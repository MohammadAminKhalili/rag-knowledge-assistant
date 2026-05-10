"""
RAG Project — STEP 4: Retriever
================================
Run after step3_embed_index.py

What this step builds:
  A multi-strategy retriever with 3 modes that can be combined:

  Strategy A — Dense Retrieval     : pure vector similarity (what Step 3 built)
  Strategy B — BM25 Sparse         : keyword-based, catches exact terms neural misses
  Strategy C — Hybrid              : A + B fused with Reciprocal Rank Fusion (RRF)
  Strategy D — Metadata Filtering  : narrow to domain/source before any search
  Strategy E — Reranking           : cross-encoder reranking of top-k candidates

  Plus a unified RAGRetriever class that wires all strategies together,
  and an interactive demo you can query from the terminal.

Install (recommended):
  pip install rank-bm25           ← BM25 sparse retrieval
  pip install sentence-transformers  ← already installed from Step 3

Usage:
  python3 src/step4_retriever.py

Input  : data/processed/chunks.jsonl       (text for BM25 index)
         data/vector_store/                 (ChromaDB for dense retrieval)
Output : data/processed/retriever_report.json
         Interactive retrieval demo in the terminal
"""

import json
import math
import time
import re
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

# ══════════════════════════════════════════════════════════════════════════
# PATHS & CONFIG
# ══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_DIR    = PROJECT_ROOT / "data" / "vector_store"
CHUNKS_FILE   = PROCESSED_DIR / "chunks.jsonl"
REPORT_FILE   = PROCESSED_DIR / "retriever_report.json"

CONFIG = {
    "collection_name": "rag_knowledge_base",
    "top_k_dense":     20,     # candidates from vector search
    "top_k_bm25":      20,     # candidates from BM25
    "top_k_final":      5,     # results returned to caller
    "rrf_k":           60,     # RRF constant (standard = 60)
    "rerank_enabled":  False,  # set True if cross-encoder is available
    # Embedding model — must match what was used in Step 3
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
}

# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════

def log(msg, tag="✓"):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {tag}  {msg}")

def warn(msg):
    log(msg, "!")

def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

# ══════════════════════════════════════════════════════════════════════════
# EMBEDDING LOADER
# Reuses the same model from Step 3 — must be identical for queries
# ══════════════════════════════════════════════════════════════════════════

def load_embedder():
    """
    Loads the same embedding model used in Step 3.
    CRITICAL: query embeddings must come from the same model as document
    embeddings, otherwise cosine similarity scores are meaningless.
    Falls back to TF-IDF if sentence-transformers is unavailable.
    """
    try:
        from sentence_transformers import SentenceTransformer
        log(f"Loading embedding model: {CONFIG['embedding_model'].split('/')[-1]} …")
        model = SentenceTransformer(CONFIG["embedding_model"])
        log("Embedding model ready")

        def embed(texts):
            vecs = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vecs.tolist()

        return embed, "neural"

    except Exception as e:
        warn(f"Neural embedder unavailable ({e}), using TF-IDF fallback")
        # Load TF-IDF state from chunks (rebuild vocabulary)
        chunks = load_jsonl(CHUNKS_FILE)
        return _build_tfidf_embedder(chunks), "tfidf"


def _build_tfidf_embedder(chunks):
    """Rebuild TF-IDF+SVD embedder from corpus (mirrors Step 3 Tier 2)."""
    import numpy as np

    STOP = set("a an the is are was were be been have has had do does did will would could should may might and or but not so of in on at to for with by from this that".split())

    def tok(text):
        return [w.strip(".,;:!?\"()") for w in text.lower().split()
                if len(w) > 2 and w not in STOP and w.strip(".,;:!?\"()").isalpha()]

    texts = [c["text"] for c in chunks]
    df = Counter()
    for t in texts:
        df.update(set(tok(t)))
    vocab = {w: i for i, (w, _) in enumerate(df.most_common(8000))}
    n = len(texts)
    idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.most_common(8000)}

    def vec_batch(batch_texts):
        V = len(vocab)
        M = np.zeros((len(batch_texts), V), dtype=np.float32)
        for i, text in enumerate(batch_texts):
            tks = tok(text)
            if not tks:
                continue
            tf = Counter(tks)
            for w, c in tf.items():
                if w in vocab:
                    M[i, vocab[w]] = (c / len(tks)) * idf[w]
            nrm = np.linalg.norm(M[i]) + 1e-9
            M[i] /= nrm
        return M

    rows = []
    for i in range(0, len(texts), 500):
        rows.append(vec_batch(texts[i:i+500]))
    M_full = np.vstack(rows)
    np.random.seed(42)
    k = 128
    Omega = np.random.randn(M_full.shape[1], k).astype(np.float32)
    Y = M_full @ Omega
    Q, _ = np.linalg.qr(Y)
    for _ in range(3):
        Z = M_full.T @ Q; Q2, _ = np.linalg.qr(Z)
        Y = M_full @ Q2;  Q, _  = np.linalg.qr(Y)
    B = Q.T @ M_full
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    Vt = Vt[:k]

    def embed(texts_in):
        tfidf = vec_batch(texts_in)
        lsa   = tfidf @ Vt.T
        nrm   = np.linalg.norm(lsa, axis=1, keepdims=True) + 1e-9
        return (lsa / nrm).tolist()

    return embed


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY A — DENSE RETRIEVAL (vector similarity)
# ══════════════════════════════════════════════════════════════════════════

# Dense retrieval encodes the query into the same vector space as documents.
# ChromaDB's HNSW index finds the approximate nearest neighbours in milliseconds
# even for 100k+ vectors. The result is ranked by cosine similarity.
# Best for: semantic similarity, paraphrase matching, cross-lingual queries.
# Weakness: misses rare keywords and exact technical terms.

class DenseRetriever:
    def __init__(self, embed_fn):
        import chromadb
        self._embed   = embed_fn
        self._client  = chromadb.PersistentClient(path=str(VECTOR_DIR))
        self._col     = self._client.get_collection(CONFIG["collection_name"])
        log(f"Dense retriever ready  ({self._col.count():,} vectors)")

    def retrieve(self, query: str, top_k: int = None,
                 domain_filter: str = None) -> list[dict]:
        """
        Query the vector index.
        Returns a list of result dicts with text, metadata, and score.

        domain_filter: if set, only search within this domain (e.g. "Law")
        This is ChromaDB metadata filtering — applied BEFORE vector search,
        so it's fast and doesn't degrade with corpus size.
        """
        k     = top_k or CONFIG["top_k_dense"]
        q_vec = self._embed([query])[0]

        where = {"domain": {"$eq": domain_filter}} if domain_filter else None

        res = self._col.query(
            query_embeddings=[q_vec],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        results = []
        for doc, meta, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            # ChromaDB cosine distance: 0=identical, 2=opposite
            # Convert → similarity score [0, 1]
            score = 1 - dist / 2
            results.append({
                "text":     doc,
                "domain":   meta.get("domain", ""),
                "title":    meta.get("title",  ""),
                "source":   meta.get("source", ""),
                "tags":     meta.get("tags",   ""),
                "score":    round(score, 4),
                "strategy": "dense",
            })
        return results


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY B — BM25 SPARSE RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════

# BM25 (Best Match 25) is the gold standard keyword retrieval algorithm,
# used by Elasticsearch and most search engines. It improves on TF-IDF with:
#   - Term saturation: doubling word frequency doesn't double the score
#   - Document length normalisation: short docs aren't penalised
#
# BM25 formula:
#   score(q,d) = Σ IDF(t) * TF(t,d) * (k+1) / (TF(t,d) + k*(1-b+b*|d|/avgdl))
#   where k=1.5 (saturation), b=0.75 (length norm), avgdl=avg doc length
#
# Best for: exact keyword matching, technical terms, product codes, names.
# Weakness: no semantic understanding — "heart attack" ≠ "myocardial infarction".
# Together with dense retrieval this is called HYBRID SEARCH.

class BM25Retriever:
    def __init__(self, chunks: list[dict]):
        self._chunks = chunks
        self._ids    = [c["chunk_id"] for c in chunks]
        self._texts  = [c["text"]     for c in chunks]
        self._meta   = {c["chunk_id"]: c for c in chunks}

        # Try rank_bm25 library first; fall back to our own implementation
        try:
            from rank_bm25 import BM25Okapi
            tokenised       = [self._tokenise(t) for t in self._texts]
            self._bm25      = BM25Okapi(tokenised)
            self._mode      = "rank_bm25"
            log(f"BM25 index ready  (rank_bm25, {len(chunks):,} docs)")
        except ImportError:
            warn("rank_bm25 not installed → using built-in BM25 implementation")
            warn("For speed on large corpora: pip install rank-bm25")
            self._build_bm25(chunks)
            self._mode = "builtin"
            log(f"BM25 index ready  (built-in, {len(chunks):,} docs)")

    # ── tokeniser ────────────────────────────────────────────────────────
    _STOP = set("a an the is are was were be been have has had do does did will would could should may might and or but not so yet of in on at to for with by from this that these those i we you he she it they".split())

    def _tokenise(self, text: str) -> list[str]:
        tokens = re.findall(r"\b[a-z][a-z0-9]{1,}\b", text.lower())
        return [t for t in tokens if t not in self._STOP]

    # ── built-in BM25 implementation ─────────────────────────────────────
    def _build_bm25(self, chunks):
        """Pure-Python BM25Okapi — no external dependencies."""
        k1, b = 1.5, 0.75
        corpus_tok  = [self._tokenise(c["text"]) for c in chunks]
        avgdl       = sum(len(d) for d in corpus_tok) / max(len(corpus_tok), 1)
        N           = len(corpus_tok)

        # Build inverted index: term → {doc_idx: term_freq}
        inv_idx     = defaultdict(dict)
        for idx, toks in enumerate(corpus_tok):
            tf = Counter(toks)
            for term, freq in tf.items():
                inv_idx[term][idx] = freq

        # IDF per term
        idf = {}
        for term, posting in inv_idx.items():
            df       = len(posting)
            idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)

        self._corpus_tok = corpus_tok
        self._inv_idx    = inv_idx
        self._idf        = idf
        self._avgdl      = avgdl
        self._k1         = k1
        self._b          = b

    def _score_builtin(self, query_tokens: list[str]) -> list[float]:
        k1, b     = self._k1, self._b
        N         = len(self._corpus_tok)
        scores    = [0.0] * N
        for term in query_tokens:
            if term not in self._inv_idx:
                continue
            idf_val = self._idf[term]
            for doc_idx, tf in self._inv_idx[term].items():
                dl    = len(self._corpus_tok[doc_idx])
                numer = tf * (k1 + 1)
                denom = tf + k1 * (1 - b + b * dl / self._avgdl)
                scores[doc_idx] += idf_val * numer / denom
        return scores

    # ── public API ────────────────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = None,
                 domain_filter: str = None) -> list[dict]:
        """
        BM25 retrieval. Optionally filter by domain after scoring.
        domain_filter is post-hoc here (BM25 has no native metadata filter).
        """
        k      = top_k or CONFIG["top_k_bm25"]
        q_toks = self._tokenise(query)

        if self._mode == "rank_bm25":
            raw_scores = self._bm25.get_scores(q_toks)
        else:
            raw_scores = self._score_builtin(q_toks)

        # Pair with index and sort descending
        ranked = sorted(enumerate(raw_scores), key=lambda x: -x[1])

        results = []
        for idx, score in ranked:
            if score <= 0:
                break
            chunk = self._chunks[idx]
            if domain_filter and chunk.get("domain") != domain_filter:
                continue
            results.append({
                "text":     chunk["text"],
                "domain":   chunk.get("domain", ""),
                "title":    chunk.get("title",  ""),
                "source":   chunk.get("source", ""),
                "tags":     ",".join(chunk.get("tags", [])),
                "score":    round(score, 4),
                "strategy": "bm25",
            })
            if len(results) >= k:
                break
        return results


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY C — HYBRID RETRIEVAL with Reciprocal Rank Fusion (RRF)
# ══════════════════════════════════════════════════════════════════════════

# Hybrid search combines dense + sparse retrieval. The challenge: their scores
# are incomparable (cosine similarity vs BM25 score). We can't just add them.
#
# Solution: Reciprocal Rank Fusion (RRF)
#   RRF_score(doc) = Σ  1 / (k + rank_i(doc))
#
# Where rank_i is the position of the document in retriever i's ranking
# and k=60 is a smoothing constant. RRF only uses ranks, not raw scores,
# so it's immune to score scale differences. It was shown in 2009 to
# consistently outperform any single retrieval method on standard benchmarks.
#
# Production systems like Elasticsearch, Weaviate and Pinecone all implement
# some form of hybrid search + RRF.

def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 60
) -> list[dict]:
    """
    Fuse multiple ranked result lists using RRF.
    Each list is a ranking from a different retrieval strategy.

    RRF formula: score(d) = Σ_i  1 / (k + rank_i(d))
    Higher = better. Documents appearing in multiple lists get boosted.
    """
    # Use text as the unique identifier for deduplication
    rrf_scores  = defaultdict(float)
    doc_records = {}   # text → best result dict

    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):
            key = doc["text"][:100]   # first 100 chars as dedup key
            rrf_scores[key]  += 1.0 / (k + rank)
            if key not in doc_records:
                doc_records[key] = doc

    # Sort by fused score
    fused = sorted(rrf_scores.items(), key=lambda x: -x[1])

    results = []
    for key, score in fused:
        entry          = dict(doc_records[key])
        entry["score"] = round(score, 6)
        entry["strategy"] = "hybrid_rrf"
        results.append(entry)

    return results


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY D — RERANKER  (cross-encoder, optional)
# ══════════════════════════════════════════════════════════════════════════

# First-stage retrieval (dense/BM25/hybrid) is fast but coarse.
# A cross-encoder reranker reads the full (query, document) pair together
# and scores relevance much more accurately — but is too slow for full corpus.
#
# The two-stage pattern (retrieve-then-rerank) is standard in production:
#   Stage 1: retrieve top-50 candidates cheaply (ms)
#   Stage 2: rerank top-50 with cross-encoder (100-500ms)
#   Return: top-5 high-precision results
#
# Popular cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2

class CrossEncoderReranker:
    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        log(f"Loading cross-encoder: {self.MODEL} …")
        self._model = CrossEncoder(self.MODEL)
        log("Cross-encoder reranker ready")

    def rerank(self, query: str, candidates: list[dict],
               top_k: int = None) -> list[dict]:
        """
        Score each (query, candidate_text) pair and re-sort.
        Returns top_k results with updated scores.
        """
        k      = top_k or CONFIG["top_k_final"]
        pairs  = [[query, c["text"]] for c in candidates]
        scores = self._model.predict(pairs)

        # Attach scores and sort
        for c, s in zip(candidates, scores):
            c["rerank_score"] = round(float(s), 4)
            c["strategy"]     = "reranked"

        reranked = sorted(candidates, key=lambda x: -x["rerank_score"])
        return reranked[:k]


# ══════════════════════════════════════════════════════════════════════════
# UNIFIED RAGRetriever
# ══════════════════════════════════════════════════════════════════════════

# This class is the single entry point for the full pipeline.
# It wires all strategies together and exposes a clean .retrieve() API
# that Step 5 (LLM generation) and Step 6 (chatbot) will call.

class RAGRetriever:
    """
    Multi-strategy retriever for the RAG pipeline.

    Usage:
        retriever = RAGRetriever()
        results   = retriever.retrieve("What is quantum entanglement?")
        for r in results:
            print(r["score"], r["domain"], r["text"][:80])
    """

    def __init__(self):
        log("Initialising RAGRetriever …")
        chunks            = load_jsonl(CHUNKS_FILE)
        self._embed, mode = load_embedder()
        self._dense       = DenseRetriever(self._embed)
        self._bm25        = BM25Retriever(chunks)
        self._reranker    = None

        if CONFIG["rerank_enabled"]:
            try:
                self._reranker = CrossEncoderReranker()
            except Exception as e:
                warn(f"Reranker unavailable: {e}")

        log(f"RAGRetriever ready  [embed={mode}  reranker={'yes' if self._reranker else 'no'}]")

    def retrieve(
        self,
        query:         str,
        strategy:      str  = "hybrid",   # "dense" | "bm25" | "hybrid"
        top_k:         int  = None,
        domain_filter: str  = None,       # e.g. "Law", "Medicine"
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query         : natural language question or search phrase
            strategy      : retrieval strategy to use
            top_k         : number of results (default from CONFIG)
            domain_filter : restrict search to one domain

        Returns:
            list of dicts with keys: text, domain, title, score, strategy
        """
        k = top_k or CONFIG["top_k_final"]
        t0 = time.time()

        if strategy == "dense":
            candidates = self._dense.retrieve(
                query, top_k=k * 4, domain_filter=domain_filter
            )

        elif strategy == "bm25":
            candidates = self._bm25.retrieve(
                query, top_k=k * 4, domain_filter=domain_filter
            )

        elif strategy == "hybrid":
            dense_res = self._dense.retrieve(
                query, top_k=CONFIG["top_k_dense"], domain_filter=domain_filter
            )
            bm25_res  = self._bm25.retrieve(
                query, top_k=CONFIG["top_k_bm25"], domain_filter=domain_filter
            )
            candidates = reciprocal_rank_fusion(
                [dense_res, bm25_res], k=CONFIG["rrf_k"]
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}. Use dense | bm25 | hybrid")

        # Optional reranking stage
        if self._reranker and len(candidates) > k:
            results = self._reranker.rerank(query, candidates[:50], top_k=k)
        else:
            results = candidates[:k]

        elapsed = round(time.time() - t0, 3)
        for r in results:
            r["latency_ms"] = round(elapsed * 1000)

        return results

    def retrieve_with_context(self, query: str, **kwargs) -> dict:
        """
        Returns results plus a formatted context string ready for LLM prompting.
        This is what Step 5 (LLM generation) will call directly.
        """
        results = self.retrieve(query, **kwargs)
        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[Source {i} | {r['domain']} | {r['title']}]\n{r['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)
        return {
            "query":    query,
            "context":  context,
            "results":  results,
            "n_sources": len(results),
        }


# ══════════════════════════════════════════════════════════════════════════
# EVALUATION — measure retrieval quality on our Q&A set
# ══════════════════════════════════════════════════════════════════════════

# We evaluate retrieval quality using two standard metrics:
#
# Hit Rate @k (Recall@k):
#   What fraction of questions have the correct answer in the top-k results?
#   If k=5 and 80% of questions have the answer in top 5 → Hit Rate = 0.80
#
# MRR (Mean Reciprocal Rank):
#   Average of 1/rank for the first correct result.
#   If the answer is always #1 → MRR = 1.0
#   If the answer is always #3 → MRR = 0.33
#   MRR penalises having the right answer buried deep in results.
#
# These metrics let us compare strategies objectively and tune CONFIG parameters.

def evaluate_retrieval(retriever: RAGRetriever) -> dict:
    """
    Run retrieval over the Q&A eval set and compute Hit Rate and MRR
    for each strategy. Uses the 'support' paragraph as ground truth.
    """
    qa_files = list((PROJECT_ROOT / "data" / "raw").glob("*_qa.jsonl"))
    qa_pairs = []
    for f in qa_files:
        qa_pairs.extend(load_jsonl(f))

    # Only use original (non-augmented) Q&A with non-empty support text
    qa_pairs = [
        q for q in qa_pairs
        if q.get("support", "").strip()
        and q.get("split") in ("test", "validation")
    ][:50]    # limit to 50 for speed

    if not qa_pairs:
        warn("No eval Q&A pairs found — skipping evaluation")
        return {}

    log(f"Evaluating on {len(qa_pairs)} Q&A pairs …")

    strategies = ["dense", "bm25", "hybrid"]
    eval_results = {}

    for strategy in strategies:
        hits = 0
        reciprocal_ranks = []

        for qa in qa_pairs:
            query   = qa["question"]
            support = qa["support"].strip()
            # Gold: first 80 chars of the support paragraph
            gold_snippet = support[:80].lower()

            results = retriever.retrieve(query, strategy=strategy, top_k=5)

            found_at = None
            for rank, r in enumerate(results, 1):
                if gold_snippet[:40] in r["text"].lower():
                    found_at = rank
                    break

            if found_at:
                hits += 1
                reciprocal_ranks.append(1.0 / found_at)
            else:
                reciprocal_ranks.append(0.0)

        hit_rate = hits / len(qa_pairs)
        mrr      = sum(reciprocal_ranks) / len(reciprocal_ranks)
        eval_results[strategy] = {
            "hit_rate_at_5": round(hit_rate, 3),
            "mrr":           round(mrr, 3),
            "n_queries":     len(qa_pairs),
        }
        log(f"[{strategy:<8}]  Hit@5={hit_rate:.3f}  MRR={mrr:.3f}")

    return eval_results


# ══════════════════════════════════════════════════════════════════════════
# INTERACTIVE DEMO
# ══════════════════════════════════════════════════════════════════════════

def print_results(results: list[dict], strategy: str):
    print(f"\n  Results ({strategy}) ─────────────────────────────────────")
    for i, r in enumerate(results, 1):
        sim = r.get("score", 0)
        print(f"\n  [{i}] domain={r['domain']:<14}  score={sim:.4f}  latency={r.get('latency_ms',0)}ms")
        print(f"       title  : {r['title'][:70]}")
        print(f"       text   : {r['text'][:150]}…")

def run_demo(retriever: RAGRetriever):
    """
    Run a fixed set of demonstration queries across all strategies
    to show the differences between dense, BM25, and hybrid retrieval.
    """
    demo_queries = [
        ("What is quantum entanglement?",               None),
        ("How does the Federal Reserve control inflation?", None),
        ("What are the symptoms of a myocardial infarction?", None),
        ("obligations and rights of contracting parties", None),
        ("What is Kant's categorical imperative?",      None),
        ("treatment resistant depression therapy",      "Medicine"),   # domain filter
        ("interest rate monetary policy",               "Finance"),    # domain filter
    ]

    print("\n" + "="*65)
    print("  RETRIEVAL DEMO — comparing all strategies")
    print("="*65)

    for query, domain in demo_queries:
        print(f"\n\n  ── Query: \"{query}\"", end="")
        if domain:
            print(f"  [filter: {domain}]", end="")
        print()

        for strategy in ["dense", "bm25", "hybrid"]:
            results = retriever.retrieve(
                query,
                strategy=strategy,
                top_k=3,
                domain_filter=domain,
            )
            print_results(results, strategy)

        print("\n" + "─"*65)


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 4: Retriever")
    print("="*65 + "\n")

    # Build retriever
    retriever = RAGRetriever()
    print()

    # Quick demo
    run_demo(retriever)

    # Evaluation
    print("\n\n" + "="*65)
    print("  EVALUATION — retrieval quality metrics")
    print("="*65 + "\n")
    eval_results = evaluate_retrieval(retriever)

    # Save report
    report = {
        "run_at":        datetime.now().isoformat(),
        "config":        CONFIG,
        "evaluation":    eval_results,
        "strategies":    ["dense", "bm25", "hybrid"],
        "reranker":      CONFIG["rerank_enabled"],
    }
    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    log(f"Report saved → {REPORT_FILE.name}")

    # Summary
    print("\n" + "="*65)
    print("  STEP 4 COMPLETE")
    print("="*65)
    print(f"\n  Strategies built:")
    print(f"    A  Dense retrieval      vector similarity (ChromaDB HNSW)")
    print(f"    B  BM25 sparse          keyword matching  (exact terms)")
    print(f"    C  Hybrid RRF           A + B fused via Reciprocal Rank Fusion")
    print(f"    D  Metadata filter      domain/source narrowing before search")
    print(f"    E  Reranker             cross-encoder (enable in CONFIG)")

    if eval_results:
        print(f"\n  Retrieval quality (Hit@5 / MRR):")
        for strat, metrics in eval_results.items():
            print(f"    {strat:<10}  Hit@5={metrics['hit_rate_at_5']:.3f}  MRR={metrics['mrr']:.3f}")

    print(f"\n  RAGRetriever is ready for Step 5 (LLM generation)")
    print(f"  Import it with:")
    print(f"    from step4_retriever import RAGRetriever")
    print(f"    retriever = RAGRetriever()")
    print(f"    ctx = retriever.retrieve_with_context('your question here')")
    print(f"\n  Next step → python3 src/step5_rag_pipeline.py")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()