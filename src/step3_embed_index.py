"""
RAG Project — STEP 3: Embed & Index into ChromaDB
==================================================
Run after step2_preprocess.py

What this step does:
  1. Loads all processed chunks from data/processed/chunks.jsonl
  2. Builds embeddings for every chunk (auto-selects best available method):
       Tier 1  →  sentence-transformers  all-MiniLM-L6-v2  (384-dim, best quality)
       Tier 2  →  TF-IDF + randomised SVD  (128-dim, pure numpy, zero install)
  3. Stores chunks + embeddings in ChromaDB (persistent, on disk)
  4. Runs a smoke-test to verify retrieval works
  5. Saves an index report

Install (recommended, run once before this step):
  pip install sentence-transformers chromadb

Usage:
  python3 src/step3_embed_index.py

Input  : data/processed/chunks.jsonl
Output : data/vector_store/            (ChromaDB files)
         data/processed/index_report.json
"""

import json
import math
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter

# ══════════════════════════════════════════════════════════════════════════
# PATHS & CONFIG
# ══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_DIR    = PROJECT_ROOT / "data" / "vector_store"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
REPORT_FILE = PROCESSED_DIR / "index_report.json"

CONFIG = {
    "collection_name":  "rag_knowledge_base",
    "batch_size":        256,
    "tfidf_vocab_size": 10000,
    "tfidf_svd_dim":     128,
    "distance_metric":  "cosine",
    "smoke_queries": [
        "What is quantum mechanics and how does it work?",
        "How does inflation affect interest rates?",
        "What are the symptoms and treatment of diabetes?",
        "What makes a contract legally valid?",
        "What did Kant argue about moral duty?",
    ],
}

# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════

def log(msg, tag="✓"):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {tag}  {msg}")

def warn(msg):
    log(msg, tag="!")

def progress(cur, total, label=""):
    pct = int(cur / total * 42)
    bar = "█" * pct + "░" * (42 - pct)
    print(f"\r  [{bar}] {cur:>6}/{total}  {label}", end="", flush=True)

def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def batches(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

# ══════════════════════════════════════════════════════════════════════════
# TIER 1 — NEURAL EMBEDDER (sentence-transformers)
# ══════════════════════════════════════════════════════════════════════════

# sentence-transformers uses a pre-trained BERT-style model to convert text
# into 384-dimensional dense vectors. Semantically similar sentences end up
# close in this vector space — "heart attack" and "myocardial infarction"
# will be near each other even though they share no words.
# This is the key advantage over TF-IDF for RAG retrieval.

class NeuralEmbedder:
    MODELS = [
        "sentence-transformers/all-MiniLM-L6-v2",        # 80 MB, best everyday choice
        "sentence-transformers/paraphrase-MiniLM-L3-v2",  # 60 MB, faster, slightly lower quality
        "sentence-transformers/all-mpnet-base-v2",         # 420 MB, highest quality
    ]

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        for model_id in self.MODELS:
            try:
                log(f"Loading model: {model_id} …")
                self._model     = SentenceTransformer(model_id)
                self.model_name = model_id.split("/")[-1]
                self.dim        = self._model.get_sentence_embedding_dimension()
                log(f"Loaded  ✓  dim={self.dim}")
                return
            except Exception as e:
                warn(f"Could not load {model_id}: {e}")
        raise RuntimeError("No model loaded.")

    def embed(self, texts):
        vecs = self._model.encode(
            texts,
            batch_size=CONFIG["batch_size"],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vecs.tolist()

    tier = "Tier 1 — neural (sentence-transformers)"


# ══════════════════════════════════════════════════════════════════════════
# TIER 2 — TF-IDF + RANDOMISED SVD (pure numpy)
# ══════════════════════════════════════════════════════════════════════════

# TF-IDF scores each word by how frequent it is in a document (TF) times
# how rare it is across all documents (IDF). Rare words that appear often
# in a specific doc are its best descriptors.
#
# SVD (Singular Value Decomposition) then compresses the sparse word matrix
# into dense 128-dim vectors capturing latent topics. This is called LSA
# (Latent Semantic Analysis) — the classical predecessor to neural embeddings.
#
# Randomised SVD avoids the heavy BLAS routines of full SVD, making it
# stable on any hardware.

class TFIDFEmbedder:

    _STOP = set("""
        a an the is are was were be been being have has had do does did will would
        could should may might must shall can i we you he she it they them their
        this that these those of in on at to for with by from up about into through
        during before after above below and or but not so yet both either neither
        nor as if then once just also only very quite rather such when where which
        who what how all any each every both few more most other some such than too
        very s t can will just don should now d ll m o re ve ain aren couldn didn
        doesn hadn hasn haven isn ma mightn needn shan shouldn wasn weren won wouldn
    """.split())

    def __init__(self, corpus_texts):
        log("Building TF-IDF vocabulary …")
        self._build_vocab(corpus_texts)
        self.dim = min(CONFIG["tfidf_svd_dim"], len(self.vocab) - 1, len(corpus_texts) - 1)
        log(f"Vocab: {len(self.vocab):,} terms  |  SVD dim: {self.dim}")
        self._fit(corpus_texts)
        log("TF-IDF + SVD embedder ready")
        self.model_name = f"tfidf_svd_d{self.dim}"

    def _tok(self, text):
        return [
            w.strip(".,;:!?\"'()[]") for w in text.lower().split()
            if len(w) > 2
            and w not in self._STOP
            and w.strip(".,;:!?\"'()[]").isalpha()
        ]

    def _build_vocab(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(self._tok(t)))
        top = df.most_common(CONFIG["tfidf_vocab_size"])
        self.vocab = {w: i for i, (w, _) in enumerate(top)}
        n = len(texts)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in top}

    def _vec_batch(self, texts):
        V = len(self.vocab)
        M = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = self._tok(text)
            if not toks:
                continue
            tf = Counter(toks)
            for w, c in tf.items():
                if w in self.vocab:
                    M[i, self.vocab[w]] = (c / len(toks)) * self.idf[w]
            nrm = np.linalg.norm(M[i]) + 1e-9
            M[i] /= nrm
        return M

    @staticmethod
    def _rand_svd(M, k, n_iter=4):
        """Randomised truncated SVD — stable on all hardware."""
        _, n = M.shape
        Omega = np.random.randn(n, k).astype(np.float32)
        Y     = M @ Omega
        Q, _  = np.linalg.qr(Y)
        for _ in range(n_iter):
            Z       = M.T @ Q
            Q2, _   = np.linalg.qr(Z)
            Y       = M @ Q2
            Q, _    = np.linalg.qr(Y)
        B        = Q.T @ M
        Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
        return Q @ Ub, S, Vt

    def _fit(self, texts):
        log("Building TF-IDF matrix …")
        rows = []
        for i in range(0, len(texts), 500):
            rows.append(self._vec_batch(texts[i:i+500]))
            progress(min(i+500, len(texts)), len(texts), "tfidf")
        M = np.vstack(rows)
        print()
        log(f"Matrix {M.shape}  |  running randomised SVD …")
        np.random.seed(42)
        _, S, Vt = self._rand_svd(M, k=self.dim)
        self._Vt       = Vt[:self.dim]
        explained      = S[:self.dim].sum() / (S.sum() + 1e-9) * 100
        log(f"SVD done  explained variance ≈ {explained:.1f}%")

    def embed(self, texts):
        tfidf = self._vec_batch(texts)
        lsa   = tfidf @ self._Vt.T
        nrm   = np.linalg.norm(lsa, axis=1, keepdims=True) + 1e-9
        return (lsa / nrm).tolist()

    tier = "Tier 2 — TF-IDF + randomised SVD (numpy)"


# ══════════════════════════════════════════════════════════════════════════
# AUTO-SELECT EMBEDDER
# ══════════════════════════════════════════════════════════════════════════

def get_embedder(texts):
    """
    Auto-selects the best available embedder.
    Tier 1: sentence-transformers (neural, best quality) — used when installed.
    Tier 2: TF-IDF + SVD (pure numpy, zero extra install) — automatic fallback.

    NOTE: The first run downloads the model (~80 MB). Subsequent runs use
    the local cache and start in seconds.
    """
    try:
        import sentence_transformers   # noqa: F401
        log("sentence-transformers found → Tier 1 neural embedder")
        return NeuralEmbedder()
    except ImportError:
        warn("sentence-transformers not installed → Tier 2 TF-IDF+SVD fallback")
        warn("Install for better quality:  pip install sentence-transformers")
        return TFIDFEmbedder(texts)
    except Exception as e:
        warn(f"Neural embedder error ({e}) → Tier 2 TF-IDF+SVD fallback")
        return TFIDFEmbedder(texts)


# ══════════════════════════════════════════════════════════════════════════
# BUILD CHROMADB INDEX
# ══════════════════════════════════════════════════════════════════════════

# ChromaDB is a vector database — it stores embeddings alongside metadata
# and supports fast approximate nearest-neighbour search using HNSW graphs.
# We supply embeddings ourselves (bypass ChromaDB's built-in model) for
# full control over the embedding process.
#
# Metadata filtering lets us narrow retrieval BEFORE doing vector search:
# "only search Law chunks" or "only eval-eligible chunks". This is much
# faster than post-filtering and a key production RAG pattern.

def build_index(chunks, embedder):
    import chromadb

    log(f"Opening ChromaDB at {VECTOR_DIR} …")
    client = chromadb.PersistentClient(path=str(VECTOR_DIR))

    # Drop old collection so re-runs start clean
    try:
        client.delete_collection(CONFIG["collection_name"])
        warn("Dropped existing collection (fresh re-index)")
    except Exception:
        pass

    collection = client.create_collection(
        name     = CONFIG["collection_name"],
        metadata = {"hnsw:space": CONFIG["distance_metric"]},
    )
    log(f"Collection created  (metric={CONFIG['distance_metric']})")
    print()

    texts = [c["text"]     for c in chunks]
    ids   = [c["chunk_id"] for c in chunks]
    n     = len(chunks)

    # ── Embed ──────────────────────────────────────────────────────────
    print(f"  Embedding {n:,} chunks …")
    t0   = time.time()
    embs = []
    for b_i, batch_t in enumerate(batches(texts, CONFIG["batch_size"])):
        progress(b_i * CONFIG["batch_size"], n, "embedding")
        embs.extend(embedder.embed(batch_t))
    progress(n, n, "embedding")
    t_embed = time.time() - t0
    print()
    log(f"Embedded  {n:,} chunks  {t_embed:.1f}s  ({n/t_embed:.0f} chunks/s)")
    print()

    # ── Metadata — ChromaDB only accepts str / int / float / bool ──────
    def meta(c):
        return {
            "source":        str(c.get("source", "")),
            "domain":        str(c.get("domain", "")),
            "title":         str(c.get("title",  ""))[:200],
            "word_count":    int(c.get("word_count",    0)),
            "quality_score": float(c.get("quality_score", 0.0)),
            "is_augmented":  bool(c.get("is_augmented",  False)),
            "eval_eligible": bool(c.get("eval_eligible", True)),
            "chunk_index":   int(c.get("chunk_index",    0)),
            "fk_grade":      float(c.get("fk_grade",     0.0)),
            "tags":          ",".join(c.get("tags", [])),
        }

    # ── Insert ─────────────────────────────────────────────────────────
    print(f"  Inserting into ChromaDB …")
    t1 = time.time()
    chunk_bs = list(batches(chunks, CONFIG["batch_size"]))
    emb_bs   = list(batches(embs,   CONFIG["batch_size"]))
    id_bs    = list(batches(ids,    CONFIG["batch_size"]))

    for b_i, (cb, eb, ib) in enumerate(zip(chunk_bs, emb_bs, id_bs)):
        progress(b_i * CONFIG["batch_size"], n, "inserting")
        collection.add(
            ids        = ib,
            embeddings = eb,
            documents  = [c["text"] for c in cb],
            metadatas  = [meta(c)   for c in cb],
        )
    progress(n, n, "inserting")
    t_insert = time.time() - t1
    print()
    log(f"Inserted  {collection.count():,} vectors  {t_insert:.1f}s")

    return {
        "embed_time_sec":  round(t_embed, 2),
        "insert_time_sec": round(t_insert, 2),
        "total_vectors":   collection.count(),
        "embedding_dim":   len(embs[0]) if embs else 0,
        "embedder_model":  embedder.model_name,
        "embedder_tier":   embedder.tier,
    }


# ══════════════════════════════════════════════════════════════════════════
# SMOKE TEST — verify the index works
# ══════════════════════════════════════════════════════════════════════════

# We immediately query the freshly built index with real questions.
# cosine distance in ChromaDB is in range [0, 2]:
#   0 = identical vectors, 2 = opposite vectors
# We convert to a similarity score: sim = 1 - dist/2  →  range [0, 1]
# A score above 0.5 means a good match; above 0.7 is excellent.

def smoke_test(embedder):
    import chromadb
    client     = chromadb.PersistentClient(path=str(VECTOR_DIR))
    collection = client.get_collection(CONFIG["collection_name"])

    print()
    print("  ── Smoke test: plain retrieval ─────────────────────────────")
    results = []
    for q in CONFIG["smoke_queries"]:
        q_vec  = embedder.embed([q])[0]
        res    = collection.query(
            query_embeddings=[q_vec],
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )
        top_doc  = res["documents"][0][0]
        top_meta = res["metadatas"][0][0]
        top_dist = res["distances"][0][0]
        sim      = round(1 - top_dist / 2, 3)

        print(f"\n  Q: {q}")
        print(f"  ↳ [{top_meta['domain']}]  sim={sim}")
        print(f"     \"{top_doc[:110]}…\"")
        results.append({"query": q, "domain": top_meta["domain"],
                        "sim": sim, "excerpt": top_doc[:200]})

    # Metadata-filtered query (domain=Law only)
    print(f"\n  ── Metadata filter test (domain = Law) ─────────────────────")
    q_vec    = embedder.embed(["rights and obligations between parties"])[0]
    filtered = collection.query(
        query_embeddings=[q_vec],
        n_results=3,
        where={"domain": {"$eq": "Law"}},
        include=["documents", "metadatas", "distances"],
    )
    for doc, m, d in zip(filtered["documents"][0],
                         filtered["metadatas"][0],
                         filtered["distances"][0]):
        sim = round(1 - d / 2, 3)
        print(f"  ↳ [{m['domain']}]  sim={sim}  \"{doc[:100]}…\"")

    # Domain stats
    print(f"\n  ── Collection stats ────────────────────────────────────────")
    total = collection.count()
    print(f"  Total vectors in index : {total:,}")
    return results


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 3: Embed & Index")
    print("="*65 + "\n")

    log(f"Loading {CHUNKS_FILE.name} …")
    chunks = load_jsonl(CHUNKS_FILE)
    log(f"Loaded {len(chunks):,} chunks")

    domain_counts = Counter(c.get("domain", "?") for c in chunks)
    print(f"\n  Domain distribution:")
    for d, n in sorted(domain_counts.items(), key=lambda x: -x[1]):
        print(f"    {d:<25} {n:>6,}")
    print()

    texts    = [c["text"] for c in chunks]
    embedder = get_embedder(texts)
    print()

    stats        = build_index(chunks, embedder)
    smoke_results = smoke_test(embedder)

    # ── Save report ─────────────────────────────────────────────────────
    report = {
        "run_at":          datetime.now().isoformat(),
        "config":          CONFIG,
        "chunks_indexed":  len(chunks),
        "domain_counts":   dict(domain_counts),
        "index_stats":     stats,
        "smoke_test":      smoke_results,
        "vector_store":    str(VECTOR_DIR),
    }
    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    log(f"Report saved → {REPORT_FILE.name}")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  STEP 3 COMPLETE")
    print("="*65)
    print(f"\n  Embedder    : {stats['embedder_tier']}")
    print(f"  Model       : {stats['embedder_model']}")
    print(f"  Vector dim  : {stats['embedding_dim']}")
    print(f"  Vectors     : {stats['total_vectors']:,}")
    print(f"  Embed time  : {stats['embed_time_sec']}s")
    print(f"  Insert time : {stats['insert_time_sec']}s")
    print(f"\n  Vector DB   : {VECTOR_DIR}")
    print(f"\n  Embedding tiers (auto-selected at startup):")
    print(f"    Tier 1  sentence-transformers all-MiniLM-L6-v2  ← install for best results")
    print(f"    Tier 2  TF-IDF + randomised SVD (pure numpy)    ← used as fallback")
    print(f"\n  Next step → python3 src/step4_retriever.py")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()