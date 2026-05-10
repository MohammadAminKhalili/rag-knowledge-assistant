"""
RAG Project — STEP 5: Full RAG Pipeline (Retrieval + LLM Generation)
======================================================================
Run after step4_retriever.py

What this step builds:
  The complete RAG pipeline that ties everything together:

  1. RAGPipeline class   — retrieves context → builds prompt → calls LLM → returns answer
  2. Multi-LLM support   — Claude API (cloud) + Ollama (local free) + mock (offline demo)
  3. Prompt engineering  — structured system prompt with citation instructions
  4. Source citations    — every answer lists which sources it used
  5. Streaming support   — token-by-token output like ChatGPT
  6. Evaluation (RAGAS-style) — faithfulness, answer relevance, context precision
  7. Interactive CLI     — ask questions from the terminal right now

LLM options (pick one):
  Option A  Anthropic Claude API  →  pip install anthropic
                                     set ANTHROPIC_API_KEY=sk-ant-...
  Option B  Ollama (local, free)  →  install ollama from https://ollama.com
                                     run: ollama pull llama3.2
  Option C  Mock LLM              →  no install, works offline, good for testing

Usage:
  python3 src/step5_rag_pipeline.py

  # With Claude API:
  set ANTHROPIC_API_KEY=sk-ant-...        (Windows)
  export ANTHROPIC_API_KEY=sk-ant-...     (Mac/Linux)
  python3 src/step5_rag_pipeline.py --llm claude

  # With Ollama (must have Ollama running):
  python3 src/step5_rag_pipeline.py --llm ollama

Input  : data/processed/chunks.jsonl   + data/vector_store/
Output : data/processed/rag_report.json
         Interactive Q&A session in the terminal
"""

import os
import sys
import json
import time
import math
import re
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from typing import Iterator

# ══════════════════════════════════════════════════════════════════════════
# PATHS & CONFIG
# ══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_DIR    = PROJECT_ROOT / "data" / "vector_store"
CHUNKS_FILE   = PROCESSED_DIR / "chunks.jsonl"
REPORT_FILE   = PROCESSED_DIR / "rag_report.json"

CONFIG = {
    # Retrieval
    "retrieval_strategy": "hybrid",   # dense | bm25 | hybrid
    "top_k":              5,          # context chunks per query
    "collection_name":    "rag_knowledge_base",

    # Generation
    "llm_provider":       "auto",     # auto | claude | ollama | mock
    "claude_model":       "claude-sonnet-4-6",
    "ollama_model":       "llama3.2",
    "ollama_url":         "http://localhost:11434",
    "max_tokens":         1024,
    "temperature":        0.1,        # low = more factual, less creative

    # Prompt
    "system_prompt": """You are a precise, helpful research assistant with access to a curated knowledge base covering Science, Medicine, Law, Finance, and Philosophy.

Your job:
1. Answer the user's question using ONLY the provided context passages.
2. Cite your sources by referencing [Source N] inline, e.g. "According to [Source 1]..."
3. If the context does not contain enough information to answer, say: "I don't have enough information in my knowledge base to answer this confidently."
4. Be concise and factual. Do not speculate beyond what the sources say.
5. At the end, list the sources you used under a "Sources used:" heading.""",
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
# STEP 4 RETRIEVER — inline copy so Step 5 is self-contained
# ══════════════════════════════════════════════════════════════════════════

def _build_retriever():
    """
    Builds the full RAGRetriever from Step 4.
    Imports step4_retriever if available; otherwise rebuilds inline.
    """
    src_dir = Path(__file__).parent
    if (src_dir / "step4_retriever.py").exists():
        sys.path.insert(0, str(src_dir))
        try:
            from step4_retriever import RAGRetriever
            log("Loaded RAGRetriever from step4_retriever.py")
            return RAGRetriever()
        except Exception as e:
            warn(f"Could not import step4_retriever ({e}), rebuilding inline")

    # Inline rebuild (mirrors Step 4 logic)
    return _InlineRetriever()


class _InlineRetriever:
    """Minimal retriever rebuilt inline — mirrors Step 4 RAGRetriever."""

    def __init__(self):
        self._chunks = load_jsonl(CHUNKS_FILE)
        self._embed, _ = self._load_embedder()
        self._dense    = self._build_dense()
        self._bm25     = self._build_bm25()
        log(f"Inline retriever ready  ({len(self._chunks):,} chunks)")

    # ── embedder (mirrors Step 3 / Step 4) ────────────────────────────────
    def _load_embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            def embed(texts):
                return model.encode(texts, normalize_embeddings=True,
                                    show_progress_bar=False).tolist()
            return embed, "neural"
        except Exception:
            return self._tfidf_embedder(), "tfidf"

    def _tfidf_embedder(self):
        import numpy as np
        STOP = set("a an the is are was were be been have has had do does did will would could should may might and or but not so of in on at to for with by from this that".split())
        def tok(t):
            return [w.strip(".,;:!?\"()") for w in t.lower().split()
                    if len(w)>2 and w not in STOP and w.strip(".,;:!?\"()").isalpha()]
        texts = [c["text"] for c in self._chunks]
        df = Counter()
        for t in texts:
            df.update(set(tok(t)))
        vocab = {w:i for i,(w,_) in enumerate(df.most_common(8000))}
        n = len(texts)
        idf = {w: math.log((n+1)/(c+1))+1 for w,c in df.most_common(8000)}
        def vec_batch(batch):
            V = len(vocab)
            M = np.zeros((len(batch), V), dtype=np.float32)
            for i, text in enumerate(batch):
                tks = tok(text)
                if not tks: continue
                tf = Counter(tks)
                for w,c in tf.items():
                    if w in vocab:
                        M[i,vocab[w]] = (c/len(tks))*idf[w]
                nrm = np.linalg.norm(M[i])+1e-9; M[i]/=nrm
            return M
        rows = []
        for i in range(0,len(texts),500):
            rows.append(vec_batch(texts[i:i+500]))
        M_full = np.vstack(rows)
        np.random.seed(42)
        k=128; Omega=np.random.randn(M_full.shape[1],k).astype(np.float32)
        Y=M_full@Omega; Q,_=np.linalg.qr(Y)
        for _ in range(3):
            Z=M_full.T@Q; Q2,_=np.linalg.qr(Z); Y=M_full@Q2; Q,_=np.linalg.qr(Y)
        B=Q.T@M_full; _,_,Vt=np.linalg.svd(B,full_matrices=False); Vt=Vt[:k]
        def embed(texts_in):
            tfidf=vec_batch(texts_in); lsa=tfidf@Vt.T
            nrm=np.linalg.norm(lsa,axis=1,keepdims=True)+1e-9
            return (lsa/nrm).tolist()
        return embed

    def _build_dense(self):
        import chromadb
        client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        return client.get_collection(CONFIG["collection_name"])

    def _build_bm25(self):
        STOP = set("a an the is are was were be been have has had do does did will would could should may might and or but not so yet of in on at to for with by from this that these those i we you he she it they".split())
        def tok(text):
            tokens = re.findall(r"\b[a-z][a-z0-9]{1,}\b", text.lower())
            return [t for t in tokens if t not in STOP]
        k1, b = 1.5, 0.75
        corpus_tok = [tok(c["text"]) for c in self._chunks]
        avgdl = sum(len(d) for d in corpus_tok) / max(len(corpus_tok), 1)
        inv_idx = defaultdict(dict)
        for idx, toks in enumerate(corpus_tok):
            tf = Counter(toks)
            for term, freq in tf.items():
                inv_idx[term][idx] = freq
        N = len(corpus_tok)
        idf = {t: math.log((N - len(p) + 0.5) / (len(p) + 0.5) + 1)
               for t, p in inv_idx.items()}
        return {"tok": tok, "corpus_tok": corpus_tok, "inv_idx": inv_idx,
                "idf": idf, "avgdl": avgdl, "k1": k1, "b": b}

    def _dense_retrieve(self, query, top_k, domain_filter=None):
        q_vec = self._embed([query])[0]
        where = {"domain": {"$eq": domain_filter}} if domain_filter else None
        res = self._dense.query(query_embeddings=[q_vec], n_results=top_k,
                                where=where, include=["documents","metadatas","distances"])
        out = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append({"text": doc, "domain": meta.get("domain",""),
                        "title": meta.get("title",""), "score": round(1-dist/2,4),
                        "strategy": "dense"})
        return out

    def _bm25_retrieve(self, query, top_k, domain_filter=None):
        bm = self._bm25
        q_toks = bm["tok"](query)
        scores = [0.0] * len(self._chunks)
        for term in q_toks:
            if term not in bm["inv_idx"]: continue
            for doc_idx, tf in bm["inv_idx"][term].items():
                dl = len(bm["corpus_tok"][doc_idx])
                numer = tf * (bm["k1"]+1)
                denom = tf + bm["k1"]*(1 - bm["b"] + bm["b"]*dl/bm["avgdl"])
                scores[doc_idx] += bm["idf"][term] * numer/denom
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        out = []
        for idx, score in ranked:
            if score <= 0: break
            c = self._chunks[idx]
            if domain_filter and c.get("domain") != domain_filter: continue
            out.append({"text": c["text"], "domain": c.get("domain",""),
                        "title": c.get("title",""), "score": round(score,4),
                        "strategy": "bm25"})
            if len(out) >= top_k: break
        return out

    def retrieve_with_context(self, query, strategy="hybrid", top_k=5,
                               domain_filter=None):
        k = top_k
        if strategy == "dense":
            results = self._dense_retrieve(query, k, domain_filter)
        elif strategy == "bm25":
            results = self._bm25_retrieve(query, k, domain_filter)
        else:  # hybrid RRF
            dense_r = self._dense_retrieve(query, 20, domain_filter)
            bm25_r  = self._bm25_retrieve(query, 20, domain_filter)
            scores  = defaultdict(float)
            docs    = {}
            for lst in [dense_r, bm25_r]:
                for rank, d in enumerate(lst, 1):
                    key = d["text"][:80]
                    scores[key] += 1.0 / (60 + rank)
                    if key not in docs: docs[key] = d
            fused = sorted(scores.items(), key=lambda x: -x[1])
            results = []
            for key, score in fused[:k]:
                r = dict(docs[key]); r["score"] = round(score,6); r["strategy"] = "hybrid"
                results.append(r)

        parts = [f"[Source {i} | {r['domain']} | {r['title']}]\n{r['text']}"
                 for i, r in enumerate(results, 1)]
        return {
            "query":    query,
            "context":  "\n\n---\n\n".join(parts),
            "results":  results,
            "n_sources": len(results),
        }


# ══════════════════════════════════════════════════════════════════════════
# LLM PROVIDERS
# ══════════════════════════════════════════════════════════════════════════

# A RAG pipeline is LLM-agnostic — the retriever doesn't care which LLM
# generates the answer. We abstract over providers so you can swap between
# Claude (cloud), Llama (local via Ollama), or a mock for testing.
# The key interface is: generate(system, user) → str
# Streaming is also supported for a better UX.

class ClaudeLLM:
    """
    Anthropic Claude API.
    Get a free API key at: https://console.anthropic.com
    Set environment variable: ANTHROPIC_API_KEY=sk-ant-...
    """
    def __init__(self):
        import anthropic
        self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.name    = CONFIG["claude_model"]
        log(f"Claude LLM ready  ({self.name})")

    def generate(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model      = CONFIG["claude_model"],
            max_tokens = CONFIG["max_tokens"],
            system     = system,
            messages   = [{"role": "user", "content": user}],
        )
        return response.content[0].text

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield tokens one by one for real-time display."""
        with self._client.messages.stream(
            model      = CONFIG["claude_model"],
            max_tokens = CONFIG["max_tokens"],
            system     = system,
            messages   = [{"role": "user", "content": user}],
        ) as stream:
            for text in stream.text_stream:
                yield text


class OllamaLLM:
    """
    Ollama — run LLMs completely locally for free.
    Install: https://ollama.com/download
    Then:    ollama pull llama3.2   (or mistral, phi3, gemma2, etc.)
    Run:     ollama serve           (starts API server on port 11434)
    """
    def __init__(self):
        import urllib.request
        url = f"{CONFIG['ollama_url']}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                data = json.loads(r.read())
            models = [m["name"] for m in data.get("models", [])]
            if not models:
                raise RuntimeError("No models installed. Run: ollama pull llama3.2")
            target = CONFIG["ollama_model"]
            # Use exact match or first available
            self.model = target if any(target in m for m in models) else models[0]
            log(f"Ollama LLM ready  ({self.model})  available: {models[:3]}")
        except Exception as e:
            raise RuntimeError(
                f"Ollama not reachable at {CONFIG['ollama_url']}.\n"
                f"  1. Install from https://ollama.com/download\n"
                f"  2. Run: ollama pull llama3.2\n"
                f"  3. Run: ollama serve\n"
                f"  Error: {e}"
            )

    def _call(self, system, user, stream=False):
        import urllib.request
        payload = json.dumps({
            "model":  self.model,
            "stream": stream,
            "options": {"temperature": CONFIG["temperature"],
                        "num_predict": CONFIG["max_tokens"]},
            "messages": [
                {"role": "system",  "content": system},
                {"role": "user",    "content": user},
            ],
        }).encode()
        req = urllib.request.Request(
            f"{CONFIG['ollama_url']}/api/chat",
            data=payload, headers={"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(req, timeout=120)

    def generate(self, system: str, user: str) -> str:
        resp = self._call(system, user, stream=False)
        data = json.loads(resp.read())
        return data["message"]["content"]

    def stream(self, system: str, user: str) -> Iterator[str]:
        resp = self._call(system, user, stream=True)
        for line in resp:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                token = obj.get("message", {}).get("content", "")
                if token:
                    yield token
                if obj.get("done"):
                    break
            except Exception:
                continue


class MockLLM:
    """
    Mock LLM for offline testing — generates a templated answer using the
    retrieved context. No API key or internet required.
    Useful for: testing the pipeline structure, CI/CD, demos without internet.
    """
    name = "mock (offline)"

    def __init__(self):
        log("Mock LLM ready  (offline, no API key needed)")

    def generate(self, system: str, user: str) -> str:
        # Extract context and question from the user prompt
        lines = user.split("\n")
        question = ""
        for line in lines:
            if line.startswith("Question:"):
                question = line.replace("Question:", "").strip()
                break

        # Extract source texts
        sources = re.findall(r"\[Source (\d+).*?\]\n(.*?)(?=\n---|\Z)", user, re.DOTALL)
        if not sources:
            return ("I could not find relevant information in the knowledge base "
                    "to answer this question.")

        parts = []
        for num, text in sources[:2]:
            snippet = text.strip()[:200]
            parts.append(f"According to [Source {num}], {snippet.lower()}")

        answer = (
            f"Based on the retrieved context:\n\n"
            + "\n\n".join(parts)
            + f"\n\nThis addresses the question about '{question}'.\n\n"
            + "Sources used:\n"
            + "\n".join(f"- [Source {n}]" for n, _ in sources[:2])
        )
        return answer

    def stream(self, system: str, user: str) -> Iterator[str]:
        answer = self.generate(system, user)
        # Simulate streaming word by word
        for word in answer.split():
            yield word + " "
            time.sleep(0.01)


def get_llm(provider: str = "auto"):
    """
    Auto-selects the best available LLM provider.
    Priority: Claude API → Ollama → Mock
    """
    if provider == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            provider = "claude"
        else:
            provider = "ollama"

    if provider == "claude":
        try:
            return ClaudeLLM()
        except ImportError:
            warn("anthropic package not installed: pip install anthropic")
        except KeyError:
            warn("ANTHROPIC_API_KEY not set. Set it then re-run.")
        warn("Falling back to Ollama …")
        provider = "ollama"

    if provider == "ollama":
        try:
            return OllamaLLM()
        except Exception as e:
            warn(f"Ollama unavailable: {e}")
            warn("Falling back to Mock LLM …")

    log("Using Mock LLM (offline demo)")
    return MockLLM()


# ══════════════════════════════════════════════════════════════════════════
# PROMPT BUILDER
# ══════════════════════════════════════════════════════════════════════════

# Prompt engineering is critical for RAG quality. The user message includes:
#   1. The retrieved context (labelled by source number, domain, title)
#   2. The user's question
#   3. A reminder to cite sources and stay grounded in the context
#
# The system prompt defines the LLM's persona and strict grounding rules.
# "Stay grounded" means: don't hallucinate facts not in the context.
# This is the key safety property of RAG vs. a standalone LLM.

def build_prompt(query: str, context: str) -> str:
    return f"""Below are relevant passages from the knowledge base:

{context}

---

Question: {query}

Instructions:
- Answer using ONLY the information in the passages above.
- Cite sources inline as [Source N].
- If the passages don't contain enough information, say so clearly.
- Be concise and factual."""


# ══════════════════════════════════════════════════════════════════════════
# MAIN RAG PIPELINE CLASS
# ══════════════════════════════════════════════════════════════════════════

# This is the heart of the project. RAGPipeline.ask() does:
#   1. Retrieve relevant chunks (Step 4 retriever)
#   2. Build a grounded prompt (context injection)
#   3. Call the LLM with that prompt
#   4. Return the answer + sources + latency metrics
#
# The retrieve_with_context() → build_prompt() → LLM.generate() chain
# is the canonical RAG pattern used in production systems.

class RAGPipeline:
    """
    Full Retrieval-Augmented Generation pipeline.

    Usage:
        pipeline = RAGPipeline()
        result   = pipeline.ask("What causes inflation?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(self, llm_provider: str = "auto"):
        log("Building RAG Pipeline …")
        self._retriever = _build_retriever()
        self._llm       = get_llm(llm_provider)
        self._history   = []   # conversation history for multi-turn
        log(f"RAG Pipeline ready  [LLM: {self._llm.name}]")

    def ask(
        self,
        question:      str,
        strategy:      str  = None,
        domain_filter: str  = None,
        stream:        bool = False,
        top_k:         int  = None,
    ) -> dict:
        """
        Answer a question using retrieved context.

        Args:
            question      : the user's natural language question
            strategy      : retrieval strategy (dense | bm25 | hybrid)
            domain_filter : restrict retrieval to one domain
            stream        : if True, print tokens in real time
            top_k         : number of context chunks to retrieve

        Returns dict with:
            answer        : the generated answer string
            sources       : list of retrieved source chunks
            context       : the full context string sent to the LLM
            latency       : timing breakdown in ms
            question      : original question
        """
        strategy = strategy or CONFIG["retrieval_strategy"]
        top_k    = top_k    or CONFIG["top_k"]

        t_start = time.time()

        # ── Stage 1: Retrieve context ──────────────────────────────────────
        retrieval = self._retriever.retrieve_with_context(
            query         = question,
            strategy      = strategy,
            top_k         = top_k,
            domain_filter = domain_filter,
        )
        t_retrieve = time.time()

        # ── Stage 2: Build prompt ──────────────────────────────────────────
        user_prompt = build_prompt(question, retrieval["context"])
        t_prompt    = time.time()

        # ── Stage 3: Generate answer ───────────────────────────────────────
        if stream:
            print("\n  ── Answer ──────────────────────────────────────────")
            answer_parts = []
            for token in self._llm.stream(CONFIG["system_prompt"], user_prompt):
                print(token, end="", flush=True)
                answer_parts.append(token)
            print("\n")
            answer = "".join(answer_parts)
        else:
            answer = self._llm.generate(CONFIG["system_prompt"], user_prompt)

        t_generate = time.time()

        # ── Stage 4: Parse citations from answer ───────────────────────────
        cited_nums = list(set(int(n) for n in re.findall(r"\[Source (\d+)\]", answer)))
        cited_sources = [retrieval["results"][i-1]
                         for i in cited_nums
                         if 1 <= i <= len(retrieval["results"])]

        result = {
            "question":      question,
            "answer":        answer,
            "sources":       retrieval["results"],
            "cited_sources": cited_sources,
            "context":       retrieval["context"],
            "n_sources":     retrieval["n_sources"],
            "strategy":      strategy,
            "domain_filter": domain_filter,
            "latency": {
                "retrieve_ms": round((t_retrieve - t_start) * 1000),
                "generate_ms": round((t_generate - t_prompt)  * 1000),
                "total_ms":    round((t_generate - t_start)   * 1000),
            },
        }

        # Store in conversation history
        self._history.append({
            "question": question,
            "answer":   answer,
            "sources":  [s["domain"] for s in retrieval["results"]],
        })

        return result

    def ask_multiturn(self, question: str, **kwargs) -> dict:
        """
        Multi-turn conversation: includes previous Q&A pairs in the context
        so the LLM can refer to earlier answers.
        Keeps last 3 turns to avoid context length issues.
        """
        history_str = ""
        for turn in self._history[-3:]:
            history_str += f"\nPrevious Q: {turn['question']}\nPrevious A: {turn['answer'][:300]}…\n"

        augmented_q = question
        if history_str:
            augmented_q = f"[Conversation history:{history_str}]\nCurrent question: {question}"

        return self.ask(augmented_q, **kwargs)


# ══════════════════════════════════════════════════════════════════════════
# EVALUATION  (RAGAS-style metrics, no external library needed)
# ══════════════════════════════════════════════════════════════════════════

# RAG systems are evaluated along three axes:
#
# 1. Faithfulness (groundedness):
#    Does the answer contain only facts from the context?
#    Heuristic: what fraction of answer sentences overlap with context words?
#    A fully faithful answer never adds facts not in the retrieved passages.
#
# 2. Answer Relevance:
#    Does the answer actually address the question?
#    Heuristic: word overlap between question keywords and answer.
#    A high-relevance answer uses the same terminology as the question.
#
# 3. Context Precision (Retrieval Quality):
#    Are the retrieved chunks actually relevant to the question?
#    Heuristic: fraction of top-k chunks that overlap with the answer.
#    High precision = the retriever returned good chunks, not noise.
#
# Production RAG uses LLM-as-judge (ask another LLM to score faithfulness).

def evaluate_faithfulness(answer: str, context: str) -> float:
    """
    Faithfulness: fraction of answer sentences whose key words appear in context.
    Range [0, 1]. 1.0 = fully grounded, 0.0 = no overlap with context.
    """
    STOP = set("a an the is are was were be been have has had do does did will would could should and or but not so of in on at to for with by from this that i we you he she it the".split())

    def key_words(text):
        return {w.lower().strip(".,;:!?\"'()") for w in text.split()
                if len(w) > 3 and w.lower() not in STOP}

    context_words = key_words(context)
    sentences     = re.split(r"[.!?]+", answer)
    grounded      = 0

    for sent in sentences:
        sent = sent.strip()
        if len(sent.split()) < 4:
            continue
        sent_words = key_words(sent)
        if not sent_words:
            continue
        overlap = sent_words & context_words
        if len(overlap) / len(sent_words) > 0.3:   # 30% word overlap threshold
            grounded += 1

    total = sum(1 for s in sentences if len(s.strip().split()) >= 4)
    return round(grounded / max(total, 1), 3)


def evaluate_answer_relevance(question: str, answer: str) -> float:
    """
    Answer relevance: how much of the question's vocabulary appears in the answer.
    Range [0, 1]. 1.0 = answer directly addresses the question.
    """
    STOP = set("what how why when where who which is are was the a an of in on at to for with by".split())

    q_words = {w.lower().strip("?.,!\"'") for w in question.split()
               if w.lower() not in STOP and len(w) > 2}
    a_words = {w.lower().strip(".,!\"'") for w in answer.lower().split()}

    if not q_words:
        return 0.0
    overlap = q_words & a_words
    return round(len(overlap) / len(q_words), 3)


def evaluate_context_precision(answer: str, sources: list[dict]) -> float:
    """
    Context precision: what fraction of retrieved sources contributed to the answer.
    Approximated by word overlap between each source and the answer.
    Range [0, 1].
    """
    if not sources:
        return 0.0
    answer_words = set(answer.lower().split())
    relevant = 0
    for src in sources:
        src_words = set(src["text"].lower().split())
        overlap   = len(answer_words & src_words) / max(len(src_words), 1)
        if overlap > 0.05:   # at least 5% overlap
            relevant += 1
    return round(relevant / len(sources), 3)


def run_evaluation(pipeline: RAGPipeline) -> list[dict]:
    """
    Run the pipeline over a small eval set and compute all three metrics.
    Uses our Q&A files from Step 1 as ground truth questions.
    """
    qa_files = list((PROJECT_ROOT / "data" / "raw").glob("*_qa.jsonl"))
    qa_pairs = []
    for f in qa_files:
        qa_pairs.extend(load_jsonl(f))
    # Keep only test-split, non-empty questions
    qa_pairs = [q for q in qa_pairs
                if q.get("split") == "test" and q.get("question", "").strip()][:15]

    if not qa_pairs:
        warn("No eval Q&A found — skipping evaluation")
        return []

    log(f"Evaluating on {len(qa_pairs)} questions …")
    eval_results = []

    for i, qa in enumerate(qa_pairs, 1):
        question = qa["question"]
        result   = pipeline.ask(question, stream=False)

        faithful = evaluate_faithfulness(result["answer"], result["context"])
        relevant = evaluate_answer_relevance(question, result["answer"])
        precise  = evaluate_context_precision(result["answer"], result["sources"])

        row = {
            "question":          question,
            "domain":            qa.get("source", "?"),
            "faithfulness":      faithful,
            "answer_relevance":  relevant,
            "context_precision": precise,
            "latency_ms":        result["latency"]["total_ms"],
            "n_sources":         result["n_sources"],
        }
        eval_results.append(row)
        print(f"  [{i:>2}/{len(qa_pairs)}]  F={faithful:.2f}  R={relevant:.2f}  P={precise:.2f}  "
              f"{result['latency']['total_ms']:>5}ms  {question[:55]}…")

    return eval_results


# ══════════════════════════════════════════════════════════════════════════
# INTERACTIVE CLI DEMO
# ══════════════════════════════════════════════════════════════════════════

def print_result(result: dict, verbose: bool = True):
    """Pretty-print a RAG result."""
    print("\n" + "─"*65)
    print(f"  Q: {result['question']}")
    print(f"  Strategy: {result['strategy']}  |  Sources: {result['n_sources']}  |  {result['latency']['total_ms']}ms")

    if verbose:
        print(f"\n  Answer:\n")
        # Indent the answer
        for line in result["answer"].split("\n"):
            print(f"    {line}")

        print(f"\n  Retrieved sources:")
        for i, src in enumerate(result["sources"], 1):
            cited = i in {int(n) for n in re.findall(r"\[Source (\d+)\]", result["answer"])}
            marker = "✓" if cited else "·"
            print(f"    {marker} [{i}] [{src['domain']:<14}] sim={src['score']:.3f}  {src['title'][:40]}")
    print("─"*65)


def run_demo(pipeline: RAGPipeline):
    """Run a set of demo questions to showcase the full pipeline."""

    demo_questions = [
        # Science
        ("What is the Heisenberg uncertainty principle?",   None),
        # Finance
        ("How does quantitative easing affect inflation?",  None),
        # Medicine
        ("What are the main risk factors for cardiovascular disease?", None),
        # Law
        ("What elements are required for a valid contract?", None),
        # Philosophy
        ("What did Kant argue about the categorical imperative?", None),
        # Cross-domain
        ("What are the ethical concerns around AI systems?", None),
        # Domain-filtered
        ("What is the treatment for Type 2 diabetes?",     "Medicine"),
    ]

    print("\n" + "="*65)
    print("  DEMO — RAG Pipeline in action")
    print("="*65)
    print(f"  LLM: {pipeline._llm.name}")
    print(f"  Retrieval: {CONFIG['retrieval_strategy']}  |  top_k={CONFIG['top_k']}")

    for question, domain in demo_questions:
        print(f"\n  Processing: \"{question}\"", end="")
        if domain:
            print(f"  [filter: {domain}]", end="")
        print(" …")
        result = pipeline.ask(question, domain_filter=domain)
        print_result(result)


def run_interactive(pipeline: RAGPipeline):
    """
    Interactive Q&A session in the terminal.
    Type a question and get a streamed answer with sources.
    Commands: /quit, /reset, /strategy hybrid|dense|bm25, /domain Medicine
    """
    print("\n" + "="*65)
    print("  INTERACTIVE RAG Q&A")
    print("="*65)
    print(f"  LLM: {pipeline._llm.name}")
    print(f"  Commands: /quit  /reset  /strategy [hybrid|dense|bm25]  /domain [name|clear]")
    print(f"  Domains:  Science | Medicine | Finance | Law | Philosophy")
    print("─"*65 + "\n")

    strategy      = CONFIG["retrieval_strategy"]
    domain_filter = None

    while True:
        try:
            user_input = input("  You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd   = parts[0].lower()
            if cmd == "/quit":
                print("  Goodbye!")
                break
            elif cmd == "/reset":
                pipeline._history.clear()
                print("  [Conversation history cleared]")
            elif cmd == "/strategy" and len(parts) > 1:
                strategy = parts[1]
                print(f"  [Strategy → {strategy}]")
            elif cmd == "/domain":
                domain_filter = None if len(parts) < 2 or parts[1] == "clear" else parts[1]
                print(f"  [Domain filter → {domain_filter or 'all'}]")
            else:
                print("  [Unknown command]")
            continue

        # Generate answer with streaming
        print("\n  Assistant: ", end="", flush=True)
        result = pipeline.ask(
            user_input,
            strategy      = strategy,
            domain_filter = domain_filter,
            stream        = True,
        )

        # Show sources
        print(f"\n  Sources ({result['n_sources']}, {result['latency']['total_ms']}ms):")
        for i, src in enumerate(result["sources"], 1):
            print(f"    [{i}] [{src['domain']:<14}] {src['title'][:50]}")
        print()


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RAG Project — Step 5")
    parser.add_argument("--llm",         default="auto",
                        choices=["auto","claude","ollama","mock"],
                        help="LLM provider (default: auto)")
    parser.add_argument("--mode",        default="demo",
                        choices=["demo","interactive","eval","all"],
                        help="Run mode (default: demo)")
    parser.add_argument("--strategy",    default="hybrid",
                        choices=["dense","bm25","hybrid"],
                        help="Retrieval strategy (default: hybrid)")
    args = parser.parse_args()

    CONFIG["retrieval_strategy"] = args.strategy

    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 5: Full RAG Pipeline")
    print("="*65 + "\n")

    # Build pipeline
    pipeline = RAGPipeline(llm_provider=args.llm)
    print()

    report = {
        "run_at":    datetime.now().isoformat(),
        "llm":       getattr(pipeline._llm, "name", "unknown"),
        "strategy":  args.strategy,
        "config":    CONFIG,
    }

    if args.mode in ("demo", "all"):
        run_demo(pipeline)

    if args.mode in ("eval", "all"):
        print("\n\n" + "="*65)
        print("  EVALUATION — faithfulness / relevance / precision")
        print("="*65 + "\n")
        eval_results = run_evaluation(pipeline)

        if eval_results:
            avg_f = sum(r["faithfulness"]      for r in eval_results) / len(eval_results)
            avg_r = sum(r["answer_relevance"]  for r in eval_results) / len(eval_results)
            avg_p = sum(r["context_precision"] for r in eval_results) / len(eval_results)
            avg_l = sum(r["latency_ms"]        for r in eval_results) / len(eval_results)

            print(f"\n  ── Average metrics ({len(eval_results)} questions) ──────────")
            print(f"  Faithfulness      : {avg_f:.3f}  (answer grounded in context)")
            print(f"  Answer relevance  : {avg_r:.3f}  (answer addresses question)")
            print(f"  Context precision : {avg_p:.3f}  (sources contributed to answer)")
            print(f"  Avg latency       : {avg_l:.0f}ms")

            report["evaluation"] = {
                "n_questions":        len(eval_results),
                "avg_faithfulness":   round(avg_f, 3),
                "avg_answer_relevance": round(avg_r, 3),
                "avg_context_precision": round(avg_p, 3),
                "avg_latency_ms":     round(avg_l),
                "per_question":       eval_results,
            }

    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    log(f"Report saved → {REPORT_FILE.name}")

    # Final summary
    print("\n" + "="*65)
    print("  STEP 5 COMPLETE")
    print("="*65)
    print(f"\n  LLM used        : {pipeline._llm.name}")
    print(f"  Retrieval       : {args.strategy}")
    print(f"\n  LLM options for your machine:")
    print(f"    Claude API (best)  →  set ANTHROPIC_API_KEY=sk-ant-...")
    print(f"                          python step5_rag_pipeline.py --llm claude")
    print(f"    Ollama (free/local)→  ollama pull llama3.2 && ollama serve")
    print(f"                          python step5_rag_pipeline.py --llm ollama")
    print(f"    Mock (offline)     →  python step5_rag_pipeline.py --llm mock")
    print(f"\n  Run modes:")
    print(f"    Demo only          →  python step5_rag_pipeline.py --mode demo")
    print(f"    Interactive chat   →  python step5_rag_pipeline.py --mode interactive")
    print(f"    Evaluation only    →  python step5_rag_pipeline.py --mode eval")
    print(f"    Everything         →  python step5_rag_pipeline.py --mode all")
    print(f"\n  Next step → python3 src/step6_chatbot.py")
    print("="*65 + "\n")

    # If demo mode, offer interactive session
    if args.mode == "demo":
        try:
            ans = input("\n  Launch interactive Q&A now? [y/N]: ").strip().lower()
            if ans == "y":
                run_interactive(pipeline)
        except (EOFError, KeyboardInterrupt):
            pass


if __name__ == "__main__":
    main()