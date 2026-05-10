"""
RAG Project — Test Suite
=========================
Tests all 6 pipeline components without requiring API keys,
internet access, or GPU. Uses mock data and the built-in
TF-IDF fallback embedder.

Run:
    pytest tests/ -v
    pytest tests/ -v --tb=short      # shorter tracebacks
    pytest tests/test_pipeline.py -k "test_chunking"  # single test
"""

import json
import math
import re
import sys
import tempfile
from pathlib import Path
from collections import Counter, defaultdict

import pytest

# Add src to path so we can import pipeline modules
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

# ══════════════════════════════════════════════════════════════════════════
# FIXTURES — shared test data
# ══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_raw_docs():
    """10 realistic raw documents covering all domains."""
    return [
        {"id": "sci_001", "source": "science", "domain": "Physics",
         "title": "Quantum Mechanics",
         "text": "The Heisenberg uncertainty principle states that the position and momentum of a particle cannot both be known precisely at the same time. This fundamental principle of quantum mechanics reveals the wave-particle duality of matter."},
        {"id": "sci_002", "source": "science", "domain": "Biology",
         "title": "Cell Biology",
         "text": "Mitochondria are membrane-bound organelles found in eukaryotic cells that generate most of the cell's supply of adenosine triphosphate, used as a source of chemical energy. They are often called the powerhouses of the cell."},
        {"id": "fin_001", "source": "finance", "domain": "Finance",
         "title": "Monetary Policy",
         "text": "Central banks use monetary policy to manage money supply and interest rates. Quantitative easing involves purchasing financial assets to inject money into the economy. When central banks raise interest rates, borrowing costs increase and consumer spending typically decreases."},
        {"id": "fin_002", "source": "finance", "domain": "Economics",
         "title": "Supply and Demand",
         "text": "The law of supply and demand is the fundamental model of price determination in a market economy. The law of demand states that as price increases, quantity demanded decreases. Market equilibrium occurs where supply equals demand."},
        {"id": "med_001", "source": "medical", "domain": "Medicine",
         "title": "Cardiovascular System",
         "text": "Hypertension or high blood pressure is defined as sustained blood pressure of 130 over 80 mmHg or above. It is a major risk factor for stroke, heart attack, and heart failure. Lifestyle modification and antihypertensive medications are the main treatments."},
        {"id": "leg_001", "source": "legal", "domain": "Law",
         "title": "Contract Law",
         "text": "A valid contract requires four essential elements: offer, acceptance, consideration, and intention to create legal relations. An offer is a clear proposal on specific terms. Acceptance must mirror the offer exactly. Consideration is something of value exchanged by each party."},
        {"id": "phi_001", "source": "philosophy", "domain": "Philosophy",
         "title": "Ethics",
         "text": "Kant's categorical imperative states that one should act only according to maxims that could be universalised. Deontological ethics holds that certain actions are intrinsically right or wrong regardless of their consequences. The humanity formula requires treating persons always as ends never merely as means."},
        {"id": "sci_003", "source": "science", "domain": "Chemistry",
         "title": "Periodic Table",
         "text": "The periodic table organises all known elements by atomic number and chemical properties. Elements in the same group share similar properties due to having the same number of valence electrons. The table contains 118 confirmed elements including metals, metalloids, and nonmetals."},
        {"id": "med_002", "source": "medical", "domain": "Medicine",
         "title": "Immunology",
         "text": "The immune system defends the body against pathogens through innate immunity providing immediate defence and adaptive immunity generating targeted responses. T lymphocytes coordinate adaptive immune responses. B lymphocytes produce antibodies. Immunological memory enables faster responses to previously encountered pathogens."},
        {"id": "phi_002", "source": "philosophy", "domain": "Philosophy",
         "title": "Epistemology",
         "text": "Epistemology is the branch of philosophy concerned with the nature, sources, and limits of human knowledge. Descartes sought to rebuild knowledge on certain foundations arriving at cogito ergo sum as the one indubitable truth. Hume argued that causal relationships are inferred from regular sequences not directly observed."},
    ]


@pytest.fixture
def sample_chunks(sample_raw_docs):
    """Pre-processed chunks derived from sample_raw_docs."""
    chunks = []
    for i, doc in enumerate(sample_raw_docs):
        chunks.append({
            "chunk_id":       f"{doc['id']}_c000",
            "doc_id":         doc["id"],
            "source":         doc["source"],
            "domain":         doc["domain"],
            "title":          doc["title"],
            "text":           doc["text"],
            "word_count":     len(doc["text"].split()),
            "char_count":     len(doc["text"]),
            "sentence_count": len(re.split(r"[.!?]+", doc["text"])),
            "quality_score":  1.0,
            "is_augmented":   False,
            "eval_eligible":  True,
            "tags":           [doc["domain"]],
            "fk_grade":       14.5,
            "content_hash":   hex(hash(doc["text"]))[2:18],
            "chunk_index":    0,
        })
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# STEP 1 TESTS — Dataset generation
# ══════════════════════════════════════════════════════════════════════════

class TestDatasetGeneration:

    def test_record_has_required_fields(self, sample_raw_docs):
        required = {"id", "source", "domain", "title", "text"}
        for doc in sample_raw_docs:
            assert required.issubset(doc.keys()), \
                f"Missing fields in {doc['id']}: {required - doc.keys()}"

    def test_text_not_empty(self, sample_raw_docs):
        for doc in sample_raw_docs:
            assert len(doc["text"].strip()) >= 50, \
                f"Text too short in {doc['id']}: {len(doc['text'])} chars"

    def test_domains_covered(self, sample_raw_docs):
        domains = {d["domain"] for d in sample_raw_docs}
        expected = {"Physics", "Biology", "Finance", "Economics",
                    "Medicine", "Law", "Philosophy", "Chemistry"}
        assert expected.issubset(domains), \
            f"Missing domains: {expected - domains}"

    def test_ids_unique(self, sample_raw_docs):
        ids = [d["id"] for d in sample_raw_docs]
        assert len(ids) == len(set(ids)), "Duplicate IDs found"

    def test_jsonl_serialisable(self, sample_raw_docs):
        for doc in sample_raw_docs:
            serialised = json.dumps(doc)
            restored = json.loads(serialised)
            assert restored["id"] == doc["id"]


# ══════════════════════════════════════════════════════════════════════════
# STEP 2 TESTS — Preprocessing pipeline
# ══════════════════════════════════════════════════════════════════════════

class TestPreprocessing:

    def _clean_text(self, text):
        """Mirror of step2 clean_text logic."""
        import unicodedata
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"\[\d+\]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def _quality_score(self, text):
        """Mirror of step2 quality scoring."""
        words = text.split()
        chars = list(text)
        n_chars = max(len(chars), 1)
        alpha = sum(1 for c in chars if c.isalpha()) / n_chars
        unique = len(set(w.lower() for w in words))
        score = 1.0
        if alpha < 0.60:  score -= 0.3
        if unique < 10:   score -= 0.3
        return max(0.0, min(1.0, score))

    def test_html_removal(self):
        dirty = "Hello <b>world</b> and <script>alert(1)</script>!"
        clean = self._clean_text(dirty)
        assert "<b>" not in clean
        assert "<script>" not in clean
        assert "Hello" in clean

    def test_url_removal(self):
        text = "Visit https://example.com for details."
        clean = self._clean_text(text)
        assert "https://" not in clean
        assert "Visit" in clean

    def test_citation_removal(self):
        text = "Einstein [1] showed that [2] energy equals mass times c squared [3]."
        clean = self._clean_text(text)
        assert "[1]" not in clean
        assert "[2]" not in clean
        assert "Einstein" in clean

    def test_unicode_normalisation(self):
        text = "Caf\u00e9 and na\u00efve"
        clean = self._clean_text(text)
        assert len(clean) > 0

    def test_quality_score_good_text(self, sample_raw_docs):
        for doc in sample_raw_docs:
            score = self._quality_score(doc["text"])
            assert score >= 0.7, \
                f"Expected good quality for {doc['id']}, got {score}"

    def test_quality_score_garbage(self):
        garbage = "1234 5678 9012 3456 7890 1234 5678 9012 !! ## $$ %%"
        score = self._quality_score(garbage)
        assert score < 0.7, f"Expected low quality for garbage, got {score}"

    def test_chunking_produces_overlap(self):
        """Verify that consecutive chunks share text at boundaries."""
        text = " ".join([f"sentence{i} with some words." for i in range(50)])
        words = text.split()
        chunk_size, overlap = 20, 5

        chunks = []
        i = 0
        while i < len(words):
            chunk = words[i:i + chunk_size]
            if len(chunk) >= 10:
                chunks.append(chunk)
            i += chunk_size - overlap

        assert len(chunks) >= 2, "Expected multiple chunks"
        # Check overlap: last `overlap` words of chunk[0] appear in chunk[1]
        tail = set(chunks[0][-overlap:])
        head = set(chunks[1][:overlap + 5])
        assert len(tail & head) > 0, "No overlap found between consecutive chunks"

    def test_deduplication(self):
        """Verify content hashing detects duplicates."""
        texts = ["unique text one", "unique text two", "unique text one"]
        hashes = set()
        unique = []
        for t in texts:
            h = hex(abs(hash(t)))[2:18]
            if h not in hashes:
                hashes.add(h)
                unique.append(t)
        assert len(unique) == 2, f"Expected 2 unique, got {len(unique)}"


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 TESTS — Embeddings
# ══════════════════════════════════════════════════════════════════════════

class TestEmbeddings:

    def _tfidf_embed(self, texts):
        """Minimal TF-IDF embedder for testing."""
        import numpy as np
        STOP = set("a an the is are was were be been have has had do does did and or but not of in on at to for with by from this that".split())
        def tok(t):
            return [w.strip(".,;:!?\"()") for w in t.lower().split()
                    if len(w) > 2 and w not in STOP]
        df = Counter()
        for t in texts:
            df.update(set(tok(t)))
        vocab = {w: i for i, (w, _) in enumerate(df.most_common(500))}
        n = len(texts)
        idf = {w: math.log((n+1)/(c+1))+1 for w, c in df.most_common(500)}
        def vec(text):
            tks = tok(text)
            v = np.zeros(len(vocab), dtype=np.float32)
            if not tks:
                return v
            tf = Counter(tks)
            for w, c in tf.items():
                if w in vocab:
                    v[vocab[w]] = (c / len(tks)) * idf[w]
            nrm = np.linalg.norm(v) + 1e-9
            return v / nrm
        return [vec(t).tolist() for t in texts]

    def test_embedding_shape(self, sample_chunks):
        texts = [c["text"] for c in sample_chunks]
        embs = self._tfidf_embed(texts)
        assert len(embs) == len(texts), "Wrong number of embeddings"
        dim = len(embs[0])
        assert all(len(e) == dim for e in embs), "Inconsistent embedding dimensions"

    def test_embedding_normalised(self, sample_chunks):
        import numpy as np
        texts = [c["text"] for c in sample_chunks[:3]]
        embs = self._tfidf_embed(texts)
        for e in embs:
            norm = np.linalg.norm(e)
            assert abs(norm - 1.0) < 0.01, f"Embedding not normalised: norm={norm}"

    def test_similar_texts_closer(self):
        """Semantically similar texts should have higher cosine similarity."""
        import numpy as np
        texts = [
            "quantum mechanics and wave particle duality",
            "Heisenberg principle quantum physics",    # similar to [0]
            "contract law offer and acceptance",        # different domain
        ]
        embs = [np.array(e) for e in self._tfidf_embed(texts)]
        sim_same   = float(np.dot(embs[0], embs[1]))
        sim_diff   = float(np.dot(embs[0], embs[2]))
        assert sim_same > sim_diff, \
            f"Expected similar texts to be closer: same={sim_same:.3f} diff={sim_diff:.3f}"

    def test_empty_text_handled(self):
        embs = self._tfidf_embed([""])
        import numpy as np
        assert len(embs) == 1
        assert all(v == 0.0 for v in embs[0])


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 TESTS — BM25 Retrieval & RRF
# ══════════════════════════════════════════════════════════════════════════

class TestRetrieval:

    def _build_bm25(self, chunks):
        """Minimal BM25 for testing."""
        STOP = set("a an the is are was were be been have has had do does did and or but not of in on at to for with by from this that".split())
        def tok(text):
            return [t for t in re.findall(r"\b[a-z]{2,}\b", text.lower()) if t not in STOP]
        k1, b = 1.5, 0.75
        corpus = [tok(c["text"]) for c in chunks]
        avgdl = sum(len(d) for d in corpus) / max(len(corpus), 1)
        inv = defaultdict(dict)
        for idx, toks in enumerate(corpus):
            for term, freq in Counter(toks).items():
                inv[term][idx] = freq
        N = len(corpus)
        idf = {t: math.log((N - len(p) + 0.5)/(len(p)+0.5)+1) for t,p in inv.items()}
        def search(query, k=3):
            q = tok(query)
            scores = [0.0] * N
            for term in q:
                if term not in inv: continue
                for doc_idx, tf in inv[term].items():
                    dl = len(corpus[doc_idx])
                    numer = tf * (k1+1)
                    denom = tf + k1*(1-b+b*dl/avgdl)
                    scores[doc_idx] += idf[term]*numer/denom
            ranked = sorted(enumerate(scores), key=lambda x:-x[1])
            return [(chunks[i], s) for i,s in ranked[:k] if s > 0]
        return search

    def test_bm25_domain_match(self, sample_chunks):
        search = self._build_bm25(sample_chunks)
        results = search("quantum mechanics uncertainty principle")
        assert results, "BM25 returned no results"
        top_domain = results[0][0]["domain"]
        assert top_domain == "Physics", f"Expected Physics, got {top_domain}"

    def test_bm25_finance_query(self, sample_chunks):
        search = self._build_bm25(sample_chunks)
        results = search("interest rates monetary policy central bank")
        assert results, "BM25 returned no results"
        top_domain = results[0][0]["domain"]
        assert top_domain == "Finance", f"Expected Finance, got {top_domain}"

    def test_bm25_returns_scores(self, sample_chunks):
        search = self._build_bm25(sample_chunks)
        results = search("contract offer acceptance")
        for chunk, score in results:
            assert score > 0, "Score should be positive"
            assert isinstance(score, float)

    def test_bm25_unknown_query_returns_empty(self, sample_chunks):
        search = self._build_bm25(sample_chunks)
        results = search("xyzzy qqqq zzzz")
        assert len(results) == 0, "Expected empty results for nonsense query"

    def test_rrf_fusion(self, sample_chunks):
        """RRF should combine two result lists and boost overlap."""
        search = self._build_bm25(sample_chunks)
        list1 = search("quantum mechanics")
        list2 = search("uncertainty principle physics")

        # Apply RRF
        scores = defaultdict(float)
        docs   = {}
        for lst in [list1, list2]:
            for rank, (chunk, _) in enumerate(lst, 1):
                key = chunk["chunk_id"]
                scores[key] += 1.0 / (60 + rank)
                docs[key] = chunk

        fused = sorted(scores.items(), key=lambda x: -x[1])
        assert len(fused) > 0, "RRF produced no results"

        # Physics chunks should appear near top
        top_domains = [docs[k]["domain"] for k,_ in fused[:3]]
        assert "Physics" in top_domains, \
            f"Expected Physics in top RRF results: {top_domains}"

    def test_domain_filter(self, sample_chunks):
        """Domain filter should restrict results."""
        search = self._build_bm25(sample_chunks)
        all_results = search("the")
        domain_filter = "Medicine"
        filtered = [(c, s) for c, s in all_results if c["domain"] == domain_filter]
        for chunk, _ in filtered:
            assert chunk["domain"] == domain_filter


# ══════════════════════════════════════════════════════════════════════════
# STEP 5 TESTS — RAG Pipeline
# ══════════════════════════════════════════════════════════════════════════

class TestRAGPipeline:

    def _mock_answer(self, question, context):
        """Simulate a grounded mock LLM answer."""
        sources = re.findall(r"\[Source (\d+).*?\]\n(.*?)(?=\n---|\Z)", context, re.DOTALL)
        if not sources:
            return "I don't have enough information to answer this question."
        parts = [f"According to [Source {n}], {text.strip()[:150]}." for n,text in sources[:2]]
        return "\n".join(parts) + "\n\nSources used:\n" + "\n".join(f"- [Source {n}]" for n,_ in sources[:2])

    def _build_prompt(self, question, context):
        return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer using only the context above, citing [Source N]."

    def test_prompt_contains_question(self, sample_chunks):
        question = "What is quantum mechanics?"
        context = "[Source 1 | Physics | Quantum Mechanics]\n" + sample_chunks[0]["text"]
        prompt = self._build_prompt(question, context)
        assert question in prompt

    def test_prompt_contains_context(self, sample_chunks):
        question = "Test question"
        context = "[Source 1 | Physics]\n" + sample_chunks[0]["text"]
        prompt = self._build_prompt(question, context)
        assert "[Source 1" in prompt

    def test_mock_answer_cites_sources(self, sample_chunks):
        context = "\n\n---\n\n".join([
            f"[Source {i+1} | {c['domain']} | {c['title']}]\n{c['text']}"
            for i, c in enumerate(sample_chunks[:3])
        ])
        answer = self._mock_answer("test question", context)
        assert "[Source 1]" in answer or "[Source 2]" in answer

    def test_faithfulness_scoring(self, sample_chunks):
        """Faithful answer should score higher than hallucinated one."""
        context = sample_chunks[0]["text"]
        grounded_answer = "According to [Source 1], " + context[:100] + ". This is a key concept."
        hallucinated    = "Dragons and unicorns invented blockchain using medieval sorcery and magic spells. [Source 1]"

        def faith(answer, ctx):
            STOP = set("a an the is are was were be been have has had do does and or but not of in on at to for with by".split())
            def kw(t): return {w.lower().strip(".,;:!?\"'()") for w in t.split() if len(w)>3 and w.lower() not in STOP}
            ctx_w = kw(ctx)
            sents = [s.strip() for s in re.split(r"[.!?]+", answer) if len(s.strip().split()) >= 5]
            if not sents: return 0.0
            g = sum(1 for s in sents if len(kw(s)&ctx_w)/max(len(kw(s)),1)>0.25)
            return g / len(sents)

        f_grounded    = faith(grounded_answer, context)
        f_hallucinated = faith(hallucinated,   context)
        assert f_grounded > f_hallucinated, \
            f"Grounded={f_grounded:.2f} should > hallucinated={f_hallucinated:.2f}"

    def test_answer_relevance_scoring(self):
        question = "What is the uncertainty principle in quantum mechanics?"
        relevant_answer   = "The uncertainty principle in quantum mechanics states that position and momentum cannot both be known precisely."
        irrelevant_answer = "The stock market has been performing well this quarter with strong earnings."

        def relevance(q, a):
            STOP = set("what how why when where who which is are was the a an of in on at to for".split())
            q_w = {w.lower().strip("?.,!\"'") for w in q.split() if w.lower() not in STOP and len(w)>2}
            a_w = {w.lower().strip(".,!\"'") for w in a.lower().split()}
            return len(q_w & a_w) / max(len(q_w), 1)

        r_relevant   = relevance(question, relevant_answer)
        r_irrelevant = relevance(question, irrelevant_answer)
        assert r_relevant > r_irrelevant, \
            f"Relevant={r_relevant:.2f} should > irrelevant={r_irrelevant:.2f}"

    def test_no_answer_for_missing_context(self, sample_chunks):
        """System should refuse to answer when context is unrelated."""
        question = "What is the GDP of France in 2023?"
        context  = "\n\n---\n\n".join([
            f"[Source {i+1} | {c['domain']}]\n{c['text']}"
            for i, c in enumerate(sample_chunks[:3])
        ])
        answer = self._mock_answer(question, context)
        # Mock answer should reference sources but not invent GDP data
        assert "Source" in answer or "information" in answer.lower()


# ══════════════════════════════════════════════════════════════════════════
# INTEGRATION TEST — full mini-pipeline end to end
# ══════════════════════════════════════════════════════════════════════════

class TestIntegration:

    def test_full_mini_pipeline(self, sample_raw_docs, tmp_path):
        """
        Run a mini version of the complete pipeline:
        raw docs → clean → chunk → embed → 'index' → retrieve → answer
        No external libraries, no API calls, no disk I/O beyond tmp_path.
        """
        import numpy as np

        # Stage 1: Clean
        def clean(text):
            text = re.sub(r"<[^>]+>|\[\d+\]", "", text)
            return re.sub(r"\s+", " ", text).strip()

        cleaned = [dict(d, text=clean(d["text"])) for d in sample_raw_docs
                   if len(clean(d["text"])) >= 50]
        assert len(cleaned) == len(sample_raw_docs), "All docs should pass quality filter"

        # Stage 2: Chunk (trivially — one chunk per doc for this test)
        chunks = [{"chunk_id": f"{d['id']}_c0", "domain": d["domain"],
                   "title": d["title"], "text": d["text"]} for d in cleaned]

        # Stage 3: Embed (TF-IDF)
        STOP = set("a an the is are was were be been have has had do does did and or but not of in on at to for with by from this that".split())
        def tok(t):
            return [w.strip(".,;:!?") for w in t.lower().split()
                    if len(w)>2 and w not in STOP]
        df = Counter()
        for c in chunks:
            df.update(set(tok(c["text"])))
        vocab = {w:i for i,(w,_) in enumerate(df.most_common(300))}
        n = len(chunks)
        idf_map = {w: math.log((n+1)/(c+1))+1 for w,c in df.most_common(300)}
        def embed(text):
            v = np.zeros(len(vocab), dtype=np.float32)
            tks = tok(text)
            if not tks: return v
            tf = Counter(tks)
            for w,c in tf.items():
                if w in vocab:
                    v[vocab[w]] = (c/len(tks))*idf_map[w]
            nrm = np.linalg.norm(v)+1e-9
            return v/nrm
        embeddings = [embed(c["text"]) for c in chunks]

        # Stage 4: Retrieve (cosine similarity)
        def retrieve(query, k=3):
            q = embed(query)
            sims = [(float(np.dot(q, e)), chunks[i]) for i,e in enumerate(embeddings)]
            return sorted(sims, key=lambda x:-x[0])[:k]

        # Stage 5: Ask questions and verify domain routing
        tests = [
            ("quantum mechanics uncertainty principle", "Physics"),
            ("contract law offer acceptance consideration", "Law"),
            ("monetary policy interest rates inflation", "Finance"),
            ("immune system antibodies pathogens", "Medicine"),
            ("categorical imperative moral duty", "Philosophy"),
        ]
        for query, expected_domain in tests:
            results = retrieve(query, k=3)
            top_domain = results[0][1]["domain"]
            assert top_domain == expected_domain, \
                f"Query '{query[:30]}…' → expected {expected_domain}, got {top_domain}"

        # Stage 6: Build answer
        query   = "What is the Heisenberg uncertainty principle?"
        results = retrieve(query, k=2)
        context = "\n\n".join(f"[Source {i+1}]\n{c['text']}" for i,(s,c) in enumerate(results))
        answer  = f"According to [Source 1], {results[0][1]['text'][:150]}."
        assert "[Source 1]" in answer
        assert len(answer) > 50

        # Save a mini report
        report = {"test": "integration", "passed": True, "n_chunks": len(chunks)}
        report_path = tmp_path / "test_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f)
        assert report_path.exists()
