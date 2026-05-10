# Architecture Deep Dive

## Why RAG?

A standalone LLM answers from its training data — which is static, may be outdated, and can hallucinate facts. RAG fixes this by first retrieving relevant documents from a controlled corpus, then grounding the LLM's response in those documents. The result is:

- **Factual accuracy** — answers cite specific sources
- **Updatable knowledge** — add new documents without retraining
- **Controllable scope** — restrict answers to your domain
- **Auditability** — trace every claim to a source

---

## Step-by-Step Data Flow

### 1. Ingestion
Raw text enters the system from multiple sources. Each document is stored as a JSONL record with fields: `id`, `source`, `domain`, `title`, `text`, `license`. The JSONL format (one JSON object per line) allows streaming processing of large datasets without loading everything into memory.

### 2. Preprocessing Pipeline

**Text Cleaning** removes noise before any ML processing:
- Unicode normalisation (NFKC collapses ligatures and full-width characters)
- HTML tag removal (common in scraped web text)
- URL and email removal
- Wikipedia citation bracket removal `[1]`, `[2]`
- Whitespace normalisation

**Quality Scoring** assigns each document a 0–1 score based on:
- Alphabetic character ratio (text vs. garbage)
- Digit ratio (not a table of numbers)
- Unique word count (not repetitive)
- Average word length (not code or symbols)

**Chunking** splits long documents into retrieval-optimal pieces. We use a sentence-aware sliding window:
- Target: 120 words per chunk
- Overlap: 20 words between consecutive chunks
- The overlap prevents answers from being split at chunk boundaries

Why chunking matters: an LLM context window can hold ~5 full chunks. Without chunking, a 10,000-word document would overwhelm the context or force truncation.

**Metadata Enrichment** adds derived fields stored alongside vectors:
- Topic tags (domain keywords)
- Flesch-Kincaid reading grade
- `eval_eligible` flag (original vs. augmented data)

**Deduplication** uses MD5 hashes of normalised text. Augmented records (prefix variations) often produce near-duplicates that waste vector space and bias retrieval.

### 3. Embeddings

**Neural (Tier 1):** `all-MiniLM-L6-v2` converts text into 384-dimensional dense vectors where semantic similarity = proximity in vector space. "Heart attack" and "myocardial infarction" end up near each other because they appear in similar contexts across the training corpus.

**TF-IDF + SVD (Tier 2):** When no ML library is available, we fall back to classical information retrieval:
- TF-IDF scores each word by frequency-in-document × rarity-in-corpus
- Randomised SVD compresses the sparse word matrix to 128 dense dimensions (Latent Semantic Analysis)
- Avoids full BLAS routines, works on any hardware

The randomised SVD algorithm (Halko et al. 2011) is used instead of full SVD because:
1. It avoids the BLAS routines that crash on some ARM/embedded hardware
2. It's faster for tall sparse matrices (many documents, large vocabulary)
3. Quality loss is minimal for k << min(m,n)

### 4. ChromaDB Vector Store

ChromaDB stores (vector, document, metadata) triples on disk using:
- **HNSW (Hierarchical Navigable Small World)** graph for approximate nearest-neighbour search
- **SQLite** for metadata and document storage
- **Cosine distance** as the similarity metric

HNSW gives O(log n) query time vs O(n) brute force. At 8,826 vectors it's fast either way, but at 1M+ vectors HNSW is essential.

Metadata filtering is applied *before* vector search — ChromaDB pushes the filter down to the index level, so `domain=Law` searches only Law vectors, not all 8,826.

### 5. Retrieval Strategies

**Dense retrieval** encodes the query with the same model used for documents and finds approximate nearest neighbours. Strength: semantic matching. Weakness: rare technical terms may not appear in the model's training distribution.

**BM25** (Best Match 25) is the industry standard for keyword retrieval. Key innovations over raw TF-IDF:
- *Term saturation*: the contribution of a term grows sub-linearly with frequency (prevents one repeated word from dominating)
- *Document length normalisation*: long documents don't get an unfair advantage

```
score(q,d) = Σ IDF(t) × tf(t,d)×(k+1) / (tf(t,d) + k×(1-b+b×|d|/avgdl))
k=1.5, b=0.75
```

**Reciprocal Rank Fusion (RRF)** fuses multiple ranked lists without requiring score normalisation:
```
RRF(d) = Σ_i  1 / (k + rank_i(d))
k = 60  (empirically optimal, Cormack et al. 2009)
```
RRF works because ranks are comparable across retrievers even when raw scores are not.

**Cross-encoder reranking** (optional): a fine-tuned BERT model reads the full (query, document) pair jointly and scores relevance more accurately than independent encodings. The two-stage pattern — retrieve 50 candidates cheaply, rerank top 50 with cross-encoder — is standard in production RAG.

### 6. Prompt Engineering

The system prompt establishes the LLM's constraints:
1. Answer ONLY from provided context
2. Cite sources inline as `[Source N]`
3. Admit when context is insufficient (don't hallucinate)

The user prompt injects context as labelled passages:
```
[Source 1 | Medicine | Cardiovascular System]
Hypertension or high blood pressure is defined as...

[Source 2 | Medicine | Risk Factors]
The main modifiable risk factors include...

Question: What causes high blood pressure?
```

This structure gives the LLM clear attribution anchors and makes citation checking trivial.

### 7. Evaluation

**Faithfulness** measures whether answers stay grounded in retrieved context. We approximate it with word-overlap between answer sentences and the context window. A production system would use LLM-as-judge (asking a second LLM to score grounding) but this requires API calls and cost.

**Answer Relevance** measures whether the answer addresses the question. We use keyword overlap between question terms and answer text.

**Context Precision** measures whether retrieved chunks contributed to the answer. We check what fraction of retrieved sources have lexical overlap with the final answer.

These are fast, offline heuristics. The RAGAS library provides more rigorous metrics using LLM evaluation.

---

## Design Decisions

### Why ChromaDB over FAISS?
ChromaDB stores metadata alongside vectors and supports metadata filtering natively. FAISS requires a separate metadata store. For a small corpus (<100k vectors) ChromaDB's convenience outweighs FAISS's speed advantage.

### Why sentence-transformers over OpenAI embeddings?
- No API cost after initial model download
- Works offline (critical for airgapped environments)
- `all-MiniLM-L6-v2` achieves 92% of `text-embedding-ada-002` quality at zero per-query cost

### Why 120-word chunks with 20-word overlap?
Empirically, 100–150 word chunks with 15–25% overlap give the best retrieval quality across diverse domains. Shorter chunks lose context; longer chunks dilute the retrieval signal with off-topic content.

### Why Hybrid RRF as the default strategy?
Academic benchmarks (BEIR, MS-MARCO) consistently show hybrid search outperforms either BM25 or dense retrieval alone. The margin is typically 3–8% on NDCG@10. RRF is the simplest fusion method that works without training.

---

## Known Limitations

1. **Legal corpus quality**: The EUR-Lex dataset from HuggingFace contains procedural EU regulatory text, not general contract/tort law. Queries like "what makes a valid contract" may retrieve EU structural fund decisions instead. Solution: augment with a curated legal textbook corpus.

2. **Low similarity scores on Finance/Medical**: Real PubMedQA abstracts use specialist vocabulary that doesn't overlap well with our augmented seed data. The neural embeddings work correctly but retrieval precision is lower than for the locally-generated science/philosophy data.

3. **Faithfulness metric**: Our heuristic (word overlap) fails when the LLM paraphrases heavily. LLM-as-judge evaluation would be more accurate but requires API calls.

4. **No query expansion**: Multi-hop questions ("What did Einstein's teacher think about quantum mechanics?") require query decomposition and multi-step retrieval, which this pipeline doesn't implement.

---

## Production Checklist

To take this system to production:

- [ ] Replace ChromaDB with Qdrant (horizontal scaling) or Weaviate (multi-tenancy)
- [ ] Add a query expansion module (HyDE or LLM-generated sub-questions)
- [ ] Enable cross-encoder reranking (`rerank_enabled: true`)
- [ ] Add PDF/DOCX ingestion (`pypdf`, `python-docx`)
- [ ] Implement caching (Redis) for repeated queries
- [ ] Add rate limiting and authentication to the API
- [ ] Set up monitoring (latency, faithfulness score distribution)
- [ ] Run RAGAS evaluation on a held-out test set
- [ ] Fine-tune the embedding model on domain-specific data
