# 🔍 RAG Knowledge Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system built from scratch, covering every layer of the stack: data ingestion, preprocessing, neural embeddings, vector search, hybrid retrieval, LLM generation, evaluation, and a Gradio chatbot UI.

**Domains covered:** Science · Medicine · Finance · Law · Philosophy  
**Stack:** Python · ChromaDB · sentence-transformers · BM25 · Claude API / Ollama · Gradio

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  DATA SOURCES                                                    │
│  HuggingFace Hub · Wikipedia · PDF/DOCX uploads · Web scraping  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 1 · download_datasets.py                                   │
│  5,000+ snippets across 5 domains · auto HuggingFace download   │
│  with local high-quality fallback                                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 2 · preprocess.py                                          │
│  Text cleaning · sentence-aware chunking (120w, 20w overlap)    │
│  quality scoring · metadata enrichment · deduplication           │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 3 · embed_index.py                                         │
│  Tier 1: sentence-transformers all-MiniLM-L6-v2 (384-dim)       │
│  Tier 2: TF-IDF + randomised SVD (128-dim, zero install)        │
│  Storage: ChromaDB persistent vector store                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 4 · retriever.py                                           │
│  Strategy A: Dense (cosine similarity, HNSW)                    │
│  Strategy B: BM25 sparse (keyword, exact terms)                  │
│  Strategy C: Hybrid RRF (A + B, Reciprocal Rank Fusion)         │
│  Strategy D: Metadata filtering (domain, source)                 │
│  Strategy E: Cross-encoder reranking (optional)                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 5 · rag_pipeline.py                                        │
│  Retrieve → Build grounded prompt → Generate with citations     │
│  LLMs: Claude API · Ollama (Llama/Mistral) · Mock (offline)     │
│  Evaluation: faithfulness · relevance · context precision        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│  STEP 6 · chatbot.py                                             │
│  Gradio browser UI · streaming · source panel · metrics panel   │
│  strategy selector · domain filter · multi-turn memory           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/rag-knowledge-assistant.git
cd rag-knowledge-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key (optional — system works without it)

```bash
# Windows
set ANTHROPIC_API_KEY=sk-ant-...

# Mac / Linux
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Run the pipeline — one step at a time

```bash
# Step 1: Download datasets (~2 min, downloads from HuggingFace)
python src/step1_download_datasets.py

# Step 2: Preprocess and chunk (~10 seconds)
python src/step2_preprocess.py

# Step 3: Embed and index (~3 min on CPU)
python src/step3_embed_index.py

# Step 4: Test retrieval strategies
python src/step4_retriever.py

# Step 5: Run full RAG pipeline
python src/step5_rag_pipeline.py --llm claude    # with Claude API
python src/step5_rag_pipeline.py --llm ollama   # with local Ollama
python src/step5_rag_pipeline.py --llm mock     # offline demo

# Step 6: Launch chatbot UI
python src/step6_chatbot.py --llm claude
# Open browser at http://localhost:7860
```

---

## Project Structure

```
rag-knowledge-assistant/
│
├── src/
│   ├── step1_download_datasets.py   # Data ingestion & generation
│   ├── step2_preprocess.py          # Text cleaning, chunking, dedup
│   ├── step3_embed_index.py         # Embeddings + ChromaDB indexing
│   ├── step4_retriever.py           # BM25 + Dense + Hybrid retrieval
│   ├── step5_rag_pipeline.py        # LLM generation + evaluation
│   └── step6_chatbot.py             # Gradio chatbot UI
│
├── configs/
│   └── config.yaml                  # All parameters in one place
│
├── tests/
│   └── test_pipeline.py             # 30 unit + integration tests
│
├── docs/
│   └── architecture.md              # Deep-dive architecture notes
│
├── data/
│   ├── raw/                         # Downloaded datasets (.gitignored)
│   ├── processed/                   # Chunks + reports (.gitignored)
│   └── vector_store/                # ChromaDB files (.gitignored)
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## What Each Step Teaches

| Step | Concept | Key Technique |
|------|---------|---------------|
| 1 | Data ingestion | HuggingFace Hub API, JSONL format, data augmentation |
| 2 | Preprocessing | Regex cleaning, sliding-window chunking, quality scoring |
| 3 | Embeddings | Dense vectors, TF-IDF vs neural, HNSW indexing |
| 4 | Retrieval | BM25 algorithm, cosine similarity, Reciprocal Rank Fusion |
| 5 | Generation | Prompt engineering, grounding, faithfulness metrics |
| 6 | UI | Gradio components, streaming, stateful sessions |

---

## Retrieval Strategies

### Dense (Vector Similarity)
Neural embeddings capture semantic meaning. "Heart attack" and "myocardial infarction" retrieve the same documents.
```python
results = retriever.retrieve("symptoms of heart failure", strategy="dense")
```

### BM25 (Keyword Matching)
Classic information retrieval. Best for exact technical terms, product codes, names.
```python
results = retriever.retrieve("BM25 Okapi tf-idf", strategy="bm25")
```

### Hybrid (Reciprocal Rank Fusion)
Combines both. Consistently outperforms either alone on diverse query types.
```python
results = retriever.retrieve("what causes inflation", strategy="hybrid")
```

### Domain Filter
Restricts search before vector comparison — fast and precise.
```python
results = retriever.retrieve("treatment options", strategy="hybrid", domain_filter="Medicine")
```

---

## LLM Options

| Provider | Setup | Cost | Quality |
|----------|-------|------|---------|
| **Claude API** | `set ANTHROPIC_API_KEY=...` | ~$0.001/query | Best |
| **Ollama** | `ollama pull llama3.2 && ollama serve` | Free | Good |
| **Mock** | None | Free | Testing only |

### Switch LLM at runtime
```bash
python src/step5_rag_pipeline.py --llm claude
python src/step5_rag_pipeline.py --llm ollama
python src/step5_rag_pipeline.py --llm mock --mode interactive
```

---

## Evaluation Metrics

The pipeline measures three aspects of answer quality without requiring an external service:

| Metric | Measures | Formula |
|--------|----------|---------|
| **Faithfulness** | Is every claim grounded in retrieved context? | Word overlap between answer sentences and context |
| **Answer Relevance** | Does the answer address the question? | Key-word overlap between question and answer |
| **Context Precision** | Did retrieved chunks help the answer? | Fraction of sources contributing to the answer |

Run evaluation:
```bash
python src/step5_rag_pipeline.py --llm claude --mode eval
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Specific test class
pytest tests/ -v -k "TestRetrieval"

# With coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=html
```

All 30 tests run offline with no API keys and complete in under 1 second.

---

## Configuration

All parameters are in `configs/config.yaml`. Key settings:

```yaml
embeddings:
  model: "sentence-transformers/all-MiniLM-L6-v2"  # swap for all-mpnet-base-v2 for better quality

retrieval:
  strategy: "hybrid"     # dense | bm25 | hybrid
  top_k_final: 5         # number of context chunks
  rerank_enabled: false  # set true for cross-encoder reranking

llm:
  claude_model: "claude-sonnet-4-6"   # or claude-haiku-4-5 for speed
  temperature: 0.1                    # low = more factual
```

---

## Extending the System

### Add a new data domain
1. Add seed articles to `DOMAIN_SEED` in `step1_download_datasets.py`
2. Re-run steps 1–3 to regenerate and re-index

### Use a different embedding model
Change `embeddings.model` in `configs/config.yaml`. Re-run step 3.

### Add PDF ingestion
```bash
pip install pypdf
```
Then add a PDF loader in step 1 using `pypdf.PdfReader`.

### Enable cross-encoder reranking
```yaml
# configs/config.yaml
retrieval:
  rerank_enabled: true
  rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

### Scale to production
Replace ChromaDB with Qdrant or Weaviate for multi-node deployments:
```bash
pip install qdrant-client
```

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.10 | 3.11 or 3.12 |
| RAM | 4 GB | 8 GB |
| Disk | 2 GB | 5 GB |
| GPU | Not required | Speeds up embedding 10x |
| Internet | Step 1 & 3 only | — |

---

## Datasets Used

| Dataset | License | Source | Used for |
|---------|---------|--------|----------|
| FiQA corpus | Open | BeIR/fiqa | Finance retrieval corpus |
| PubMedQA | MIT | qiaojin/PubMedQA | Medical Q&A |
| EUR-Lex (LexGLUE) | Open | coastalcph/lex_glue | Legal documents |
| SciQ | CC BY-NC 3.0 | allenai/sciq | Science Q&A evaluation |
| wiki_snippets | CC BY-SA 4.0 | lucadiliello | Wikipedia knowledge |

When HuggingFace is unavailable, the system generates high-quality local data matching the same schema.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

Built with:
- [sentence-transformers](https://www.sbert.net/) — neural text embeddings
- [ChromaDB](https://www.trychroma.com/) — vector database
- [Gradio](https://www.gradio.app/) — ML web UI
- [Anthropic Claude](https://www.anthropic.com/) — LLM generation
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — BM25 retrieval
