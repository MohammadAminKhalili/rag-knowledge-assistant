"""
RAG Project — STEP 2: Preprocessing Pipeline
=============================================
Run after step1_download_datasets.py

What this pipeline does to every document:
  Stage 1 — Text Cleaning      : remove noise, normalise whitespace, fix encoding
  Stage 2 — Document Parsing   : extract structured fields, detect language, score quality
  Stage 3 — Chunking           : split into retrieval-optimal chunks with overlap
  Stage 4 — Metadata Enrichment: add stats, domain tags, chunk position info
  Stage 5 — Quality Filter     : drop chunks that are too short, too noisy, or duplicates

Input  : data/raw/combined_corpus.jsonl          (5,000 raw documents)
Output : data/processed/chunks.jsonl             (processed chunks, ready for embedding)
         data/processed/processing_report.json   (full pipeline stats)

Usage:
  python3 src/step2_preprocess.py
"""

import json
import re
import hashlib
import unicodedata
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
RAW_DIR        = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE     = RAW_DIR / "combined_corpus.jsonl"
OUTPUT_FILE    = PROCESSED_DIR / "chunks.jsonl"
REPORT_FILE    = PROCESSED_DIR / "processing_report.json"

# ══════════════════════════════════════════════════════════════════════════
# CONFIG  — tweak these to experiment
# ══════════════════════════════════════════════════════════════════════════

CONFIG = {
    # Chunking
    "chunk_size_words":    120,    # target words per chunk
    "chunk_overlap_words":  20,    # words shared between consecutive chunks
    "min_chunk_words":      30,    # discard chunks shorter than this
    "max_chunk_words":     300,    # discard chunks longer than this (safety)

    # Quality filters
    "min_alpha_ratio":     0.60,   # at least 60% alphabetic characters
    "max_digit_ratio":     0.30,   # at most 30% digits
    "min_unique_words":    10,     # at least 10 distinct words
    "dedup_enabled":      True,    # remove near-duplicate chunks

    # Text cleaning
    "fix_unicode":        True,
    "lowercase_index":    False,   # keep original case in text, lowercase only in hash
    "remove_urls":        True,
    "remove_emails":      True,
}

# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════

def log(msg: str, tag: str = "✓"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {tag}  {msg}")

def progress(current: int, total: int, label: str = ""):
    pct = int(current / total * 40)
    bar = "█" * pct + "░" * (40 - pct)
    print(f"\r  [{bar}] {current:>5}/{total}  {label}", end="", flush=True)

def load_jsonl(path: Path) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def save_jsonl(records: list, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def content_hash(text: str) -> str:
    """Short hash for deduplication — works on normalised lowercase text."""
    normalised = " ".join(text.lower().split())
    return hashlib.md5(normalised.encode()).hexdigest()[:16]

# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — TEXT CLEANING
# ══════════════════════════════════════════════════════════════════════════

# What we learn here:
#   Real-world text is messy. Before any NLP, we need to normalise it.
#   These patterns cover the most common noise in web/dataset text.

_URL_RE      = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE    = re.compile(r"\S+@\S+\.\S+")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NL    = re.compile(r"\n{3,}")
_BRACKET_REF = re.compile(r"\[\d+\]")          # Wikipedia citation refs [1]
_HTML_TAG    = re.compile(r"<[^>]+>")
_CTRL_CHARS  = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

def clean_text(text: str) -> str:
    """
    Stage 1: Text Cleaning
    ──────────────────────
    Applies a sequential pipeline of regex transformations.
    Order matters: Unicode normalisation first, then structural fixes.
    """
    if not isinstance(text, str):
        return ""

    # 1a. Unicode normalisation (NFKC collapses ligatures, full-width chars, etc.)
    if CONFIG["fix_unicode"]:
        text = unicodedata.normalize("NFKC", text)

    # 1b. Remove HTML tags (common in scraped web text)
    text = _HTML_TAG.sub(" ", text)

    # 1c. Remove control characters
    text = _CTRL_CHARS.sub("", text)

    # 1d. Remove URLs
    if CONFIG["remove_urls"]:
        text = _URL_RE.sub("", text)

    # 1e. Remove email addresses
    if CONFIG["remove_emails"]:
        text = _EMAIL_RE.sub("", text)

    # 1f. Remove Wikipedia-style citation brackets [1], [2], etc.
    text = _BRACKET_REF.sub("", text)

    # 1g. Collapse multiple spaces / tabs to single space
    text = _MULTI_SPACE.sub(" ", text)

    # 1h. Collapse excessive newlines
    text = _MULTI_NL.sub("\n\n", text)

    # 1i. Strip leading/trailing whitespace
    text = text.strip()

    return text

# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — DOCUMENT PARSING & QUALITY SCORING
# ══════════════════════════════════════════════════════════════════════════

# What we learn here:
#   Not all documents are equal. Before chunking, we assess document quality
#   and extract structured fields. Low-quality docs get flagged early.

def compute_quality_score(text: str) -> dict:
    """
    Stage 2: Quality Assessment
    ───────────────────────────
    Returns a dict of quality signals used for filtering.
    These heuristics are fast (no ML) and catch the worst offenders.
    """
    words   = text.split()
    chars   = list(text)
    n_words = len(words)
    n_chars = len(chars) if chars else 1

    alpha_count = sum(1 for c in chars if c.isalpha())
    digit_count = sum(1 for c in chars if c.isdigit())
    unique_words = len(set(w.lower() for w in words))

    # Sentence count via regex (no NLTK needed)
    sentences    = re.split(r"(?<=[.!?])\s+", text.strip())
    n_sentences  = len([s for s in sentences if len(s) > 10])

    # Average word length (very short = likely garbage/code)
    avg_word_len = (sum(len(w) for w in words) / n_words) if n_words else 0

    # Repetition ratio: what fraction of words appear more than 3 times?
    from collections import Counter
    word_freq    = Counter(w.lower() for w in words)
    repeated     = sum(1 for w, c in word_freq.items() if c > 3 and len(w) > 3)
    repeat_ratio = repeated / max(unique_words, 1)

    alpha_ratio  = alpha_count / n_chars
    digit_ratio  = digit_count / n_chars

    # Composite quality score 0.0 → 1.0
    score = 1.0
    if alpha_ratio  < CONFIG["min_alpha_ratio"]:  score -= 0.3
    if digit_ratio  > CONFIG["max_digit_ratio"]:  score -= 0.2
    if unique_words < CONFIG["min_unique_words"]:  score -= 0.3
    if avg_word_len < 3.5:                         score -= 0.2
    if repeat_ratio > 0.3:                         score -= 0.2
    score = max(0.0, min(1.0, score))

    return {
        "word_count":    n_words,
        "char_count":    n_chars,
        "sentence_count": n_sentences,
        "unique_words":  unique_words,
        "alpha_ratio":   round(alpha_ratio,  3),
        "digit_ratio":   round(digit_ratio,  3),
        "avg_word_len":  round(avg_word_len, 2),
        "repeat_ratio":  round(repeat_ratio, 2),
        "quality_score": round(score,        2),
    }

def parse_document(raw: dict) -> dict | None:
    """
    Stage 2: Document Parsing
    ─────────────────────────
    Extracts and normalises all fields we need downstream.
    Returns None if the document is fundamentally unusable.
    """
    text = clean_text(raw.get("text", ""))

    if len(text) < 50:          # too short to be useful
        return None

    quality = compute_quality_score(text)

    if quality["quality_score"] < 0.4:    # below minimum quality
        return None

    return {
        "doc_id":        raw.get("id", ""),
        "source":        raw.get("source", "unknown"),
        "domain":        raw.get("domain", "General"),
        "title":         raw.get("title",  "").strip(),
        "text_clean":    text,
        "is_augmented":  raw.get("is_augmented", False),
        "quality":       quality,
        "license":       raw.get("license", ""),
    }

# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — CHUNKING
# ══════════════════════════════════════════════════════════════════════════

# What we learn here:
#   Retrieval works best on short, focused passages. Chunking splits long
#   documents into overlapping windows so context isn't lost at boundaries.
#   The overlap (sliding window) is a critical RAG design decision.

def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences without requiring NLTK.
    Handles abbreviations, decimals, and common edge cases.
    """
    # Protect common abbreviations so we don't split on their periods
    abbrevs = ["Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Sr.", "Jr.",
                "etc.", "vs.", "e.g.", "i.e.", "Fig.", "No.", "Vol."]
    protected = text
    placeholders = {}
    for i, abbr in enumerate(abbrevs):
        ph = f"__ABBR{i}__"
        placeholders[ph] = abbr
        protected = protected.replace(abbr, ph)

    # Split on sentence-ending punctuation followed by space + uppercase
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", protected)

    # Restore abbreviations
    restored = []
    for part in parts:
        for ph, abbr in placeholders.items():
            part = part.replace(ph, abbr)
        part = part.strip()
        if part:
            restored.append(part)

    return restored if restored else [text]


def chunk_document(doc: dict) -> list[dict]:
    """
    Stage 3: Chunking (Sliding Window)
    ───────────────────────────────────
    Strategy: sentence-aware sliding window.

    1. Split text into sentences
    2. Pack sentences into chunks up to `chunk_size_words`
    3. Each new chunk starts `chunk_overlap_words` before the previous ended
       → overlapping context prevents answers being split across boundaries

    Why overlap matters:
      Without overlap: "The answer is 42. The reason is..." might split
      between chunks, so the retriever finds the answer but not the reason.
      With overlap: consecutive chunks share sentences, so context travels.
    """
    sentences  = split_into_sentences(doc["text_clean"])
    target     = CONFIG["chunk_size_words"]
    overlap    = CONFIG["chunk_overlap_words"]
    chunks_out = []
    chunk_idx  = 0

    # Group sentences into word-budget windows
    i = 0
    while i < len(sentences):
        current_words  = []
        current_sents  = []
        word_count     = 0

        j = i
        while j < len(sentences):
            sent_words = sentences[j].split()
            if word_count + len(sent_words) > target and current_sents:
                break
            current_sents.append(sentences[j])
            current_words.extend(sent_words)
            word_count += len(sent_words)
            j += 1

        chunk_text = " ".join(current_sents).strip()
        n_words    = len(current_words)

        # Quality gate on the chunk itself
        if CONFIG["min_chunk_words"] <= n_words <= CONFIG["max_chunk_words"]:
            chunks_out.append({
                "chunk_id":      f"{doc['doc_id']}_c{chunk_idx:03d}",
                "doc_id":        doc["doc_id"],
                "source":        doc["source"],
                "domain":        doc["domain"],
                "title":         doc["title"],
                "text":          chunk_text,
                "is_augmented":  doc["is_augmented"],
                "license":       doc["license"],

                # Metadata for retrieval & evaluation
                "chunk_index":   chunk_idx,
                "word_count":    n_words,
                "char_count":    len(chunk_text),
                "sentence_count": len(current_sents),
                "quality_score": doc["quality"]["quality_score"],
                "content_hash":  content_hash(chunk_text),

                # Position signals (useful for re-ranking later)
                "is_first_chunk": chunk_idx == 0,
            })
            chunk_idx += 1

        # Advance by (target - overlap) words, measured in sentence count
        # Find how many sentences cover `overlap` words back from end
        words_back = 0
        overlap_start = len(current_sents) - 1
        while overlap_start > 0 and words_back < overlap:
            words_back += len(current_sents[overlap_start].split())
            overlap_start -= 1

        # Advance i to just before the overlap window
        advance_sents = max(1, len(current_sents) - max(0, overlap_start))
        i += advance_sents

    # Mark last chunk
    if chunks_out:
        chunks_out[-1]["is_last_chunk"] = True

    return chunks_out

# ══════════════════════════════════════════════════════════════════════════
# STAGE 4 — METADATA ENRICHMENT
# ══════════════════════════════════════════════════════════════════════════

# What we learn here:
#   Rich metadata makes retrieval smarter. We can filter by domain, source,
#   quality score, or chunk position before or after vector search.

DOMAIN_TAGS = {
    "Finance":      ["monetary", "finance", "economics", "market", "investment",
                     "banking", "stock", "bond", "trade", "currency", "crypto"],
    "Medicine":     ["medical", "clinical", "disease", "patient", "treatment",
                     "health", "drug", "therapy", "diagnosis", "symptom"],
    "Law":          ["legal", "court", "statute", "contract", "liability",
                     "right", "judge", "law", "regulation", "jurisdiction"],
    "Philosophy":   ["ethics", "moral", "epistem", "metaphysic", "philosophy",
                     "argument", "reason", "consciousness", "virtue", "justice"],
    "Physics":      ["quantum", "relativity", "energy", "force", "particle",
                     "wave", "thermodynamic", "electro", "nuclear", "gravity"],
    "Chemistry":    ["molecule", "atom", "element", "reaction", "chemical",
                     "bond", "compound", "periodic", "acid", "base"],
    "Biology":      ["cell", "gene", "dna", "protein", "evolution", "organism",
                     "species", "enzyme", "neural", "metabolism"],
    "Astronomy":    ["star", "galaxy", "planet", "universe", "solar", "black hole",
                     "cosmolog", "telescope", "orbit", "nebula"],
}

def enrich_metadata(chunk: dict) -> dict:
    """
    Stage 4: Metadata Enrichment
    ────────────────────────────
    Adds derived tags and signals without changing the text.
    These fields are stored alongside the vector in the vector DB.
    """
    text_lower = chunk["text"].lower()

    # Auto-detect topic tags from keyword presence
    tags = []
    for tag, keywords in DOMAIN_TAGS.items():
        if any(kw in text_lower for kw in keywords):
            tags.append(tag)

    # Reading complexity estimate (Flesch-Kincaid approximation)
    # FK Grade ≈ 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
    # We approximate syllables as vowel groups (good enough for filtering)
    words     = chunk["text"].split()
    sentences = max(chunk["sentence_count"], 1)
    syllables = sum(len(re.findall(r"[aeiouAEIOU]+", w)) for w in words)
    n_words   = max(chunk["word_count"], 1)
    fk_grade  = 0.39 * (n_words / sentences) + 11.8 * (syllables / n_words) - 15.59
    fk_grade  = max(0, round(fk_grade, 1))

    # Is this an augmented (expanded) record?
    # Augmented chunks are valid for retrieval but excluded from eval sets
    retrieval_eligible = True
    eval_eligible      = not chunk.get("is_augmented", False)

    chunk["tags"]               = tags
    chunk["fk_grade"]           = fk_grade          # 0=easy, 18+=very complex
    chunk["retrieval_eligible"] = retrieval_eligible
    chunk["eval_eligible"]      = eval_eligible
    chunk["processed_at"]       = datetime.now().isoformat()

    return chunk

# ══════════════════════════════════════════════════════════════════════════
# STAGE 5 — DEDUPLICATION
# ══════════════════════════════════════════════════════════════════════════

# What we learn here:
#   Duplicate chunks waste vector space and bias retrieval toward repeated
#   content. We use MD5 hashes of normalised text for exact dedup,
#   and could add MinHash/LSH for near-dedup (Step 5 extension).

def deduplicate(chunks: list[dict]) -> tuple[list[dict], int]:
    """
    Stage 5: Exact Deduplication
    ─────────────────────────────
    Removes chunks with identical content_hash.
    The first occurrence is kept; duplicates are dropped.
    """
    seen   = set()
    unique = []
    dupes  = 0
    for chunk in chunks:
        h = chunk["content_hash"]
        if h not in seen:
            seen.add(h)
            unique.append(chunk)
        else:
            dupes += 1
    return unique, dupes

# ══════════════════════════════════════════════════════════════════════════
# PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════

def run_pipeline():
    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 2: Preprocessing Pipeline")
    print("="*65 + "\n")

    # ── Load raw data ───────────────────────────────────────────────────
    log(f"Loading {INPUT_FILE.name} …")
    raw_docs = load_jsonl(INPUT_FILE)
    log(f"Loaded {len(raw_docs):,} raw documents")
    print()

    # ── Stage 1+2: Clean + Parse ────────────────────────────────────────
    print("  Stage 1+2: Cleaning & Parsing documents …")
    parsed       = []
    parse_failed = 0

    for i, raw in enumerate(raw_docs):
        if i % 500 == 0:
            progress(i, len(raw_docs), "cleaning")
        doc = parse_document(raw)
        if doc:
            parsed.append(doc)
        else:
            parse_failed += 1

    progress(len(raw_docs), len(raw_docs), "cleaning")
    print()
    log(f"Parsed: {len(parsed):,} kept   {parse_failed:,} dropped (low quality)")
    print()

    # ── Stage 3: Chunking ───────────────────────────────────────────────
    print("  Stage 3: Chunking documents …")
    all_chunks  = []
    chunk_stats = defaultdict(int)

    for i, doc in enumerate(parsed):
        if i % 500 == 0:
            progress(i, len(parsed), "chunking")
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        chunk_stats[doc["domain"]] += len(chunks)

    progress(len(parsed), len(parsed), "chunking")
    print()
    log(f"Produced {len(all_chunks):,} chunks from {len(parsed):,} documents")
    log(f"Average chunks per doc: {len(all_chunks)/max(len(parsed),1):.1f}")
    print()

    # ── Stage 4: Metadata Enrichment ────────────────────────────────────
    print("  Stage 4: Enriching metadata …")
    for i, chunk in enumerate(all_chunks):
        if i % 1000 == 0:
            progress(i, len(all_chunks), "enriching")
        enrich_metadata(chunk)

    progress(len(all_chunks), len(all_chunks), "enriching")
    print()
    log("Metadata enrichment complete")
    print()

    # ── Stage 5: Deduplication ──────────────────────────────────────────
    print("  Stage 5: Deduplicating …")
    final_chunks, n_dupes = deduplicate(all_chunks)
    log(f"Removed {n_dupes:,} duplicate chunks")
    log(f"Final chunk count: {len(final_chunks):,}")
    print()

    # ── Save output ─────────────────────────────────────────────────────
    save_jsonl(final_chunks, OUTPUT_FILE)
    log(f"Chunks saved → {OUTPUT_FILE.name}")
    print()

    # ── Build report ────────────────────────────────────────────────────
    domain_counts = defaultdict(int)
    tag_counts    = defaultdict(int)
    word_counts   = []
    quality_scores = []
    fk_grades     = []
    eval_count    = 0

    for c in final_chunks:
        domain_counts[c["domain"]] += 1
        for t in c.get("tags", []):
            tag_counts[t] += 1
        word_counts.append(c["word_count"])
        quality_scores.append(c["quality_score"])
        fk_grades.append(c["fk_grade"])
        if c.get("eval_eligible"):
            eval_count += 1

    avg_words   = sum(word_counts) / max(len(word_counts), 1)
    avg_quality = sum(quality_scores) / max(len(quality_scores), 1)
    avg_fk      = sum(fk_grades) / max(len(fk_grades), 1)

    report = {
        "run_at":           datetime.now().isoformat(),
        "config":           CONFIG,
        "input_documents":  len(raw_docs),
        "parsed_documents": len(parsed),
        "parse_dropped":    parse_failed,
        "total_chunks":     len(final_chunks),
        "duplicates_removed": n_dupes,
        "eval_eligible_chunks": eval_count,
        "avg_words_per_chunk":  round(avg_words, 1),
        "avg_quality_score":    round(avg_quality, 3),
        "avg_fk_grade":         round(avg_fk, 1),
        "chunks_by_domain":     dict(sorted(domain_counts.items())),
        "top_topic_tags":       dict(sorted(tag_counts.items(), key=lambda x: -x[1])[:15]),
        "chunks_by_source":     dict(chunk_stats),
    }

    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    log(f"Report saved → {REPORT_FILE.name}")

    # ── Print summary ────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  STEP 2 COMPLETE — Preprocessing Summary")
    print("="*65)
    print(f"\n  Input documents      : {len(raw_docs):>8,}")
    print(f"  After quality filter : {len(parsed):>8,}  ({parse_failed} dropped)")
    print(f"  Chunks produced      : {len(all_chunks):>8,}")
    print(f"  After deduplication  : {len(final_chunks):>8,}")
    print(f"  Eval-eligible chunks : {eval_count:>8,}  (non-augmented only)")
    print(f"\n  Avg words / chunk    : {avg_words:>8.1f}")
    print(f"  Avg quality score    : {avg_quality:>8.3f}  (0=bad, 1=good)")
    print(f"  Avg Flesch-Kincaid   : {avg_fk:>8.1f}  (grade level)")

    print(f"\n  Chunks by domain:")
    for domain, count in sorted(domain_counts.items(), key=lambda x: -x[1]):
        bar = "█" * (count // 50)
        print(f"    {domain:<22} {count:>5,}  {bar}")

    # Show 3 sample chunks
    print(f"\n  Sample chunks:")
    import random
    samples = random.sample(final_chunks, min(3, len(final_chunks)))
    for s in samples:
        print(f"\n  ┌─ {s['chunk_id']}  [{s['domain']}]  quality={s['quality_score']}")
        preview = s['text'][:160].replace('\n', ' ')
        print(f"  │  {preview}…")
        print(f"  └─ {s['word_count']} words  |  tags: {s['tags']}")

    print(f"\n  Output : {OUTPUT_FILE}")
    print(f"\n   Next step → python3 src/step3_embed_index.py")
    print("="*65 + "\n")

    return final_chunks, report

# ══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_pipeline()
