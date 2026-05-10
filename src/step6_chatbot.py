"""
RAG Project — STEP 6: Gradio Chatbot UI
=========================================
Run after step5_rag_pipeline.py

What this builds:
  A fully featured browser-based chatbot powered by the RAG pipeline,
  built with Gradio — the same library used by HuggingFace Spaces.

  Features:
    • Chat interface with streaming responses
    • Sidebar: choose retrieval strategy, domain filter, top-k
    • Source panel: see exactly which chunks were retrieved
    • Metrics panel: faithfulness / relevance / latency per answer
    • Conversation history with multi-turn context
    • Example questions preloaded for each domain
    • Dark/light mode, responsive layout

Install:
  pip install gradio anthropic

Usage:
  # With Claude API (best):
  set ANTHROPIC_API_KEY=sk-ant-...
  python src/step6_chatbot.py --llm claude

  # With Ollama (free local):
  python src/step6_chatbot.py --llm ollama

  # Mock (offline testing):
  python src/step6_chatbot.py --llm mock

Then open http://localhost:7860 in your browser.
"""

import os
import sys
import re
import json
import time
import math
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from typing import Iterator

# ══════════════════════════════════════════════════════════════════════════
# BOOTSTRAP — import pipeline from Step 5
# ══════════════════════════════════════════════════════════════════════════

SRC_DIR      = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_DIR    = PROJECT_ROOT / "data" / "vector_store"
CHUNKS_FILE   = PROCESSED_DIR / "chunks.jsonl"

def log(msg, tag="✓"):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {tag}  {msg}")

def warn(msg):
    log(msg, "!")

# ══════════════════════════════════════════════════════════════════════════
# LOAD PIPELINE (reuses Step 5 components)
# ══════════════════════════════════════════════════════════════════════════

def load_pipeline(llm_provider: str = "auto"):
    """Load the full RAG pipeline from Step 5."""
    try:
        from step5_rag_pipeline import RAGPipeline, CONFIG
        CONFIG["retrieval_strategy"] = "hybrid"
        pipeline = RAGPipeline(llm_provider=llm_provider)
        log(f"Pipeline loaded from step5_rag_pipeline  [LLM: {pipeline._llm.name}]")
        return pipeline
    except Exception as e:
        warn(f"Could not load step5_rag_pipeline ({e})")
        raise


# ══════════════════════════════════════════════════════════════════════════
# IMPROVED FAITHFULNESS METRIC
# Fixes the markdown/prose issue from the Step 5 eval
# ══════════════════════════════════════════════════════════════════════════

def score_faithfulness(answer: str, context: str) -> float:
    """
    Improved faithfulness: strips markdown before word-overlap check.
    Also checks if answer cites sources (strong signal of grounding).
    """
    # Strip markdown
    clean_answer = re.sub(r'\*\*|##|---|\[Source \d+\]|`', '', answer)
    clean_answer = re.sub(r'\s+', ' ', clean_answer).strip()

    # Bonus: if answer cites sources it's grounded
    has_citations = bool(re.search(r'\[Source \d+\]', answer))

    STOP = set("a an the is are was were be been have has had do does did will would could should and or but not so of in on at to for with by from this that i we you he she it the".split())
    def kw(t):
        return {w.lower().strip(".,;:!?\"'()[]") for w in t.split()
                if len(w) > 3 and w.lower() not in STOP}

    ctx_words = kw(context)
    sentences = [s.strip() for s in re.split(r'[.!?\n]+', clean_answer) if len(s.strip().split()) >= 5]

    if not sentences:
        return 1.0 if has_citations else 0.0

    grounded = sum(
        1 for s in sentences
        if len(kw(s) & ctx_words) / max(len(kw(s)), 1) > 0.25
    )
    base_score = grounded / len(sentences)

    # Boost if citations present
    if has_citations:
        base_score = min(1.0, base_score + 0.2)

    return round(base_score, 3)


def score_relevance(question: str, answer: str) -> float:
    STOP = set("what how why when where who which is are was the a an of in on at to for with by".split())
    q_words = {w.lower().strip("?.,!\"'") for w in question.split()
               if w.lower() not in STOP and len(w) > 2}
    a_words = {w.lower().strip(".,!\"'[]()") for w in answer.lower().split()}
    if not q_words:
        return 0.0
    return round(len(q_words & a_words) / len(q_words), 3)


# ══════════════════════════════════════════════════════════════════════════
# GRADIO CHATBOT
# ══════════════════════════════════════════════════════════════════════════

# Gradio is a Python library for building ML demos and web UIs in minutes.
# It handles HTML/CSS/JS automatically. Components like gr.Chatbot,
# gr.Textbox, and gr.Dropdown connect to Python functions via events.
# The .stream() pattern yields partial results token by token, giving
# the same feel as ChatGPT.

DOMAIN_CHOICES = ["All domains", "Science", "Medicine", "Finance", "Law", "Philosophy"]

EXAMPLE_QUESTIONS = {
    "Science":     ["What is the Heisenberg uncertainty principle?",
                    "How does nuclear fusion power the Sun?",
                    "What is wave-particle duality?"],
    "Medicine":    ["What are the risk factors for cardiovascular disease?",
                    "How does the immune system fight infections?",
                    "What is the difference between Type 1 and Type 2 diabetes?"],
    "Finance":     ["How does quantitative easing affect the economy?",
                    "What is the efficient market hypothesis?",
                    "How does compound interest work?"],
    "Law":         ["What elements are required for a valid contract?",
                    "What is the principle of separate legal personality?",
                    "What rights does GDPR give individuals?"],
    "Philosophy":  ["What did Kant argue about the categorical imperative?",
                    "What is the hard problem of consciousness?",
                    "What is Rawls's veil of ignorance?"],
}

# Flatten for the examples list
ALL_EXAMPLES = [q for qs in EXAMPLE_QUESTIONS.values() for q in qs[:2]]


def build_chatbot_app(pipeline):
    """Build and return the Gradio app."""
    import gradio as gr

    # ── State ──────────────────────────────────────────────────────────────
    # We store conversation history and last retrieval results in gr.State
    # so each user session is independent.

    def respond(
        message: str,
        history: list,
        strategy: str,
        domain: str,
        top_k: int,
        stream_mode: bool,
    ):
        """
        Core chat function called by Gradio on each user message.
        Yields partial responses for streaming, or returns full response.

        Gradio chat history format:
          history = [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """
        if not message.strip():
            yield history, "", "", ""
            return

        # Map UI domain choice to filter
        domain_filter = None if domain == "All domains" else domain

        t0 = time.time()

        # ── Retrieve context ───────────────────────────────────────────────
        retrieval = pipeline._retriever.retrieve_with_context(
            query         = message,
            strategy      = strategy.lower(),
            top_k         = top_k,
            domain_filter = domain_filter,
        )

        # ── Build prompt ───────────────────────────────────────────────────
        from step5_rag_pipeline import build_prompt, CONFIG
        user_prompt = build_prompt(message, retrieval["context"])

        # ── Sources panel (shown immediately while generating) ─────────────
        sources_md = format_sources(retrieval["results"])

        # ── Stream or batch generate ───────────────────────────────────────
        if stream_mode:
            partial_answer = ""
            history = history + [{"role": "user", "content": message}]

            for token in pipeline._llm.stream(CONFIG["system_prompt"], user_prompt):
                partial_answer += token
                history_with_partial = history + [
                    {"role": "assistant", "content": partial_answer}
                ]
                yield history_with_partial, sources_md, "", ""

            full_answer = partial_answer
        else:
            history = history + [{"role": "user", "content": message}]
            full_answer = pipeline._llm.generate(CONFIG["system_prompt"], user_prompt)

        # ── Final history ──────────────────────────────────────────────────
        final_history = history + [{"role": "assistant", "content": full_answer}]

        # ── Metrics ────────────────────────────────────────────────────────
        latency_ms = round((time.time() - t0) * 1000)
        faithful   = score_faithfulness(full_answer, retrieval["context"])
        relevant   = score_relevance(message, full_answer)

        metrics_md = format_metrics(faithful, relevant, latency_ms,
                                    retrieval["n_sources"], strategy)

        # Store in pipeline history for multi-turn
        pipeline._history.append({
            "question": message,
            "answer":   full_answer,
            "sources":  [s["domain"] for s in retrieval["results"]],
        })

        yield final_history, sources_md, metrics_md, ""


    def format_sources(results: list) -> str:
        """Format retrieved sources as markdown for the Sources panel."""
        if not results:
            return "_No sources retrieved._"
        lines = ["### Retrieved Sources\n"]
        for i, r in enumerate(results, 1):
            score = r.get("score", 0)
            domain = r.get("domain", "?")
            title  = r.get("title", "")[:60]
            text   = r.get("text", "")[:220]
            strategy = r.get("strategy", "")
            lines.append(
                f"**[Source {i}]** `{domain}` — *{title}*  \n"
                f"Score: `{score:.4f}` | Strategy: `{strategy}`  \n"
                f"> {text}…\n"
            )
        return "\n---\n".join(lines)


    def format_metrics(faithful, relevant, latency_ms, n_sources, strategy) -> str:
        """Format evaluation metrics as markdown."""
        def bar(v):
            filled = int(v * 10)
            return "█" * filled + "░" * (10 - filled) + f" {v:.2f}"

        return f"""### Answer Metrics

| Metric | Score |
|--------|-------|
| 🎯 Faithfulness | `{bar(faithful)}` |
| 💬 Relevance | `{bar(relevant)}` |

**Retrieval**
- Sources used: `{n_sources}`
- Strategy: `{strategy}`
- Latency: `{latency_ms} ms`

> **Faithfulness** — how grounded the answer is in the retrieved context  
> **Relevance** — how well the answer addresses the question
"""


    def clear_all():
        """Reset chat and panels."""
        pipeline._history.clear()
        return [], "", "", ""


    def use_example(example_question: str):
        """Prefill the input box with an example question."""
        return example_question


    # ── Build the Gradio interface ─────────────────────────────────────────

    llm_name = getattr(pipeline._llm, "name", "unknown")

    with gr.Blocks(
        title="RAG Knowledge Assistant",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css="""
        .source-panel { font-size: 13px; }
        .metric-panel { font-size: 13px; }
        .example-btn  { font-size: 12px !important; }
        footer { display: none !important; }
        """
    ) as app:

        # ── Header ──────────────────────────────────────────────────────────
        gr.Markdown(f"""
# 🔍 RAG Knowledge Assistant
**Multi-domain knowledge base** · Science · Medicine · Finance · Law · Philosophy

LLM: `{llm_name}` · Embeddings: `all-MiniLM-L6-v2 (384-dim)` · Vector DB: `ChromaDB`
""")

        with gr.Row():

            # ── LEFT: Chat ─────────────────────────────────────────────────
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=480,
                    buttons=["copy"],
                    avatar_images=(None, "🤖"),
                    placeholder="Ask anything about Science, Medicine, Finance, Law, or Philosophy...",
                )

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Type your question here…",
                        show_label=False,
                        scale=5,
                        lines=1,
                        autofocus=True,
                    )
                    send_btn = gr.Button("Send ➤", variant="primary", scale=1)

                with gr.Row():
                    clear_btn = gr.Button("🗑 Clear", variant="secondary", scale=1)
                    with gr.Column(scale=3):
                        gr.Markdown("Press **Enter** to send · **Shift+Enter** for new line")

                # ── Example questions ──────────────────────────────────────
                gr.Markdown("**Quick examples:**")
                with gr.Row():
                    for q in ALL_EXAMPLES[:5]:
                        btn = gr.Button(q[:45] + ("…" if len(q)>45 else ""),
                                        size="sm", elem_classes="example-btn")
                        btn.click(use_example, inputs=btn, outputs=msg_box)

                with gr.Row():
                    for q in ALL_EXAMPLES[5:10]:
                        btn = gr.Button(q[:45] + ("…" if len(q)>45 else ""),
                                        size="sm", elem_classes="example-btn")
                        btn.click(use_example, inputs=btn, outputs=msg_box)

            # ── RIGHT: Controls + Info ─────────────────────────────────────
            with gr.Column(scale=2):

                with gr.Group():
                    gr.Markdown("### ⚙️ Retrieval Settings")

                    strategy_dd = gr.Dropdown(
                        choices=["Hybrid", "Dense", "BM25"],
                        value="Hybrid",
                        label="Retrieval strategy",
                        info="Hybrid = BM25 + Dense (recommended)",
                    )
                    domain_dd = gr.Dropdown(
                        choices=DOMAIN_CHOICES,
                        value="All domains",
                        label="Domain filter",
                        info="Restrict search to one knowledge domain",
                    )
                    topk_sl = gr.Slider(
                        minimum=1, maximum=10, value=5, step=1,
                        label="Context chunks (top-k)",
                        info="More chunks = more context, slower response",
                    )
                    stream_cb = gr.Checkbox(
                        value=True,
                        label="Stream responses",
                        info="Show tokens as they are generated",
                    )

                # ── Metrics panel ──────────────────────────────────────────
                with gr.Group():
                    metrics_md = gr.Markdown(
                        "### 📊 Metrics\n_Ask a question to see metrics._",
                        elem_classes="metric-panel",
                    )

        # ── Sources panel (full width below chat) ──────────────────────────
        with gr.Accordion("📚 Retrieved Sources", open=False):
            sources_md = gr.Markdown(
                "_Sources will appear here after your first question._",
                elem_classes="source-panel",
            )

        # ── About / Help ───────────────────────────────────────────────────
        with gr.Accordion("ℹ️ About this system", open=False):
            gr.Markdown(f"""
### How it works

This chatbot uses **Retrieval-Augmented Generation (RAG)**:

1. **Retrieve** — Your question is embedded into a 384-dim vector and searched against
   {8826:,} indexed chunks using hybrid BM25 + cosine similarity
2. **Augment** — The top-k most relevant chunks are injected into the LLM prompt as context
3. **Generate** — `{llm_name}` generates a grounded answer citing `[Source N]`

### Retrieval strategies
| Strategy | Best for |
|----------|----------|
| **Hybrid** | General use — combines keyword + semantic search |
| **Dense** | Conceptual / semantic questions |
| **BM25** | Exact keyword / technical term lookup |

### Domains covered
| Domain | Chunks |
|--------|--------|
| Medicine | ~3,500 |
| Finance | ~2,500 |
| Law | ~1,400 |
| Philosophy | ~660 |
| Science | ~600 |

### Metrics explained
- **Faithfulness** — Does the answer stay grounded in the retrieved context?
- **Relevance** — Does the answer address the actual question?
""")

        # ── Wire events ────────────────────────────────────────────────────
        inputs  = [msg_box, chatbot, strategy_dd, domain_dd, topk_sl, stream_cb]
        outputs = [chatbot, sources_md, metrics_md, msg_box]

        msg_box.submit(respond,  inputs=inputs, outputs=outputs)
        send_btn.click(respond,  inputs=inputs, outputs=outputs)
        clear_btn.click(clear_all, outputs=[chatbot, sources_md, metrics_md, msg_box])

    return app


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RAG Chatbot — Step 6")
    parser.add_argument("--llm",  default="auto",
                        choices=["auto","claude","ollama","mock"])
    parser.add_argument("--port", default=7860, type=int)
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    args = parser.parse_args()

    print("\n" + "="*65)
    print("  RAG PROJECT — STEP 6: Gradio Chatbot")
    print("="*65 + "\n")

    # Check Gradio
    try:
        import gradio as gr
        log(f"Gradio {gr.__version__} ready")
    except ImportError:
        print("\n  Gradio not installed. Run:")
        print("    pip install gradio")
        sys.exit(1)

    # Load pipeline
    log("Loading RAG pipeline …")
    pipeline = load_pipeline(args.llm)
    print()

    # Build app
    log("Building Gradio interface …")
    app = build_chatbot_app(pipeline)

    log(f"Launching on http://localhost:{args.port}")
    print(f"\n  Open your browser at:  http://localhost:{args.port}")
    if args.share:
        print(f"  Public link will appear below ↓")
    print("\n  Press Ctrl+C to stop the server\n")

    app.launch(
        server_port = args.port,
        share       = args.share,
    )


if __name__ == "__main__":
    main()