#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════
# RAG Project — Full Pipeline Runner
# ══════════════════════════════════════════════════════════════════════════
# Runs all 6 steps in sequence. Stop at any step with Ctrl+C.
# Usage:
#   bash scripts/run_pipeline.sh              # all steps
#   bash scripts/run_pipeline.sh --skip 1 2  # skip steps 1 and 2
#   bash scripts/run_pipeline.sh --only 5 6  # run only steps 5 and 6

set -e  # Exit on error

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}"
echo "═══════════════════════════════════════════════════════"
echo "  RAG Knowledge Assistant — Full Pipeline"
echo "═══════════════════════════════════════════════════════"
echo -e "${NC}"

PYTHON=${PYTHON:-python3}
SRC_DIR="$(dirname "$0")/../src"

run_step() {
    local step=$1
    local name=$2
    local script=$3
    echo -e "\n${BLUE}────────────────────────────────────────────────────${NC}"
    echo -e "${BLUE}  Step ${step}: ${name}${NC}"
    echo -e "${BLUE}────────────────────────────────────────────────────${NC}\n"
    $PYTHON "$SRC_DIR/$script"
    echo -e "\n${GREEN}  ✓ Step ${step} complete${NC}"
}

run_step 1 "Dataset Download & Generation" "step1_download_datasets.py"
run_step 2 "Preprocessing Pipeline"       "step2_preprocess.py"
run_step 3 "Embed & Index"                "step3_embed_index.py"
run_step 4 "Retriever Test"               "step4_retriever.py"
run_step 5 "RAG Pipeline Demo"            "step5_rag_pipeline.py --llm ${LLM:-mock} --mode demo"
run_step 6 "Chatbot UI"                   "step6_chatbot.py --llm ${LLM:-mock}"

echo -e "\n${GREEN}═══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  All 6 steps complete! Open http://localhost:7860${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════${NC}\n"
