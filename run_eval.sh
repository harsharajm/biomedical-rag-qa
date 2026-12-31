#!/usr/bin/env bash
# The whole answer-quality evaluation in one command (macOS on Apple Silicon, or Linux).
#
#   OLLAMA_MODEL=ministral-3:14b ./run_eval.sh            # 50 questions
#   OLLAMA_MODEL=ministral-3:14b ./run_eval.sh --n 2      # 2-question smoke test first
#   JUDGE_MODEL=gemma3:12b OLLAMA_MODEL=... ./run_eval.sh # optional: a different judge
#
# Safe to rerun: every step skips work that is already done, and the RAGAS run
# resumes from results/. Add --fresh to throw away earlier results.
set -euo pipefail
cd "$(dirname "$0")"

: "${OLLAMA_MODEL:?Set OLLAMA_MODEL first, e.g.  OLLAMA_MODEL=ministral-3:14b ./run_eval.sh}"
JUDGE_MODEL="${JUDGE_MODEL:-$OLLAMA_MODEL}"
CTX="${OLLAMA_NUM_CTX:-8192}"   # Ollama defaults to 4096 tokens: too small for 5 passages + RAGAS prompts

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing '$1'. $2"; exit 1; }; }
need uv     "Install it: brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)"
need ollama "Install it: brew install ollama   (or the app from https://ollama.com/download)"
curl -sf http://localhost:11434/api/version >/dev/null \
  || { echo "Ollama is not running. Open the Ollama app, or run 'ollama serve' in another terminal."; exit 1; }

echo "== 1/4 Python environment"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -q -r requirements-eval.txt
PY=.venv/bin/python

echo "== 2/4 Data and search index (first run only, a few minutes)"
[ -f data/test_questions.jsonl ] || "$PY" prepare_data.py
[ -f index/embeddings.npy ] || "$PY" build_index.py

echo "== 3/4 Ollama models, with a ${CTX}-token context window"
with_ctx() {  # pulls the model and makes a copy of it with a larger context; prints the copy's name
  local base="$1" name
  name="$(echo "$base" | tr ':/' '--')-ctx$CTX"
  ollama pull "$base" >&2
  printf 'FROM %s\nPARAMETER num_ctx %s\n' "$base" "$CTX" > .Modelfile.tmp
  ollama create "$name" -f .Modelfile.tmp >&2
  rm -f .Modelfile.tmp
  echo "$name"
}
GEN="$(with_ctx "$OLLAMA_MODEL")"
if [ "$JUDGE_MODEL" = "$OLLAMA_MODEL" ]; then JUD="$GEN"; else JUD="$(with_ctx "$JUDGE_MODEL")"; fi

echo "== 4/4 RAGAS evaluation (generator $GEN, judge $JUD)"
KEEP_AWAKE=""
command -v caffeinate >/dev/null 2>&1 && KEEP_AWAKE="caffeinate -i"   # stop the Mac sleeping mid-run
OLLAMA_MODEL="$GEN" JUDGE_MODEL="$JUD" $KEEP_AWAKE "$PY" evaluate_answers.py "$@"
