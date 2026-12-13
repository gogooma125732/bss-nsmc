#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SESSION=kcelectra_semantic_study
mkdir -p "$ROOT/logs"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Already running: $SESSION"
else
  tmux new-session -d -s "$SESSION" \
    "cd '$ROOT' && bash scripts/run_all.sh 2>&1 | tee -a logs/main.log"
  echo "Started: $SESSION"
fi
echo "Watch: tail -f '$ROOT/logs/main.log'"
