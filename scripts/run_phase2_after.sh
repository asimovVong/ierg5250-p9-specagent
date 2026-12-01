#!/bin/zsh
# Runs after run_phase2.sh (waits for its ALL DONE). Tests the back-to-back hypothesis found in the night's
# analysis: a speculative hit removes the tool wait, so the next planner request waits for the server's
# post-response prompt-cache insert. A: penalty vs idle gap on the stock server; B: the same on the insert-first
# server (scripts/serve_insert_first.py); C: B0 vs B2 rerun on the insert-first server (table tasks, XL, 3 reps).
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
P2=${0:A:h}/../../09_第二阶段/02_实验结果
export SPEC_RESULTS_DIR=$P2
STATUS=$P2/_pipeline_status.txt
BENCH=$P2/背靠背请求
mkdir -p $BENCH
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $STATUS; }
up() { curl -s -m 3 http://127.0.0.1:$1/v1/models >/dev/null; }
LOG=../04_实验结果/_server_logs
W8B=$HOME/.lmstudio/models/Qwen/Qwen3-8B-MLX-4bit

until grep -q "pipeline ALL DONE" $STATUS 2>/dev/null; do sleep 60; done
note "after-pipeline start"

pkill -f "mlx_lm.server|serve_insert_first" 2>/dev/null; sleep 3
scripts/serve_models.sh planner; for i in {1..120}; do up 8080 && break; sleep 1; done
note "A stock server: back-to-back bench"
$PY scripts/bench_backtoback.py --out $BENCH/bench_stock.jsonl --gaps 0 0.5 1 3 --reps 2 >> $BENCH/_bench.log 2>&1 \
  && note "A done" || note "A FAILED"

pkill -f "mlx_lm.server|serve_insert_first" 2>/dev/null; sleep 3
nohup .venv_server/bin/python scripts/serve_insert_first.py --model $W8B --port 8080 \
  --chat-template-args '{"enable_thinking": false}' --max-tokens 512 --prompt-cache-size 2 --log-level WARNING \
  > $LOG/server_8080_insert_first.log 2>&1 &
for i in {1..120}; do up 8080 && break; sleep 1; done
up 8080 && note "insert-first server up" || note "insert-first server FAILED"
note "B insert-first server: back-to-back bench"
$PY scripts/bench_backtoback.py --out $BENCH/bench_insert_first.jsonl --gaps 0 0.5 1 3 --reps 2 >> $BENCH/_bench.log 2>&1 \
  && note "B done" || note "B FAILED"
note "C insert-first server: B0 vs B2, table tasks, XL, 3 reps"
$PY scripts/run_experiment.py --tag p2_insert_first_b0b2 --split test --classes heavy hard --variants B0 B2 \
  --sizes XL --reps 3 --calibration $P2/calibration.json >> $P2/_pipeline_insert_first.log 2>&1 \
  && note "C done" || note "C FAILED"
echo "planner served by scripts/serve_insert_first.py (prompt cache stored before response completion)" \
  > $P2/$(date +%Y%m%d)_p2_insert_first_b0b2/SERVER_NOTE.txt

pkill -f "mlx_lm.server|serve_insert_first" 2>/dev/null; sleep 3
scripts/serve_models.sh both >/dev/null
note "after-pipeline ALL DONE (stock servers restored)"
