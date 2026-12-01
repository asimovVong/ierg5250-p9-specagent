#!/bin/zsh
# After run_phase2_after2.sh: what keeps the server busy after a response? Instrumented stock server, 6 tasks,
# gaps 0 and 3 s, 2 reps, with server-side timing probes and client wall-clock timestamps.
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
P2=${0:A:h}/../../09_第二阶段/02_实验结果
STATUS=$P2/_pipeline_status.txt
D=$P2/背靠背请求/诊断
mkdir -p $D
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $STATUS; }
until grep -qE "after2 ALL DONE" $STATUS 2>/dev/null; do sleep 30; done
pkill -f "mlx_lm.server|serve_insert_first|serve_instrumented" 2>/dev/null; sleep 3
nohup .venv_server/bin/python scripts/serve_instrumented.py --probe-log $D/server_probes.jsonl \
  --model $HOME/.lmstudio/models/Qwen/Qwen3-8B-MLX-4bit --port 8080 --chat-template-args '{"enable_thinking": false}' \
  --max-tokens 512 --prompt-cache-size 2 --log-level WARNING > $D/server.log 2>&1 &
for i in {1..120}; do curl -s -m 3 http://127.0.0.1:8080/v1/models >/dev/null && break; sleep 1; done
note "diag: instrumented server up"
$PY scripts/bench_backtoback.py --out $D/client.jsonl --gaps 0 3 --reps 2 --limit 6 >> $D/bench.log 2>&1 && note "diag done" || note "diag FAILED"
pkill -f "serve_instrumented" 2>/dev/null; sleep 3
scripts/serve_models.sh both >/dev/null
note "diag ALL DONE (stock servers restored)"
