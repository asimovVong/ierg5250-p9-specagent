#!/bin/zsh
# tau-bench airline end to end: record N conversations (live simulated customer), then time the four variants with
# the recorded customer. Resumable; servers are restarted fresh every 5 tasks (long prompts grow MLX's buffer cache).
#   N=20 REPS=2 scripts/run_tau_e2e.sh
cd ${0:A:h}/..
SRC=../09_第二阶段/02_实验结果/桥A_tau-bench/tau-bench-src
D=../09_第二阶段/02_实验结果/桥A_tau-bench/端到端; mkdir -p $D
ST=../09_第二阶段/02_实验结果/_pipeline_status.txt
PY=/opt/anaconda3/bin/python3; export LITELLM_LOCAL_MODEL_COST_MAP=True
N=${N:-12}; REPS=${REPS:-1}; CH=4
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $ST; }
up() { for p in "$@"; do until curl -s -m 2 http://127.0.0.1:$p/v1/models >/dev/null; do sleep 2; done; done; }
fresh() { pkill -f mlx_lm.server; sleep 4; scripts/serve_models.sh $1 >/dev/null; if [[ $1 == both ]]; then up 8080 8081; else up 8080; fi; }
note "tau e2e: record start (N=$N)"
for s in $(seq 0 $CH $((N - 1))); do
  fresh planner
  $PY scripts/tau_e2e.py record --src $SRC --dir $D --tasks $s $((s + CH > N ? N : s + CH)) >> $D/record.log 2>&1 || note "tau e2e: record chunk $s FAILED"
done
note "tau e2e: record done"
for rep in $(seq 0 $((REPS - 1))); do
  for s in $(seq 0 $CH $((N - 1))); do
    fresh both
    $PY scripts/tau_e2e.py timed --src $SRC --dir $D --tasks $s $((s + CH > N ? N : s + CH)) --rep-start $rep --reps 1 \
      --variants none rules oracle small >> $D/timed.log 2>&1 || note "tau e2e: timed rep $rep chunk $s FAILED"
  done
  note "tau e2e: timed rep $rep done"
done
note "tau e2e: ALL DONE"
