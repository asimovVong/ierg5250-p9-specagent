#!/bin/zsh
# tau-bench airline end to end: per chunk of 4 tasks, record the conversations (live simulated customer), then time
# the four variants with the recorded customer, so results arrive chunk by chunk. Resumable; servers are restarted
# fresh for every chunk (long prompts grow MLX's buffer cache).
# The customer is gpt-4o as in tau-bench: only the record pass calls it, with the key injected by the shared launcher.
#   N=20 REPS=2 scripts/run_tau_e2e.sh      (USER_MODEL=local: the 8B plays the customer, no key needed)
cd ${0:A:h}/..
SRC=../09_第二阶段/02_实验结果/桥A_tau-bench/tau-bench-src
D=../09_第二阶段/02_实验结果/桥A_tau-bench/端到端; mkdir -p $D
ST=../09_第二阶段/02_实验结果/_pipeline_status.txt
PY=/opt/anaconda3/bin/python3; export LITELLM_LOCAL_MODEL_COST_MAP=True
N=${N:-12}; REPS=${REPS:-1}; CH=4; USER_MODEL=${USER_MODEL:-gpt-4o}
KEY=(); [[ $USER_MODEL != local ]] && KEY=(~/.config/shared-ai/with-openai)
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $ST; }
up() { for p in "$@"; do until curl -s -m 2 http://127.0.0.1:$p/v1/models >/dev/null; do sleep 2; done; done; }
fresh() { pkill -f mlx_lm.server; sleep 4; scripts/serve_models.sh $1 >/dev/null; if [[ $1 == both ]]; then up 8080 8081; else up 8080; fi; }
note "tau e2e: start (N=$N, customer=$USER_MODEL, record then time per chunk)"
for s in $(seq 0 $CH $((N - 1))); do
  e=$((s + CH > N ? N : s + CH))
  fresh planner
  $KEY $PY scripts/tau_e2e.py record --src $SRC --dir $D --tasks $s $e --user-model $USER_MODEL \
    >> $D/record.log 2>&1 || note "tau e2e: record chunk $s FAILED"
  for rep in $(seq 0 $((REPS - 1))); do
    fresh both
    $PY scripts/tau_e2e.py timed --src $SRC --dir $D --tasks $s $e --rep-start $rep --reps 1 \
      --variants none rules oracle small >> $D/timed.log 2>&1 || note "tau e2e: timed rep $rep chunk $s FAILED"
  done
  note "tau e2e: tasks $s-$((e - 1)) recorded and timed"
done
note "tau e2e: ALL DONE"
