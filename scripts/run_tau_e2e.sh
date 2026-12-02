#!/bin/zsh
# tau-bench airline end to end: per chunk of 4 tasks, record the conversations (live simulated customer), then time
# the four variants with the recorded customer, so results arrive chunk by chunk. Resumable; failed runs are retried.
# Servers restart before every recorded task and every timed run: with both models loaded, MLX's buffer cache grew over
# a few long conversations until Metal ran out of memory, and a fresh server also gives every timed run the same start.
# The 1.7B is loaded only for its own variant: on the longest conversations even an idle second model tipped the 8B
# over macOS's 16 GB GPU limit.
# The customer is gpt-4o as in tau-bench: only the record pass calls it, with the key injected by the shared launcher.
#   N=20 REPS=2 scripts/run_tau_e2e.sh      (USER_MODEL=local: the 8B plays the customer, no key needed;
#                                            VARIANTS="none rules oracle" skips the same-GPU 1.7B predictor)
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
note "tau e2e: start (N=$N, customer=$USER_MODEL, record then time per chunk, fresh server per run)"
VS=(${=VARIANTS:-none rules oracle small})
for s in $(seq 0 $CH $((N - 1))); do
  e=$((s + CH > N ? N : s + CH))
  for t in $(seq $s $((e - 1))); do
    fresh planner
    $KEY $PY scripts/tau_e2e.py record --src $SRC --dir $D --tasks $t $((t + 1)) --user-model $USER_MODEL \
      >> $D/record.log 2>&1 || note "tau e2e: record task $t FAILED"
  done
  for rep in $(seq 0 $((REPS - 1))); do
    for t in $(seq $s $((e - 1))); do
      k=$((t % ${#VS})); for v in ${VS[@]:$k} ${VS[@]:0:$k}; do  # rotate the order per task
        if [[ $v == small ]]; then fresh both; else fresh planner; fi
        $PY scripts/tau_e2e.py timed --src $SRC --dir $D --tasks $t $((t + 1)) --rep-start $rep --reps 1 --variants $v \
          >> $D/timed.log 2>&1 || note "tau e2e: timed task $t $v rep $rep FAILED"
      done
    done
  done
  note "tau e2e: tasks $s-$((e - 1)) recorded and timed"
done
note "tau e2e: ALL DONE"
