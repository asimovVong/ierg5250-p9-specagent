#!/bin/zsh
# Phase-2 overnight pipeline. GPU stages run strictly one after another (they share one GPU), every stage is
# resumable, and the model servers are checked (and restarted) before each stage, so the run survives an
# unattended night. Progress: ../09_第二阶段/02_实验结果/_pipeline_status.txt
#   1 B3 main test   B0 B2 B3 B3-dry x 24 test tasks x XL x 3 reps (paired within this batch)
#   1b demo         pick the most robust demo task from stage 1, record it at 2560x1440
#   2 bridge A       tau-bench airline + retail replay, Qwen3-8B (:8080) then Qwen3-1.7B (:8081), one model loaded
#                    at a time and freshly restarted per stage: long tau-bench prompts grow MLX's GPU buffer cache
#                    (14 GB wired and 6.5 GB swap in the smoke test), which slowed prefill ~10x
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
P2=${0:A:h}/../../09_第二阶段/02_实验结果
export SPEC_RESULTS_DIR=$P2
STATUS=$P2/_pipeline_status.txt
TAU=$P2/桥A_tau-bench
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $STATUS; }

up() { curl -s -m 3 http://127.0.0.1:$1/v1/models >/dev/null; }
only() {  # only($port): restart that server fresh and stop the other one
  pkill -f "mlx_lm.server" 2>/dev/null; sleep 3
  [[ $1 == 8080 ]] && scripts/serve_models.sh planner || scripts/serve_models.sh predictor
  for i in {1..120}; do up $1 && break; sleep 1; done
  note "only :$1 loaded ($(memory_pressure | tail -1))"
}
NEED="8080 8081"
ensure_servers() {
  for port in ${=NEED}; do
    if ! up $port; then
      note "server :$port down, restarting"
      pkill -f "mlx_lm.server.*--port $port" 2>/dev/null; sleep 2
      [[ $port == 8080 ]] && scripts/serve_models.sh planner || scripts/serve_models.sh predictor
      for i in {1..120}; do up $port && break; sleep 1; done
      up $port && note "server :$port back" || { note "server :$port FAILED to start"; return 1; }
    fi
  done
}
retry() {  # resumable stages: rerun on failure (e.g. a server crash mid-run), at most 3 times
  local name=$1; shift
  for attempt in 1 2 3; do
    ensure_servers || return 1
    note "start $name (attempt $attempt)"
    if "$@" >> $P2/_pipeline_$name.log 2>&1; then note "done $name"; return 0; fi
    note "FAILED $name (attempt $attempt), see _pipeline_$name.log"
    sleep 20
  done
  return 1
}

note "pipeline start"
retry b3_test $PY scripts/run_experiment.py --tag p2_b3_test --split test --variants B0 B2 B3 B3-dry \
  --sizes XL --reps 3 --calibration $P2/calibration.json
# demo: chosen from this batch (largest worst-rep B2 saving among always-correct table tasks), recorded while the
# GPU is otherwise idle, before the replays
DEMO=${0:A:h}/../../09_第二阶段/07_Demo_v2
TASK=$($PY scripts/pick_demo_task.py $P2/$(date +%Y%m%d)_p2_b3_test --out $DEMO/demo_task_choice.json 2>>$STATUS)
note "demo task: $TASK"
NEED=8080; only 8080
retry demo_record $PY scripts/record_demo.py --task $TASK --size XL --out-dir $DEMO
for dom in airline retail; do
  for spec in "qwen3-8b 8080" "qwen3-1.7b 8081"; do
    set -- ${=spec}
    NEED=$2; only $2
    # airline: all 50 tasks (as in SWYR's online tau-bench protocol); retail: first 40 of 115 tasks by id to bound
    # the night (resumable: rerun with a larger --limit to extend the same file)
    retry tau_${dom}_$1 $PY scripts/replay_taubench.py --data $TAU/data --domain $dom --label $1 \
      --url http://127.0.0.1:$2/v1 --max-tokens 160 --limit $([[ $dom == retail ]] && echo 40 || echo 0) \
      --out $TAU/replay_${dom}_$1.jsonl
  done
done
NEED="8080 8081"; only 8080; scripts/serve_models.sh predictor >/dev/null  # leave both up for the morning
note "pipeline ALL DONE"
