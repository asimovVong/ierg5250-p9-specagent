#!/bin/zsh
# After run_phase2_after.sh: re-record the demo with the fixed warm-up (stock servers, GPU otherwise idle).
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
P2=${0:A:h}/../../09_第二阶段/02_实验结果
STATUS=$P2/_pipeline_status.txt
DEMO=${0:A:h}/../../09_第二阶段/07_Demo_v2
note() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $STATUS; }
until grep -q "after-pipeline ALL DONE" $STATUS 2>/dev/null; do sleep 60; done
pkill -f "mlx_lm.server" 2>/dev/null; sleep 3
scripts/serve_models.sh planner; for i in {1..120}; do curl -s -m 3 http://127.0.0.1:8080/v1/models >/dev/null && break; sleep 1; done
TASK=$($PY -c "import json; print(json.load(open('$DEMO/demo_task_choice.json'))[0]['task_id'])")
note "demo re-record ($TASK, fixed warm-up)"
SPEC_RESULTS_DIR=$P2 $PY scripts/record_demo.py --task $TASK --size XL --out-dir $DEMO >> $P2/_pipeline_demo2.log 2>&1 && note "demo re-record done" || note "demo re-record FAILED"
scripts/serve_models.sh predictor >/dev/null
note "after2 ALL DONE"
