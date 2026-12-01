#!/bin/zsh
# Tonight's full pipeline (sequential: all runs share one GPU, so never run two at once).
#   1 dev calibration (B1 @ XL) -> 2 freeze calibration -> 3 main test (4 variants @ M, XL)
#   4 cost-curve extension (B0, B2 @ S, L on table-heavy classes)
set -e
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
R=../04_实验结果
echo "[$(date +%H:%M:%S)] 1 dev calibration"
$PY scripts/run_experiment.py --tag dev_calib --split dev --variants B1 --sizes XL
echo "[$(date +%H:%M:%S)] 2 freeze calibration"
$PY scripts/calibrate.py $R/$(date +%Y%m%d)_dev_calib
echo "[$(date +%H:%M:%S)] 3 main test"
$PY scripts/run_experiment.py --tag test_main --split test --variants B0 B1 B2 B1-nogate --sizes M XL
echo "[$(date +%H:%M:%S)] 4 cost curve"
$PY scripts/run_experiment.py --tag test_curve --split test --classes heavy hard --variants B0 B2 --sizes S L
echo "[$(date +%H:%M:%S)] ALL DONE"
