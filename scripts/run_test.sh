#!/bin/zsh
# Steps 3-4 of run_all.sh (after calibration is frozen): main test, then cost-curve extension.
set -e
cd ${0:A:h}/..
PY=/opt/anaconda3/bin/python3
echo "[$(date +%H:%M:%S)] 3 main test"
$PY scripts/run_experiment.py --tag test_main --split test --variants B0 B1 B2 B1-nogate --sizes M XL
echo "[$(date +%H:%M:%S)] 4 cost curve"
$PY scripts/run_experiment.py --tag test_curve --split test --classes heavy hard --variants B0 B2 --sizes S L
echo "[$(date +%H:%M:%S)] ALL DONE"
