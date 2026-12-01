"""Paths, model endpoints and experiment variants.

Everything that changes between runs is read from environment variables so the
same code path serves every variant (A/B on one pipeline, one switch at a time).
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent  # 00_期末实现与提交/
DATA_DIR = Path(os.environ.get("SPEC_DATA_DIR", PROJECT_DIR / "03_数据集"))
RESULTS_DIR = Path(os.environ.get("SPEC_RESULTS_DIR", PROJECT_DIR / "04_实验结果"))

# Planner and predictor run as two mlx_lm.server processes, so B3 really shares the GPU.
LLM_BASE_URL = os.environ.get("SPEC_LLM_URL", "http://127.0.0.1:8080/v1")
PREDICTOR_URL = os.environ.get("SPEC_PREDICTOR_URL", "http://127.0.0.1:8081/v1")
PLANNER_MODEL = os.environ.get("SPEC_PLANNER", "default_model")
PREDICTOR_MODEL = os.environ.get("SPEC_PREDICTOR", "default_model")
MODEL_DIR = Path(os.environ.get("SPEC_MODEL_DIR", Path.home() / ".lmstudio/models/lmstudio-community"))
PLANNER_WEIGHTS = Path.home() / ".lmstudio/models/Qwen/Qwen3-8B-MLX-4bit"  # official Qwen MLX, via ModelScope
PREDICTOR_WEIGHTS = MODEL_DIR / "Qwen3-1.7B-MLX-4bit"

MOCK_HOST = "127.0.0.1"
MOCK_PORT = int(os.environ.get("SPEC_MOCK_PORT", "8765"))

# Rows in sales_<size>.csv. Tool time grows with size, which gives the x-axis
# of the "when does speculation pay off" curve.
SALES_SIZES = {"S": 200_000, "M": 1_000_000, "L": 3_000_000, "XL": 8_000_000}

MAX_STEPS = 8

# One switch at a time. B1-nogate differs from B1 only in the speculative gate;
# the gate on confirmed calls stays on in every variant.
VARIANTS: dict[str, dict] = {
    "B0": {"speculate": False, "predictor": None, "benefit_check": False, "spec_gate": True},
    "B1": {"speculate": True, "predictor": "rules", "benefit_check": False, "spec_gate": True},
    "B2": {"speculate": True, "predictor": "rules", "benefit_check": True, "spec_gate": True},
    "B1-nogate": {"speculate": True, "predictor": "rules", "benefit_check": False, "spec_gate": False},
    "B3": {"speculate": True, "predictor": "small_model", "benefit_check": True, "spec_gate": True},
    # B3-dry differs from B3 only in execution: the small model predicts and the gate and benefit check decide as
    # in B3, but nothing runs; each would-be candidate is scored against the next confirmed call. B3-dry vs B0 is
    # the cost of the predictor alone sharing the GPU with the planner.
    "B3-dry": {"speculate": True, "predictor": "small_model", "benefit_check": True, "spec_gate": True, "execute": False},
    # Calibration only (dev split), the small-model counterpart of B1: every gated prediction runs, so the hit rate
    # is measured over all of them rather than only those a benefit check would keep.
    "B3-nocheck": {"speculate": True, "predictor": "small_model", "benefit_check": False, "spec_gate": True},
}

# B2 benefit check: speculate only when p_hit * est_tool_s - overhead exceeds this.
BENEFIT_THRESHOLD_S = float(os.environ.get("SPEC_BENEFIT_THRESHOLD", "0.15"))
SPEC_OVERHEAD_S = 0.05
DEFAULT_P_HIT = 0.5
