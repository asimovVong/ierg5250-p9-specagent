"""Slide figure: the most speculation could hide (oracle ceiling, from B0 timings) vs. what B2 saved.

Bars: median per-task ceiling sum(min(T, W)) by table size (phase 1 B0 runs, heavy+hard tasks).
Dots: B2's median saving with 95% cluster-bootstrap CI: phase 1 (one run per task) at every size, and the
phase-2 replication at 8M rows (3 runs per task), plus the insert-first server rerun if available.

  fig_ceiling.py --phase1 <桥B_阶段一数据 dir> --phase2 <B3 analysis dir> [--insert-first <dir>] --out <png>
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIZES = ["S", "M", "L", "XL"]
ROWS = {"S": "0.2M", "M": "1M", "L": "3M", "XL": "8M"}
B2, MUTED, GRID, TEXT, BAR = "#1baf7a", "#52514e", "#e6e5e1", "#0b0b0b", "#d9d8d2"
plt.rcParams.update({"font.size": 13, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True)
    ap.add_argument("--phase2", required=True)
    ap.add_argument("--insert-first")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ceil = pd.read_csv(Path(a.phase1) / "ceiling_per_task.csv")
    ceil = ceil[ceil.cls.isin(["heavy", "hard"])].groupby("size").ceiling_s.median().reindex(SIZES)
    s1 = pd.read_csv(Path(a.phase1) / "savings_vs_ceiling.csv")
    s1 = s1[s1.variant == "B2"].set_index("size").reindex(SIZES)
    lo1 = s1.saved_ci95.str.strip("[]").str.split(",", expand=True).astype(float)
    p2 = pd.read_csv(Path(a.phase2) / "p2_savings_contention.csv")
    p2 = p2[(p2.variant == "B2") & (p2.tasks == "table (heavy+hard)")].iloc[0]
    x = np.arange(len(SIZES))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(x, ceil.values, width=0.6, color=BAR, label="ceiling: all tool time hidden")
    for xi, v in zip(x, ceil.values):
        ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", va="bottom", color=MUTED, fontsize=11)
    ax.errorbar(x - 0.12, s1.saved_median_s, yerr=[s1.saved_median_s - lo1[0], lo1[1] - s1.saved_median_s], fmt="o",
                color=B2, mfc="white", mew=2, ms=8, capsize=4, lw=1.6, label="B2 saved, phase 1 (1 run per task)")
    ax.errorbar([3 + 0.12], [p2.saved_median_s], yerr=[[p2.saved_median_s - p2.saved_ci95_lo], [p2.saved_ci95_hi - p2.saved_median_s]],
                fmt="o", color=B2, ms=9, capsize=4, lw=2, label="B2 saved, phase 2 (3 runs per task)")
    ax.text(3 + 0.28, p2.saved_median_s, f"{p2.saved_median_s:.2f}", va="center", color=TEXT, fontsize=11)
    if a.insert_first and (Path(a.insert_first) / "p2_savings_contention.csv").exists():
        q = pd.read_csv(Path(a.insert_first) / "p2_savings_contention.csv")
        q = q[(q.variant == "B2") & (q.tasks == "table (heavy+hard)")].iloc[0]
        ax.errorbar([3 + 0.36], [q.saved_median_s], yerr=[[q.saved_median_s - q.saved_ci95_lo], [q.saved_ci95_hi - q.saved_median_s]],
                    fmt="D", color="#6250d6", ms=8, capsize=4, lw=2, label="B2 saved, insert-first server")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, [f"{ROWS[s]} rows" for s in SIZES])
    ax.set_ylabel("seconds per task")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=220)
    plt.close(fig)
    print("->", a.out)


if __name__ == "__main__":
    main()
