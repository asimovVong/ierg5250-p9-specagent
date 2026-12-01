"""Back-to-back request penalty: step-1 latency and cached prompt tokens vs. the idle gap before step 1,
stock mlx-lm server vs. the insert-first server.

Penalty at gap g = median over tasks of (step-1 latency at gap g - step-1 latency at the largest gap), paired by task.

  analyze_backtoback.py --dir <背靠背请求 dir> --out <dir>
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERVERS = {"bench_stock.jsonl": ("stock mlx-lm 0.32.2", "#2a78d6"),
           "bench_insert_first.jsonl": ("insert-first patch", "#1baf7a")}
MUTED, GRID, TEXT = "#52514e", "#e6e5e1", "#0b0b0b"
plt.rcParams.update({"font.size": 12, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for f, (name, _) in SERVERS.items():
        p = Path(a.dir) / f
        if p.exists():
            d = pd.DataFrame([json.loads(l) for l in open(p)])
            d["server"] = name
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for (srv, gap), g in df.groupby(["server", "gap_s"]):
        base = df[(df.server == srv) & (df.gap_s == df[df.server == srv].gap_s.max())].groupby("task_id").step1_s.median()
        own = g.groupby("task_id").step1_s.median()
        diff = (own - base.reindex(own.index)).dropna()
        rng = np.random.default_rng(0)
        boots = [np.median(rng.choice(diff.to_numpy(), len(diff))) for _ in range(4000)] if len(diff) else [np.nan]
        rows.append({"server": srv, "gap_s": gap, "trials": len(g), "step1_median_s": g.step1_s.median(),
                     "penalty_vs_largest_gap_s": diff.median(), "ci95_lo": np.percentile(boots, 2.5),
                     "ci95_hi": np.percentile(boots, 97.5),
                     "cached_tokens_median": g.step1_cached_tokens.median() if g.step1_cached_tokens.notna().any() else np.nan,
                     "prompt_tokens_median": g.step1_prompt_tokens.median(), "step0_median_s": g.step0_s.median()})
    S = pd.DataFrame(rows)
    S.to_csv(out / "backtoback_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for srv, g in S.groupby("server"):
        color = next(c for n, c in SERVERS.values() if n == srv)
        ax.errorbar(g.gap_s, g.penalty_vs_largest_gap_s, yerr=[g.penalty_vs_largest_gap_s - g.ci95_lo, g.ci95_hi - g.penalty_vs_largest_gap_s],
                    fmt="-o", color=color, lw=2, ms=7, capsize=4)
        ax.text(g.gap_s.iloc[0] + 0.08, g.penalty_vs_largest_gap_s.iloc[0], srv, color=TEXT, fontsize=11, va="bottom")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("idle gap between planner step 0 and step 1 (s)")
    ax.set_ylabel("extra step-1 time vs. longest gap (s)")
    ax.grid(color=GRID)
    fig.tight_layout()
    fig.savefig(out / "fig_backtoback.png", dpi=220)
    plt.close(fig)
    print(S.round(3).to_markdown(index=False))
    (out / "backtoback_summary.md").write_text(S.round(3).to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main()
