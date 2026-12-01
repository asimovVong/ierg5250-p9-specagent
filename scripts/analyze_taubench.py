"""Bridge A analysis: next-call Hit@1 on tau-bench replays, and what it would buy an on-device agent.

1 Hit@1 (exact name + argument dict) per model and domain, with 95% CIs from a bootstrap over trajectories;
  breakdowns by the gate class of the true call (read_io / pure / side_effect) and by position in the trajectory.
2 Projection (bridge A x bridge B): for every recorded call i, W_i = the 8B planner's measured on-device time to
  produce that call (prefill of the new context + decode), T_i = an assumed latency L for read-only I/O tools.
  A speculation launched when the predictor answers (after d_i) hides min(T_i, max(0, W_i - d_i)) if the guess is
  exact and the gate allows it (read_io only). Projected saving = sum hidden / sum(W_i + T_i) over the
  agent's own time (user turns excluded), for oracle, Qwen3-8B-as-predictor and Qwen3-1.7B predictors,
  optionally minus a fixed back-to-back penalty per hit (measured separately).

  analyze_taubench.py --replays <dir> --out <dir> [--penalty-s 0.0]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SWYR = {  # Speculate While You Reason (arXiv 2607.25816), Hit@1 in %, verified against the paper on 2026-12-02
    "Table 1 (online, tau-bench airline, 50 queries): Qwen3-1.7B external": 25.4,
    "Table 1: Qwen3-4B self-speculation": 37.2,
    "Table 2: Qwen3-4B base, tau-Airline": 35.6,
    "Table 2: Qwen3-4B base, tau-Retail": 39.7,
}
COLORS = {"oracle": "#52514e", "qwen3-8b": "#2a78d6", "qwen3-1.7b": "#e87ba4",
          "oracle (every read call guessed)": "#52514e", "8B accuracy, guessing for free": "#2a78d6",
          "1.7B on the same GPU": "#e87ba4"}
GRID, MUTED, TEXT = "#e6e5e1", "#52514e", "#0b0b0b"
plt.rcParams.update({"font.size": 12, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED})


def load(d):
    rows = []
    for f in sorted(Path(d).glob("replay_*_*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return pd.DataFrame(rows)


def boot_rate(df, col, n=4000, seed=0):
    g = df.groupby("task_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    rates = s[idx].sum(1) / c[idx].sum(1)
    return 100 * s.sum() / c.sum(), *np.percentile(100 * rates, [2.5, 97.5])


def fig_hit1(H, path):
    """Our Hit@1 (with CI) next to SWYR's published numbers for the same metric and benchmark family."""
    h = H[H.subset == "all calls"].sort_values(["domain", "model"])
    rows = [(f"{r.model} · {r.domain} (ours)", r.hit1_exact_pct, r.ci95_lo, r.ci95_hi, COLORS.get(r.model, MUTED)) for r in h.itertuples()]
    rows += [("Qwen3-1.7B external · airline (SWYR T1)", 25.4, None, None, "#c3c2b7"),
             ("Qwen3-4B self · airline (SWYR T1)", 37.2, None, None, "#c3c2b7"),
             ("Qwen3-4B base · retail (SWYR T2)", 39.7, None, None, "#c3c2b7")]
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, lo, hi, c) in zip(y, rows):
        ax.barh(yi, v, color=c, height=0.62)
        if lo is not None:
            ax.plot([lo, hi], [yi, yi], color=TEXT, lw=1.6)
        ax.text((hi if hi is not None else v) + 1, yi, f"{v:.1f}", va="center", fontsize=11, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("next tool call exactly right, Hit@1 (%)")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


PREDICTORS = {  # name -> (accuracy from, latency: None = free, "measured" = the predictor's own replay latency)
    "oracle (every read call guessed)": ("oracle", None),
    "8B accuracy, guessing for free": ("qwen3-8b", None),
    "1.7B on the same GPU": ("qwen3-1.7b", "measured"),
}


def project(df, Ls, penalty, k_pred):
    """Projected saving per predictor and domain vs. read-tool latency L. W_i = the 8B's measured time to produce
    call i. A predictor that runs on the same GPU also slows the planner by k_pred x its overlap with each step
    (measured in B3: 0.32 s per s), charged at every call whether or not the guess is right."""
    W = df[df.label == "qwen3-8b"].set_index(["domain", "task_id", "msg_idx"])
    out = []
    for dom in sorted(df.domain.unique()):
        w = W.loc[dom]
        for name, (src, lat) in PREDICTORS.items():
            if src == "oracle":
                p = w.assign(hit_exact=True, latency_s=0.0)
            else:
                sub = df[(df.label == src) & (df.domain == dom)].set_index(["task_id", "msg_idx"])
                p = sub.reindex(w.index)
                if lat is None:
                    p = p.assign(latency_s=0.0)
            ok = p.index.isin(w.index) & p["hit_exact"].fillna(False).astype(bool).to_numpy()
            read = (w["gold_class"] == "read_io").to_numpy()
            d = p["latency_s"].fillna(np.inf).to_numpy()
            Wi = w["latency_s"].to_numpy()
            contention = k_pred * np.minimum(np.where(np.isfinite(d), d, 0.0), Wi) if lat == "measured" else np.zeros(len(Wi))
            for L in Ls:
                T = np.where(read, L, 0.0)
                hide = np.where(ok & read, np.minimum(T, np.maximum(0.0, Wi - d)), 0.0)
                hide = np.where(hide > 0, np.maximum(0.0, hide - penalty), 0.0)
                net = hide.sum() - contention.sum()
                out.append({"domain": dom, "predictor": name, "L_s": L, "saving_frac": net / (Wi.sum() + T.sum()),
                            "hidden_s_per_call": hide.sum() / len(Wi), "contention_s_per_call": contention.sum() / len(Wi),
                            "calls": len(Wi), "speculable_hits": int((ok & read).sum())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--penalty-s", type=float, default=0.0)
    ap.add_argument("--k-pred", type=float, default=0.32, help="planner slowdown per s of concurrent small-model work (B3)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.replays)
    df["first_call"] = df["call_idx"] == 0
    rows = []
    for (dom, label), g in df.groupby(["domain", "label"]):
        for subset, q in [("all calls", g), ("read_io (gate allows speculation)", g[g.gold_class == "read_io"]),
                          ("pure (think/calculate)", g[g.gold_class == "pure"]),
                          ("side_effect (gate blocks)", g[g.gold_class == "side_effect"]),
                          ("first call of trajectory", g[g.first_call]), ("later calls", g[~g.first_call])]:
            if len(q) == 0:
                continue
            h, lo, hi = boot_rate(q, "hit_exact")
            nm, _, _ = boot_rate(q, "hit_name")
            rows.append({"domain": dom, "model": label, "subset": subset, "calls": len(q), "trajectories": q.task_id.nunique(),
                         "hit1_exact_pct": h, "ci95_lo": lo, "ci95_hi": hi, "tool_name_match_pct": nm,
                         "no_tool_call_pct": 100 * q.pred_name.isna().mean(),
                         "latency_median_s": q.latency_s.median(), "latency_p90_s": q.latency_s.quantile(0.9)})
    H = pd.DataFrame(rows)
    H.to_csv(out / "taubench_hit1.csv", index=False)
    fig_hit1(H, out / "fig_taubench_hit1.png")
    mix = df[df.label == df.label.iloc[0]].groupby("domain").gold_class.value_counts(normalize=True).unstack().round(4)
    mix.to_csv(out / "taubench_gate_mix.csv")
    P = project(df, [0.1, 0.25, 0.5, 1, 2, 5], a.penalty_s, a.k_pred) if "qwen3-8b" in set(df.label) else pd.DataFrame()
    if len(P):
        P.to_csv(out / "taubench_projection.csv", index=False)
        fig, axes = plt.subplots(1, P.domain.nunique(), figsize=(6.8 * P.domain.nunique(), 4.0), sharey=True, squeeze=False)
        for ax, (dom, g) in zip(axes[0], P.groupby("domain")):
            for pred, q in g.groupby("predictor"):
                ax.plot(q.L_s, 100 * q.saving_frac, "-o", color=COLORS[pred], lw=2, ms=6)
                ax.text(q.L_s.iloc[-1] * 1.08, 100 * q.saving_frac.iloc[-1], pred, color=TEXT, va="center", fontsize=10)
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_xscale("log")
            ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5], ["0.1", "0.25", "0.5", "1", "2", "5"])
            ax.minorticks_off()
            ax.set_xlabel("latency of each read-only tool call (s)")
            ax.set_title(f"tau-bench {dom}", loc="left", fontsize=12, color=MUTED)
            ax.grid(color=GRID)
        axes[0][0].set_ylabel("projected agent time saved (%)")
        fig.tight_layout()
        fig.savefig(out / "fig_taubench_projection.png", dpi=220)
        plt.close(fig)
    with open(out / "taubench_summary.md", "w") as f:
        f.write("## Hit@1 (exact tool name + arguments), 95% CI by trajectory bootstrap\n\n")
        f.write(H.round(2).to_markdown(index=False) + "\n\n")
        f.write("## Reference numbers from SWYR (different trajectories: the agent's own live rollouts)\n\n")
        f.write("\n".join(f"- {k}: {v}" for k, v in SWYR.items()) + "\n\n")
        f.write("## Share of true calls by gate class\n\n" + mix.to_markdown() + "\n\n")
        if len(P):
            f.write(f"## Projected saving (penalty per hit {a.penalty_s} s)\n\n" + P.round(4).to_markdown(index=False) + "\n")
    print(open(out / "taubench_summary.md").read())


if __name__ == "__main__":
    main()
