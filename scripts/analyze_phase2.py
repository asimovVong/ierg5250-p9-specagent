"""Phase 2: B3 (small-model predictor) and B3-dry (predict only) against B0 and B2, one batch, 3 reps.

Statistics respect the design: the unit of replication is the task (reps of one task are not independent),
so confidence intervals come from a cluster bootstrap over tasks and significance from a Wilcoxon signed-rank
test on per-task means. Latency compares only pairs where both answers are correct; accuracy uses all runs.

  analyze_phase2.py <batch_dir> --out <dir>
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

COLORS = {"B0": "#2a78d6", "B1": "#eb6834", "B2": "#1baf7a", "B1-nogate": "#eda100", "B3": "#e87ba4", "B3-dry": "#008300"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
TABLE = ("heavy", "hard")
plt.rcParams.update({"font.size": 12, "axes.axisbelow": True, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def _overlap(a, b, spans):
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e in spans)


def overlaps(r, only_step0=False):
    """Seconds of planner decode that ran concurrently with (a) speculative tool runs and (b) small-model requests."""
    spans = [(s["llm_start"], s["llm_end"]) for s in r["steps"]][: 1 if only_step0 else None]
    spec = sum(_overlap(x["start"], x["end"], spans) for x in r["specs"] if x.get("end") is not None)
    pred = sum(_overlap(e["pred_start"], e["pred_end"], spans) for e in r["spec_events"] if "pred_end" in e)
    return spec, pred


def load(d):
    return [json.loads(l) for l in open(Path(d) / "traces.jsonl")]


def frame(rows):
    out = []
    for r in rows:
        s = r["spec"]
        out.append({"task_id": r["task_id"], "cls": r["cls"], "variant": r["variant"], "size": r["size"], "rep": r["rep"],
                    "success": bool(r["success"]), "wall_s": r["wall_s"], "drain_s": r["drain_s"], "llm_s": r["llm_s"],
                    "tool_s": r["critical_tool_s"], "hidden_s": r["hidden_s"], "n_steps": r["n_llm_calls"],
                    "step_llm": [st["llm_s"] for st in r["steps"]], "hit": s["hit"], "miss": s["miss"],
                    "speculated": s["speculated"], "skipped_busy": s["skipped_busy"], "too_late": s["too_late"],
                    "skipped_low_benefit": s["skipped_low_benefit"], "predictor_busy": s.get("predictor_busy", 0),
                    "intended": s.get("intended", 0), "intended_hit": s.get("intended_hit", 0),
                    "intended_redundant": s.get("intended_redundant", 0), "wasted_s": s["wasted_s"],
                    "late_predictions": s.get("late_predictions", 0), "pred_latency": s.get("pred_latency_s", []),
                    "viol": r["outbound"]["restricted_violations"], "spec_out": r["outbound"]["received_speculative"],
                    "spec_overlap_s": overlaps(r)[0], "pred_overlap_s": overlaps(r)[1],
                    "s0_spec_overlap_s": overlaps(r, True)[0], "s0_pred_overlap_s": overlaps(r, True)[1],
                    "s0_llm_s": r["steps"][0]["llm_s"] if r["steps"] else np.nan,
                    "s0_ctok": r["steps"][0]["completion_tokens"] if r["steps"] else -1,
                    "events": r["spec_events"], "steps": r["steps"]})
    return pd.DataFrame(out)


def pairs(df, v):
    b0 = df[df.variant == "B0"].set_index(["task_id", "size", "rep"])
    x = df[df.variant == v].set_index(["task_id", "size", "rep"])
    j = x.join(b0, rsuffix="_b0", how="inner")
    j["both_ok"] = j["success"] & j["success_b0"]
    j["saved_s"] = j["wall_s_b0"] - j["wall_s"]
    j["dllm_s"] = j["llm_s"] - j["llm_s_b0"]
    j["dtool_s"] = j["tool_s"] - j["tool_s_b0"]
    j["dllm_step0_s"] = [a[0] - b[0] if a and b else np.nan for a, b in zip(j["step_llm"], j["step_llm_b0"])]
    return j.reset_index()


def cluster_boot(p, col, n=4000, seed=0, stat=np.median):
    tasks = p["task_id"].unique()
    if len(tasks) == 0:
        return np.nan, np.nan
    groups = {t: p.loc[p.task_id == t, col].to_numpy() for t in tasks}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(tasks, len(tasks), replace=True)
        vals.append(stat(np.concatenate([groups[t] for t in pick])))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def task_wilcoxon(p, col):
    m = p.groupby("task_id")[col].mean()
    m = m[m != 0]
    if len(m) < 5:
        return np.nan, len(m)
    return float(wilcoxon(m).pvalue), len(m)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def contention_fit(df, variants, n=2000, seed=0):
    """Controlled measurement of contention on the planner's FIRST step: its input is identical across variants
    (bar the random session tag) and decoding is greedy, so pairs whose step-0 output has the same token count
    differ in step-0 time only through what ran concurrently. Fit
        d(step-0 time) = k_tool * (spec. tool run overlapping step 0) + k_pred * (small-model request overlapping step 0) + c
    with CIs from a cluster bootstrap over tasks."""
    p = pd.concat([pairs(df, v) for v in variants], ignore_index=True)
    p = p[(p.s0_ctok == p.s0_ctok_b0) & (p.s0_ctok > 0)].reset_index(drop=True)
    X = np.column_stack([p.s0_spec_overlap_s, p.s0_pred_overlap_s, np.ones(len(p))])
    y = (p.s0_llm_s - p.s0_llm_s_b0).to_numpy()
    use = [i for i in range(2) if X[:, i].std() > 1e-9] + [2]
    coef = np.linalg.lstsq(X[:, use], y, rcond=None)[0]
    tasks = p.task_id.unique()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        idx = np.concatenate([np.flatnonzero(p.task_id.to_numpy() == t) for t in rng.choice(tasks, len(tasks))])
        boots.append(np.linalg.lstsq(X[idx][:, use], y[idx], rcond=None)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["k_tool (step-0 slowdown per s of overlapped speculative tool run)",
             "k_pred (step-0 slowdown per s of overlapped small-model request)", "intercept_s"]
    return pd.DataFrame([{"term": names[u], "estimate": c, "ci95_lo": l, "ci95_hi": h} for u, c, l, h in zip(use, coef, lo, hi)]
                        + [{"term": "pairs", "estimate": len(p), "ci95_lo": np.nan, "ci95_hi": np.nan}])


def summarize(df, variants):
    rows = []
    for v in variants:
        p = pairs(df, v)
        for grp, cls in (("table (heavy+hard)", TABLE), ("other (light+restricted)", ("light", "restricted")), ("all", None)):
            q = p[p.both_ok & (p.cls.isin(cls) if cls else True)]
            lo, hi = cluster_boot(q, "saved_s")
            pv, nt = task_wilcoxon(q, "saved_s")
            clo, chi = cluster_boot(q, "dllm_s")
            rows.append({"variant": v, "tasks": grp, "pairs": len(q), "task_clusters": q.task_id.nunique(),
                         "saved_median_s": q.saved_s.median(), "saved_ci95_lo": lo, "saved_ci95_hi": hi,
                         "saved_mean_s": q.saved_s.mean(), "wilcoxon_p_task_means": pv,
                         "saved_frac_median": (q.saved_s / q.wall_s_b0).median(),
                         "dllm_median_s": q.dllm_s.median(), "dllm_ci95_lo": clo, "dllm_ci95_hi": chi,
                         "dllm_step0_median_s": q.dllm_step0_s.median(), "dtool_median_s": q.dtool_s.median()})
    return pd.DataFrame(rows)


def accuracy(df):
    rows = []
    for v, g in df.groupby("variant"):
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"variant": v, "correct": k, "runs": n, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
                     "restricted_violations": int(g.viol.sum()), "speculative_outbound": int(g.spec_out.sum())})
    return pd.DataFrame(rows)


def predictor_stats(df):
    rows = []
    for v, g in df.groupby("variant"):
        lat = [x for l in g.pred_latency for x in l]
        ev = [e for es in g.events for e in es]
        intended = [e for e in ev if "intended_outcome" in e]
        rows.append({"variant": v, "runs": len(g), "predictions": sum(1 for e in ev if e.get("decision") not in ("predictor_busy",)),
                     "no_prediction": sum(1 for e in ev if e.get("decision") == "no_prediction"),
                     "intended": len(intended), "intended_hit": sum(1 for e in intended if e["intended_outcome"] == "hit"),
                     "intended_hit_rate": (sum(1 for e in intended if e["intended_outcome"] == "hit") / len(intended)) if intended else np.nan,
                     "executed_hit": int(g.hit.sum()), "executed_miss": int(g.miss.sum()), "skipped_busy": int(g.skipped_busy.sum()),
                     "too_late": int(g.too_late.sum()), "late_predictions": int(g.late_predictions.sum()),
                     "predictor_busy": int(g.predictor_busy.sum()), "skipped_low_benefit": int(g.skipped_low_benefit.sum()),
                     "wasted_tool_s": float(g.wasted_s.sum()),
                     "pred_latency_median_s": float(np.median(lat)) if lat else np.nan,
                     "pred_latency_p90_s": float(np.percentile(lat, 90)) if lat else np.nan})
    return pd.DataFrame(rows)


def intended_by_tool(df):
    rows = []
    for v, g in df.groupby("variant"):
        for es in g.events:
            for e in es:
                if "intended_outcome" in e:
                    rows.append({"variant": v, "tool": e.get("name"), "hit": e["intended_outcome"] == "hit"})
    t = pd.DataFrame(rows)
    return t.groupby(["variant", "tool"]).hit.agg(["sum", "count"]).reset_index() if len(t) else t


def timing_points(df):
    """Each small-model prediction: its latency vs. the planner step it raced against."""
    pts = []
    for _, r in df[df.variant.isin(["B3", "B3-dry"])].iterrows():
        step_end = {s["step"]: s["llm_end"] for s in r["steps"]}
        step_start = {s["step"]: s["llm_start"] for s in r["steps"]}
        for e in r["events"]:
            if "pred_latency_s" in e and e["for_step"] in step_end:  # late = answer arrived after the planner returned
                pts.append({"variant": r["variant"], "cls": r["cls"], "latency_s": e["pred_latency_s"],
                            "step_s": step_end[e["for_step"]] - step_start[e["for_step"]],
                            "late": e["pred_end"] > step_end[e["for_step"]], "decision": e.get("decision")})
    return pd.DataFrame(pts)


def fig_dot(summary, col, lo, hi, xlabel, path, noise=None, label_fmt="{:+.2f} s"):
    s = summary[summary.tasks == "table (heavy+hard)"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(s))[::-1]
    if noise is not None:
        ax.axvspan(-noise, noise, color=GRID, zorder=0)
        ax.text(noise, y.max() + 0.55, f" ±{noise:.2f} s noise band", color=MUTED, fontsize=10, va="bottom")
    ax.axvline(0, color=MUTED, lw=1)
    for yi, (_, r) in zip(y, s.iterrows()):
        c = COLORS[r.variant]
        ax.plot([r[lo], r[hi]], [yi, yi], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r[col], yi, "o", color=c, ms=10, mec="white", mew=2)
        ax.text(r[hi], yi + 0.18, "  " + label_fmt.format(r[col]), color=TEXT, fontsize=11, va="bottom")
    ax.set_yticks(y, [f"{r.variant} vs B0  (n={r.pairs})" for _, r in s.iterrows()])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID)
    ax.set_ylim(-0.6, len(s) - 0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_timing(pts, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    m = max(pts.latency_s.max(), pts.step_s.max()) * 1.05 if len(pts) else 1
    ax.plot([0, m], [0, m], color=MUTED, lw=1)
    ax.text(m * 0.98, m * 0.93, "prediction = step", color=MUTED, ha="right", fontsize=10, rotation=36)
    for v in ["B3", "B3-dry"]:
        q = pts[pts.variant == v]
        ax.scatter(q.step_s, q.latency_s, s=26, color=COLORS[v], alpha=0.75, edgecolor="white", linewidth=0.6,
                   label=f"{v}: {int((~q.late).sum())}/{len(q)} on time")
    ax.set_xlabel("planner step duration (s)")
    ax.set_ylabel("small-model prediction latency (s)")
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = frame(load(a.batch))
    variants = [v for v in ["B2", "B3", "B3-dry"] if v in set(df.variant)]
    S = summarize(df, variants)
    A = accuracy(df)
    P = predictor_stats(df)
    T = intended_by_tool(df)
    pts = timing_points(df)
    K = contention_fit(df, variants)
    K.to_csv(out / "p2_contention_fit.csv", index=False)
    S.to_csv(out / "p2_savings_contention.csv", index=False)
    A.to_csv(out / "p2_accuracy.csv", index=False)
    P.to_csv(out / "p2_predictor.csv", index=False)
    if len(T):
        T.to_csv(out / "p2_intended_by_tool.csv", index=False)
    pts.to_csv(out / "p2_prediction_timing.csv", index=False)
    fig_dot(S, "saved_median_s", "saved_ci95_lo", "saved_ci95_hi", "seconds saved per task vs B0 (median, 95% cluster-bootstrap CI)",
            out / "fig_p2_savings.png", noise=0.20)
    fig_dot(S, "dllm_median_s", "dllm_ci95_lo", "dllm_ci95_hi", "extra planner time per task vs B0 (median, 95% CI)",
            out / "fig_p2_contention.png", noise=0.20)
    if len(pts):
        fig_timing(pts, out / "fig_p2_prediction_timing.png")
    pd.set_option("display.width", 220)
    with open(out / "p2_summary.md", "w") as f:
        for name, t in [("savings and planner slowdown (pairs where both answers are correct)", S), ("accuracy (all runs)", A),
                        ("predictor and speculation outcomes", P), ("intended candidates by tool", T),
                        ("contention model: planner slowdown per second of concurrent work", K)]:
            f.write(f"## {name}\n\n{t.round(3).to_markdown(index=False) if len(t) else '(none)'}\n\n")
    print(open(out / "p2_summary.md").read())


if __name__ == "__main__":
    main()
