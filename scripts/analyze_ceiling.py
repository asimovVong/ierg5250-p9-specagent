"""Bridge B: how much time can speculation hide at most, and how much did it hide?

Per tool call j in a B0 run: T_j = tool time on the critical path, W_j = the planner decode of the step that
issued it (a candidate launched at step start can overlap that decode, and nothing earlier). Perfect one-step
prediction hides min(T_j, W_j); the oracle ceiling of a task is the sum over its calls. Measured savings of a
speculative variant are compared with (a) that ceiling and (b) a prediction built only from B0's timings and
the variant's actual hits: sum of min(T_j, W_j) over calls it reused. The gap between (b) and the measured
saving is what the model does not capture (contention, scheduling, noise).

  analyze_ceiling.py <run_dir> [<run_dir> ...] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = ["S", "M", "L", "XL"]


def load(dirs):
    rows = []
    for d in dirs:
        for line in open(Path(d) / "traces.jsonl"):
            r = json.loads(line)
            r["batch"] = Path(d).name
            rows.append(r)
    return rows


def call_key(c):
    return json.dumps([c["name"], c.get("canonical", c["args"])], sort_keys=True)


def b0_profile(r):
    """Per-call T, W and min(T, W) for one B0 run."""
    calls = []
    for s in r["steps"]:
        for c in s["calls"]:
            if c["source"] in ("executed", "spec_hit"):
                T, W = c["critical_s"], s["llm_s"]
                calls.append({"key": call_key(c), "name": c["name"], "T": T, "W": W, "hide": min(T, W)})
    return calls


def bootstrap_median_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=["heavy", "hard"], help="table-tool tasks, as in phase 1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.runs)

    # 1 oracle ceiling from B0 runs
    prof = []
    b0 = {}
    for r in rows:
        if r["variant"] != "B0":
            continue
        calls = b0_profile(r)
        b0[(r["batch"], r["task_id"], r["size"], r["rep"])] = (r, calls)
        T = sum(c["T"] for c in calls)
        W = sum(s["llm_s"] for s in r["steps"])
        prof.append({"batch": r["batch"], "task_id": r["task_id"], "cls": r["cls"], "size": r["size"], "rep": r["rep"],
                     "success": r["success"], "wall_s": r["wall_s"], "llm_s": W, "tool_s": T,
                     "ceiling_s": sum(c["hide"] for c in calls),
                     "ceiling_read_only_s": sum(c["hide"] for c in calls if c["name"] != "public_directory_search")})
    P = pd.DataFrame(prof)
    P["ceiling_frac"] = P["ceiling_s"] / P["wall_s"]
    P["tool_share"] = P["tool_s"] / P["wall_s"]
    P["r"] = P["tool_s"] / P["llm_s"]
    P.to_csv(out / "ceiling_per_task.csv", index=False)
    tab = P[P["cls"].isin(a.classes)].groupby("size").agg(
        n=("task_id", "size"), wall_s=("wall_s", "median"), llm_s=("llm_s", "median"), tool_s=("tool_s", "median"),
        tool_share=("tool_share", "median"), r=("r", "median"), ceiling_s=("ceiling_s", "median"),
        ceiling_frac=("ceiling_frac", "median")).reindex([s for s in SIZES if s in set(P["size"])])

    # 2 measured savings vs ceiling and vs the B0-based prediction
    pairs = []
    for r in rows:
        if r["variant"] == "B0":
            continue
        k = (r["batch"], r["task_id"], r["size"], r["rep"])
        if k not in b0:
            continue
        r0, calls0 = b0[k]
        by_key = {}
        for c in calls0:
            by_key.setdefault(c["key"], []).append(c)
        predicted = 0.0
        for s in r["steps"]:
            for c in s["calls"]:
                if c["source"] == "spec_hit" and by_key.get(call_key(c)):
                    predicted += by_key[call_key(c)].pop(0)["hide"]
        pairs.append({"batch": r["batch"], "variant": r["variant"], "task_id": r["task_id"], "cls": r["cls"],
                      "size": r["size"], "rep": r["rep"], "both_ok": bool(r["success"] and r0["success"]),
                      "saved_s": r0["wall_s"] - r["wall_s"], "predicted_s": predicted,
                      "ceiling_s": sum(c["hide"] for c in calls0), "b0_wall_s": r0["wall_s"],
                      "llm_delta_s": r["llm_s"] - r0["llm_s"], "hits": r["spec"]["hit"]})
    Q = pd.DataFrame(pairs)
    Q.to_csv(out / "pairs_vs_ceiling.csv", index=False)
    q = Q[Q["both_ok"] & Q["cls"].isin(a.classes)]
    summ = []
    for (v, size), g in q.groupby(["variant", "size"]):
        lo, hi = bootstrap_median_ci(g["saved_s"])
        summ.append({"variant": v, "size": size, "pairs": len(g), "saved_median_s": g["saved_s"].median(),
                     "saved_ci95": f"[{lo:.2f}, {hi:.2f}]", "predicted_median_s": g["predicted_s"].median(),
                     "ceiling_median_s": g["ceiling_s"].median(),
                     "efficiency_of_medians": g["saved_s"].median() / g["ceiling_s"].median() if g["ceiling_s"].median() > 0 else np.nan,
                     "llm_delta_median_s": g["llm_delta_s"].median()})
    S = pd.DataFrame(summ)
    S.to_csv(out / "savings_vs_ceiling.csv", index=False)

    # 3 does B0-based prediction explain measured savings? (pairs with at least one hit)
    h = q[q["predicted_s"] > 0]
    fit = {}
    if len(h) >= 3:
        slope, icpt = np.polyfit(h["predicted_s"], h["saved_s"], 1)
        corr = np.corrcoef(h["predicted_s"], h["saved_s"])[0, 1]
        fit = {"n": int(len(h)), "slope": round(float(slope), 3), "intercept_s": round(float(icpt), 3),
               "pearson_r": round(float(corr), 3),
               "median_residual_s": round(float((h["saved_s"] - h["predicted_s"]).median()), 3)}

    # 4 what-if: same tool times, faster or slower planner (W scaled by 1/k): ceiling as a share of task time
    whatif = []
    xl = [(r, c) for (bt, tid, size, rep), (r, c) in b0.items() if r["cls"] in a.classes]
    for k in [0.5, 1, 2, 4, 8]:
        for size in SIZES:
            vals = []
            for r, calls in xl:
                if r["size"] != size:
                    continue
                W = sum(s["llm_s"] for s in r["steps"]) / k
                T = sum(c["T"] for c in calls)
                hide = sum(min(c["T"], c["W"] / k) for c in calls)
                vals.append(hide / (W + T))
            if vals:
                whatif.append({"planner_speedup": k, "size": size, "ceiling_frac_median": float(np.median(vals))})
    pd.DataFrame(whatif).to_csv(out / "whatif_planner_speed.csv", index=False)

    report = {"ceiling_by_size": tab.round(4).reset_index().to_dict("records"),
              "savings_vs_ceiling": S.round(4).to_dict("records"), "prediction_fit": fit}
    (out / "bridge_b_summary.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(tab.round(3).to_string())
    print(S.round(3).to_string(index=False))
    print("fit:", fit)


if __name__ == "__main__":
    main()
