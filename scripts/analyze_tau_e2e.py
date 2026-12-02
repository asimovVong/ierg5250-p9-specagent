"""End-to-end tau-bench airline results: agent time saved per conversation, by variant, against no speculation.

Pairs are formed per task and repetition between `none` and each variant; a pair counts only when both runs took
exactly the recorded actions (same conversation) and finished without error, so the variants differ in time only.
Task-level bootstrap CIs and a Wilcoxon signed-rank test on per-task mean savings.

  analyze_tau_e2e.py --dir <tau_e2e dir> --out <dir>
"""
import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

NAMES = {"rules": "rules", "oracle": "perfect prediction\n(ceiling)", "small": "Qwen3-1.7B on\nthe same GPU"}
COLORS = {"rules": "#2E9E6B", "oracle": "#9AA5B1", "small": "#D9534F"}


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(vals, k=len(vals))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (d / "timed.jsonl").read_text().splitlines()]
    rec = {x["task_index"]: x for x in map(json.loads, (d / "record.jsonl").read_text().splitlines())}
    by = {(r["task_index"], r["variant"], r["rep"]): r for r in rows}  # a retried run replaces its failed attempt
    rows = list(by.values())
    variants = sorted({r["variant"] for r in rows} - {"none"}, key=list(NAMES).index)
    summary = {"tasks_recorded": len(rec), "record_reward": round(st.mean(x["reward"] for x in rec.values()), 3),
               "runs": len(rows), "by_variant": {}}
    for v in ["none"] + variants:
        rs = [r for r in rows if r["variant"] == v]
        summary["by_variant"].setdefault(v, {}).update({
            "runs": len(rs), "reward": round(st.mean(r["reward"] for r in rs), 3) if rs else None,
            "same_as_record": sum(1 for r in rs if r["same_as_record"]), "errors": sum(1 for r in rs if r["error"]),
            "agent_s_median": round(st.median(r["agent_s"] for r in rs), 2) if rs else None,
            "read_calls": sum(r["read_calls"] for r in rs), "spec_hits": sum(r["spec_hits"] for r in rs),
            "spec_misses": sum(r["spec_misses"] for r in rs)})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, v in enumerate(variants):
        per_task, pct = defaultdict(list), defaultdict(list)
        for (ti, vv, rep), r in by.items():
            b = by.get((ti, "none", rep))
            if vv != v or not b or r["error"] or b["error"] or not r["same_as_record"] or not b["same_as_record"]:
                continue
            per_task[ti].append(b["agent_s"] - r["agent_s"])
            pct[ti].append((b["agent_s"] - r["agent_s"]) / b["agent_s"])
        if not per_task:
            continue
        tm = [st.mean(x) for x in per_task.values()]
        tp = [st.mean(x) for x in pct.values()]
        lo, hi = boot(tm)
        p = wilcoxon(tm).pvalue if len(tm) >= 6 and any(tm) else None
        s = summary["by_variant"][v]
        s.update({"paired_tasks": len(tm), "saved_median_s": round(st.median(tm), 3), "saved_ci95": [round(lo, 3), round(hi, 3)],
                  "saved_median_pct": round(100 * st.median(tp), 1), "wilcoxon_p": round(p, 4) if p is not None else None,
                  "hit_rate_of_read_calls": round(s["spec_hits"] / s["read_calls"], 3) if s["read_calls"] else None})
        ax.bar(i, st.median(tm), color=COLORS[v], width=0.6)
        ax.errorbar(i, st.median(tm), yerr=[[st.median(tm) - lo], [hi - st.median(tm)]], fmt="none", ecolor="#333", capsize=5)
        ax.text(i, max(hi, 0) + 0.15, f"{st.median(tm):+.2f} s\n({100 * st.median(tp):+.1f}%)", ha="center", fontsize=9)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(len(variants)), [NAMES[v] for v in variants])
    ax.set_ylabel("agent time saved per conversation (s)")
    ax.set_title("tau-bench airline, end to end on one laptop (lookups 1 s, searches 5 s)")
    fig.tight_layout()
    fig.savefig(out / "fig_tau_e2e.png", dpi=200)
    (out / "tau_e2e_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
