"""End-to-end tau-bench airline results: agent time saved per conversation, by variant, against no speculation.

Pairs are formed per task and repetition between `none` and each variant; a pair counts only when both runs took
exactly the recorded actions (same conversation) and finished without error, so the variants differ in time only.
Task-level bootstrap CIs and a Wilcoxon signed-rank test on per-task mean savings. Agent time is also split into its
two parts: tool waiting on the critical path, which speculation removes and which throttling does not touch, and
planner decoding, which carries the laptop's run-to-run drift (the same conversation can decode 20% slower) and any
GPU contention from a second model.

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
LABEL = {"rules": "rules", "oracle": "perfect prediction", "small": "same-GPU 1.7B"}
COLORS = {"rules": "#2E9E6B", "oracle": "#5B6B7F", "small": "#D9534F"}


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
    ok = lambda r: r and not r["error"] and r["same_as_record"]  # noqa: E731
    base = sorted((r for r in rows if r["variant"] == "none" and ok(r)), key=lambda r: r["agent_s"])
    share = [r["tool_wait_s"] / r["agent_s"] for r in base]
    if share:
        summary["tool_share_of_agent_time"] = {"median_pct": round(100 * st.median(share), 1),
                                               "min_pct": round(100 * min(share), 1), "max_pct": round(100 * max(share), 1)}
    forest = []
    for v in variants:
        per_task, pct, tool_saved, plan_extra = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for (ti, vv, rep), r in by.items():
            b = by.get((ti, "none", rep))
            if vv != v or not ok(r) or not ok(b):
                continue
            per_task[ti].append(b["agent_s"] - r["agent_s"])
            pct[ti].append((b["agent_s"] - r["agent_s"]) / b["agent_s"])
            tool_saved[ti].append(b["tool_wait_s"] - r["tool_wait_s"])
            plan_extra[ti].append(r["planner_s"] / b["planner_s"] - 1)
        if not per_task:
            continue
        tm = [st.mean(x) for x in per_task.values()]
        tp = [st.mean(x) for x in pct.values()]
        tw = [st.mean(x) for x in tool_saved.values()]
        lo, hi = boot(tm)
        p = wilcoxon(tm).pvalue if len(tm) >= 6 and any(tm) else None
        s = summary["by_variant"][v]
        s.update({"paired_tasks": len(tm), "saved_median_s": round(st.median(tm), 3), "saved_ci95": [round(lo, 3), round(hi, 3)],
                  "saved_median_pct": round(100 * st.median(tp), 1), "wilcoxon_p": round(p, 4) if p is not None else None,
                  "hit_rate_of_read_calls": round(s["spec_hits"] / s["read_calls"], 3) if s["read_calls"] else None,
                  "tool_wait_saved_median_s": round(st.median(tw), 3), "tool_wait_saved_ci95": [round(x, 3) for x in boot(tw)],
                  "planner_change_median_pct": round(100 * st.median(st.mean(x) for x in plan_extra.values()), 1),
                  "planner_change_ci95_pct": [round(100 * x, 1) for x in boot([st.mean(x) for x in plan_extra.values()])]})
        forest += [(f"{LABEL[v]}: tool wait removed", st.median(tw), *boot(tw), COLORS[v]),
                   (f"{LABEL[v]}: agent time saved", st.median(tm), lo, hi, COLORS[v])]

    # left: where a conversation's agent time goes without speculation; right: what speculation changed
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ys = range(len(base))
    a1.barh(ys, [r["planner_s"] for r in base], color="#8FA3BF", height=0.6, label="planner decoding")
    a1.barh(ys, [r["tool_wait_s"] for r in base], left=[r["planner_s"] for r in base], color="#E07B39", height=0.6,
            label="waiting for tools")
    for y, r in zip(ys, base):
        a1.text(r["agent_s"] + 8, y, f"{100 * r['tool_wait_s'] / r['agent_s']:.0f}%", va="center", fontsize=8, color="#444")
    a1.set_yticks(list(ys), [f"task {r['task_index']}" for r in base], fontsize=8)
    a1.set_xlabel("agent time per conversation, no speculation (s)")
    a1.set_title("Tools are a small share of agent time", fontsize=11)
    a1.legend(fontsize=8, loc="lower right", frameon=False)
    for k, (lab, m, lo_, hi_, c) in enumerate(forest):
        y = len(forest) - 1 - k
        a2.errorbar(m, y, xerr=[[m - lo_], [hi_ - m]], fmt="o", color=c, ecolor=c, capsize=4, ms=7, lw=2)
        a2.text(hi_, y, f"  {m:+.1f} s", fontsize=8, color="#333", va="center")
    a2.axvline(0, color="#999", lw=0.8)
    a2.set_ylim(-0.6, len(forest) - 0.4)
    a2.set_xlim(right=a2.get_xlim()[1] * 1.12)
    a2.set_yticks(range(len(forest)), [f[0] for f in reversed(forest)], fontsize=9)
    a2.set_xlabel("seconds saved per conversation (median, 95% CI over tasks)")
    a2.set_title("Speculation removes tool waits; total time stays within drift", fontsize=11)
    fig.suptitle("tau-bench airline end to end on one laptop: local 8B agent, GPT-4o customer (lookups 1 s, searches 5 s)",
                 fontsize=10, color="#333")
    fig.tight_layout()
    fig.savefig(out / "fig_tau_e2e.png", dpi=200)
    (out / "tau_e2e_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    md = ["| variant | paired tasks | identical conversations | hits / read calls | tool wait removed (s) | agent time saved (s) | decoding time change |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for v in variants:
        s = summary["by_variant"][v]
        if "paired_tasks" not in s:
            md.append(f"| {v} | 0 | {s['same_as_record']}/{s['runs']} | {s['spec_hits']}/{s['read_calls']} | – | – | – |")
            continue
        md.append(f"| {v} | {s['paired_tasks']} | {s['same_as_record']}/{s['runs']} | {s['spec_hits']}/{s['read_calls']} | "
                  f"{s['tool_wait_saved_median_s']:.1f} ({s['tool_wait_saved_ci95'][0]:.1f} to {s['tool_wait_saved_ci95'][1]:.1f}) | "
                  f"{s['saved_median_s']:+.1f} ({s['saved_ci95'][0]:+.1f} to {s['saved_ci95'][1]:+.1f}) | "
                  f"{s['planner_change_median_pct']:+.1f}% ({s['planner_change_ci95_pct'][0]:+.1f} to {s['planner_change_ci95_pct'][1]:+.1f}%) |")
    t = summary.get("tool_share_of_agent_time")
    md += ["", f"Conversations recorded: {summary['tasks_recorded']} (customer task success {summary['record_reward']:.2f}). "
               + (f"Without speculation, tools were {t['median_pct']}% of agent time (median; range {t['min_pct']}–{t['max_pct']}%)."
                  if t else "")]
    (out / "tau_e2e_summary.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
