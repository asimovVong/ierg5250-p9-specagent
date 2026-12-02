"""What during the gap makes the next step slow? Gap-load diagnostic plus the sustained-decode test.

Step-1 time in each condition minus the same task's step-1 time after a 3 s idle gap (task-paired; bootstrap over
tasks), the prompt tokens reused from cache, and decode speed over time in one long generation.

  analyze_gapload.py --gapload <client.jsonl> [--sustained <file.json>] --out <dir>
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

LABEL = {(0.0, "idle"): "no gap", (3.0, "idle"): "3 s idle", (3.0, "cpu"): "3 s, CPU busy",
         (3.0, "gpu"): "3 s, GPU busy\n(other process)", (3.0, "server"): "3 s, same server\nbusy (other prompt)"}
ORDER = [(0.0, "idle"), (3.0, "gpu"), (3.0, "server"), (3.0, "cpu")]


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(vals, k=len(vals))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gapload", required=True)
    ap.add_argument("--sustained")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.gapload)]
    base = defaultdict(list)
    for r in rows:
        if (r["gap_s"], r["load"]) == (3.0, "idle"):
            base[r["task_id"]].append(r["step1_s"])
    summary = {"n_rows": len(rows), "conditions": []}
    for cond in [(3.0, "idle")] + ORDER:
        per_task = defaultdict(list)
        cached = []
        for r in rows:
            if (r["gap_s"], r["load"]) == cond and r["task_id"] in base:
                per_task[r["task_id"]].append(r["step1_s"] - st.mean(base[r["task_id"]]))
                cached.append(r.get("step1_cached_tokens"))
        if not per_task:
            continue
        task_means = [st.mean(v) for v in per_task.values()]
        lo, hi = boot(task_means)
        summary["conditions"].append({"gap_s": cond[0], "load": cond[1], "tasks": len(task_means),
                                      "runs": sum(len(v) for v in per_task.values()),
                                      "extra_step1_median_s": round(st.median(task_means), 3),
                                      "ci95": [round(lo, 3), round(hi, 3)],
                                      "cached_tokens_median": st.median([c for c in cached if c is not None]) if any(
                                          c is not None for c in cached) else None})
    fig, axes = plt.subplots(1, 2 if a.sustained else 1, figsize=(12 if a.sustained else 6.5, 4.2))
    ax = axes[0] if a.sustained else axes
    cs = [c for c in summary["conditions"] if (c["gap_s"], c["load"]) in ORDER]
    xs = range(len(cs))
    ax.bar(xs, [c["extra_step1_median_s"] for c in cs], color=["#E07B39", "#D9534F", "#8E44AD", "#5B8DB8"][:len(cs)],
           width=0.6)
    ax.errorbar(xs, [c["extra_step1_median_s"] for c in cs],
                yerr=[[c["extra_step1_median_s"] - c["ci95"][0] for c in cs], [c["ci95"][1] - c["extra_step1_median_s"] for c in cs]],
                fmt="none", ecolor="#333", capsize=4)
    ax.set_xticks(list(xs), [LABEL[(c["gap_s"], c["load"])] for c in cs], fontsize=9)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("extra step-1 time vs 3 s idle gap (s)")
    ax.set_title("What happens in the gap before step 1")
    if a.sustained:
        sus = json.load(open(a.sustained))
        ax2 = axes[1]
        rates = []
        for rec in sus["long"]:
            t = rec["chunk_times_s"]
            if not t:
                continue
            bins = defaultdict(int)
            for x in t:
                bins[int(x)] += 1
            xs2 = sorted(bins)[1:-1]
            ax2.plot(xs2, [bins[b] for b in xs2], lw=1.2, alpha=0.8, label=f"run {rec['rep'] + 1}")
            rates.append({"rep": rec["rep"], "first_5s_tok_s": st.mean([bins[b] for b in xs2[:5]]),
                          "last_5s_tok_s": st.mean([bins[b] for b in xs2[-5:]]), "seconds": xs2[-1] if xs2 else None})
        rec_by_gap = defaultdict(list)
        for rec in sus["recovery"]:
            t = rec["chunk_times_s"]
            if len(t) > 20:
                rec_by_gap[rec["gap_s"]].append((len(t) - 10) / (t[-1] - t[9]))
        summary["sustained"] = {"long_runs": rates,
                                "short_decode_tok_s_by_gap": {str(g): round(st.median(v), 2) for g, v in sorted(rec_by_gap.items())}}
        ax2.set_xlabel("seconds since the request started")
        ax2.set_ylabel("chunks per second (about tokens/s)")
        ax2.set_title("Decode speed during one long generation")
        ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_gapload.png", dpi=200)
    (out / "gapload_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
