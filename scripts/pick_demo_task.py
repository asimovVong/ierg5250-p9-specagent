"""Pick the live-demo task from a batch with repetitions: among table tasks where B0 and B2 answered correctly
in every rep, the one whose worst-rep saving is largest (robust on stage, not a lucky single run).

  pick_demo_task.py <batch_dir> [--out stats.json]   -> prints the task id
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("batch")
ap.add_argument("--out")
a = ap.parse_args()
runs = defaultdict(dict)
for line in open(Path(a.batch) / "traces.jsonl"):
    r = json.loads(line)
    if r["variant"] in ("B0", "B2") and r["cls"] in ("heavy", "hard"):
        runs[(r["task_id"], r["size"], r["rep"])][r["variant"]] = r
per_task = defaultdict(list)
for (tid, size, rep), v in runs.items():
    if "B0" in v and "B2" in v:
        ok = v["B0"]["success"] and v["B2"]["success"]
        per_task[tid].append({"rep": rep, "ok": ok, "saved_s": round(v["B0"]["wall_s"] - v["B2"]["wall_s"], 3),
                              "b0_s": v["B0"]["wall_s"], "b2_s": v["B2"]["wall_s"], "b2_hits": v["B2"]["spec"]["hit"]})
stats = []
for tid, reps in per_task.items():
    if reps and all(x["ok"] for x in reps):
        s = sorted(x["saved_s"] for x in reps)
        stats.append({"task_id": tid, "reps": len(reps), "min_saved_s": s[0], "median_saved_s": s[len(s) // 2], "runs": reps})
stats.sort(key=lambda x: (x["min_saved_s"], x["median_saved_s"]), reverse=True)
if a.out:
    Path(a.out).write_text(json.dumps(stats, indent=1))
print(stats[0]["task_id"] if stats else "hard-21")
