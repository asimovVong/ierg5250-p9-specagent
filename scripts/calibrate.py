"""Freeze B2's inputs from dev runs: per-rule hit rate and per-tool duration per size."""
import argparse
import json
import statistics
from collections import defaultdict

import _path  # noqa: F401
from specagent import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories with traces.jsonl (dev split)")
    a = ap.parse_args()
    hits, tries = defaultdict(int), defaultdict(int)
    durs = defaultdict(lambda: defaultdict(list))
    n = 0
    for d in a.runs:
        for line in open(f"{d}/traces.jsonl"):
            r = json.loads(line)
            if r["split"] != "dev":
                continue
            n += 1
            for s in r["specs"]:
                tries[s["rule"]] += 1
                hits[s["rule"]] += s["status"] == "hit"
            for st in r["steps"]:
                for c in st["calls"]:
                    if c["source"] in ("executed", "spec_hit"):
                        durs[r["size"]][c["name"]].append(c["tool_s"])
    p_hit = {k: round(hits[k] / tries[k], 3) for k in tries}
    tool_s = {size: {name: round(statistics.median(v), 4) for name, v in d.items()} for size, d in durs.items()}
    # query_table cost scales with rows; fill sizes not measured on dev linearly from the measured ones.
    # Size-independent tools: reuse the measured value for every size. Table tools scale with rows:
    # sizes without a dev measurement are filled linearly from the largest measured size.
    measured_sizes = dict(tool_s)
    for size, rows in config.SALES_SIZES.items():
        tool_s.setdefault(size, {})
        for d in measured_sizes.values():
            for name, v in d.items():
                if name not in ("query_table", "group_table"):
                    tool_s[size].setdefault(name, v)
    for table_tool in ("query_table", "group_table"):
        measured = {s: v[table_tool] for s, v in measured_sizes.items() if table_tool in v}
        if not measured:
            continue
        ref_size, ref_s = max(measured.items(), key=lambda kv: config.SALES_SIZES[kv[0]])
        for size, rows in config.SALES_SIZES.items():
            if size not in measured:
                tool_s[size][table_tool] = round(ref_s * rows / config.SALES_SIZES[ref_size], 4)
    out = {"from_runs": a.runs, "dev_runs": n, "p_hit": p_hit, "tries": dict(tries), "tool_s": tool_s,
           "threshold_s": config.BENEFIT_THRESHOLD_S, "overhead_s": config.SPEC_OVERHEAD_S}
    path = config.RESULTS_DIR / "calibration.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("frozen ->", path)


if __name__ == "__main__":
    main()
