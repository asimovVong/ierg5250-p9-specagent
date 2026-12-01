"""Freeze B2's inputs from dev runs: per-rule hit rate and per-tool duration per size."""
import argparse
import json
import statistics
from pathlib import Path
from collections import defaultdict

import _path  # noqa: F401
from specagent import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories with traces.jsonl (dev split)")
    ap.add_argument("--base", help="existing calibration to extend: keeps its tool times and adds hit rates for new rules")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "calibration.json"))
    a = ap.parse_args()
    hits, tries = defaultdict(int), defaultdict(int)
    durs = defaultdict(lambda: defaultdict(list))
    n = 0
    variants_seen = set()
    for d in a.runs:
        for line in open(f"{d}/traces.jsonl"):
            r = json.loads(line)
            if r["split"] != "dev":
                continue
            if r["variant"].startswith("B3") and r["variant"] != "B3-nocheck":
                continue  # small-model hit rate only from unfiltered runs (no benefit check in the sample)
            n += 1
            variants_seen.add(r["variant"])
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
    if a.base:  # e.g. phase 2: rules keep their frozen phase-1 numbers, the small model gets its own hit rate
        base = json.loads(open(a.base).read())
        new_rules = {k: v for k, v in p_hit.items() if k not in base["p_hit"]}
        if not new_rules:
            raise SystemExit("no new rule had any speculative attempt in these runs; nothing to extend")
        if any(r.startswith("B3") for r in variants_seen) and "small_model" not in new_rules:
            raise SystemExit("B3-nocheck runs given but the small model made no speculative attempt; refusing")
        out = dict(base, p_hit={**base["p_hit"], **new_rules},
                   tries={**base.get("tries", {}), **{k: tries[k] for k in new_rules}},
                   extended_from=a.base, extension_runs=a.runs, extension_dev_runs=n)
    path = Path(a.out)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("frozen ->", path)


if __name__ == "__main__":
    main()
