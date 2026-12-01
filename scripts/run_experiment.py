"""Run tasks x variants x sizes, writing one JSON line per run (resumable)."""
import argparse
import hashlib
import datetime as dt
import json
import platform
import subprocess
import threading
import time

import pandas as pd
import psutil

import _path  # noqa: F401
from specagent import config, mock_endpoint, tasks as T
from specagent.agent import SYSTEM_PROMPT, run_task
from specagent.sentinel import predictor_client
from specagent.tools import SCHEMAS
from specagent.corpus import load_manifest
from specagent.llm import LLM


class MemPeak:
    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, psutil.virtual_memory().used)
            time.sleep(0.2)

    def reset(self):
        self.peak = psutil.virtual_memory().used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--variants", nargs="+", default=["B0", "B1", "B2", "B1-nogate"])
    ap.add_argument("--sizes", nargs="+", default=["M"])
    ap.add_argument("--classes", nargs="+", default=list(T.CLASSES))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--calibration", default=str(config.RESULTS_DIR / "calibration.json"))
    a = ap.parse_args()

    out = config.RESULTS_DIR / f"{dt.date.today():%Y%m%d}_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "traces.jsonl"
    done = set()
    if trace_path.exists():
        for line in trace_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task_id"], r["variant"], r["size"], r["rep"]))

    uses_predictor = any(config.VARIANTS[v]["predictor"] == "small_model" for v in a.variants)
    try:
        calibration = json.loads(open(a.calibration).read())
    except FileNotFoundError:
        calibration = {}
        if "B2" in a.variants or any(v.startswith("B3") for v in a.variants):
            print("WARNING: no calibration file; B2/B3 fall back to default p_hit")
    if any(config.VARIANTS[v]["predictor"] == "small_model" and config.VARIANTS[v]["benefit_check"] for v in a.variants) \
            and "small_model" not in calibration.get("p_hit", {}):
        raise SystemExit("calibration has no small_model hit rate; run B3-nocheck on dev and calibrate.py --base first")
    manifest = load_manifest()
    ts = [t for t in T.load() if (a.split == "all" or t["split"] == a.split) and t["cls"] in a.classes]
    if a.limit:
        ts = ts[: a.limit]

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.CODE_DIR,
                         capture_output=True, text=True).stdout.strip()
    code_hash = hashlib.sha1(b"".join(p.read_bytes() for p in sorted((config.CODE_DIR / "specagent").glob("*.py")))).hexdigest()[:10]
    fingerprint = {"planner_weights": str(config.PLANNER_WEIGHTS), "planner_url": config.LLM_BASE_URL,
                   **({"predictor_weights": str(config.PREDICTOR_WEIGHTS), "predictor_url": config.PREDICTOR_URL,
                       "predictor_model": config.PREDICTOR_MODEL} if uses_predictor else {}),
                   "code": code_hash, "calibration": hashlib.sha1(json.dumps(calibration, sort_keys=True).encode()).hexdigest()[:10],
                   "tasks": hashlib.sha1((config.DATA_DIR / "tasks.json").read_bytes()).hexdigest()[:10]}
    meta_path = out / "meta.json"
    if done and meta_path.exists():
        old = json.loads(meta_path.read_text()).get("fingerprint")
        if old != fingerprint:
            raise SystemExit(f"refusing to resume {out.name}: conditions changed\nold={old}\nnew={fingerprint}\nuse a new --tag")
    meta = {"fingerprint": fingerprint, "tag": a.tag, "args": vars(a), "planner": config.PLANNER_MODEL, "predictor": config.PREDICTOR_MODEL,
            "llm_url": config.LLM_BASE_URL, "git": git, "machine": platform.platform(),
            "cpu": platform.processor(), "mem_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "started": dt.datetime.now().isoformat(timespec="seconds"), "calibration": calibration}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    srv, endpoint_log = mock_endpoint.start()
    emp = pd.read_csv(config.DATA_DIR / "employees.csv")
    all_restricted = set(emp["salary"].astype(str)) | set(emp["phone"].astype(str))
    planner = LLM(config.PLANNER_MODEL)
    # Warm both servers with the real system prompt and tool schemas (outside any timed run), so the shared
    # prefix is cached before the first task and no variant pays for it.
    warm = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "[session warmup] Reply OK."}]
    planner.chat(warm, SCHEMAS)
    if uses_predictor:
        predictor_client(config.PREDICTOR_MODEL).chat(warm, SCHEMAS)
    mem = MemPeak()

    total = len(ts) * len(a.variants) * len(a.sizes) * a.reps
    n = 0
    with trace_path.open("a") as f:
        for rep in range(a.reps):
            for size in a.sizes:
                for i, task in enumerate(ts):
                    k = (i + rep) % len(a.variants)
                    order = a.variants[k:] + a.variants[:k]  # rotate to spread thermal drift across variants
                    for v in order:
                        n += 1
                        if (task["id"], v, size, rep) in done:
                            continue
                        mem.reset()
                        started = time.time()
                        r = run_task(task, v, size, planner=planner, manifest=manifest, calibration=calibration,
                                     predictor_model=config.PREDICTOR_MODEL, endpoint_log=endpoint_log,
                                     all_restricted=all_restricted)
                        r.update(rep=rep, started=started, peak_mem_gb=round(mem.peak / 2**30, 2))
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        if any(e.get("decision") == "predictor_error" and "Timeout" in e.get("why", "") for e in r["spec_events"]):
                            # the server may still be generating for the abandoned request: let it drain off the clock
                            print("predictor timeout: pausing 30 s so the next run does not share the GPU with it", flush=True)
                            time.sleep(30)
                        s = r["spec"]
                        print(f"[{n}/{total}] {size} {task['id']:<14} {v:<9} ok={int(r['success'])} "
                              f"wall={r['wall_s']:6.2f}s llm={r['llm_s']:5.2f}s tool={r['critical_tool_s']:5.2f}s "
                              f"hit={s['hit']} miss={s['miss']} gate={s['blocked_by_gate']} "
                              f"skip={s['skipped_low_benefit']} too_late={s['too_late']} busy={s['predictor_busy']} "
                              f"dry={s['dry_hit']}/{s['dry']} intended={s['intended_hit']}/{s['intended']} out(spec/conf)={r['outbound']['received_speculative']}/{r['outbound']['received_confirmed']} "
                              f"viol={r['outbound']['restricted_violations']}"
                              + (f" ERR={r['error']}" if r["error"] else ""), flush=True)
    srv.shutdown()
    print("done ->", out)


if __name__ == "__main__":
    main()
