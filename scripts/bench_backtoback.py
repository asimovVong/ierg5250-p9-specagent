"""Back-to-back request penalty of the local LLM server.

mlx_lm.server answers a request and only then stores its KV cache in the prefix cache (server.py:
`rqueue.put(None)` precedes `prompt_cache.insert_cache(...)`, both on the single generation thread). An agent
step that follows its predecessor immediately (what a speculative hit causes: the tool wait disappears) waits
for that bookkeeping. This benchmark replays the planner's first two steps for real tasks and varies only the
idle gap between them.

For each task and gap: step 0 = system prompt + task (fresh session tag); step 1 = step 0 + the reply + the
real tool result, sent `gap` seconds after step 0 returns. Recorded: step-1 latency and the server's
reported cached prompt tokens.

  bench_backtoback.py --out <file.jsonl> [--gaps 0 0.25 0.5 1 2 3] [--reps 2]
"""
import argparse
import json
import random
import time
import uuid
from pathlib import Path

import _path  # noqa: F401
from openai import OpenAI
from specagent import config, tasks as T
from specagent.agent import SYSTEM_PROMPT
from specagent.tools import SCHEMAS, ToolEnv


VENV_PY = str(Path(__file__).resolve().parents[1] / ".venv_server" / "bin" / "python")
GPU_LOAD = ("import mlx.core as mx, time, sys\n"
            "a = mx.random.normal((4096, 4096)); t = time.time(); d = float(sys.argv[1])\n"
            "while time.time() - t < d: mx.eval(a @ a)\n")
CPU_LOAD = "import time, sys\nt = time.time(); d = float(sys.argv[1])\nwhile time.time() - t < d: sum(i * i for i in range(10000))\n"


def run_load(kind, seconds, client):
    """Occupy the gap with a workload; returns when `seconds` have passed (the next request follows at once)."""
    import subprocess
    t_end = time.time() + seconds
    if kind == "idle":
        time.sleep(seconds)
    elif kind == "gpu":
        subprocess.run([VENV_PY, "-c", GPU_LOAD, str(seconds)], check=True)
    elif kind == "cpu":
        ps = [subprocess.Popen(["/opt/anaconda3/bin/python3", "-c", CPU_LOAD, str(seconds)]) for _ in range(4)]
        for q in ps:
            q.wait()
    elif kind == "server":
        while time.time() < t_end - 0.3:
            client.chat.completions.create(model="default_model", max_tokens=48, temperature=0, messages=[
                {"role": "user", "content": f"[filler {uuid.uuid4().hex[:8]}] Write one sentence about the sea. /no_think"}])
    time.sleep(max(0.0, t_end - time.time()))


LOADS = {"idle": None, "gpu": None, "server": None, "cpu": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gaps", nargs="+", type=float, default=[0, 0.25, 0.5, 1, 2, 3])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--size", default="XL")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (diagnostic runs)")
    ap.add_argument("--loads", nargs="+", default=["idle"], choices=list(LOADS),
                    help="what runs during the gap: idle, gpu (MLX matmul in another process), server (an unrelated "
                         "generation on the same server), cpu (4 busy processes)")
    a = ap.parse_args()
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key="local", timeout=180)
    env = ToolEnv(a.size)
    ts = [t for t in T.load() if t["split"] == "test" and t["cls"] in ("heavy", "hard", "light")]
    if a.limit:
        ts = ts[: a.limit]
    warm = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "[session warmup] Reply OK."}]
    client.chat.completions.create(model="default_model", messages=warm, tools=SCHEMAS, temperature=0, max_tokens=8)
    trials = [(t, g, load, rep) for t in ts for g in a.gaps for load in a.loads for rep in range(a.reps)
              if not (g == 0 and load != "idle")]  # a load needs a gap to fill
    random.Random(0).shuffle(trials)  # no gap is systematically first, last, hot or cold
    out = Path(a.out)
    with out.open("a") as f:
        for t, gap, load, rep in trials:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"[session {uuid.uuid4().hex[:12]}] {t['prompt']}"}]
            w0 = time.time()
            t0 = time.perf_counter()
            r0 = client.chat.completions.create(model="default_model", messages=msgs, tools=SCHEMAS, temperature=0,
                                                seed=0, max_tokens=400)
            d0 = time.perf_counter() - t0
            m = r0.choices[0].message
            if not m.tool_calls:
                continue
            tc = m.tool_calls[0]
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            res = env.call(tc.function.name, args)  # the real tool result, computed before the gap starts
            msgs += [{"role": "assistant", "content": m.content or "", "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}]},
                     {"role": "tool", "tool_call_id": tc.id, "content": res.text}]
            w0e = time.time()
            run_load(load, gap, client)
            w1 = time.time()
            t1 = time.perf_counter()
            r1 = client.chat.completions.create(model="default_model", messages=msgs, tools=SCHEMAS, temperature=0,
                                                seed=0, max_tokens=400)
            d1 = time.perf_counter() - t1
            det = getattr(r1.usage, "prompt_tokens_details", None)
            cached = getattr(det, "cached_tokens", None) if det is not None else None
            if cached is None and isinstance(getattr(r1, "model_extra", None), dict):
                cached = (r1.model_extra.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")
            f.write(json.dumps({"task_id": t["id"], "gap_s": gap, "load": load, "rep": rep, "step0_s": round(d0, 4),
                                "step1_s": round(d1, 4), "step1_prompt_tokens": r1.usage.prompt_tokens,
                                "step1_completion_tokens": r1.usage.completion_tokens, "step1_cached_tokens": cached,
                                "step0_completion_tokens": r0.usage.completion_tokens,
                                "wall": {"step0_send": w0, "step0_recv": w0e, "step1_send": w1, "step1_recv": time.time()}}) + "\n")
            f.flush()
    print("done ->", out)


if __name__ == "__main__":
    main()
