"""Live demo: run one task under B0 and B2 and show both timelines.

  python scripts/demo.py --task heavy-12 --size XL          # live (needs LM Studio running)
  python scripts/demo.py --from-trace <run_dir> --task heavy-12 --size XL   # redraw from a saved run
"""
import argparse
import json
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import _path  # noqa: F401,E402
from specagent import config, mock_endpoint, tasks as T  # noqa: E402
from specagent.agent import SYSTEM_PROMPT, run_task  # noqa: E402
from specagent.tools import SCHEMAS  # noqa: E402
from specagent.corpus import load_manifest  # noqa: E402
from specagent.llm import LLM  # noqa: E402

MODEL_C, TOOL_C, SPEC_C, MISS_C = "#2a78d6", "#eb6834", "#1baf7a", "#8c959f"
DEMO_DIR = config.PROJECT_DIR / "05_Demo演示"


def lanes(r):
    model = [(s["llm_start"], s["llm_end"]) for s in r["steps"]]
    tool = [(c["t_start"], c["t_end"]) for s in r["steps"] for c in s["calls"] if c.get("critical_s", 0) > 0.005]
    spec = [(s["start"], s["end"], s["status"]) for s in r["specs"] if s["end"] is not None]
    return model, tool, spec


def ascii_timeline(r, width=72, scale=None):
    scale = scale or r["wall_s"]
    model, tool, spec = lanes(r)

    def row(spans, ch):
        line = [" "] * width
        for a, b, *_ in spans:
            for i in range(int(a / scale * width), max(int(a / scale * width) + 1, int(b / scale * width))):
                if i < width:
                    line[i] = ch
        return "".join(line)

    return "\n".join([f"  model │{row(model, '█')}│",
                      f"  tool  │{row(tool, '▓')}│",
                      f"  spec  │{row([s for s in spec if s[2] == 'hit'], '▒')}│  (▒ = speculative run reused)"])


def plot(runs, path, title):
    fig, axes = plt.subplots(len(runs), 1, figsize=(10, 1.5 + 1.3 * len(runs)), sharex=True)
    axes = axes if len(runs) > 1 else [axes]
    xmax = max(r["wall_s"] for r in runs) * 1.02
    for ax, r in zip(axes, runs):
        model, tool, spec = lanes(r)
        ax.broken_barh([(a, b - a) for a, b in model], (20, 8), color=MODEL_C)
        ax.broken_barh([(a, b - a) for a, b in tool], (10, 8), color=TOOL_C)
        ax.broken_barh([(a, b - a) for a, b, st in spec], (0, 8),
                       color=[SPEC_C if st == "hit" else MISS_C for *_, st in spec])
        ax.set_yticks([4, 14, 24], ["speculative", "tool (waiting)", "model"])
        ax.set_xlim(0, xmax)
        ax.set_title(f"{r['variant']}: {r['wall_s']:.2f}s total, answer {'correct' if r['success'] else 'wrong'}",
                     loc="left", fontsize=12)
        ax.grid(axis="y", visible=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("seconds since task start")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--size", default="XL")
    ap.add_argument("--variants", nargs="+", default=["B0", "B2"])
    ap.add_argument("--from-trace")
    ap.add_argument("--out-dir", default=str(DEMO_DIR), help="where the timeline figure goes")
    a = ap.parse_args()
    task = next(t for t in T.load() if t["id"] == a.task)
    print(f"\nTask [{task['id']}, {task['cls']}]: {task['prompt']}\nsales table: {a.size}\n")
    runs = []
    if a.from_trace:
        for line in open(Path(a.from_trace) / "traces.jsonl"):
            r = json.loads(line)
            if r["task_id"] == a.task and r["size"] == a.size and r["variant"] in a.variants and r.get("rep", 0) == 0:
                runs.append(r)
        runs.sort(key=lambda r: a.variants.index(r["variant"]))
    else:
        calibration = json.loads((config.RESULTS_DIR / "calibration.json").read_text())
        srv, _ = mock_endpoint.start()
        planner = LLM(config.PLANNER_MODEL)
        # Warm the shared prefix (system prompt + tool schemas) so the first variant shown is not charged for it:
        # a plain "OK" warm-up left B0 cold after a server restart and made B2 look 1.9x faster than it is.
        warm = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "[session warmup] Reply OK."}]
        planner.chat(warm, SCHEMAS)
        planner.chat(warm, SCHEMAS)
        for v in a.variants:
            stop = threading.Event()

            def tick(v=v, t0=time.perf_counter()):  # live elapsed counter so the room sees the run progressing
                while not stop.wait(0.5):
                    print(f"\rrunning {v} ... {time.perf_counter() - t0:5.1f}s", end="", flush=True)
            th = threading.Thread(target=tick, daemon=True)
            th.start()
            r = run_task(task, v, a.size, planner=planner, manifest=load_manifest(), calibration=calibration)
            stop.set()
            th.join()
            print(f"\rrunning {v} ... done in {r['wall_s']:.1f}s   ", flush=True)
            runs.append(r)
        srv.shutdown()
    scale = max(r["wall_s"] for r in runs)
    for r in runs:
        s = r["spec"]
        print(f"{r['variant']}: {r['wall_s']:.2f}s  answer: {r['final']!s:.90}")
        print(ascii_timeline(r, scale=scale))
        print(f"  hits={s['hit']} misses={s['miss']} hidden={r['hidden_s']:.2f}s\n")
    if len(runs) >= 2:
        print(f"B0 → {runs[-1]['variant']}: {runs[0]['wall_s'] - runs[-1]['wall_s']:+.2f}s saved "
              f"({runs[0]['wall_s'] / runs[-1]['wall_s']:.2f}×)")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"timeline_{a.task}_{a.size}_{'trace' if a.from_trace else 'live'}.png"
    plot(runs, path, f"{task['id']} on {a.size}: {task['prompt'][:70]}…")
    print("timeline figure ->", path)


if __name__ == "__main__":
    main()
