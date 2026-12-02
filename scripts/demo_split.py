"""Split-screen demo: the same task without (B0) and with (B2) speculation, shown like a terminal agent.

The page `demo_ui/split.html` draws two terminal panes (prompt, thinking, tool calls with arguments, tool time,
results, answer), a speculative pre-run as a background job, and both timelines on one axis.

  demo_split.py --from-trace <batch dir> --task hard-24 --size XL --rep 0   # replay a recorded run at real speed
  demo_split.py --live --task hard-24 --size XL                             # run B0 then B2 now, stream both, replay
  demo_split.py --video out.mp4                                             # render the current replay to a video

Live mode never runs the two variants at once: they would share the GPU and both get slower. It runs B0, then B2,
streams each into its pane, and then replays both from t = 0 using the exact timings of the runs just made.
"""
import argparse
import http.server
import json
import os
import subprocess
import tempfile
import threading
import time
import webbrowser
from functools import partial
from pathlib import Path

import _path  # noqa: F401
from specagent import config, mock_endpoint, tasks as T  # noqa: E402
from specagent.agent import SYSTEM_PROMPT, run_task  # noqa: E402
from specagent.corpus import load_manifest  # noqa: E402
from specagent.llm import LLM  # noqa: E402
from specagent.tools import SCHEMAS, ToolEnv  # noqa: E402

UI = config.CODE_DIR / "demo_ui"
ROWS = {"S": "200,000-row", "M": "1M-row", "L": "4M-row", "XL": "8,000,000-row"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def ck(name, args):
    return json.dumps([name, args], sort_keys=True).lower()


def page_run(r, results):
    """A run record (as returned by run_task) reduced to what the page draws, plus each tool's output text."""
    steps = [{"llm_start": s["llm_start"], "llm_end": s["llm_end"], "tokens": s.get("completion_tokens"),
              "calls": [{**{k: c.get(k) for k in ("name", "args", "source", "t_start", "t_end", "spec_start", "rule")},
                         "result": results.get(ck(c["name"], c["args"]))} for c in s["calls"]]} for s in r["steps"]]
    specs = [{k: s.get(k) for k in ("name", "args", "rule", "status", "start", "end")} for s in r.get("specs", [])]
    return {"variant": r["variant"], "wall_s": r["wall_s"], "success": r["success"], "final": r["final"],
            "steps": steps, "specs": specs, "done": True}


def header(task, size):
    return {"task": {"id": task["id"], "prompt": task["prompt"]}, "rows_note": f"{ROWS.get(size, size)} table scan",
            "setup": f"task {task['id']} · local Qwen3-8B (MLX, 4-bit) · MacBook Air M3 24 GB · sales table with "
                     f"{ROWS.get(size, size).replace('-row', ' rows')} · rule-based prediction, read-only tools only"}


def write_js(data, path=UI / "data_replay.js"):
    path.write_text("window.DEMO = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print("replay data ->", path)


def from_trace(a, task):
    runs = {}
    for line in open(Path(a.from_trace) / "traces.jsonl"):
        r = json.loads(line)
        if r["task_id"] == a.task and r["size"] == a.size and r["variant"] in ("B0", "B2") and r.get("rep", 0) == a.rep:
            runs[r["variant"]] = r
    env, results = ToolEnv(a.size), {}
    for r in runs.values():  # tool outputs are not in the trace; the tools are deterministic, so recompute them
        for c in (c for s in r["steps"] for c in s["calls"]):
            if ck(c["name"], c["args"]) not in results:
                results[ck(c["name"], c["args"])] = env.call(c["name"], c["args"]).text
    saved = runs["B0"]["wall_s"] - runs["B2"]["wall_s"]
    data = {**header(task, a.size), "runs": {k: page_run(v, results) for k, v in runs.items()},
            "mode_note": "REPLAY · a recorded run at real speed",
            "note": f"Recorded in the phase-2 experiment ({Path(a.from_trace).name}, repetition {a.rep + 1} of 3); "
                    f"this pair saved {saved:.2f} s. Single runs vary; the slides use the median over 3 runs per task."}
    write_js(data)


class Live:
    """Writes the run in progress to demo_ui/live.json for the page to poll."""

    def __init__(self, task, size):
        self.lock = threading.Lock()
        self.state = {**header(task, size), "status": "warming", "message": "warming up the model", "runs": {},
                      "note": "Live run on this laptop. Afterwards both runs replay from t = 0 with their exact timings."}
        self.active, self.t0, self.results = None, 0.0, {}
        self.write()

    def now(self):
        return round(time.perf_counter() - self.t0, 3)

    def run(self):
        return self.state["runs"][self.active]

    def write(self):
        with self.lock:
            if self.active:
                self.run()["now"] = self.now()
            fd, tmp = tempfile.mkstemp(dir=UI, suffix=".json")
            with os.fdopen(fd, "w") as f:
                json.dump(self.state, f, ensure_ascii=False)
            os.replace(tmp, UI / "live.json")

    def begin(self, variant):
        self.active, self.t0 = variant, time.perf_counter()
        self.state.update(status="running", message=f"running {'without' if variant == 'B0' else 'with'} speculation")
        self.state["runs"][variant] = {"variant": variant, "steps": [], "specs": [], "final": None, "done": False}
        self.write()

    def end(self, r):
        self.state["runs"][self.active] = page_run(r, self.results)
        self.active = None
        self.write()

    def install(self):
        """Wrap the planner and the tools so each step reaches the page as it happens."""
        chat0, call0 = LLM.chat, ToolEnv.call
        live = self

        def chat(llm, messages, tools=None):
            if live.active is None:  # warm-up calls
                return chat0(llm, messages, tools)
            run = live.run()
            for c in (c for s in run["steps"] for c in s["calls"] if c.get("t_end") is None):
                c.update(source=c.get("source") or "spec_hit", t_end=live.now())  # no execution seen: served early
            st = {"llm_start": live.now(), "llm_end": None, "tokens": None, "calls": []}
            run["steps"].append(st)
            live.write()
            reply = chat0(llm, messages, tools)
            st.update(llm_end=live.now(), tokens=reply.completion_tokens,
                      calls=[{"name": tc.name, "args": tc.args, "t_start": live.now()} for tc in reply.tool_calls])
            if not reply.tool_calls:
                run["final"] = reply.content
            live.write()
            return reply

        def call(env, name, args, speculative=False):
            if live.active is None:
                return call0(env, name, args, speculative=speculative)
            run = live.run()
            if speculative:
                sp = {"name": name, "args": args, "start": live.now(), "end": None}
                run["specs"].append(sp)
                live.write()
                res = call0(env, name, args, speculative=True)
                sp["end"] = live.now()
            else:
                pending = [c for s in run["steps"] for c in s["calls"] if c.get("t_end") is None and c["name"] == name]
                if pending:
                    pending[-1].update(source="executed", t_start=live.now())
                live.write()
                res = call0(env, name, args)
                if pending:
                    pending[-1].update(t_end=live.now(), result=res.text)
            live.results[ck(name, args)] = res.text
            live.write()
            return res

        LLM.chat, ToolEnv.call = chat, call


def serve(port):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Quiet, directory=str(UI)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def live(a, task):
    live = Live(task, a.size)
    srv = serve(a.port)
    url = f"http://127.0.0.1:{a.port}/split.html?live=1"
    print("open", url)
    if not a.no_open:
        webbrowser.open(url)
    live.install()
    calibration = json.loads((config.RESULTS_DIR / "calibration.json").read_text())
    ep, _ = mock_endpoint.start()
    planner = LLM(config.PLANNER_MODEL)
    warm = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "[session warmup] Reply OK."}]
    planner.chat(warm, SCHEMAS)  # same warm-up as the experiments: the shared prefix is warm for both variants
    planner.chat(warm, SCHEMAS)
    runs = {}
    for v in ("B0", "B2"):
        live.begin(v)
        r = run_task(task, v, a.size, planner=planner, manifest=load_manifest(), calibration=calibration)
        live.end(r)
        runs[v] = r
        print(f"{v}: {r['wall_s']:.2f}s  answer: {r['final']!s:.90}")
        if v == "B0":
            time.sleep(a.pause)  # let the room read the left pane before the right one starts
    ep.shutdown()
    live.state.update(status="done", message="done")
    live.write()
    d = runs["B0"]["wall_s"] - runs["B2"]["wall_s"]
    print(f"B0 → B2: {d:+.2f}s saved ({runs['B0']['wall_s'] / runs['B2']['wall_s']:.2f}×)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"live_{task['id']}_{a.size}_{stamp}.json").write_text(json.dumps(live.state, ensure_ascii=False))
    write_js({**live.state, "mode_note": "REPLAY · the live run, real speed",
              "note": f"Live run {stamp}; this pair saved {d:.2f} s. Single runs vary; the slides use the median over 3 runs."},
             UI / "data_last_live.js")
    try:
        input("page stays up; press Enter to stop the local server ")
    except EOFError:  # started without a terminal: keep the page up for a while instead
        time.sleep(a.keep)
    srv.shutdown()


def video(a):
    data = json.loads((UI / a.data).read_text().split("=", 1)[1].rstrip().rstrip(";"))
    end = max(r["wall_s"] for r in data["runs"].values()) + 4.0
    frames = Path(tempfile.mkdtemp())
    page = (UI / "split.html").as_uri()
    ts = [round(-1.2 + i / a.fps, 3) for i in range(int((end + 1.2) * a.fps) + 1)]
    for i, t in enumerate(ts):
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={a.width},{a.height}",
                        f"--screenshot={frames / f'{i:05d}.png'}", f"{page}?t={t}&src={a.data}"], capture_output=True, check=True)
        if i % 25 == 0:
            print(f"frame {i + 1}/{len(ts)}", flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(frames / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.video], check=True)
    print("video ->", a.video)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hard-24")
    ap.add_argument("--size", default="XL")
    ap.add_argument("--from-trace")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--port", type=int, default=8790, help="page server; 8765 is the mock external endpoint")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between the two live runs")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--keep", type=float, default=600, help="seconds the page stays up without a terminal")
    ap.add_argument("--out-dir", default=str(config.PROJECT_DIR / "09_第二阶段" / "07_Demo_v2" / "分屏演示"))
    ap.add_argument("--video")
    ap.add_argument("--data", default="data_replay.js", help="replay data file in demo_ui/ for --video")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    a = ap.parse_args()
    if a.video:
        return video(a)
    task = next(t for t in T.load() if t["id"] == a.task)
    if a.live:
        return live(a, task)
    if a.from_trace:
        return from_trace(a, task)
    ap.error("choose --from-trace, --live or --video")


if __name__ == "__main__":
    main()
