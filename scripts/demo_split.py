"""Split-screen demo: the same task without (B0) and with (B2) speculation, shown like a terminal agent.

The page `demo_ui/split.html` draws two terminal panes (prompt, thinking, tool calls with arguments, tool time,
results, answer), a speculative pre-run as a background job, and both timelines on one axis.

  demo_split.py --from-trace <batch dir> --task hard-24 --size XL --rep 0   # replay a recorded run at real speed
  demo_split.py --live --task hard-24 --size XL                             # run B0 then B2 now, stream both, replay
  demo_split.py --terminal                                                  # the same live run, in the terminal only
  demo_split.py --video out.mp4                                             # render the current replay to a video

Live mode never runs the two variants at once: they would share the GPU and both get slower. It runs B0, then B2,
streams each into its pane, and then replays both from t = 0 using the exact timings of the runs just made.
Every live run also prints each event in the terminal as it happens (model steps with token counts, tool runs,
predictions, the gate's decision, background pre-runs and their reuse), then a summary table and a text timeline.
"""
import argparse
import http.server
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
import threading
import time
import webbrowser
from functools import partial
from pathlib import Path

import _path  # noqa: F401
from specagent import config, mock_endpoint, tasks as T  # noqa: E402
from specagent.agent import SYSTEM_PROMPT, run_task  # noqa: E402
from specagent.corpus import load_manifest  # noqa: E402
from specagent.executor import SpeculativeExecutor  # noqa: E402
from specagent.gate import Gate  # noqa: E402
from specagent.llm import LLM  # noqa: E402
from specagent.sentinel import BenefitCheck  # noqa: E402
from specagent.tools import SCHEMAS, ToolEnv  # noqa: E402

UI = config.CODE_DIR / "demo_ui"
ROWS = {"S": "200,000-row", "M": "1M-row", "L": "4M-row", "XL": "8,000,000-row"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
GLYPHS = "✢✳✶✻✽✻✶✳"
B, DIM, RST = "\033[1m", "\033[2m", "\033[0m"
ORANGE, RED, GREEN = "\033[38;5;173m", "\033[38;5;203m", "\033[38;5;78m"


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


def fmt_call(name, args):
    return f"{B}{name}{RST}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in (args or {}).items())})"


def fmt_result(text, n=110):
    try:
        obj = json.loads(text)
        text = "  ".join(f"{k} {v / 1e6:.1f}M" if isinstance(v, (int, float)) and v > 1e5 else f"{k} {v}"
                         for k, v in obj.items())
    except (ValueError, AttributeError):
        pass
    return text if len(text) <= n else text[:n - 1] + "…"


class Term:
    """The run in the terminal: one timestamped line per event, and a spinner line for whatever is in progress
    (the model and a background pre-run can be in progress at the same time)."""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.lock = threading.Lock()
        self.busy_now = {}  # lane -> (text, since)
        self.t0 = time.perf_counter()
        if self.tty:
            threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        i = 0
        while True:
            time.sleep(0.1)
            i += 1
            with self.lock:
                if self.busy_now:
                    now = time.perf_counter()
                    parts = [f"{color}{GLYPHS[i % 8]} {text} {now - since:.1f}s{RST}"
                             for color, text, since in self.busy_now.values()]
                    sys.stdout.write("\r\033[K" + " " * 11 + f"  {DIM}│{RST}  ".join(parts))
                    sys.stdout.flush()

    def say(self, text, t=None):
        stamp = f"{DIM}[{t:6.2f}s]{RST} " if t is not None else " " * 11
        with self.lock:
            sys.stdout.write(("\r\033[K" if self.tty else "") + stamp + text + "\n")
            sys.stdout.flush()

    def busy(self, lane, text=None, color=ORANGE):
        with self.lock:
            if text:
                self.busy_now[lane] = (color, text, time.perf_counter())
            else:
                self.busy_now.pop(lane, None)
            if self.tty:
                sys.stdout.write("\r\033[K")

    def rule(self, title):
        self.say(f"\n{B}━━ {title} {'━' * max(4, 76 - len(title))}{RST}")


class Live:
    """Writes the run in progress to demo_ui/live.json for the page to poll, and prints it in the terminal."""

    def __init__(self, task, size, term):
        self.lock = threading.Lock()
        self.term = term
        self.state = {**header(task, size), "status": "warming", "message": "warming up the model", "runs": {},
                      "note": "Live run on this laptop. Afterwards both runs replay from t = 0 with their exact timings."}
        self.active, self.t0, self.results, self.rule = None, 0.0, {}, None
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
        """Wrap the planner, the tools, the gate and the executor so each step reaches the page and the terminal
        as it happens. The wrappers only observe: arguments and return values pass through unchanged."""
        chat0, call0, gate0 = LLM.chat, ToolEnv.call, Gate.check_speculative
        submit0, take0, worth0 = SpeculativeExecutor.submit, SpeculativeExecutor.take, BenefitCheck.evaluate
        live, term = self, self.term

        def chat(llm, messages, tools=None):
            if live.active is None:  # warm-up calls
                return chat0(llm, messages, tools)
            run = live.run()
            for c in (c for s in run["steps"] for c in s["calls"] if c.get("t_end") is None):
                c.update(source=c.get("source") or "spec_hit", t_end=live.now())  # no execution seen: served early
            st = {"llm_start": live.now(), "llm_end": None, "tokens": None, "calls": []}
            run["steps"].append(st)
            live.write()
            term.busy("model", f"model thinking (step {len(run['steps'])})")
            try:
                reply = chat0(llm, messages, tools)
            finally:
                term.busy("model")
            st.update(llm_end=live.now(), tokens=reply.completion_tokens,
                      calls=[{"name": tc.name, "args": tc.args, "t_start": live.now()} for tc in reply.tool_calls])
            term.say(f"● model step {len(run['steps'])}: read {reply.prompt_tokens:,} tokens, wrote "
                     f"{reply.completion_tokens} {DIM}· {reply.duration_s:.2f}s on the local 8B{RST}", st["llm_end"])
            for tc in reply.tool_calls:
                term.say(f"  ⎿ calls {fmt_call(tc.name, tc.args)}")
            if not reply.tool_calls:
                run["final"] = reply.content
                term.say(f"  ⎿ answers: {B}{reply.content}{RST}")
            live.write()
            return reply

        def call(env, name, args, speculative=False):
            if live.active is None:
                return call0(env, name, args, speculative=speculative)
            run = live.run()
            what = f"{env.sales_path.name}, {ROWS.get(env.size, env.size)} scan" if name.endswith("_table") else "local"
            if speculative:
                k = len(run["specs"]) + 1
                sp = {"name": name, "args": args, "rule": live.rule, "start": live.now(), "end": None}
                run["specs"].append(sp)
                live.write()
                term.say(f"{GREEN}⚡ pre-run #{k} started in the background{RST} {DIM}({what}){RST}", sp["start"])
                term.busy("spec", f"pre-run #{k} {name}", GREEN)
                try:
                    res = call0(env, name, args, speculative=True)
                finally:
                    term.busy("spec")
                sp["end"] = live.now()
                term.say(f"{GREEN}⚡ pre-run #{k} finished in {res.duration_s:.2f}s{RST} · result held, "
                         f"not given to the model", sp["end"])
            else:
                pending = [c for s in run["steps"] for c in s["calls"] if c.get("t_end") is None and c["name"] == name]
                if pending:
                    pending[-1].update(source="executed", t_start=live.now())
                live.write()
                t_a = live.now()
                term.say(f"{RED}●{RST} {B}{name}{RST} running {DIM}({what}){RST} · {RED}model idle, waiting{RST}", t_a)
                term.busy("tool", f"running {name}", RED)
                try:
                    res = call0(env, name, args)
                finally:
                    term.busy("tool")
                if pending:
                    pending[-1].update(t_end=live.now(), result=res.text)
                term.say(f"  ⎿ done in {RED}{res.duration_s:.2f}s{RST} → {fmt_result(res.text)}", live.now())
            live.results[ck(name, args)] = res.text
            live.write()
            return res

        def gate(g, name, args, restricted):
            ok, why = gate0(g, name, args, restricted)
            if live.active is not None:
                mark = f"{GREEN}allowed{RST}" if ok else f"{RED}blocked{RST}"
                term.say(f"{GREEN}⚡{RST} predicted next call: {fmt_call(name, args)}", live.now())
                term.say(f"  ⎿ gate: {mark} ({why})")
            return ok, why

        def worth(bc, name, rule):
            out = worth0(bc, name, rule)
            if live.active is not None:
                ok, gain, p, est = out
                term.say(f"  ⎿ benefit check: {GREEN + 'run it' if ok else RED + 'skip'}{RST} {DIM}(rule {rule} hit rate "
                         f"{p:.0%} × typical {name} time {est:.2f}s, minus overhead = {gain:+.2f}s){RST}")
            return out

        def submit(ex, name, args, rule, for_step, key=None):
            live.rule = rule
            out = submit0(ex, name, args, rule, for_step, key=key)
            if live.active is not None and out != "speculated":
                term.say(f"  ⎿ not started: {out}", live.now())
            return out

        def take(ex, key):
            spec = ex.current
            got = take0(ex, key)
            if live.active is None:
                return got
            k = next((i + 1 for i, s in enumerate(ex.all) if s is spec), "?")
            if got:
                res, spec = got
                run = live.run()
                pending = [c for s in run["steps"] for c in s["calls"] if c.get("t_end") is None and c["name"] == spec.name]
                t = live.now()
                if pending:
                    pending[-1].update(source="spec_hit", t_end=t, result=res.text)
                live.results[ck(spec.name, spec.args)] = res.text
                live.write()
                term.say(f"{GREEN}●{RST} {B}{spec.name}{RST} {GREEN}same call as pre-run #{k} → result handed over, "
                         f"no tool wait{RST}", t)
                term.say(f"  ⎿ {fmt_result(res.text)}")
            elif spec is not None:
                term.say(f"  ⎿ pre-run #{k} discarded: the model asked for a different call", live.now())
            return got

        LLM.chat, ToolEnv.call, Gate.check_speculative = chat, call, gate
        SpeculativeExecutor.submit, SpeculativeExecutor.take, BenefitCheck.evaluate = submit, take, worth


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


def text_timeline(runs, width=64):
    """Both runs on one time axis, as text: model thinking, waiting on a tool, background pre-run."""
    scale = max(r["wall_s"] for r in runs.values()) / width
    lines = []
    for v, label in (("B0", "without"), ("B2", "with")):
        r = runs[v]
        row = [" "] * width
        for s in r["steps"]:
            for i in range(int(s["llm_start"] / scale), min(width, int(round(s["llm_end"] / scale)))):
                row[i] = f"{ORANGE}█{RST}"
            for c in s["calls"]:
                for i in range(int(c["t_start"] / scale), min(width, int(round(c["t_end"] / scale)))):
                    row[i] = f"{RED}░{RST}"
        lines.append(f"  {label:<8} {''.join(row)}  {B}{r['wall_s']:.2f}s{RST}")
        for k, sp in enumerate(r["specs"]):
            if sp.get("end") is None:
                continue
            used = next((c["t_start"] for s in r["steps"] for c in s["calls"] if c.get("source") == "spec_hit"), None)
            row = [" "] * width
            for i in range(int(sp["start"] / scale), min(width, int(round(sp["end"] / scale)))):
                row[i] = f"{GREEN}▬{RST}"
            for i in range(int(round(sp["end"] / scale)), min(width, int(round((used or sp["end"]) / scale)))):
                row[i] = f"{GREEN}·{RST}"
            note = f"pre-run #{k + 1} {sp['end'] - sp['start']:.2f}s" + (f", used at {used:.2f}s" if used else ", not used")
            lines.append(f"  {'':<8} {''.join(row)}  {DIM}{note}{RST}")
    lines.append(f"  {'':<8} {DIM}0s{' ' * (width - 8)}{max(r['wall_s'] for r in runs.values()):.1f}s{RST}")
    lines.append(f"  {'':<8} {ORANGE}█{RST} model thinking   {RED}░{RST} model idle, waiting on a tool   "
                 f"{GREEN}▬{RST} pre-run in the background   {GREEN}·{RST} result held")
    return "\n".join(lines)


def summary(runs, term):
    term.rule("result")
    term.say(f"  {'':<8} {'total':>8} {'model':>8} {'waiting on tools':>18}   answer")
    for v, label in (("B0", "without"), ("B2", "with")):
        r = runs[v]
        ok = f"{GREEN}✓ correct{RST}" if r["success"] else f"{RED}✗ wrong{RST}"
        term.say(f"  {label:<8} {r['wall_s']:>7.2f}s {r['llm_s']:>7.2f}s {r['critical_tool_s']:>17.2f}s   {ok} "
                 f"{DIM}(expected {r['expected']}){RST}")
    d = runs["B0"]["wall_s"] - runs["B2"]["wall_s"]
    word = "saved" if d >= 0 else "lost"
    term.say(f"  {word:<8} {GREEN if d >= 0 else RED}{B}{abs(d):>7.2f}s{RST} {DIM}({abs(100 * d / runs['B0']['wall_s']):.0f}% of "
             f"the total time){RST}")
    term.say("")
    for line in text_timeline(runs).splitlines():
        term.say(line)


def check_server():
    try:
        with urllib.request.urlopen(config.LLM_BASE_URL + "/models", timeout=3) as f:
            return [m["id"] for m in json.load(f)["data"]]
    except Exception:
        return None


def live(a, task):
    term = Term()
    models = check_server()
    if models is None:
        sys.exit(f"No model server at {config.LLM_BASE_URL}. Start it first (about 30 s):  scripts/serve_models.sh planner")
    env = ToolEnv(a.size)
    term.rule("speculative tool execution · live run on this laptop")
    term.say(f"model   {config.PLANNER_WEIGHTS.name} via mlx_lm.server {DIM}{config.LLM_BASE_URL} · serving {Path(models[0]).name}{RST}")
    term.say(f"data    {env.sales_path.name} {DIM}({env.sales_path.stat().st_size / 1e6:.0f} MB, {ROWS.get(a.size, a.size)} "
             f"table, read with pandas on every query){RST}")
    term.say(f"task    {task['id']}: {B}{task['prompt']}{RST}")
    live = Live(task, a.size, term)
    srv = None
    if not a.terminal:
        srv = serve(a.port)
        url = f"http://127.0.0.1:{a.port}/split.html?live=1"
        term.say(f"page    {url}")
        if not a.no_open:
            webbrowser.open(url)
    live.install()
    calibration = json.loads((config.RESULTS_DIR / "calibration.json").read_text())
    ep, _ = mock_endpoint.start()
    planner = LLM(config.PLANNER_MODEL)
    warm = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "[session warmup] Reply OK."}]
    term.busy("model", "warming up the model (2 short calls)")
    planner.chat(warm, SCHEMAS)  # same warm-up as the experiments: the shared prefix is warm for both variants
    planner.chat(warm, SCHEMAS)
    term.busy("model")
    runs = {}
    for v, title in (("B0", "run 1/2 · without speculation"), ("B2", "run 2/2 · with speculation (rules, read-only tools only)")):
        term.rule(title)
        live.begin(v)
        term.say(f"› {task['prompt']}", 0.0)
        r = run_task(task, v, a.size, planner=planner, manifest=load_manifest(), calibration=calibration)
        live.end(r)
        runs[v] = r
        term.say(f"  {DIM}finished in {r['wall_s']:.2f}s · waited on tools {r['critical_tool_s']:.2f}s{RST}", r["wall_s"])
        if v == "B0":
            time.sleep(a.pause)  # let the room read the left pane before the right one starts
    ep.shutdown()
    live.state.update(status="done", message="done")
    live.write()
    summary(runs, term)
    d = runs["B0"]["wall_s"] - runs["B2"]["wall_s"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"live_{task['id']}_{a.size}_{stamp}.json").write_text(json.dumps(live.state, ensure_ascii=False))
    write_js({**live.state, "mode_note": "REPLAY · the live run, real speed",
              "note": f"Live run {stamp}; this pair saved {d:.2f} s. Single runs vary; the slides use the median over 3 runs."},
             UI / "data_last_live.js")
    if srv is None:
        return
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
    ap.add_argument("--terminal", action="store_true", help="live run shown in the terminal only, no web page")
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
    if a.live or a.terminal:
        return live(a, task)
    if a.from_trace:
        return from_trace(a, task)
    ap.error("choose --from-trace, --live, --terminal or --video")


if __name__ == "__main__":
    main()
