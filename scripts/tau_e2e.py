"""End-to-end speculation on tau-bench airline: the local 8B planner serves simulated customers, with and without
speculative execution of read-only tools.

The official tau-bench code supplies the database, tool implementations, tasks and success check
(`calculate_reward`); its user-simulator prompt is reused verbatim at temperature 0, run by gpt-4o as in tau-bench
(--user-model gpt-4o, key from the environment, record pass only) or by the local 8B (--user-model local).

Two passes, so that every variant sees the same customer:
  record  the customer is generated live; each reply is cached under a hash of the customer's own history, and
          each planner call is cached under a hash of the agent's messages (the oracle's answer key)
  timed   customer replies come from the cache after a fixed typing pause (GPU idle, excluded from agent time);
          a cache miss means the conversation diverged: the run is flagged (and stops if the
          customer model needs a key the timed pass does not have)
Read-only I/O tools get an injected latency standing in for a real backend: record lookups (user, reservation,
airport list) 1 s as an internal database, flight searches 5 s as an external inventory system. Only these are ever
speculated; a result is reused only if tool name and arguments match exactly. Variants:
  none    no speculation
  rules   airline rules a developer would write (user id in the customer's words; reservations listed by
          get_user_details, in order)
  small   Qwen3-1.7B on the same GPU, given the planner's exact messages and tools, acts as the agent (as B3);
          its call is speculated as soon as it arrives if the planner is still decoding; one prediction in flight
  oracle  the recorded planner's next call, i.e. a perfect predictor at zero cost (the ceiling)
Agent time = planner calls + tool waits on the critical path.

  tau_e2e.py record --src <tau-bench-src> --tasks 0 20 --dir <out>
  tau_e2e.py timed  --src <tau-bench-src> --tasks 0 20 --dir <out> --variants none rules oracle small --reps 1
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from openai import OpenAI

READ_IO = {"get_user_details", "get_reservation_details", "search_direct_flight", "search_onestop_flight",
           "list_all_airports"}
USER_ID = re.compile(r"\b[a-z]+_[a-z]+_\d{3,5}\b")
SEARCH = {"search_direct_flight", "search_onestop_flight"}
RES_ID = re.compile(r"\b(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6}\b")


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def key(name, args):
    return json.dumps([name, args], sort_keys=True)


class User:
    """tau-bench's LLM customer (same prompt), replies cached by the customer's own history."""

    def __init__(self, client, model, build_prompt, cache, delay):
        self.client, self.model, self.build_prompt, self.cache, self.delay = client, model, build_prompt, cache, delay
        self.messages, self.live, self.live_s, self.hits, self.tok_in, self.tok_out = [], 0, 0.0, 0, 0, 0

    def _next(self):
        k = h(self.messages)
        if k in self.cache:
            msg = self.cache[k]
            self.hits += 1
            time.sleep(self.delay)
        else:
            t = time.perf_counter()
            r = self.client().chat.completions.create(model=self.model, messages=self.messages, temperature=0,
                                                      max_tokens=200)
            self.live_s += time.perf_counter() - t
            self.live += 1
            if r.usage:
                self.tok_in, self.tok_out = self.tok_in + r.usage.prompt_tokens, self.tok_out + r.usage.completion_tokens
            msg = self.cache[k] = r.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": msg})
        return msg

    def reset(self, instruction=None):
        self.messages = [{"role": "system", "content": self.build_prompt(instruction)},
                         {"role": "user", "content": "Hi! How can I help you today?"}]
        return self._next()

    def step(self, content):
        self.messages.append({"role": "user", "content": content})
        return self._next()

    def get_total_cost(self):
        return 0.0


def rule_predict(messages, called, known_res):
    last = messages[-1]
    if last["role"] == "user":
        for uid in USER_ID.findall(last["content"]):
            if key("get_user_details", {"user_id": uid}) not in called:
                return "get_user_details", {"user_id": uid}
        for rid in RES_ID.findall(last["content"]):
            if key("get_reservation_details", {"reservation_id": rid}) not in called:
                return "get_reservation_details", {"reservation_id": rid}
    if last["role"] == "tool" and last.get("name") in ("get_user_details", "get_reservation_details"):
        for rid in known_res:
            if key("get_reservation_details", {"reservation_id": rid}) not in called:
                return "get_reservation_details", {"reservation_id": rid}
    return None


class Spec:
    """One speculative read in flight; the result stays private until an identical call claims it."""

    def __init__(self, name, args, run_tool, source):
        self.key, self.name, self.source, self.result, self.t0 = key(name, args), name, source, None, time.perf_counter()

        def go():
            try:
                self.result = run_tool(name, args)
            except Exception as e:  # noqa: BLE001
                self.result = f"Error: {e}"
        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()


def run_task(a, env, user, planner, predictor, tools, ti, variant, oracle):
    obs = env.reset(task_index=ti).observation
    messages = [{"role": "system", "content": env.wiki}, {"role": "user", "content": obs}]
    called, known_res, steps, actions, plans = set(), [], [], [], {}
    pred_busy = {"thread": None}
    reward, err, done = 0.0, None, False

    def run_tool(name, args):
        if name in READ_IO:
            time.sleep(a.search_latency if name in SEARCH else a.tool_latency)
        return env.tools_map[name].invoke(data=env.data, **args)

    try:
        for i in range(a.max_steps):
            ev = {"i": i}
            spec, lock, state = None, threading.Lock(), {"planner_done": False, "spec": None}
            mk = h(messages)
            if variant == "rules":
                g = rule_predict(messages, called, known_res)
                if g and g[0] in READ_IO:
                    spec = Spec(*g, run_tool, "rules")
            elif variant == "oracle":
                g = oracle.get(mk)
                if g and g[0] in READ_IO:
                    spec = Spec(*g, run_tool, "oracle")
            elif variant == "small":
                if pred_busy["thread"] is not None and pred_busy["thread"].is_alive():
                    ev["pred"] = "busy"
                else:
                    t0 = time.perf_counter()
                    snap = json.loads(json.dumps(messages))

                    def ask(ev=ev, state=state, lock=lock, t0=t0, snap=snap):
                        try:
                            r = predictor.chat.completions.create(model="default_model", messages=snap, tools=tools,
                                                                  temperature=0, max_tokens=160)
                            tc = (r.choices[0].message.tool_calls or [None])[0]
                            g = (tc.function.name, json.loads(tc.function.arguments or "{}")) if tc else None
                        except Exception as e:  # noqa: BLE001
                            g, ev["pred_error"] = None, str(e)[:200]
                        with lock:
                            ev["pred"], ev["pred_latency_s"] = g, round(time.perf_counter() - t0, 3)
                            ev["pred_on_time"] = not state["planner_done"]
                            if g and g[0] in READ_IO and not state["planner_done"]:
                                state["spec"] = Spec(*g, run_tool, "small")
                    pred_busy["thread"] = threading.Thread(target=ask, daemon=True)
                    pred_busy["thread"].start()
            t0 = time.perf_counter()
            r = planner.chat.completions.create(model="default_model", messages=messages, tools=tools, temperature=0,
                                                max_tokens=512)
            t1 = time.perf_counter()
            with lock:
                state["planner_done"] = True
                spec = spec or state["spec"]
            ev["planner_s"] = round(t1 - t0, 3)
            m = r.choices[0].message
            ev["out_tokens"] = r.usage.completion_tokens if r.usage else None
            if m.tool_calls:
                tc = m.tool_calls[0]
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                plans[mk] = [name, args]
                k = key(name, args)
                if spec and spec.key == k:
                    spec.thread.join()
                    out, ev["spec"] = spec.result, "hit"
                    ev["spec_head_start_s"] = round(t1 - spec.t0, 3)
                else:
                    if spec:
                        ev["spec"] = "miss"
                    try:
                        out = run_tool(name, args) if name in env.tools_map else f"Unknown action {name}"
                    except Exception as e:  # noqa: BLE001
                        out = f"Error: {e}"
                ev["tool_wait_s"] = round(time.perf_counter() - t1, 3)
                ev["call"] = [name, args]
                from tau_bench.types import Action
                env.actions.append(Action(name=name, kwargs=args))
                called.add(k)
                actions.append([name, args])
                if name == "get_user_details":
                    try:
                        known_res = list(json.loads(out).get("reservations", []))
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        pass
                cid = f"call_{i}"  # server ids are random; fixed ids keep message hashes comparable across runs
                messages.append({"role": "assistant", "content": m.content or "", "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
                messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": str(out)})
                steps.append(ev)
                if name in env.terminate_tools:
                    done = True
                    break
            else:
                if spec:
                    ev["spec"] = "miss"
                text = m.content or ""
                plans[mk] = ["respond", None]
                ev["call"] = ["respond", None]
                ev["tool_wait_s"] = 0.0
                steps.append(ev)
                actions.append(["respond", text[:300]])
                from tau_bench.types import Action
                env.actions.append(Action(name="respond", kwargs={"content": text}))
                messages.append({"role": "assistant", "content": text})
                reply = user.step(text)
                if "###STOP###" in reply:
                    done = True
                    break
                messages.append({"role": "user", "content": reply})
        user_step = user.step
        user.step = lambda content: ""  # ground-truth replay inside calculate_reward must not talk to the customer
        reward = env.calculate_reward().reward
        user.step = user_step
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:300]
    if pred_busy["thread"] is not None:
        pred_busy["thread"].join()
    return {"reward": reward, "done": done, "error": err, "steps": steps, "actions": actions, "plans": plans}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "timed"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tasks", nargs=2, type=int, default=[0, 20])
    ap.add_argument("--variants", nargs="+", default=["none", "rules", "oracle", "small"])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--tool-latency", type=float, default=1.0, help="record lookups (s)")
    ap.add_argument("--search-latency", type=float, default=5.0, help="flight searches (s)")
    ap.add_argument("--user-delay", type=float, default=2.0, help="customer typing pause in timed runs (GPU idle)")
    ap.add_argument("--planner-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--predictor-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--max-steps", type=int, default=30, help="tau-bench's own limit")
    ap.add_argument("--user-model", default="gpt-4o", help="'local' = the planner server")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import tau_bench.envs.base as base
    from tau_bench.envs.user import LLMUserSimulationEnv

    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    planner = OpenAI(base_url=a.planner_url, api_key="local", timeout=300, max_retries=0)
    predictor = OpenAI(base_url=a.predictor_url, api_key="local", timeout=180, max_retries=0)
    cache_f, oracle_f = d / "user_cache.json", d / "oracle_plans.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    oracle = json.loads(oracle_f.read_text()) if oracle_f.exists() else {}
    if a.user_model == "local":
        user_client, user_model = (lambda: planner), "default_model"
    else:  # created on first live reply, so timed runs (all replies cached) need no key
        cloud = {}
        user_client, user_model = (lambda: cloud.setdefault("c", OpenAI(timeout=120, max_retries=3))), a.user_model
    user = User(user_client, user_model, lambda ins: LLMUserSimulationEnv.build_system_prompt(None, ins), cache,
                0.0 if a.mode == "record" else a.user_delay)
    base.load_user = lambda *args, **kw: user
    from tau_bench.envs.airline.env import MockAirlineDomainEnv
    env = MockAirlineDomainEnv(user_strategy="llm", user_model="local", user_provider="openai", task_split="test",
                               task_index=a.tasks[0])
    tools = [t.get_info() for t in env.tools_map.values()]
    out_f = d / ("record.jsonl" if a.mode == "record" else "timed.jsonl")
    done_keys = set()
    if out_f.exists():
        for line in out_f.read_text().splitlines():
            x = json.loads(line)
            if not x["error"]:  # a failed run (e.g. a crashed server) is retried on the next start
                done_keys.add((x["task_index"], x["variant"], x["rep"]))
    record = {}
    if (d / "record.jsonl").exists():
        for line in (d / "record.jsonl").read_text().splitlines():
            x = json.loads(line)
            record[x["task_index"]] = x["actions"]

    # warm the shared prefix (policy + tool schemas) on every server a variant uses, as in the main harness
    warm = [{"role": "system", "content": env.wiki}, {"role": "user", "content": "Hi"}]
    for c in [planner] + ([predictor] if a.mode == "timed" and "small" in a.variants else []):
        for _ in range(2):
            c.chat.completions.create(model="default_model", messages=warm, tools=tools, temperature=0, max_tokens=16)

    for rep in range(a.rep_start, a.rep_start + a.reps):
        for ti in range(*a.tasks):
            if ti >= len(env.tasks):
                break
            vs = ["record"] if a.mode == "record" else a.variants[ti % len(a.variants):] + a.variants[:ti % len(a.variants)]
            for v in vs:
                if (ti, v, rep) in done_keys:
                    continue
                user.live, user.live_s, user.hits, user.tok_in, user.tok_out = 0, 0.0, 0, 0, 0
                t0 = time.perf_counter()
                res = run_task(a, env, user, planner, predictor, tools, ti, "none" if v == "record" else v, oracle)
                wall = time.perf_counter() - t0
                if a.mode == "record":
                    oracle.update(res["plans"])
                    oracle_f.write_text(json.dumps(oracle))
                    cache_f.write_text(json.dumps(cache, ensure_ascii=False))
                st = res["steps"]
                rec = {"task_index": ti, "variant": v, "rep": rep, "tool_latency_s": a.tool_latency, "search_latency_s": a.search_latency,
                       "reward": res["reward"], "done": res["done"], "error": res["error"],
                       "agent_s": round(sum(s["planner_s"] + s["tool_wait_s"] for s in st), 3),
                       "planner_s": round(sum(s["planner_s"] for s in st), 3),
                       "tool_wait_s": round(sum(s["tool_wait_s"] for s in st), 3), "wall_s": round(wall, 3),
                       "user_model": a.user_model, "user_live": user.live, "user_live_s": round(user.live_s, 3),
                       "user_cached": user.hits, "user_tokens_in": user.tok_in, "user_tokens_out": user.tok_out,
                       "same_as_record": (res["actions"] == record.get(ti)) if a.mode == "timed" else None,
                       "predictor_lean": bool(os.environ.get("PRED_LEAN")) if v == "small" else None,
                       "n_steps": len(st), "read_calls": sum(1 for s in st if s["call"][0] in READ_IO),
                       "spec_hits": sum(1 for s in st if s.get("spec") == "hit"),
                       "spec_misses": sum(1 for s in st if s.get("spec") == "miss"),
                       "actions": res["actions"], "steps": st}
                with out_f.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{time.strftime('%H:%M:%S')}] task {ti} {v} rep{rep}: reward={rec['reward']} "
                      f"agent={rec['agent_s']:.1f}s planner={rec['planner_s']:.1f}s tools={rec['tool_wait_s']:.1f}s "
                      f"reads={rec['read_calls']} hits={rec['spec_hits']} misses={rec['spec_misses']} "
                      f"live_user={user.live} same={rec['same_as_record']} err={rec['error']}", flush=True)


if __name__ == "__main__":
    main()
