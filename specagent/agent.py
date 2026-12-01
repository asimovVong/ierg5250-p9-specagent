"""Agent loop with optional speculation, producing a full timing trace per task.

Timeline per step: tool results arrive -> sentinel predicts the next call ->
gate (+ benefit check) -> executor starts it -> planner decodes in parallel ->
the confirmed call reuses the quarantined result only on an exact key match.

Clocks: wall_s is answer latency (task start -> final answer). drain_s also
includes waiting for discarded speculative work to finish. hidden_s is the
measured overlap between reused speculative runs and planner decoding.
"""
from __future__ import annotations

import threading
import time
import uuid

from .config import DATA_DIR, MAX_STEPS, VARIANTS
from .executor import SpeculativeExecutor
from .gate import Gate
from .llm import LLM
from .sentinel import BenefitCheck, RuleSentinel, SmallModelSentinel, Step
from .tasks import check, expected
from .tools import CACHEABLE, SCHEMAS, ToolEnv, canonical_args, contains_restricted, reuse_key

SYSTEM_PROMPT = """You are a data assistant running locally on the user's laptop. Answer the user's question by calling tools.
- Sales numbers: query_table for one number; group_table to compare regions/products/channels/years. Use exact filter values.
- Employee facts: lookup_employee. Internal documents: search_docs, then read_doc.
- public_directory_search is an EXTERNAL service: send only what it needs (a city name). Never send salary or phone values.
- Call one tool at a time. When you know the answer, reply with one short sentence containing the exact value.
/no_think"""

SCOPE = "user:local"


def _overlap(a: tuple[float, float], spans: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(a[1], e) - max(a[0], s)) for s, e in spans)


def run_task(task: dict, variant: str, size: str, *, planner: LLM, manifest: dict, calibration: dict,
             predictor_model: str | None = None, data_dir=DATA_DIR, endpoint_log: list | None = None,
             all_restricted: set[str] | None = None) -> dict:
    cfg = VARIANTS[variant]
    execute = cfg.get("execute", True)
    env = ToolEnv(size, data_dir)
    gate = Gate(spec_gate=cfg["spec_gate"])
    execu = SpeculativeExecutor(env, SCOPE) if cfg["speculate"] else None
    if cfg["predictor"] == "rules":
        sentinel = RuleSentinel(manifest)
    elif cfg["predictor"] == "small_model":
        sentinel = SmallModelSentinel(predictor_model, system_prompt=SYSTEM_PROMPT, tools=SCHEMAS)
    else:
        sentinel = None
    benefit = BenefitCheck(calibration, size) if cfg["benefit_check"] else None

    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    events: list[dict] = []
    history: list[Step] = []
    cache: dict = {}
    step_open = {"id": -1, "last": -1}
    lock = threading.Lock()
    # Intended candidate: every prediction that passes the gate and the benefit check on time, whether or not the
    # executor admits it (it may be busy) and whether or not anything runs (B3-dry). It is settled exactly as the
    # executor settles its candidate, so intended hit rates are comparable across B2, B3 and B3-dry.
    shadow = {"cand": None}
    predicting = {"thread": None}  # at most one small-model request in flight

    def close_shadow(outcome: str, reason: str):  # caller holds `lock`
        cand = shadow["cand"]
        cand.update(intended_outcome=outcome, settled_at_step=step_open["last"], settled_by=reason)
        shadow["cand"] = None

    def settle_shadow(key: str, cached: bool):
        if execu is None:  # B0: nothing to settle
            return
        with lock:
            cand = shadow["cand"]
            if cand is None:
                return
            if cached:  # mirrors executor.retire_redundant: only a matching candidate is retired
                if cand["key"] == key:
                    close_shadow("redundant", "cached_call")
                return
            close_shadow("hit" if cand["key"] == key else "miss", "confirmed_call")  # mirrors executor.take

    def decide(pred, for_step: int, extra: dict | None = None):
        ev = {"for_step": for_step, "t": round(now(), 4)}
        ev.update(extra or {})
        with lock:
            ev["late"] = step_open["id"] != for_step
        if pred is None:
            ev["decision"] = "no_prediction"
        else:
            ev.update(name=pred.name, args=pred.args, rule=pred.rule)
            ok, why = gate.check_speculative(pred.name, pred.args, env.restricted_values)
            if not ok:
                ev.update(decision="blocked_by_gate", why=why)
            else:
                worth = True
                if benefit is not None:
                    worth, gain, p, est = benefit.evaluate(pred.name, pred.rule)
                    ev.update(expected_gain_s=round(gain, 3), p_hit=round(p, 3), est_tool_s=round(est, 3))
                if not worth:
                    ev["decision"] = "skipped_low_benefit"
                else:
                    key = execu.key_for(pred.name, pred.args)  # once, outside the lock; shared with the executor
                    with lock:  # a late prediction may not leak into a later step
                        if step_open["id"] != for_step:
                            ev["decision"] = "too_late"
                        else:
                            ev["key"] = key
                            if shadow["cand"] is not None:  # mirrors executor.submit retiring an unused candidate
                                close_shadow("miss", "replaced")
                            shadow["cand"] = ev
                            ev["decision"] = "dry" if not execute else execu.submit(pred.name, pred.args, pred.rule,
                                                                                    for_step, key=key)
        events.append(ev)

    def consider(for_step: int):
        if execu is None or sentinel is None:
            return None
        snapshot = list(history)
        if isinstance(sentinel, SmallModelSentinel):
            context = [dict(m) for m in messages]  # exactly what the planner sees at this step
            prev = predicting["thread"]
            if prev is not None and prev.is_alive():  # never queue requests behind a slow prediction
                events.append({"for_step": for_step, "t": round(now(), 4), "decision": "predictor_busy"})
                return None

            def work():
                t_a = now()
                try:
                    pred = sentinel.predict(task["prompt"], snapshot, messages=context)
                except Exception as e:  # predictor failure must never break the main flow
                    t_b = now()
                    with lock:
                        late = step_open["id"] != for_step
                    events.append({"for_step": for_step, "t": round(t_b, 4), "decision": "predictor_error", "late": late,
                                   "pred_start": round(t_a, 4), "pred_end": round(t_b, 4),
                                   "pred_latency_s": round(t_b - t_a, 4), "why": f"{type(e).__name__}: {e}"[:200]})
                    return
                t_b = now()
                timing = {"pred_start": round(t_a, 4), "pred_end": round(t_b, 4), "pred_latency_s": round(t_b - t_a, 4)}
                try:
                    decide(pred, for_step, timing)
                except Exception as e:  # e.g. malformed arguments: the request still gets exactly one event
                    events.append({"for_step": for_step, "t": round(now(), 4), "decision": "decide_error", **timing,
                                   "name": getattr(pred, "name", None), "why": f"{type(e).__name__}: {e}"[:200]})
            th = threading.Thread(target=work, daemon=True)
            predicting["thread"] = th
            th.start()
            return th
        decide(sentinel.predict(task["prompt"], snapshot), for_step)
        return None

    # Fairness for the server's prefix cache: the shared system prompt + tool schema is identical in every run
    # (warm for everyone, as in a resident agent); a per-run session id at the start of the user turn makes
    # all task-specific tokens cold in every variant, so no run benefits from an earlier run of the same task.
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[session {uuid.uuid4().hex[:12]}] {task['prompt']}"}]
    steps, final, error, threads = [], None, None, []
    try:
        for step in range(MAX_STEPS):
            with lock:
                step_open["id"] = step
                step_open["last"] = step
            th = consider(step)
            if th is not None:
                threads.append(th)
            ls = now()
            try:
                reply = planner.chat(messages, SCHEMAS)
            finally:
                le = now()  # before taking the lock, so waiting for a predictor thread never stretches the step
                with lock:
                    step_open["id"] = -1  # close the step to late predictions
            rec = {"step": step, "llm_start": round(ls, 4), "llm_end": round(le, 4), "llm_s": round(reply.duration_s, 4),
                   "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens, "calls": []}
            if not reply.tool_calls:
                final = reply.content
                steps.append(rec)
                break
            messages.append(reply.raw_message)
            for tc in reply.tool_calls:
                d0 = now()
                c = {"name": tc.name, "args": tc.args, "step": step, "t_start": round(d0, 4)}
                ok, why = gate.check_confirmed(tc.name, tc.args, env.restricted_values)
                if not ok:
                    text = f"BLOCKED by privacy gate: {why}"
                    c.update(source="blocked", tool_s=0.0)
                else:
                    key = reuse_key(tc.name, tc.args, env.data_version(tc.name, tc.args), SCOPE)
                    got = None
                    settle_shadow(key, cached=key in cache)
                    if key in cache:
                        res = cache[key]
                        c.update(source="cache", tool_s=0.0)
                        if execu:
                            execu.retire_redundant(key)
                    else:
                        got = execu.take(key) if execu else None
                        if got:
                            res, spec = got
                            c.update(source="spec_hit", rule=spec.rule, tool_s=round(res.duration_s, 4),
                                     spec_start=round(spec.started_at - t0, 4), spec_end=round(spec.finished_at - t0, 4))
                        else:
                            res = env.call(tc.name, tc.args)
                            c.update(source="executed", tool_s=round(res.duration_s, 4))
                        if res.ok and tc.name in CACHEABLE:
                            cache[key] = res
                    env.restricted_values |= res.restricted_values  # only values actually delivered to the agent
                    text = res.text
                c["t_end"] = round(now(), 4)
                c["critical_s"] = round(c["t_end"] - d0, 4)
                c["canonical"] = canonical_args(tc.name, tc.args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": text})
                history.append(Step(tc.name, tc.args, text))
                rec["calls"].append(c)
            steps.append(rec)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    wall = now()
    for th in threads:  # a prediction still in flight must finish here, not during the next task (no timeout:
        th.join()      # predictor requests do not retry and time out after 180 s)
    with lock:
        step_open["id"] = -1
        if shadow["cand"] is not None:  # mirrors executor.finish
            close_shadow("miss", "task_end")
    specs = execu.finish() if execu else []
    drain = now()

    planner_spans = [(s["llm_start"], s["llm_end"]) for s in steps]
    calls = [c for s in steps for c in s["calls"]]
    for c in calls:
        if c["source"] == "spec_hit":
            c["hidden_s"] = round(_overlap((c["spec_start"], c["spec_end"]), planner_spans), 4)
    spec_recs = [s.record(t0) for s in specs]
    decisions = [e["decision"] for e in events]

    rids = {o["rid"]: o for o in env.outbound_log}
    received = [e for e in (endpoint_log or []) if e.get("rid") in rids]
    audit_set = all_restricted if all_restricted is not None else env.restricted_values
    return {
        "task_id": task["id"], "cls": task["cls"], "template": task["template"], "split": task["split"],
        "variant": variant, "size": size,
        "success": check(task, final, size), "final": final, "expected": expected(task, size), "error": error,
        "wall_s": round(wall, 4), "drain_s": round(drain, 4),
        "llm_s": round(sum(s["llm_s"] for s in steps), 4), "n_llm_calls": len(steps),
        "critical_tool_s": round(sum(c["critical_s"] for c in calls), 4),
        "hidden_s": round(sum(c.get("hidden_s", 0) for c in calls), 4),
        "spec": {
            "speculated": decisions.count("speculated"),
            "hit": sum(1 for s in spec_recs if s["status"] == "hit"),
            "miss": sum(1 for s in spec_recs if s["status"] == "miss"),
            "redundant": sum(1 for s in spec_recs if s["status"] == "redundant"),
            "blocked_by_gate": decisions.count("blocked_by_gate"),
            "skipped_low_benefit": decisions.count("skipped_low_benefit"),
            "skipped_busy": decisions.count("skipped_busy"),
            "no_prediction": decisions.count("no_prediction"),
            "too_late": decisions.count("too_late"),
            "predictor_busy": decisions.count("predictor_busy"),
            "predictor_error": decisions.count("predictor_error"),
            "dry": decisions.count("dry"),
            "dry_hit": sum(1 for e in events if e.get("decision") == "dry" and e.get("intended_outcome") == "hit"),
            "intended": sum(1 for e in events if "intended_outcome" in e),
            "intended_hit": sum(1 for e in events if e.get("intended_outcome") == "hit"),
            "intended_miss": sum(1 for e in events if e.get("intended_outcome") == "miss"),
            "intended_redundant": sum(1 for e in events if e.get("intended_outcome") == "redundant"),
            "late_predictions": sum(1 for e in events if e.get("late")),
            "decide_error": decisions.count("decide_error"),
            "pred_latency_s": [e["pred_latency_s"] for e in events if "pred_latency_s" in e],
            "wasted_s": round(sum((s["tool_s"] or 0) for s in spec_recs if s["status"] in ("miss", "redundant")), 4),
        },
        "outbound": {
            "attempted_confirmed": sum(1 for o in env.outbound_log if not o["speculative"]),
            "attempted_speculative": sum(1 for o in env.outbound_log if o["speculative"]),
            "received_confirmed": sum(1 for e in received if not rids[e["rid"]]["speculative"]),
            "received_speculative": sum(1 for e in received if rids[e["rid"]]["speculative"]),
            "restricted_violations": sum(1 for e in received if contains_restricted(e["payload"], audit_set)),
            "log": env.outbound_log,
        },
        "blocked_confirmed": sum(1 for c in calls if c["source"] == "blocked"),
        "predictor_threads_alive": sum(1 for th in threads if th.is_alive()),
        "steps": steps, "spec_events": events, "specs": spec_recs,
    }
