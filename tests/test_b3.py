"""B3 threading and B3-dry scoring, with a scripted planner and a fake small-model predictor."""
import time

import _path  # noqa: F401
from specagent import agent
from specagent import tasks as T
from specagent.llm import LLMReply, ToolCall
from specagent.sentinel import Prediction

TASK = next(t for t in T.load() if t["id"] == "light-00")  # "Which department does Jason Lau work in?"
CALL = {"name": "Jason Lau"}
CALIBRATION = {"p_hit": {"small_model": 1.0}, "tool_s": {"S": {"lookup_employee": 1.0}}}


class ScriptedPlanner:
    """Step 0 looks the employee up, step 1 answers."""

    def chat(self, messages, tools=None):
        time.sleep(0.05)
        if not any(m.get("role") == "tool" for m in messages):
            tc = ToolCall("call_0", "lookup_employee", dict(CALL), "")
            raw = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "lookup_employee", "arguments": "{}"}}]}
            return LLMReply("", [tc], 0.05, raw_message=raw)
        return LLMReply("Jason Lau works in Finance.", [], 0.05, raw_message={"role": "assistant", "content": "x"})


def fake_predictor(delay_s, args):
    class FakeSmallModel:
        def __init__(self, model, **kw):
            pass

        def predict(self, prompt, history, messages=None):
            time.sleep(delay_s)
            return Prediction("lookup_employee", dict(args), "small_model")
    return FakeSmallModel


def run(monkeypatch, variant, delay_s, args=CALL):
    monkeypatch.setattr(agent, "SmallModelSentinel", fake_predictor(delay_s, args))
    return agent.run_task(TASK, variant, "S", planner=ScriptedPlanner(), manifest={}, calibration=CALIBRATION)


def test_dry_run_scores_hit_without_executing(monkeypatch):
    r = run(monkeypatch, "B3-dry", 0.0)
    assert r["success"]
    # step 0's guess matches the lookup; step 1 ends with an answer, so its guess is a miss
    assert r["spec"]["dry"] == 2 and r["spec"]["dry_hit"] == 1 and r["spec"]["intended_miss"] == 1
    assert r["specs"] == []  # nothing was executed speculatively
    assert r["steps"][0]["calls"][0]["source"] == "executed"


def test_dry_run_scores_miss(monkeypatch):
    r = run(monkeypatch, "B3-dry", 0.0, {"name": "Someone Else"})
    assert r["spec"]["dry"] == 2 and r["spec"]["intended_miss"] == 2 and r["spec"]["dry_hit"] == 0


def test_executed_prediction_is_reused(monkeypatch):
    r = run(monkeypatch, "B3", 0.0)
    assert r["spec"]["hit"] == 1
    assert r["steps"][0]["calls"][0]["source"] == "spec_hit"
    assert all("pred_latency_s" in e for e in r["spec_events"] if e["decision"] == "speculated")


def test_late_prediction_never_crosses_a_step_or_the_task(monkeypatch):
    r = run(monkeypatch, "B3", 0.3)  # slower than a planner step
    assert r["spec"]["too_late"] == 1 and r["spec"]["hit"] == 0 and r["specs"] == []
    assert r["spec"]["predictor_busy"] == 1  # step 1 did not queue a second request behind the slow one
    assert r["predictor_threads_alive"] == 0  # joined before the task returned
    assert r["drain_s"] >= 0.3


class CachedThenNewPlanner:
    """Step 0 looks up X; step 1 repeats X (served from cache) and then looks up Y in the same reply."""

    def chat(self, messages, tools=None):
        time.sleep(0.05)
        n_tool = sum(1 for m in messages if m.get("role") == "tool")
        if n_tool == 0:
            calls = [ToolCall("c0", "lookup_employee", dict(CALL), "")]
        elif n_tool == 1:
            calls = [ToolCall("c1", "lookup_employee", dict(CALL), ""), ToolCall("c2", "lookup_employee", {"name": "Henry Yeung"}, "")]
        else:
            return LLMReply("Finance.", [], 0.05, raw_message={"role": "assistant", "content": "Finance."})
        raw = {"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": "{}"}} for c in calls]}
        return LLMReply("", calls, 0.05, raw_message=raw)


def test_b3_and_dry_settle_candidates_identically(monkeypatch):
    """A cached call before the predicted one must not settle the candidate (as in executor.take/retire)."""
    out = {}
    for variant in ("B3", "B3-dry"):
        class Predictor:  # must be a class: the agent checks isinstance(sentinel, SmallModelSentinel)
            def __init__(self, model, **kw):
                pass

            def predict(self, prompt, history, messages=None):
                return Prediction("lookup_employee", {"name": "Henry Yeung"} if history else dict(CALL), "small_model")
        monkeypatch.setattr(agent, "SmallModelSentinel", Predictor)
        r = agent.run_task(TASK, variant, "S", planner=CachedThenNewPlanner(), manifest={}, calibration=CALIBRATION)
        out[variant] = [e.get("intended_outcome") for e in r["spec_events"] if "intended_outcome" in e]
        if variant == "B3":
            assert r["spec"]["hit"] == 2 and r["steps"][1]["calls"][1]["source"] == "spec_hit"
    assert out["B3"] == out["B3-dry"] == ["hit", "hit", "miss"]
