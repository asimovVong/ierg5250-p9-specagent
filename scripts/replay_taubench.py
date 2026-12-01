"""Bridge A: next-tool-call prediction on public tau-bench trajectories (Hit@1, SWYR protocol).

For every tool call in a trajectory, the trajectory is truncated just before that call and a local model,
given the same system policy, tool schemas and conversation, acts as the agent; its first tool call is the
prediction. Hit@1 = tool name and the full parsed argument dict both equal the recorded call
(Speculate While You Reason, arXiv 2607.25816, sec. 2.1/4.1). We also log the model's latency, which on this
laptop is the on-device stand-in for the planner's decode window W (bridge B).

Tool schemas are read statically from tau-bench's tool files (ast, no import), so no downloaded code runs.

  replay_taubench.py --data <tau-bench data dir> --domain airline --label qwen3-8b --url http://127.0.0.1:8080/v1
"""
import argparse
import ast
import json
import time
from pathlib import Path

from openai import OpenAI

# Read-only tools that do real I/O; calculate/think are pure computation (nothing to hide); the rest change state.
READ_IO = {
    "airline": {"get_user_details", "get_reservation_details", "search_direct_flight", "search_onestop_flight",
                "list_all_airports"},
    "retail": {"find_user_id_by_email", "find_user_id_by_name_zip", "get_user_details", "get_order_details",
               "get_product_details", "list_all_product_types"},
}
PURE = {"calculate", "think"}


def tool_schemas(tools_dir: Path) -> list[dict]:
    out = []
    for f in sorted(tools_dir.glob("*.py")):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_info":
                ret = next(n for n in ast.walk(node) if isinstance(n, ast.Return))
                out.append(ast.literal_eval(ret.value))
    return out


def gate_class(domain: str, name: str) -> str:
    if name in READ_IO[domain]:
        return "read_io"
    if name in PURE:
        return "pure"
    return "side_effect"


def clean(m: dict) -> dict:
    m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}
    if m.get("content") is None:
        m["content"] = ""
    if m["role"] != "tool":
        m.pop("name", None)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--domain", required=True, choices=["airline", "retail"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N trajectories only (smoke test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    data = Path(a.data)
    tools = tool_schemas(data / "tools" / a.domain)
    trajs = [t for t in json.load(open(data / "trajectories" / f"gpt-4o-{a.domain}.json")) if t["trial"] == a.trial]
    trajs.sort(key=lambda t: t["task_id"])
    if a.limit:
        trajs = trajs[: a.limit]
    client = OpenAI(base_url=a.url, api_key="local", timeout=300)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["task_id"], r["msg_idx"]) for r in map(json.loads, out.read_text().splitlines())}
    n_tools = len(tools)
    with out.open("a") as f:
        for t in trajs:
            traj = t["traj"]
            for i, m in enumerate(traj):
                if m["role"] != "assistant" or not m.get("tool_calls") or (t["task_id"], i) in done:
                    continue
                gold = m["tool_calls"][0]["function"]
                gold_args = json.loads(gold["arguments"] or "{}")
                ctx = [clean(x) for x in traj[:i]]
                t0 = time.perf_counter()
                err, pred_name, pred_args, content, usage = None, None, None, "", None
                try:
                    r = client.chat.completions.create(model="default_model", messages=ctx, tools=tools, temperature=0,
                                                       seed=0, max_tokens=a.max_tokens)
                    msg = r.choices[0].message
                    usage = r.usage
                    content = msg.content or ""
                    if msg.tool_calls:
                        pred_name = msg.tool_calls[0].function.name
                        raw = msg.tool_calls[0].function.arguments
                        try:
                            pred_args = json.loads(raw) if isinstance(raw, str) else raw
                        except json.JSONDecodeError:
                            pred_args = {"__unparsed__": raw}
                except Exception as e:  # keep going; a failed request counts as no prediction
                    err = f"{type(e).__name__}: {e}"[:300]
                dt = time.perf_counter() - t0
                rec = {"domain": a.domain, "label": a.label, "task_id": t["task_id"], "trial": a.trial, "msg_idx": i,
                       "call_idx": sum(1 for x in traj[:i] if x.get("tool_calls")), "n_ctx_msgs": len(ctx),
                       "gold_name": gold["name"], "gold_args": gold_args, "gold_class": gate_class(a.domain, gold["name"]),
                       "pred_name": pred_name, "pred_args": pred_args, "pred_content": content[:300],
                       "hit_exact": pred_name == gold["name"] and pred_args == gold_args,
                       "hit_name": pred_name == gold["name"], "latency_s": round(dt, 4),
                       "prompt_tokens": getattr(usage, "prompt_tokens", None),
                       "completion_tokens": getattr(usage, "completion_tokens", None),
                       "error": err, "task_reward": t.get("reward"), "n_tools": n_tools}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print("done ->", out)


if __name__ == "__main__":
    main()
