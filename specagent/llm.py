"""OpenAI-compatible client for the local LM Studio server, with timing."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from openai import OpenAI

from .config import LLM_BASE_URL

_THINK = re.compile(r"<think>.*?</think>", re.S)
_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_BARE_CALL = re.compile(r"^\s*([a-z_]+)\s*\(?\s*(\{.*\})\s*\)?\s*$", re.S)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    raw_args: str


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall]
    duration_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_message: dict = field(default_factory=dict)


class LLM:
    def __init__(self, model: str, base_url: str = LLM_BASE_URL, max_tokens: int = 400, max_retries: int = 2):
        self.client = OpenAI(base_url=base_url, api_key="lm-studio", timeout=180, max_retries=max_retries)
        self.model = model
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        t0 = time.perf_counter()
        kw = {"tools": tools} if tools else {}
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                seed=0, max_tokens=self.max_tokens, **kw)
        dt = time.perf_counter() - t0
        msg = r.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(tc.id or f"call_{len(calls)}", tc.function.name,
                                  args if isinstance(args, dict) else {}, json.dumps(args)))
        content = _THINK.sub("", msg.content or "").strip()
        if not calls and "<tool_call>" in content:  # server returned Qwen's raw tool-call tags
            for i, blob in enumerate(_TOOL_TAG.findall(content)):
                try:
                    obj = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                args = obj.get("arguments") or {}
                calls.append(ToolCall(f"call_{i}", obj.get("name", ""), args if isinstance(args, dict) else {},
                                      json.dumps(args)))
            content = _TOOL_TAG.sub("", content).replace("<tool_call>", "").strip()
        if not calls and tools:  # lenient: a reply that is only `tool_name\n{json args}`
            m = _BARE_CALL.match(content)
            names = {t["function"]["name"] for t in tools}
            if m and m.group(1) in names:
                try:
                    args = json.loads(m.group(2))
                    calls.append(ToolCall("call_0", m.group(1), args if isinstance(args, dict) else {}, m.group(2)))
                    content = ""
                except json.JSONDecodeError:
                    pass
        raw = {"role": "assistant", "content": content}
        if calls:
            raw["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.raw_args or "{}"}} for c in calls]
        u = r.usage
        return LLMReply(content, calls, dt, getattr(u, "prompt_tokens", 0) or 0,
                        getattr(u, "completion_tokens", 0) or 0, raw)
