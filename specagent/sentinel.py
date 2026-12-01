"""Opportunity sentinels: predict the next tool call from what the agent already sees.

RuleSentinel uses the task text, the last tool result and the local data catalog.
SmallModelSentinel asks a small local model. Neither may grant permission; every
prediction still goes through the gate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import BENEFIT_THRESHOLD_S, DEFAULT_P_HIT, PREDICTOR_URL, SPEC_OVERHEAD_S
from .llm import LLM


@dataclass
class Step:
    name: str
    args: dict
    result: str


@dataclass
class Prediction:
    name: str
    args: dict
    rule: str


def _table_tool(q: dict) -> str:
    return "group_table" if q.get("group_by") else "query_table"


class RuleSentinel:
    def __init__(self, manifest: dict):
        self.m = manifest

    def _find(self, text: str, options) -> list:
        low = text.lower()
        return [o for o in options if re.search(rf"\b{re.escape(str(o).lower())}\b", low)]

    def _table_query(self, prompt: str) -> dict | None:
        low = prompt.lower()
        products = self._find(prompt, self.m["products"])
        regions = self._find(prompt, self.m["regions"])
        years = [int(y) for y in self._find(prompt, self.m["years"])]
        channels = self._find(prompt, ["online", "retail", "partner"])
        if not (products or regions or years) or not re.search(r"revenue|units|sold|sales|orders", low):
            return None
        if "average" in low or "mean" in low:
            metric, column = "mean", "revenue"
        elif "units" in low:
            metric, column = "sum", "units"
        elif "how many orders" in low:
            metric, column = "count", "revenue"
        else:
            metric, column = "sum", "revenue"
        q = {"table": "sales", "metric": metric, "column": column, "filters": {}}
        m = re.search(r"which (region|product|channel)", low)
        if m:
            q["group_by"] = m.group(1)
        elif len(years) >= 2 and re.search(r"\bor\b", low):  # "2024 or 2025?" -> compare years
            q["group_by"] = "year"
            years = []
        if products:
            q["filters"]["product"] = products[0]
        if regions and q.get("group_by") != "region":
            q["filters"]["region"] = regions[0]
        if channels:
            q["filters"]["channel"] = channels[0]
        if years:
            q["filters"]["year"] = min(years)
        return q

    def predict(self, prompt: str, history: list[Step]) -> Prediction | None:
        last = history[-1] if history else None
        if last is None or last.name == "list_tables":
            q = self._table_query(prompt)
            if q and "project" not in prompt.lower():
                return Prediction(_table_tool(q), q, "R_task_to_query")
            names = self._find(prompt, self.m["employee_names"])
            if names:
                return Prediction("lookup_employee", {"name": names[0]}, "R_task_to_lookup")
            codes = self._find(prompt, [p["codename"] for p in self.m["projects"]])
            if codes:
                return Prediction("search_docs", {"query": f"project {codes[0]}"}, "R_task_to_search")
            return None
        if last.name == "search_docs":
            try:
                hits = json.loads(last.result)
                return Prediction("read_doc", {"path": hits[0]["path"]}, "R_search_to_read") if hits else None
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                return None
        if last.name == "read_doc":
            m = re.search(r"Product:\s*(\w+)", last.result)
            if m and re.search(r"units|revenue|sold", prompt.lower()):
                q = self._table_query(prompt.replace("that product", m.group(1))) or {}
                if q:
                    q["filters"]["product"] = m.group(1)
                    return Prediction(_table_tool(q), q, "R_doc_to_query")
            return None
        if last.name == "lookup_employee":
            try:
                city = json.loads(last.result).get("city")
            except (json.JSONDecodeError, AttributeError):
                city = None
            if city:
                return Prediction("public_directory_search", {"query": f"{city} office address"}, "R_lookup_to_directory")
            return None
        if last.name in ("query_table", "group_table"):
            years = [int(y) for y in self._find(prompt, self.m["years"])]
            done = (last.args.get("filters") or {}).get("year")
            rest = [y for y in years if str(y) != str(done)]
            if done is not None and rest:
                q = json.loads(json.dumps(last.args))
                q["filters"]["year"] = rest[0]
                return Prediction(last.name, q, "R_query_next_year")
        return None


SMALL_SYSTEM = ("You predict the NEXT tool call a data assistant will make. Reply with ONLY one JSON object: "
                "{\"name\": <tool name>, \"arguments\": {...}} or {\"name\": \"none\"}. /no_think")
TOOL_SIGS = ("search_docs(query) | read_doc(path) | list_tables() | "
             "query_table(table='sales', filters={col: value}, metric in sum/mean/count/max/min, column in units/revenue) | "
             "group_table(same args + group_by in region/product/channel/year) | "
             "lookup_employee(name) | public_directory_search(query) | write_note(title, content)")


class SmallModelSentinel:
    def __init__(self, model: str):
        self.llm = LLM(model, base_url=PREDICTOR_URL, max_tokens=160)
        self.last_latency_s = 0.0

    def predict(self, prompt: str, history: list[Step]) -> Prediction | None:
        hist = "\n".join(f"- {s.name}({json.dumps(s.args)}) -> {s.result[:300]}" for s in history[-3:]) or "(none yet)"
        user = f"Task: {prompt}\nTools: {TOOL_SIGS}\nCalls so far:\n{hist}\nNext call JSON:"
        r = self.llm.chat([{"role": "system", "content": SMALL_SYSTEM}, {"role": "user", "content": user}])
        self.last_latency_s = r.duration_s
        m = re.search(r"\{.*\}", r.content, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        name = obj.get("name")
        if not name or name == "none":
            return None
        args = obj.get("arguments") or {}
        return Prediction(name, args if isinstance(args, dict) else {}, "small_model")


class BenefitCheck:
    """B2: speculate only if p_hit(rule) * est_tool_s(tool) - overhead clears the threshold."""

    def __init__(self, calibration: dict, size: str):
        self.p_hit = calibration.get("p_hit", {})
        self.tool_s = calibration.get("tool_s", {}).get(size, {})

    def evaluate(self, name: str, rule: str) -> tuple[bool, float, float, float]:
        p = self.p_hit.get(rule, DEFAULT_P_HIT)
        est = self.tool_s.get(name, 0.05)
        gain = p * est - SPEC_OVERHEAD_S
        return gain >= BENEFIT_THRESHOLD_S, gain, p, est
