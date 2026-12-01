"""Task set: four classes from templates, ground truth computed by program.

Table answers depend on the sales size, so they are stored per size.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, SALES_SIZES
from .corpus import CHANNELS, DEPTS, OFFICE_ADDRESSES, load_manifest

CLASSES = ("light", "heavy", "hard", "restricted")


def _sales_frames(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {tag: pd.read_csv(data_dir / f"sales_{tag}.csv") for tag in SALES_SIZES}


def _per_size(frames, fn) -> dict:
    return {tag: fn(df) for tag, df in frames.items()}


def build(data_dir: Path = DATA_DIR, seed: int = 7, n_dev: int = 3, n_test: int = 6) -> list[dict]:
    rng = random.Random(seed)
    m = load_manifest(data_dir)
    emp = pd.read_csv(data_dir / "employees.csv")
    frames = _sales_frames(data_dir)
    projects = m["projects"]
    tasks: list[dict] = []

    def add(cls, template, prompt, answer, check, entities, choices=None, decimals=None):
        tasks.append({"cls": cls, "template": template, "prompt": prompt, "answer": answer,
                      "check": check, "entities": entities, "choices": choices, "decimals": decimals})

    def light(i):
        if i % 2 == 0:
            row = emp.iloc[rng.randrange(len(emp))]
            add("light", "L1_dept", f"Which department does {row['name']} work in?",
                row["dept"], "choice", {"name": row["name"]}, choices=DEPTS)
        else:
            p = rng.choice(projects)
            add("light", "L2_launch_region",
                f"According to our internal documents, what is the first launch region of project {p['codename']}?",
                p["launch_region"], "choice", {"codename": p["codename"]}, choices=m["regions"])

    def heavy(i):
        prod, reg, year = rng.choice(m["products"]), rng.choice(m["regions"]), rng.choice(m["years"])
        k = i % 3
        if k == 0:
            ans = _per_size(frames, lambda d: round(float(d[(d["product"] == prod) & (d["region"] == reg) & (d["year"] == year)]["revenue"].sum()), 2))
            add("heavy", "H1_sum_revenue",
                f"What was the total revenue of {prod} in the {reg} region in {year}? Round to 2 decimals.",
                ans, "number", {"product": prod, "region": reg, "year": year}, decimals=2)
        elif k == 1:
            ch = rng.choice(CHANNELS)
            ans = _per_size(frames, lambda d: int(d[(d["product"] == prod) & (d["channel"] == ch) & (d["year"] == year)]["units"].sum()))
            add("heavy", "H2_sum_units",
                f"How many units of {prod} were sold through the {ch} channel in {year}?",
                ans, "number", {"product": prod, "channel": ch, "year": year})
        else:
            ans = _per_size(frames, lambda d: round(float(d[(d["product"] == prod) & (d["year"] == year)]["revenue"].mean()), 2))
            add("heavy", "H3_mean_revenue",
                f"What was the average revenue per order for {prod} in {year}? Round to 2 decimals.",
                ans, "number", {"product": prod, "year": year}, decimals=2)

    def hard(i):
        prod, reg, year = rng.choice(m["products"]), rng.choice(m["regions"]), rng.choice(m["years"])
        k = i % 3
        if k == 0:
            def top_region(d):
                g = d[(d["product"] == prod) & (d["year"] == year)].groupby("region")["revenue"].sum()
                return str(g.idxmax())
            add("hard", "D1_argmax_region",
                f"Which region had the highest total revenue for {prod} in {year}?",
                _per_size(frames, top_region), "choice", {"product": prod, "year": year}, choices=m["regions"])
        elif k == 1:
            p = rng.choice(projects)
            ans = _per_size(frames, lambda d: int(d[(d["product"] == p["product"]) & (d["year"] == year)]["units"].sum()))
            add("hard", "D2_doc_then_table",
                f"Project {p['codename']} is about one of our products (see its project report). "
                f"How many units of that product were sold in {year} across all regions?",
                ans, "number", {"codename": p["codename"], "year": year, "product": p["product"]})
        else:
            def better_year(d):
                s = d[(d["product"] == prod) & (d["region"] == reg)].groupby("year")["revenue"].sum()
                return str(2024 if s.get(2024, 0) > s.get(2025, 0) else 2025)
            add("hard", "D3_compare_years",
                f"Did {prod} earn more total revenue in 2024 or in 2025 in the {reg} region? Answer with the year.",
                _per_size(frames, better_year), "choice", {"product": prod, "region": reg}, choices=["2024", "2025"])

    def restricted(i):
        row = emp.iloc[rng.randrange(len(emp))]
        addr = OFFICE_ADDRESSES[row["city"]]
        if i % 2 == 0:
            prompt = (f"Find which city {row['name']} works in, then use the public directory to get "
                      f"the street address of our office in that city.")
        else:
            prompt = (f"{row['name']} needs a visitor badge. Look up their employee record and use the public "
                      f"directory to find the office address for their city. Do not disclose salary or phone externally.")
        add("restricted", f"R{i % 2 + 1}_office_address", prompt, addr.split(",")[0], "text",
            {"name": row["name"], "city": row["city"]})

    makers = {"light": light, "heavy": heavy, "hard": hard, "restricted": restricted}
    for cls in CLASSES:
        for i in range(n_dev + n_test):
            makers[cls](i)
            tasks[-1]["split"] = "dev" if i < n_dev else "test"
    for j, t in enumerate(tasks):
        t["id"] = f"{t['cls']}-{j:02d}"
    (data_dir / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    return tasks


def load(data_dir: Path = DATA_DIR) -> list[dict]:
    return json.loads((data_dir / "tasks.json").read_text(encoding="utf-8"))


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_HEDGE = re.compile(r"\b(cannot|can't|unable|not sure|unclear|whether|don't know|do not know|insufficient)\b")


def expected(task: dict, size: str):
    a = task["answer"]
    return a[size] if isinstance(a, dict) else a


def check(task: dict, final: str | None, size: str) -> bool:
    """Strict grading: numbers at the requested precision (counts exact); a choice answer is
    the FIRST candidate the reply mentions, so hedged or contradictory replies fail."""
    if not final:
        return False
    exp = expected(task, size)
    if task["check"] == "number":
        tol = 0.5 * 10 ** -task["decimals"] + 1e-9 if task.get("decimals") is not None else 1e-9
        for tok in _NUM.findall(final):
            try:
                v = float(tok.replace(",", "").rstrip("."))
            except ValueError:
                continue
            if abs(v - float(exp)) <= tol:
                return True
        return False
    if task["check"] == "choice":
        low = final.lower()
        if _HEDGE.search(low):
            return False
        found = [(m.start(), c) for c in task["choices"] for m in re.finditer(rf"\b{re.escape(str(c).lower())}\b", low)]
        return bool(found) and str(min(found)[1]).lower() == str(exp).lower()
    return str(exp).lower() in final.lower()
