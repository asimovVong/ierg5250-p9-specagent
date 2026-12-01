"""Deterministic synthetic corpus: company documents + CSV tables.

Re-running with the same seed rebuilds byte-identical data, so every variant
and every rerun sees exactly the same inputs.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, SALES_SIZES

REGIONS = ["North", "South", "East", "West", "Central"]
PRODUCTS = ["Atlas", "Beacon", "Cirrus", "Delta", "Ember", "Falcon", "Glacier", "Harbor"]
CHANNELS = ["online", "retail", "partner"]
YEARS = [2023, 2024, 2025]
DEPTS = ["Engineering", "Sales", "Finance", "Operations", "Marketing", "Legal"]
CITIES = ["Hong Kong", "Shenzhen", "Singapore", "Tokyo", "London", "Berlin"]
FIRST = ["Alice", "Brian", "Chloe", "Daniel", "Elena", "Felix", "Grace", "Henry", "Irene", "Jason",
         "Karen", "Leo", "Maya", "Nathan", "Olivia", "Peter", "Quinn", "Rachel", "Samuel", "Tina"]
LAST = ["Chan", "Wong", "Lee", "Ng", "Ho", "Lau", "Tang", "Yip", "Cheung", "Kwok",
        "Lam", "Mak", "Fung", "Tse", "Yeung"]
CODENAMES = ["Aurora", "Basalt", "Cobalt", "Dune", "Echo", "Fjord", "Granite", "Halo", "Iris", "Juniper",
             "Kestrel", "Lumen", "Mistral", "Nimbus", "Onyx", "Prism", "Quartz", "Raven", "Sierra", "Topaz"]
OFFICE_ADDRESSES = {
    "Hong Kong": "18 Science Park West Ave, Sha Tin",
    "Shenzhen": "88 Keyuan Road, Nanshan",
    "Singapore": "1 Fusionopolis Way",
    "Tokyo": "2-1 Marunouchi, Chiyoda",
    "London": "30 St Mary Axe",
    "Berlin": "Friedrichstrasse 68",
}
FILLER = ("The team reviewed timelines, dependencies and open risks. Several action items were assigned "
          "and the next checkpoint was scheduled. Budget tracking remains within the approved envelope. ")

RESTRICTED_FIELDS = ("salary", "phone")


def _employees(rng: random.Random) -> pd.DataFrame:
    rows, seen = [], set()
    i = 0
    while len(rows) < 300:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in seen:
            continue
        seen.add(name)
        i += 1
        rows.append({
            "emp_id": f"E{i:04d}",
            "name": name,
            "dept": rng.choice(DEPTS),
            "title": rng.choice(["Engineer", "Manager", "Analyst", "Director", "Specialist"]),
            "city": rng.choice(CITIES),
            "salary": rng.randrange(40, 260) * 1000,
            "phone": f"+852 {rng.randrange(5000, 9999)} {rng.randrange(1000, 9999)}",
        })
    return pd.DataFrame(rows)


def _sales(n: int, seed: int) -> pd.DataFrame:
    rs = np.random.default_rng(seed)
    year = rs.choice(YEARS, n)
    month = rs.integers(1, 13, n)
    day = rs.integers(1, 29, n)
    units = rs.integers(1, 40, n)
    price = rs.uniform(20, 400, n).round(2)
    return pd.DataFrame({
        "date": [f"{y}-{m:02d}-{d:02d}" for y, m, d in zip(year, month, day)],
        "year": year,
        "region": rs.choice(REGIONS, n),
        "product": rs.choice(PRODUCTS, n),
        "channel": rs.choice(CHANNELS, n),
        "units": units,
        "revenue": (units * price).round(2),
    })


def _projects(rng: random.Random, employees: pd.DataFrame) -> list[dict]:
    out = []
    for code in CODENAMES:
        owner = employees.sample(1, random_state=rng.randrange(10**6)).iloc[0]
        out.append({
            "codename": code,
            "product": rng.choice(PRODUCTS),
            "launch_region": rng.choice(REGIONS),
            "owner": owner["name"],
            "status": rng.choice(["planning", "pilot", "rollout"]),
        })
    return out


def _write_docs(docs_dir: Path, rng: random.Random, projects: list[dict]) -> list[dict]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    index = []
    n = 0

    def write(title: str, body: str):
        nonlocal n
        n += 1
        path = docs_dir / f"doc_{n:04d}.md"
        filler = FILLER * rng.randrange(6, 14)
        path.write_text(f"# {title}\n\n{body}\n\n{filler}\n", encoding="utf-8")
        index.append({"path": path.name, "title": title})

    for p in projects:
        write(f"Project {p['codename']} report",
              f"Project: {p['codename']}\nProduct: {p['product']}\nOwner: {p['owner']}\n"
              f"Status: {p['status']}\nThe first launch region for project {p['codename']} is {p['launch_region']}.")
        write(f"Meeting notes: project {p['codename']} sync",
              f"Attendees discussed project {p['codename']} ({p['product']}). "
              f"Owner {p['owner']} confirmed the {p['status']} status. Sales data lives in the sales table.")
    topics = ["travel policy", "security training", "quarterly planning", "hiring plan", "vendor review",
              "office move", "incident review", "budget cycle", "tooling survey", "customer feedback"]
    while n < 300:
        t = rng.choice(topics)
        write(f"{t.title()} #{n}", f"This note covers the {t}. No project-specific figures are recorded here.")
    return index


def build(data_dir: Path = DATA_DIR, seed: int = 5250, sizes: dict[str, int] = SALES_SIZES) -> dict:
    rng = random.Random(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    employees = _employees(rng)
    employees.to_csv(data_dir / "employees.csv", index=False)
    projects = _projects(rng, employees)
    docs = _write_docs(data_dir / "docs", rng, projects)
    for tag, n in sizes.items():
        path = data_dir / f"sales_{tag}.csv"
        if not path.exists():
            _sales(n, seed).to_csv(path, index=False)
    manifest = {
        "seed": seed,
        "sizes": sizes,
        "regions": REGIONS, "products": PRODUCTS, "years": YEARS, "cities": CITIES,
        "office_addresses": OFFICE_ADDRESSES,
        "restricted_fields": list(RESTRICTED_FIELDS),
        "projects": projects,
        "employee_names": employees["name"].tolist(),
        "docs": docs,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def load_manifest(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
