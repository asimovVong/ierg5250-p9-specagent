"""Build the synthetic corpus and task set (idempotent, seeded)."""
import time

import _path  # noqa: F401
from specagent import corpus, tasks
from specagent.config import DATA_DIR, SALES_SIZES
from specagent.tools import ToolEnv

if __name__ == "__main__":
    t = time.time()
    m = corpus.build()
    print(f"corpus: {len(m['docs'])} docs, {len(m['employee_names'])} employees, sizes {SALES_SIZES} ({time.time() - t:.1f}s)")
    ts = tasks.build()
    by = {}
    for x in ts:
        by.setdefault((x["cls"], x["split"]), 0)
        by[(x["cls"], x["split"])] += 1
    print("tasks:", by)
    for size in SALES_SIZES:
        env = ToolEnv(size)
        r = env.call("query_table", {"table": "sales", "metric": "sum", "column": "revenue",
                                     "filters": {"product": "Atlas", "year": 2024}})
        print(f"query_table on {size}: {r.duration_s:.3f}s -> {r.text[:80]}")
    print("data dir:", DATA_DIR)
