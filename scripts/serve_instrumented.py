"""Stock mlx_lm.server with timing probes, to see what the generation thread does after a response.

Each probe appends one JSON line {t0, t1, ev, thread} (wall-clock seconds) to --probe-log for:
BatchGenerator.next / insert_segments / extract_cache / remove, LRUPromptCache.insert_cache / fetch_nearest_cache,
and the moment the end-of-response marker (None) is put on a response queue. Nothing else changes.

  .venv_server/bin/python scripts/serve_instrumented.py --probe-log <file.jsonl> --model <dir> --port 8080 [...]
"""
import functools
import importlib.util
import json
import queue
import sys
import threading
import time

import mlx_lm  # noqa: F401

G = importlib.import_module("mlx_lm.generate")  # `from mlx_lm import generate` is the function, not the module
C = importlib.import_module("mlx_lm.models.cache")

args = sys.argv[1:]
i = args.index("--probe-log")
LOG = open(args[i + 1], "a", buffering=1)
del args[i:i + 2]
sys.argv = [sys.argv[0]] + args
lock = threading.Lock()


def emit(ev, t0, t1):
    with lock:
        LOG.write(json.dumps({"t0": t0, "t1": t1, "ev": ev, "thread": threading.current_thread().name}) + "\n")


def probe(cls, name):
    fn = getattr(cls, name)

    @functools.wraps(fn)
    def wrapper(*a, **k):
        t0 = time.time()
        try:
            return fn(*a, **k)
        finally:
            emit(f"{cls.__name__}.{name}", t0, time.time())
    setattr(cls, name, wrapper)


for n in ("next", "insert_segments", "extract_cache", "remove"):
    if hasattr(G.BatchGenerator, n):
        probe(G.BatchGenerator, n)
for n in ("insert_cache", "fetch_nearest_cache"):
    probe(C.LRUPromptCache, n)


class ProbedQueue(queue.Queue):
    def put(self, item, *a, **k):
        if item is None:
            t = time.time()
            emit("response_end_marker", t, t)
        return super().put(item, *a, **k)


path = importlib.util.find_spec("mlx_lm.server").origin
spec = importlib.util.spec_from_loader("mlx_lm.server", loader=None, origin=path)
mod = importlib.util.module_from_spec(spec)
mod.__file__, mod.__package__ = path, "mlx_lm"
sys.modules["mlx_lm.server"] = mod
exec(compile(open(path).read(), path, "exec"), mod.__dict__)
mod.Queue = ProbedQueue  # response queues are created as Queue() inside the module
print("mlx_lm.server with timing probes ->", LOG.name, flush=True)
mod.main()
