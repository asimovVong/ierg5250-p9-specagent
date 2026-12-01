"""mlx_lm.server with one change: store the prompt cache BEFORE signalling the response as complete.

Stock mlx-lm (0.32.2) puts the end-of-response marker on the queue and only then inserts the request's KV cache
into the prefix cache, on the same single generation thread. A request that arrives right after the previous
one (an agent step whose tool result was ready early, i.e. a speculative hit) waits for that bookkeeping. Here
the two statements are swapped at load time (the installed package is not modified), so the bookkeeping is
charged to the step that produced it, whether or not a tool wait follows.

  .venv_server/bin/python scripts/serve_insert_first.py --model <dir> --port 8080 [same args as mlx_lm.server]
"""
import importlib.util
import sys

import mlx_lm  # noqa: F401  (package context for the relative imports in server.py)

path = importlib.util.find_spec("mlx_lm.server").origin
src = open(path).read()
single_old = """            rqueue.put(None)

            # Save the KV cache again
            self.prompt_cache.insert_cache(
                self.model_provider.model_key, cache_key, cache
            )
"""
single_new = """            # Save the KV cache again (before signalling completion)
            self.prompt_cache.insert_cache(
                self.model_provider.model_key, cache_key, cache
            )

            rqueue.put(None)
"""
batch_old = """                        if r.finish_reason is not None:
                            result["rqueue"].put(None)
                            self.prompt_cache.insert_cache(
                                current_model_key,
                                r.all_tokens[:],
                                r.prompt_cache,
                                cache_type="assistant",
                            )
"""
batch_new = """                        if r.finish_reason is not None:
                            self.prompt_cache.insert_cache(
                                current_model_key,
                                r.all_tokens[:],
                                r.prompt_cache,
                                cache_type="assistant",
                            )
                            result["rqueue"].put(None)
"""
for old, new in ((single_old, single_new), (batch_old, batch_new)):
    if src.count(old) != 1:
        raise SystemExit(f"mlx_lm.server source changed; patch site not found exactly once in {path}")
    src = src.replace(old, new)
spec = importlib.util.spec_from_loader("mlx_lm.server", loader=None, origin=path)
mod = importlib.util.module_from_spec(spec)
mod.__file__, mod.__package__ = path, "mlx_lm"
sys.modules["mlx_lm.server"] = mod
exec(compile(src, path, "exec"), mod.__dict__)
print("mlx_lm.server: prompt cache stored before response completion (insert-first patch)", flush=True)
mod.main()
