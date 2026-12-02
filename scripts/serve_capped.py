"""Stock mlx_lm.server with MLX's buffer cache capped, so a second server can share the GPU with the planner.

MLX keeps freed buffers for reuse up to its memory limit; two servers doing that on one 24 GB Mac ran Metal out of
memory on long tau-bench conversations. Everything else is unchanged.

  .venv_server/bin/python scripts/serve_capped.py --cache-gb 1 --model <dir> --port 8081 [...]
"""
import sys

import mlx.core as mx
from mlx_lm import server

args = sys.argv[1:]
i = args.index("--cache-gb")
mx.set_cache_limit(int(float(args[i + 1]) * 2**30))
del args[i:i + 2]
sys.argv = [sys.argv[0]] + args
server.main()
