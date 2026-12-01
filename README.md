# specagent — local speculative tool execution for an on-device agent

IERG5250 Group P9. This code measures when pre-running an agent's next tool call pays off on a single 24 GB laptop. A gate makes sure a guess never leaves the device.

## Layout

```
specagent/
  config.py         paths, model endpoints, variants B0/B1/B2/B1-nogate/B3, sales sizes S/M/L/XL
  corpus.py         seeded synthetic corpus: 300 docs, employees (salary/phone restricted), sales tables
  tasks.py          36 templated tasks (4 classes, dev/test), programmatic answers, strict grader
  tools.py          7 tools with gate categories; canonical args shared by execution and reuse key
  gate.py           speculative calls: local read-only only; confirmed outbound calls: no restricted values
  executor.py       isolated speculative executor: one candidate at a time, exact-key reuse, waste accounting
  sentinel.py       RuleSentinel (B1/B2), SmallModelSentinel (B3), BenefitCheck (B2)
  agent.py          agent loop + full timing trace (answer latency, drain, hidden overlap, outbound audit)
  llm.py            OpenAI-compatible client (mlx_lm.server)
  mock_endpoint.py  local stand-in for the external directory; logs what actually arrives
scripts/
  gen_data.py       build corpus + tasks (idempotent)
  serve_models.sh   start mlx_lm.server (planner :8080, predictor :8081)
  run_experiment.py run tasks × variants × sizes → 04_实验结果/<date>_<tag>/traces.jsonl (resumable)
  calibrate.py      freeze B2 inputs from dev runs → 04_实验结果/calibration.json
  run_all.sh        dev calibration → calibration → main test → cost curve
  analyze.py        tables, slide figures, experiment-harness run.json + HTML
  demo.py           one task under B0 and B2 with timelines (live or from a saved run)
tests/test_core.py  reuse keys, gate, executor budget, execution/key agreement
```

## Reproduce

```bash
PY=/opt/anaconda3/bin/python3                       # Python 3.13 with requirements.txt
$PY scripts/gen_data.py                             # ~20 s, ~570 MB of CSV
uv venv -p 3.13 .venv_server && uv pip install -p .venv_server mlx-lm   # server env (mlx-lm 0.32.2)
scripts/serve_models.sh planner                     # Qwen3-8B-MLX-4bit on :8080
$PY -m pytest -q tests
scripts/run_all.sh                                  # about 1 h on a MacBook Air M3
$PY scripts/analyze.py ../04_实验结果/<date>_test_main ../04_实验结果/<date>_test_curve --out ../04_实验结果/分析_<date>
```

The planner weights are official Qwen3-8B-MLX-4bit from ModelScope, sha256-verified. Set `SPEC_MODEL_DIR` or edit `config.py` if your path differs.

## Fairness rules built into the harness

- Every variant runs the same model (temperature 0), tasks and data. Variant order rotates per task.
- The shared system prompt and tool schema stay warm in the server's prefix cache for all runs. A per-run session tag makes every task-specific token cold.
- One switch at a time: B1-nogate differs from B1 only in the speculative gate. The confirmed-call gate is always on.
- B2's hit rates and tool-time estimates are calibrated on the dev split and frozen before the test split runs.
- Latency is compared only on pairs where both answers are correct. Failures are reported separately.

## AI use

Most of this code was written with AI coding assistants (Claude Code and Codex) under the group's direction. We acknowledge this under the course's AI-use policy (Approach 3).
