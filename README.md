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

## Phase 2 (small-model predictor, public benchmark, ceiling)

Variants: `B3` replaces B2's rules with Qwen3-1.7B acting as a stand-in agent (it sees exactly the planner's
messages and tool schemas; the call it would make is the guess); `B3-dry` predicts but never executes, so B3-dry
vs B0 is the predictor's own cost; `B3-nocheck` (dev only) calibrates the small model's hit rate. Every speculating
variant also logs "intended candidates" (guesses that pass the gate and benefit check), settled exactly like the
executor, so hit rates are comparable whether or not the executor was free.

```
scripts/run_phase2.sh          B0/B2/B3/B3-dry x 24 test tasks x XL x 3 reps; demo task pick + recording; tau-bench replays
scripts/replay_taubench.py     Hit@1 on public tau-bench trajectories (truncate before each call, model acts as the agent)
scripts/analyze_phase2.py      paired savings with task-cluster bootstrap CIs, Wilcoxon on task means, contention fit
scripts/analyze_ceiling.py     oracle ceiling sum(min(tool time, issuing decode)) vs measured savings
scripts/analyze_taubench.py    Hit@1 with trajectory-bootstrap CIs, gate mix, on-device projection
scripts/bench_backtoback.py    the same step-1 request sent 0-3 s after step 0 (back-to-back slowdown)
scripts/serve_insert_first.py  mlx_lm.server storing its prompt cache before replying (runtime patch, package untouched)
scripts/serve_instrumented.py  mlx_lm.server with timing probes on the generation thread
scripts/record_demo.py         renders a real demo run to a 2560x1440 video from its timestamped output
scripts/bench_backtoback.py --loads idle gpu server cpu   what runs during the gap: GPU work in another process,
                               the same server busy, or CPU load (is it request proximity or recent chip load?)
scripts/bench_sustained.py     decode speed over one long generation and after rests of 0-10 s (throttling test)
scripts/analyze_gapload.py     gap-load and sustained-decode analysis
scripts/tau_e2e.py             tau-bench airline end to end: official env, tools, tasks and reward; the local 8B
                               serves customers simulated with tau-bench's own user prompt; record once, then time
                               none / rules / oracle / small with the recorded customer (identical conversations)
scripts/run_tau_e2e.sh         resumable pipeline for the above (servers restarted every 4 tasks)
scripts/analyze_tau_e2e.py     paired agent-time savings per conversation
```

tau-bench data are not in this repo: download `historical_trajectories/gpt-4o-{airline,retail}.json` and
`tau_bench/envs/{airline,retail}/tools/*.py` from https://github.com/sierra-research/tau-bench (MIT) into
`<data>/trajectories/` and `<data>/tools/<domain>/`; tool schemas are read with `ast`, no tau-bench code runs.

## AI use

Most of this code was written with AI coding assistants (Claude Code and Codex) under the group's direction. We acknowledge this under the course's AI-use policy (Approach 3).
