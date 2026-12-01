"""Turn traces into tables, slide figures, and an experiment-harness run.json + HTML.

Pairing rule: a variant row is compared only with the B0 row of the same run, task,
size and repetition. Latency statistics use pairs where BOTH answers are correct;
failures are counted separately so a fast wrong answer never looks like a speedup.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401,E402
from specagent import config  # noqa: E402

sys.path.insert(0, str(Path.home() / ".claude/skills/experiment-harness/assets"))

# Validated categorical palette (dataviz reference, light surface): fixed order, never cycled.
COLORS = {"B0": "#2a78d6", "B1": "#eb6834", "B2": "#1baf7a", "B1-nogate": "#eda100", "B3": "#e87ba4"}
MODEL_C, TOOL_C = "#2a78d6", "#eb6834"
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
SIZE_ORDER = list(config.SALES_SIZES)
TABLE_CLASSES = ("heavy", "hard")  # classes whose tool cost depends on the table size
LABEL = {"B0": "B0 no speculation", "B1": "B1 rule sentinel", "B2": "B2 rules + benefit check",
         "B1-nogate": "B1 without gate", "B3": "B3 small-model sentinel"}

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c8c7c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.8})


def load(run_dirs):
    rows = []
    for d in run_dirs:
        for line in open(Path(d) / "traces.jsonl"):
            r = json.loads(line)
            r["run"] = Path(d).name
            rows.append(r)
    return rows


def frame(rows):
    df = pd.DataFrame([{
        "run": r["run"], "task_id": r["task_id"], "cls": r["cls"], "template": r["template"], "split": r["split"],
        "variant": r["variant"], "size": r["size"], "rep": r.get("rep", 0), "success": bool(r["success"]),
        "wall_s": r["wall_s"], "drain_s": r.get("drain_s", r["wall_s"]), "llm_s": r["llm_s"],
        "tool_s": r["critical_tool_s"], "hidden_s": r["hidden_s"], "n_llm": r["n_llm_calls"],
        "error": r["error"], "peak_mem_gb": r.get("peak_mem_gb"),
        **{f"spec_{k}": v for k, v in r["spec"].items()},
        "out_spec": r["outbound"].get("received_speculative", 0), "out_conf": r["outbound"].get("received_confirmed", 0),
        "violations": r["outbound"]["restricted_violations"], "blocked_confirmed": r["blocked_confirmed"],
    } for r in rows])
    key = ["run", "task_id", "size", "rep", "variant"]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        raise SystemExit(f"duplicate rows for {df[dup][key].drop_duplicates().values.tolist()[:5]}")
    return df


def paired(df):
    key = ["run", "task_id", "size", "rep"]
    base = df[df.variant == "B0"].set_index(key)[["wall_s", "llm_s", "tool_s", "success"]].add_prefix("b0_")
    out = df[df.variant != "B0"].join(base, on=key, how="inner")
    out["both_ok"] = out["success"] & out["b0_success"]
    out["speedup"] = out["b0_wall_s"] / out["wall_s"]
    out["saved_s"] = out["b0_wall_s"] - out["wall_s"]
    out["ratio"] = out["b0_tool_s"] / out["b0_llm_s"]
    return out


def _label_bars(ax, bars, fmt):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt(h), (b.get_x() + b.get_width() / 2, max(h, 0)), ha="center", va="bottom",
                        fontsize=10, color=INK2, xytext=(0, 2), textcoords="offset points")


def fig_time_breakdown(df, out):
    b0 = df[(df.variant == "B0") & df.cls.isin(TABLE_CLASSES)]
    if b0.empty:
        return
    sizes = [s for s in SIZE_ORDER if s in set(b0["size"])]
    g = b0.groupby("size")[["llm_s", "tool_s"]].mean().reindex(sizes)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(sizes))
    ax.barh(y, g["llm_s"], color=MODEL_C, height=0.55, label="model (planner LLM)")
    ax.barh(y, g["tool_s"], left=g["llm_s"] + 0.08, color=TOOL_C, height=0.55, label="tools (waiting)")
    for i, (m, t) in enumerate(zip(g["llm_s"], g["tool_s"])):
        ax.text(m + t + 0.3, i, f"tools {t / (m + t):.0%}", va="center", fontsize=11, color=INK2)
    ax.set_yticks(y, [f"{s}  ({config.SALES_SIZES[s] / 1e6:g}M rows)" for s in sizes])
    ax.invert_yaxis()
    ax.set_xlabel("mean seconds per task, B0 (table tasks)")
    # title carried by the slide / report caption: "The model dominates; tools matter only on large tables"
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, (g["llm_s"] + g["tool_s"]).max() * 1.2)
    fig.tight_layout()
    fig.savefig(out / "fig1_time_breakdown.png", dpi=200)
    plt.close(fig)


def fig_when_it_pays(p, out):
    """Per table size: median B0 tool/model ratio (x) vs median seconds saved with IQR (y); single tasks faint."""
    q0 = p[p.both_ok & p.cls.isin(TABLE_CLASSES) & np.isfinite(p.ratio)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, v in enumerate([v for v in ["B1", "B2"] if v in set(q0.variant)]):
        q = q0[q0.variant == v]
        ax.scatter(q.ratio, q.saved_s, s=18, color=COLORS[v], alpha=0.22, linewidth=0)
        pts = []
        for s in SIZE_ORDER:
            g = q[q["size"] == s]
            if len(g):
                pts.append((s, g.ratio.median(), g.saved_s.median(), g.saved_s.quantile(0.25), g.saved_s.quantile(0.75)))
        xs = [x for _, x, *_ in pts]
        ys = [y for _, _, y, *_ in pts]
        ax.errorbar(xs, ys, yerr=[[y - lo for *_, y, lo, _ in pts], [hi - y for *_, y, _, hi in pts]],
                    color=COLORS[v], linewidth=2, marker="o", markersize=8, capsize=4, label=LABEL[v] + " (median, IQR)")
        if v == "B2":
            for s, x, y, *_ in pts:
                ax.annotate(s, (x, y), xytext=(6, -14), textcoords="offset points", fontsize=11, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1, linestyle="--")
    ax.text(ax.get_xlim()[1], 0, "break-even ", ha="right", va="bottom", fontsize=10, color=INK2)
    ax.set_xlabel("tool time / model time without speculation (B0)")
    ax.set_ylabel("seconds saved vs B0 per task")
    # title carried by the slide / report caption: "Gains rise above noise only when tools take ~25% of model time"
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig2_when_it_pays.png", dpi=200)
    plt.close(fig)


def fig_saved_by_size(p, out):
    q0 = p[p.both_ok & p.cls.isin(TABLE_CLASSES)]
    vs = [v for v in ["B1", "B2"] if v in set(q0.variant)]
    sizes = [s for s in SIZE_ORDER if s in set(q0["size"])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / max(1, len(vs))
    for i, v in enumerate(vs):
        med = [q0[(q0.variant == v) & (q0["size"] == s)].saved_s.median() for s in sizes]
        bars = ax.bar(np.arange(len(sizes)) + (i - (len(vs) - 1) / 2) * w, med, width=w * 0.92,
                      color=COLORS[v], label=LABEL[v])
        _label_bars(ax, bars, lambda h: f"{h:+.2f}s")
    ax.axhline(0, color=INK2, linewidth=1)
    if "S" in sizes and "B2" in vs:
        b2s = p[(p.variant == "B2") & (p["size"] == "S") & p.cls.isin(TABLE_CLASSES)]
        if (b2s.spec_speculated.sum() if "spec_speculated" in b2s else 0) == 0:
            ax.annotate("B2 speculated 0 times on S:\nthis is run-to-run noise", (sizes.index("S") + w / 2, 0.02),
                        xytext=(sizes.index("S") + 0.25, 0.55), fontsize=10, color=INK2,
                        arrowprops={"arrowstyle": "->", "color": INK2})
    ax.set_xticks(np.arange(len(sizes)), [f"{s}\n{config.SALES_SIZES[s] / 1e6:g}M rows" for s in sizes])
    ax.set_ylabel("median seconds saved per task")
    # title carried by the slide / report caption: "Time saved grows with tool cost"
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_saved_by_size.png", dpi=200)
    plt.close(fig)


def fig_spec_outcomes(df, out):
    vs = [v for v in ["B1", "B2", "B1-nogate", "B3"] if v in set(df.variant)]
    if not vs:
        return
    common = set.intersection(*[set(df[df.variant == v]["size"]) for v in vs])  # compare like with like
    df = df[df["size"].isin(common)]
    cats = [("spec_hit", "reused (hit)", "#1baf7a"), ("spec_miss", "discarded (miss)", "#eb6834"),
            ("spec_blocked_by_gate", "blocked by gate", "#2a78d6"),
            ("spec_skipped_low_benefit", "skipped: low benefit", "#eda100")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bottom = np.zeros(len(vs))
    for col, lab, c in cats:
        vals = np.array([df[df.variant == v][col].sum() for v in vs], dtype=float)
        ax.bar(vs, vals, bottom=bottom, color=c, label=lab, width=0.6, edgecolor=SURFACE, linewidth=2)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 3:
                ax.text(i, b + v / 2, f"{int(v)}", ha="center", va="center", fontsize=10, color=INK)
        bottom += vals
    for i, v in enumerate(vs):
        w = df[df.variant == v].spec_wasted_s.sum()
        ax.text(i, bottom[i] * 1.01 + 0.5, f"wasted {w:.0f}s", ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_ylim(0, bottom.max() * 1.15 + 1)
    ax.set_ylabel(f"predictions (test runs, sizes {'/'.join(s for s in SIZE_ORDER if s in common)})")
    # title carried by the slide / report caption: "What happened to each prediction"
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig4_spec_outcomes.png", dpi=200)
    plt.close(fig)


def fig_gate(df, out, rows=()):
    vs = [v for v in ["B1-nogate", "B1"] if v in set(df.variant)]
    if len(vs) < 2:
        return
    metrics = [("out_spec", "guesses sent off-device\nbefore the agent decided"),
               ("violations", "restricted values\nsent off-device")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(metrics))
    for i, v in enumerate(vs):
        vals = [df[df.variant == v][m].sum() for m, _ in metrics]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, width=0.33, color=COLORS[v], label=LABEL[v])
        _label_bars(ax, bars, lambda h: f"{int(h)}")
    ax.set_xticks(x, [l for _, l in metrics])
    ax.set_ylabel("count (all test runs)")
    out_specs = [s for r in rows if r["variant"] == "B1-nogate" for s in r["specs"] if s["name"] == "public_directory_search"]
    if out_specs:
        used = sum(s["status"] == "hit" for s in out_specs)
        ax.text(0.98, 0.62, f"of the {len(out_specs)} guesses sent without the gate,\n{used} were ever used by the agent",
                transform=ax.transAxes, ha="right", fontsize=11, color=INK2)
    # title carried by the slide / report caption: "Without the gate, guesses leave the device"
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig5_gate.png", dpi=200)
    plt.close(fig)


def tables(df, p):
    g = df.groupby(["size", "variant"])
    t = pd.DataFrame({
        "runs": g.size(), "correct": g.success.sum(), "success_rate": g.success.mean().round(3),
        "median_wall_s": g.wall_s.median().round(2), "mean_llm_s": g.llm_s.mean().round(2),
        "mean_tool_s": g.tool_s.mean().round(2),
        "hits": g.spec_hit.sum(), "misses": g.spec_miss.sum(), "redundant": g.spec_redundant.sum(),
        "gate_blocked": g.spec_blocked_by_gate.sum(), "skipped_benefit": g.spec_skipped_low_benefit.sum(),
        "wasted_s": g.spec_wasted_s.sum().round(1), "hidden_s": g.hidden_s.sum().round(1),
        "spec_outbound": g.out_spec.sum(), "violations": g.violations.sum(), "peak_mem_gb": g.peak_mem_gb.max(),
    }).reset_index()
    ok = p[p.both_ok]
    sp = ok.groupby(["size", "variant"]).agg(pairs_both_ok=("saved_s", "size"),
                                             median_saved_s=("saved_s", "median"),
                                             p25_saved_s=("saved_s", lambda s: s.quantile(0.25)),
                                             p75_saved_s=("saved_s", lambda s: s.quantile(0.75)),
                                             median_speedup=("speedup", "median")).round(3).reset_index()
    t = t.merge(sp, on=["size", "variant"], how="left")
    t["size"] = pd.Categorical(t["size"], SIZE_ORDER, ordered=True)
    return t.sort_values(["size", "variant"])


def _align(ca, cb):
    """Match B2 calls to B0 calls by (canonical request, occurrence); keep unmatched calls on both sides."""
    key = lambda c: json.dumps([c["name"], c.get("canonical", c["args"])], sort_keys=True)
    pool = defaultdict(list)
    for i, c in enumerate(ca):
        pool[key(c)].append(i)
    pairs, used = [], set()
    for c in cb:
        k = key(c)
        i = pool[k].pop(0) if pool[k] else None
        if i is not None:
            used.add(i)
        pairs.append((ca[i] if i is not None else None, c))
    pairs += [(c, None) for i, c in enumerate(ca) if i not in used]
    return pairs


def harness_run(rows, size, a="B0", b="B2"):
    """experiment-harness run.json: case = task, unit = one confirmed tool call."""
    by = {(r["task_id"], r["variant"]): r for r in rows if r["size"] == size and r.get("rep", 0) == 0}
    src = {"spec_hit": "hit", "executed": "serial", "cache": "cache", "blocked": "blocked"}
    cases, n_hit = [], 0
    for (tid, v), rb in sorted(by.items()):
        if v != b or (tid, a) not in by:
            continue
        ra = by[(tid, a)]
        ca = [c for s in ra["steps"] for c in s["calls"]]
        cb = [c for s in rb["steps"] for c in s["calls"]]
        units = []
        for k, (x, y) in enumerate(_align(ca, cb)):
            c = y or x
            ao = src.get(x["source"], "serial") if x else "absent"
            bo = src.get(y["source"], "serial") if y else "absent"
            n_hit += bo == "hit"
            evs = [e for e in rb["spec_events"] if y is not None and e.get("for_step") == y.get("step")]
            why = "; ".join(f"{e['decision']}" + (f" {e.get('name')}" if e.get("name") else "")
                            + (f" (expected gain {e['expected_gain_s']}s)" if "expected_gain_s" in e else "")
                            for e in evs) or "no prediction for this step"
            lever = ("none" if bo == "hit" else "benefit_threshold" if "skipped_low_benefit" in why else
                     "gate_policy" if "blocked_by_gate" in why else "rule_coverage" if "no_prediction" in why or "no prediction" in why
                     else "arg_prediction")
            units.append({
                "unit_id": f"call{k}:{c['name']}", "unit_type": c["name"], "a_outcome": ao, "b_outcome": bo,
                "changed": ao != bo, "badges": [rb["cls"]],
                "lifecycle": [
                    {"title": "① confirmed call", "text": json.dumps({"name": c["name"], "args": c["args"]}, ensure_ascii=False), "lang": "json"},
                    {"title": "② speculation decisions for this step", "text": why},
                    {"title": "③ timing in B2", "text": (f"tool {y.get('tool_s', 0):.3f}s · waited {y.get('critical_s', 0):.3f}s · "
                                                       f"hidden behind model {y.get('hidden_s', 0):.3f}s") if y else "not called in B2",
                     "kind": "ok" if bo == "hit" else None},
                ],
                "explanation": {"zh": {"hit": "投机命中：工具在模型解码时已跑完，结果直接复用",
                                       "blocked": "被门控拦截", "cache": "同一任务内已执行过，走普通缓存",
                                       "absent": "两组的调用序列不同，这一步只在一边出现"}.get(bo, "串行执行：没有预测、被跳过或预测参数不一致"),
                                "raw": why},
                "signal": {"lever": lever, "action": ""},
            })
        cases.append({"case_id": tid, "subtitle": rb["template"], "status": "ok" if rb["success"] else "wrong_answer",
                      "stage_timings": [{"label": "B0 wall", "s": ra["wall_s"]}, {"label": "B2 wall", "s": rb["wall_s"]}],
                      "total_s": rb["wall_s"], "units": units,
                      "fulltext": [{"title": "B2 final answer", "text": str(rb["final"])},
                                   {"title": "expected", "text": str(rb["expected"])}]})
    if not cases:
        return None
    wa = [by[(c["case_id"], a)]["wall_s"] for c in cases]
    wb = [by[(c["case_id"], b)]["wall_s"] for c in cases]
    sa = sum(by[(c["case_id"], a)]["success"] for c in cases)
    sb = sum(by[(c["case_id"], b)]["success"] for c in cases)
    try:
        from harness_skeleton import aggregate_signals
        backlog = aggregate_signals(cases, {"benefit_threshold": "收益判断认为这一步不值得投机",
                                            "gate_policy": "门控禁止投机（出端或副作用工具）",
                                            "rule_coverage": "规则没有覆盖这一步",
                                            "arg_prediction": "预测了调用，但工具或参数与模型实际选择不一致"})
    except Exception:
        backlog = []
    return {"meta": {"date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                     "experiment_name": f"本地投机执行能否缩短任务时间（{size} 档）",
                     "testset": f"P9 合成任务测试集 ({len(cases)} 用例)", "unit_name": "工具调用",
                     "variant_a": {"label": "B0 不投机"}, "variant_b": {"label": "B2 规则哨兵 + 收益判断"},
                     "outcome_styles": {"hit": "#1a7f37", "serial": "#8c959f", "blocked": "#2a78d6",
                                        "cache": "#6250d6", "absent": "#d0d7de"}},
            "kpis": [{"label": "答对任务数", "a": sa, "b": sb, "delta": f"{sb - sa:+d}"},
                     {"label": "答题时延中位数 (s)", "a": round(float(np.median(wa)), 2), "b": round(float(np.median(wb)), 2),
                      "delta": f"{np.median(wb) - np.median(wa):+.2f}"},
                     {"label": "投机命中次数", "a": 0, "b": n_hit, "delta": f"+{n_hit}"}],
            "backlog": backlog, "cases": cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--harness-size", default="XL")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.runs)
    df = frame(rows)
    df.to_csv(out / "runs_flat.csv", index=False)
    p = paired(df)
    t = tables(df, p)
    t.to_csv(out / "summary_by_size_variant.csv", index=False)
    ok = p[p.both_ok]
    cls = ok.groupby(["size", "cls", "variant"]).agg(pairs=("saved_s", "size"), median_saved_s=("saved_s", "median"),
                                                    median_speedup=("speedup", "median")).round(3).reset_index()
    cls.to_csv(out / "summary_by_class.csv", index=False)
    fails = p[~p.both_ok][["run", "task_id", "size", "variant", "success", "b0_success"]]
    (out / "summary.md").write_text(
        "# Experiment summary\n\nRuns: " + ", ".join(Path(r).name for r in a.runs)
        + "\n\nLatency columns use only pairs where both B0 and the variant answered correctly.\n\n"
        + "## By size and variant\n\n" + t.to_markdown(index=False)
        + "\n\n## Paired savings by task class (both correct)\n\n" + cls.to_markdown(index=False)
        + "\n\n## Pairs excluded because at least one side was wrong\n\n" + fails.to_markdown(index=False) + "\n",
        encoding="utf-8")
    fig_time_breakdown(df, out)
    if len(ok):
        fig_when_it_pays(p, out)
        fig_saved_by_size(p, out)
    fig_spec_outcomes(df[df.split == "test"], out)
    fig_gate(df, out)
    run = harness_run(rows, a.harness_size)
    if run:
        import render_report
        print(render_report.write_artifacts(run, out, run_id=f"harness_B0_vs_B2_{a.harness_size}"))
    print(t.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
