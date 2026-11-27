"""Turn a directory of run folders (each with eval.json) into tables and charts.

Charts follow a small design system: thin marks, hairline grid, one ordinal blue ramp
for the model ladder, neutral gray for non-learned references, direct labels, and a
separately stepped dark-mode palette (not an automatic inversion).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LADDER = ["v0_mf_ids_only", "v1_content", "v2_logq", "v3_history", "v4_full", "v5_cold_sim"]
REFERENCES = ["random", "popularity", "oracle_relevance", "oracle_logged"]

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "gray": "#9c9c9c",
        "gray_dark": "#666666",
        "ordinal": ["#84b9f3", "#6aabf1", "#519ced", "#257de0", "#1b64be", "#0f4a96"],  # 250..650
        "cat": ["#257de0", "#f47230", "#00b894"],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "gray": "#6e6e6e",
        "gray_dark": "#9c9c9c",
        "ordinal": ["#9dc8f7", "#84b9f3", "#6aabf1", "#338ced", "#2370cd", "#1757ac"],  # 200..600
        "cat": ["#338ced", "#e76624", "#00a888"],
    },
}


# ---------------------------------------------------------------------------- loading
def load_runs(results_dir: Path) -> dict[str, dict]:
    runs = {}
    for p in sorted(Path(results_dir).glob("*/eval.json")):
        runs[p.parent.name] = json.loads(p.read_text())
    return runs


def _m(run: dict, scorer: str, key: str) -> float:
    return run["metrics"][scorer][key]


# ---------------------------------------------------------------------------- styling
def _style(ax, th):
    ax.set_facecolor(th["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=th["ink2"], labelsize=9, length=0)
    ax.xaxis.label.set_color(th["ink2"])
    ax.yaxis.label.set_color(th["ink2"])
    ax.title.set_color(th["ink"])
    ax.grid(axis="x", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(w=8.2, h=4.2, th=None):
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    fig.patch.set_facecolor(th["surface"])
    _style(ax, th)
    return fig, ax


def _ref_lines(ax, th, refs: dict[str, float], n_bars: int, fmt: str = "{:.3f}"):
    """Vertical reference lines with labels staggered in a band below the bars."""
    ys = [-0.55, -0.95, -1.35]
    for i, (lab, x) in enumerate(refs.items()):
        ax.axvline(x, color=th["gray_dark"], linewidth=1.2, zorder=2)
        ax.text(
            x,
            ys[i % len(ys)],
            f"{lab} {fmt.format(x)}",
            color=th["gray_dark"],
            fontsize=8.5,
            ha="center",
            va="center",
            bbox={"facecolor": th["surface"], "edgecolor": "none", "pad": 1.5},
        )
    ax.set_ylim(-0.45 - 0.4 * min(len(refs), 3) - 0.2, n_bars - 0.4)


def _save(fig, out: Path, name: str, mode: str):
    suffix = "" if mode == "light" else "_dark"
    fig.savefig(out / f"{name}{suffix}.png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------- charts
def chart_ladder(runs: dict, out: Path, mode: str, metric: str = "hit@50"):
    th = THEMES[mode]
    names = [n for n in LADDER if n in runs]
    if not names:
        return
    vals = [_m(runs[n], "model", metric) for n in names]
    any_run = runs[names[-1]]
    pop = _m(any_run, "popularity", metric)
    oracle = _m(any_run, "oracle_logged", metric)
    labels = [n.replace("_", " ") for n in names]

    fig, ax = _fig(8.2, 0.55 * len(names) + 1.6, th)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.55, color=th["ordinal"][: len(names)], zorder=3)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", ha="left", fontsize=9, color=th["ink"])
    _ref_lines(ax, th, {"popularity": pop, "logged-positive oracle": oracle}, len(names))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=th["ink"])
    ax.set_xlim(0, max(oracle, max(vals)) * 1.18)
    ax.set_xlabel(f"test {metric} (full-corpus ranking, logged positives)")
    ax.set_title(
        "Model ladder: each step adds one design change", loc="left", fontsize=11, color=th["ink"]
    )
    _save(fig, out, "ladder_hit50", mode)


def chart_slices(runs: dict, out: Path, mode: str):
    th = THEMES[mode]
    ladder_done = [n for n in LADDER if n in runs]
    best = ladder_done[-1] if ladder_done else None  # latest ladder step available
    series = [
        (n, lab)
        for n, lab in ((best, (best or "").replace("_", " ")), ("v0_mf_ids_only", "v0 ids only"))
        if n in runs and n is not None
    ]
    if not series:
        return
    ref = runs[series[0][0]]
    slices = [
        ("ads_established", "ads: launched before training"),
        ("ads_warm_new", "ads: launched mid-training"),
        ("ads_cold_start", "ads: cold-start (test only)"),
        ("users_new", "users: no training clicks"),
        ("users_light_1_5", "users: 1–5 clicks"),
        ("users_medium_6_20", "users: 6–20 clicks"),
        ("users_heavy_21plus", "users: 21+ clicks"),
    ]
    slices = [s for s in slices if s[0] in ref["slices"]["model"]]
    k = "hit@50"
    n_series = len(series) + 1
    fig, ax = _fig(8.6, 0.42 * len(slices) * n_series / 2 + 1.8, th)
    y = np.arange(len(slices))[::-1] * (n_series + 0.8)
    h = 0.9
    colors = [th["cat"][0], th["cat"][1]]
    for i, (name, lab) in enumerate(series):
        v = [runs[name]["slices"]["model"][s]["hit@50"] for s, _ in slices]
        ax.barh(y - i * (h + 0.15), v, height=h, color=colors[i], label=lab, zorder=3)
    vpop = [ref["slices"]["popularity"][s][k] for s, _ in slices]
    ax.barh(
        y - len(series) * (h + 0.15), vpop, height=h, color=th["gray"], label="popularity", zorder=3
    )
    ax.set_yticks(y - (n_series - 1) * (h + 0.15) / 2)
    ax.set_yticklabels(
        [f"{lab}  (n={ref['slice_sizes'][s]:,})" for s, lab in slices], color=th["ink"], fontsize=9
    )
    ax.set_xlabel("test hit@50")
    ax.set_title(
        "Where the gains come from: hit@50 by slice",
        loc="left",
        fontsize=11,
        color=th["ink"],
        pad=28,
    )
    leg = ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=9)
    for t in leg.get_texts():
        t.set_color(th["ink"])
    _save(fig, out, "slices_hit50", mode)


def chart_training_curves(runs: dict, out: Path, mode: str):
    th = THEMES[mode]
    names = [n for n in LADDER if n in runs and "training" in runs[n]]
    if not names:
        return
    fig, ax = _fig(8.2, 4.0, th)
    ax.grid(axis="y", color=th["grid"], linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for i, n in enumerate(names):
        hist = runs[n]["training"]["history"]
        xs = [h["epoch"] + 1 for h in hist]
        ys = [h["val_hit@50"] for h in hist]
        ax.plot(
            xs,
            ys,
            color=th["ordinal"][i],
            linewidth=2,
            marker="o",
            markersize=4,
            label=n.replace("_", " "),
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation hit@50")
    ax.set_title(
        "Validation curves (early stopping on hit@50, patience 2)",
        loc="left",
        fontsize=11,
        color=th["ink"],
    )
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right")
    for t in leg.get_texts():
        t.set_color(th["ink"])
    _save(fig, out, "training_curves", mode)


def chart_accuracy_vs_coverage(runs: dict, out: Path, mode: str):
    th = THEMES[mode]
    fig, ax = _fig(7.6, 4.6, th)
    ax.grid(axis="y", color=th["grid"], linewidth=0.8)
    pts = []
    for n, r in runs.items():
        pts.append(
            (
                n.replace("_", " "),
                _m(r, "model", "hit@50"),
                _m(r, "model", "coverage@50"),
                th["cat"][0],
            )
        )
    any_run = next(iter(runs.values()))
    for ref in ("popularity", "oracle_logged", "oracle_relevance"):
        pts.append(
            (
                ref.replace("_", " "),
                _m(any_run, ref, "hit@50"),
                _m(any_run, ref, "coverage@50"),
                th["gray_dark"],
            )
        )
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    xr = max(xs.max() - xs.min(), 1e-9)
    yr = max(ys.max() - ys.min(), 1e-9)
    offsets = [(6, 4), (6, -12), (6, 18), (6, -26), (6, 32)]  # staggered for near-coincident points
    placed: list[tuple[float, float]] = []
    for lab, x, yv, c in pts:
        ax.scatter([x], [yv], s=42, color=c, zorder=3, edgecolors=th["surface"], linewidths=1.5)
        near = sum(1 for px, py in placed if abs(px - x) / xr < 0.08 and abs(py - yv) / yr < 0.06)
        dx, dy = offsets[min(near, len(offsets) - 1)]
        ax.annotate(
            lab, (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=th["ink"]
        )
        placed.append((x, yv))
    ax.set_xlabel("test hit@50 (accuracy on logged positives)")
    ax.set_ylabel("catalog coverage@50 (diversity)")
    ax.set_title(
        "Accuracy vs. coverage: are gains coming from popularity collapse?",
        loc="left",
        fontsize=11,
        color=th["ink"],
    )
    _save(fig, out, "accuracy_vs_coverage", mode)


def chart_popularity_lift(runs: dict, out: Path, mode: str):
    """Diverging bars of log2(pop_lift) per ladder step: < 0 recommends rarer ads than users
    click (the PMI inversion of uncorrected softmax), > 0 amplifies popularity."""
    th = THEMES[mode]
    names = [n for n in LADDER if n in runs]
    if not names:
        return
    vals = np.log2([_m(runs[n], "model", "pop_lift") for n in names])
    any_run = runs[names[-1]]
    refs = {
        f"popularity ×{_m(any_run, 'popularity', 'pop_lift'):.2f}": np.log2(
            _m(any_run, "popularity", "pop_lift")
        ),
        f"logged-positive oracle ×{_m(any_run, 'oracle_logged', 'pop_lift'):.2f}": np.log2(
            _m(any_run, "oracle_logged", "pop_lift")
        ),
    }
    neg, pos = ("#257de0", "#ec4647") if mode == "light" else ("#338ced", "#eb6263")
    fig, ax = _fig(8.2, 0.55 * len(names) + 1.8, th)
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.55, color=[neg if v < 0 else pos for v in vals], zorder=3)
    for yi, v in zip(y, vals, strict=True):
        ax.text(
            v + (0.04 if v >= 0 else -0.04),
            yi,
            f"×{2**v:.2f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9,
            color=th["ink"],
        )
    ax.axvline(0, color=th["axis"], linewidth=1.0, zorder=2)
    _ref_lines(ax, th, refs, len(names), fmt="")
    # overwrite the helper's labels with multiplicative values
    for t in [t for t in ax.texts if t.get_text().endswith(" ")]:
        t.set_text(t.get_text().strip())
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("_", " ") for n in names], color=th["ink"])
    lim = max(abs(vals).max(), abs(min(refs.values())), abs(max(refs.values()))) * 1.35 + 0.1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(
        "popularity of recommended ads ÷ popularity of clicked ads (log2 scale; 1.0 = matched)"
    )
    ax.set_title(
        "Popularity lift: uncorrected softmax inverts popularity; logQ restores it",
        loc="left",
        fontsize=11,
        color=th["ink"],
    )
    _save(fig, out, "popularity_lift", mode)


# ---------------------------------------------------------------------------- tables
def _fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def table_main(runs: dict) -> str:
    cols = ["hit@10", "hit@50", "hit@100", "ndcg@10", "coverage@50", "pop_lift", "exp_ctr@10"]
    head = (
        "| run | what changed | "
        + " | ".join(cols)
        + " | best epoch |\n|---|---|"
        + "---|" * (len(cols) + 1)
        + "\n"
    )
    rows = []
    for n in LADDER:
        if n not in runs:
            continue
        r = runs[n]
        m = r["metrics"]["model"]
        rows.append(
            f"| **{n}** | {r['config'].get('description', '')} | "
            + " | ".join(
                _fmt(m.get(c, float("nan")), 3 if c in ("coverage@50", "pop_lift") else 4)
                for c in cols
            )
            + f" | {r.get('training', {}).get('best_epoch', '')} |"
        )
    any_run = runs.get("v4_full") or next(iter(runs.values()))
    for ref in REFERENCES:
        m = any_run["metrics"][ref]
        rows.append(
            f"| _{ref}_ | reference | "
            + " | ".join(
                _fmt(m.get(c, float("nan")), 3 if c in ("coverage@50", "pop_lift") else 4)
                for c in cols
            )
            + " | – |"
        )
    return head + "\n".join(rows) + "\n"


def table_ablations(runs: dict) -> str:
    names = [n for n in runs if n.startswith("abl_")]
    if "v4_full" not in runs or not names:
        return "_no ablation runs found_\n"
    base = runs["v4_full"]["metrics"]["model"]
    cols = ["hit@10", "hit@50", "hit@100", "coverage@50", "pop_lift", "exp_ctr@10"]
    head = (
        "| run | change vs v4_full | "
        + " | ".join(cols)
        + " | Δ hit@50 |\n|---|---|"
        + "---|" * (len(cols) + 1)
        + "\n"
    )
    rows = [
        "| **v4_full** | – | "
        + " | ".join(
            _fmt(
                base.get(c, float("nan")),
                3 if c in ("coverage@50", "pop_lift", "new_item_share@50") else 4,
            )
            for c in cols
        )
        + " | – |"
    ]
    for n in names:
        m = runs[n]["metrics"]["model"]
        d = m["hit@50"] - base["hit@50"]
        rows.append(
            f"| {n} | {runs[n]['config'].get('description', '')} | "
            + " | ".join(
                _fmt(
                    m.get(c, float("nan")),
                    3 if c in ("coverage@50", "pop_lift", "new_item_share@50") else 4,
                )
                for c in cols
            )
            + f" | {d:+.4f} |"
        )
    return head + "\n".join(rows) + "\n"


def table_slices(runs: dict) -> str:
    names = [n for n in ("v0_mf_ids_only", "v2_logq", "v4_full", "v5_cold_sim") if n in runs]
    if not names:
        return ""
    ref = runs[names[-1]]
    slices = list(ref["slices"]["model"].keys())
    head = (
        "| slice | n | "
        + " | ".join(names)
        + " | popularity | oracle_logged |\n|---|---|"
        + "---|" * (len(names) + 2)
        + "\n"
    )
    rows = []
    for s in slices:
        vals = [runs[n]["slices"]["model"][s]["hit@50"] for n in names]
        rows.append(
            f"| {s} | {ref['slice_sizes'][s]:,} | "
            + " | ".join(_fmt(v) for v in vals)
            + f" | {_fmt(ref['slices']['popularity'][s]['hit@50'])} | {_fmt(ref['slices']['oracle_logged'][s]['hit@50'])} |"
        )
    return head + "\n".join(rows) + "\n"


def table_ann(runs: dict) -> str:
    n = "v4_full" if "v4_full" in runs else next(iter(runs))
    a = runs[n].get("ann")
    if not a:
        return ""
    return (
        f"| index | items | recall@{a['k']} vs exact | p50 latency | p99 latency |\n|---|---|---|---|---|\n"
        f"| IndexFlatIP (exact) | {a['n_items']:,} | 1.000 | {a['flat_latency']['p50_ms']:.3f} ms | {a['flat_latency']['p99_ms']:.3f} ms |\n"
        f"| IndexHNSWFlat (M=32, efSearch=128) | {a['n_items']:,} | {a['hnsw_recall_vs_exact']:.4f} | {a['hnsw_latency']['p50_ms']:.3f} ms | {a['hnsw_latency']['p99_ms']:.3f} ms |\n"
    )


def render_auto_section(runs: dict) -> str:
    v4 = runs.get("v4_full")
    ci = v4["metrics"]["model"].get("hit@50_ci95") if v4 else None
    ci_txt = f" (95% bootstrap CI {ci[0]:.4f}–{ci[1]:.4f})" if ci else ""
    parts = [
        "### Main ladder (test days 12–13, full-corpus ranking)\n",
        table_main(runs),
        f"\n`v4_full` hit@50{ci_txt}. `exp_ctr@10` is the mean *true* click probability of the top-10 under the "
        "generator's click model (exposure-free); `pop_lift` > 1 means recommendations are more popular than what users actually clicked.\n",
        "\n### Ablations around the full model\n",
        table_ablations(runs),
        "\n### Slices (hit@50)\n",
        table_slices(runs),
        "\n### ANN parity (ad embeddings of the full model)\n",
        table_ann(runs),
    ]
    return "".join(parts)


def write_report(results_dir: Path, docs_path: Path, assets_dir: Path) -> None:
    runs = load_runs(results_dir)
    if not runs:
        raise SystemExit(f"no eval.json under {results_dir}")
    assets_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        chart_ladder(runs, assets_dir, mode)
        chart_slices(runs, assets_dir, mode)
        chart_training_curves(runs, assets_dir, mode)
        chart_accuracy_vs_coverage(runs, assets_dir, mode)
        chart_popularity_lift(runs, assets_dir, mode)

    auto = render_auto_section(runs)
    begin, end = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
    if docs_path.exists() and begin in docs_path.read_text():
        text = docs_path.read_text()
        pre, rest = text.split(begin, 1)
        _, post = rest.split(end, 1)
        docs_path.write_text(f"{pre}{begin}\n{auto}\n{end}{post}")
    else:
        docs_path.write_text(f"# Experiments\n\n{begin}\n{auto}\n{end}\n")
    (results_dir / "summary.md").write_text(auto)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--docs", type=Path, default=Path("docs/experiments.md"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    a = p.parse_args()
    write_report(a.results, a.docs, a.assets)
    print(f"report → {a.docs}, charts → {a.assets}")
