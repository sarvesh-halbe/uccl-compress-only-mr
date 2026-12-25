"""Plot results of benchmark_reg_overhead.py.

Reads the summary CSV (--csv) and, optionally, the per-sample CSV (--raw-csv)
written by benchmark_reg_overhead.py and saves static PNG figures:

  reg_latency.png     p50 registration latency vs buffer size, one panel per
                      scenario, one line per API; whiskers span min..p95.
  reg_savings.png     p50 time saved by reg_compress_only() relative to reg(),
                      as a percentage, per scenario and size.
  lifecycle.png       p50 reg+dereg lifecycle latency, same layout as
                      reg_latency.png.
  reg_ecdf.png        (needs --raw-csv) distribution of per-sample reg latency
                      at the largest size, one panel per scenario.

Every figure carries a footer with the GPU, host and run id taken from the
CSV, so the figure states where its numbers came from.

Usage:
  python bench/plot_reg_overhead.py reg_overhead.csv \\
      [--raw-csv reg_overhead_raw.csv] [--out-dir figures]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

SCENARIOS = ("cold-same", "cold-fresh", "warm")
SCENARIO_TITLES = {
    "cold-same": "cold-same (MR cache miss)",
    "cold-fresh": "cold-fresh (miss, new address)",
    "warm": "warm (MR cache hit)",
}

# Validated categorical slots 1-3 (light surface), assigned in fixed order.
API_STYLE = {
    "reg": {"color": "#257de0", "marker": "o", "label": "reg()"},
    "reg_compress_only": {
        "color": "#f47230",
        "marker": "s",
        "label": "reg_compress_only()",
    },
    "reg_noctx": {"color": "#00b894", "marker": "^", "label": "reg(), no compress ctx"},
}
SCENARIO_COLOR = {"cold-same": "#257de0", "cold-fresh": "#f47230", "warm": "#00b894"}

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10.5,
        "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.facecolor": "white",
    }
)


def _pretty_size(n: int) -> str:
    for unit, div in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div and n % div == 0:
            return f"{n // div} {unit}"
    return f"{n} B"


def _load_summary(path: str):
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        sys.exit(f"ERROR: {path} has no rows")
    # (scenario, api, metric) -> {size: row}
    table: Dict[Tuple[str, str, str], Dict[int, Dict]] = defaultdict(dict)
    for r in rows:
        table[(r["scenario"], r["api"], r["metric"])][int(r["size_bytes"])] = r
    return rows, table


def _provenance(rows: List[Dict]) -> str:
    def uniq(key):
        return ", ".join(sorted({r.get(key, "?") for r in rows}))

    return (
        f"GPU: {uniq('gpu')}  |  host: {uniq('host')}  |  dtype: {uniq('dtype')}"
        f"  |  run: {uniq('run_id')}  |  source: benchmark_reg_overhead.py"
    )


def _footer(fig, rows):
    fig.text(0.01, 0.01, _provenance(rows), fontsize=7.5, color=TEXT_2, ha="left")


def _present(table, keys) -> List[str]:
    return [k for k in keys if any(t[0] == k for t in table)]


def _latency_figure(table, rows, metric: str, title: str, path: str) -> None:
    scenarios = _present(table, SCENARIOS)
    apis = [a for a in API_STYLE if any(t[1] == a for t in table)]
    sizes = sorted({int(r["size_bytes"]) for r in rows})

    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(4.2 * len(scenarios), 3.9), squeeze=False
    )
    for ax, sc in zip(axes[0], scenarios):
        for api in apis:
            pts = table.get((sc, api, metric))
            if not pts:
                continue
            xs = sorted(pts)
            p50 = [float(pts[s]["p50_us"]) for s in xs]
            lo = [p - float(pts[s]["min_us"]) for p, s in zip(p50, xs)]
            hi = [float(pts[s]["p95_us"]) - p for p, s in zip(p50, xs)]
            st = API_STYLE[api]
            ax.errorbar(
                xs,
                p50,
                yerr=[lo, hi],
                color=st["color"],
                marker=st["marker"],
                markersize=6,
                linewidth=2,
                capsize=3,
                elinewidth=1,
                markeredgecolor="white",
                markeredgewidth=1.2,
                label=st["label"],
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([_pretty_size(s) for s in sizes])
        ax.set_title(SCENARIO_TITLES.get(sc, sc))
        ax.set_xlabel("buffer size")
    axes[0][0].set_ylabel(f"{metric} latency, p50 (µs, log)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(
        0.01,
        0.905,
        "markers: median; whiskers: min to p95",
        fontsize=8.5,
        color=TEXT_2,
    )
    _footer(fig, rows)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def _savings_figure(table, rows, path: str) -> None:
    scenarios = _present(table, SCENARIOS)
    sizes = sorted({int(r["size_bytes"]) for r in rows})
    width = 0.8 / max(1, len(scenarios))

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, sc in enumerate(scenarios):
        base = table.get((sc, "reg", "reg"), {})
        co = table.get((sc, "reg_compress_only", "reg"), {})
        xs, ys = [], []
        for j, s in enumerate(sizes):
            if s in base and s in co:
                b = float(base[s]["p50_us"])
                c = float(co[s]["p50_us"])
                xs.append(j + (i - (len(scenarios) - 1) / 2) * width)
                ys.append((b - c) / b * 100 if b > 0 else 0.0)
        bars = ax.bar(
            xs,
            ys,
            width=width - 0.03,
            color=SCENARIO_COLOR.get(sc, "#999999"),
            label=SCENARIO_TITLES.get(sc, sc),
            edgecolor="white",
            linewidth=2,
        )
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=TEXT, padding=2)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([_pretty_size(s) for s in sizes])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("buffer size")
    ax.set_ylabel("p50 reg() time saved (%)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=len(scenarios))
    fig.suptitle(
        "Time saved by reg_compress_only() vs reg()",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    fig.text(
        0.01,
        0.9,
        "(p50 reg − p50 reg_compress_only) / p50 reg",
        fontsize=8.5,
        color=TEXT_2,
    )
    _footer(fig, rows)
    fig.tight_layout(rect=(0, 0.11, 1, 0.89))
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def _ecdf_figure(raw_path: str, rows, path: str) -> None:
    raw = list(csv.DictReader(open(raw_path, newline="")))
    if not raw:
        print(f"skip {path}: {raw_path} has no rows")
        return
    size = max(int(r["size_bytes"]) for r in raw)
    data: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in raw:
        if int(r["size_bytes"]) == size:
            data[(r["scenario"], r["api"])].append(int(r["reg_ns"]) / 1e3)
    scenarios = [s for s in SCENARIOS if any(k[0] == s for k in data)]

    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(4.2 * len(scenarios), 3.7), squeeze=False
    )
    for ax, sc in zip(axes[0], scenarios):
        for api, st in API_STYLE.items():
            vals = sorted(data.get((sc, api), []))
            if not vals:
                continue
            n = len(vals)
            ax.step(
                vals,
                [(i + 1) / n for i in range(n)],
                where="post",
                color=st["color"],
                linewidth=2,
                label=f"{st['label']} (n={n})",
            )
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(SCENARIO_TITLES.get(sc, sc))
        ax.set_xlabel("reg latency (µs, log)")
    axes[0][0].set_ylabel("fraction of samples ≤ x")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), fontsize=9)
    fig.suptitle(
        f"Per-sample reg latency distribution at {_pretty_size(size)}",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    _footer(fig, rows)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", help="summary CSV from benchmark_reg_overhead.py --csv")
    p.add_argument("--raw-csv", help="per-sample CSV from --raw-csv")
    p.add_argument("--out-dir", default="figures")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows, table = _load_summary(args.csv)
    out = lambda name: os.path.join(args.out_dir, name)  # noqa: E731

    _latency_figure(
        table, rows, "reg", "Registration latency: reg() vs reg_compress_only()",
        out("reg_latency.png"),
    )
    _savings_figure(table, rows, out("reg_savings.png"))
    _latency_figure(
        table, rows, "lifecycle", "reg + dereg lifecycle latency",
        out("lifecycle.png"),
    )
    if args.raw_csv:
        _ecdf_figure(args.raw_csv, rows, out("reg_ecdf.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
