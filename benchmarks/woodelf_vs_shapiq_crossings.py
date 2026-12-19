"""
Switch points of the Woodelf vs shapiq experiments.

Reads ``results/woodelf_vs_shapiq_experiment.json`` (interventional) and
``results/woodelf_vs_shapiq_path_dependent_experiment.json`` (path-dependent), whichever
exist, and prints two tables:

1. **Crossings** — for every n-sweep (mode, dataset, order, D, m), the ``n`` from which
   Woodelf stays faster than shapiq.  It is interpolated in log-log between the last ``n``
   shapiq wins and the next one; shapiq is linear in ``n`` and Woodelf close to flat, so the
   interpolation is tight.  ``<= n`` means Woodelf already wins at the smallest ``n``,
   ``> n`` that shapiq still wins at the largest.
2. **Rules** — how a routing rule does on the measured cells.  For every cell the rule picks
   one library; its slowdown is the picked time over the faster time.  Rows: shapiq 1.9.0's
   rule (interventional ``n × m >= 100,000``, path-dependent never), and the best rule of
   the form ``n × (m + m0) >= C`` (interventional) or ``n >= C`` (path-dependent), fitted to
   minimise the geometric-mean slowdown, over all orders and per order.

Usage::

    python -m benchmarks.woodelf_vs_shapiq_crossings            # reads results/
    python -m benchmarks.woodelf_vs_shapiq_crossings some/dir   # or another results dir
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

EXPERIMENTS = {
    "interventional": "woodelf_vs_shapiq_experiment",
    "path-dependent": "woodelf_vs_shapiq_path_dependent_experiment",
}

#: shapiq 1.9.0 ``_WOODELF_INTERVENTIONAL_CUTOFF``: interventional n × m at or above it runs Woodelf.
SHAPIQ_CUTOFF = 100_000

_ORDER_BY_TASK = {
    "Background SHAP": 1,
    "Background SHAP Interactions": 2,
    "Background SHAP Interactions (order 3)": 3,
    "Path-Dependent SHAP": 1,
    "Path-Dependent SHAP Interactions": 2,
    "Path-Dependent SHAP Interactions (order 3)": 3,
}

_M0_GRID = [0, 10, 30, 100, 300, 1_000, 3_000]
_C_GRID = [10 ** (k / 20) for k in range(0, 161)]      # 1 .. 1e8, 20 steps per decade


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_cells(results_dir: Path = Path("results")) -> pd.DataFrame:
    """One row per measured cell that has a valid time for both libraries."""
    rows = []
    for mode, name in EXPERIMENTS.items():
        path = Path(results_dir) / f"{name}.json"
        if not path.exists():
            continue
        for mission in json.loads(path.read_text())["missions"]:
            for tr in mission["task_results"]:
                times = {}
                for ar in tr["approach_results"].values():
                    if not ar or ar.get("error") or ar.get("not_supported") or ar.get("memory_crash"):
                        continue
                    if ar.get("runtime_error") or ar["running_time"] <= 0:
                        continue
                    times[ar["method"]] = ar
                if "woodelf" not in times or "shapiq" not in times:
                    continue
                p = tr["params"]
                rows.append({
                    "mode": mode,
                    "dataset": mission["dataset"],
                    "order": _ORDER_BY_TASK[tr["task_name"]],
                    "D": p["D"],
                    "m": p["m"],
                    "n": p["n"],
                    "woodelf_s": times["woodelf"]["running_time"],
                    "shapiq_s": times["shapiq"]["running_time"],
                    "shapiq_estimated": times["shapiq"]["is_estimated"],
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Crossings
# ---------------------------------------------------------------------------

def _crossing(sweep: pd.DataFrame) -> tuple[str, float]:
    """(relation, n) for one sweep sorted by n — see the module docstring."""
    ns = sweep["n"].to_numpy(dtype=float)
    log_ratio = np.log(sweep["woodelf_s"].to_numpy() / sweep["shapiq_s"].to_numpy())
    shapiq_wins = np.flatnonzero(log_ratio > 0)
    if len(shapiq_wins) == 0:
        return "<=", ns[0]
    last = shapiq_wins[-1]
    if last == len(ns) - 1:
        return ">", ns[-1]
    r0, r1 = log_ratio[last], log_ratio[last + 1]
    x0, x1 = math.log(ns[last]), math.log(ns[last + 1])
    return "=", math.exp(x0 + (x1 - x0) * r0 / (r0 - r1))


def crossing_table(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per sweep: the crossing n, n × m there, and Woodelf's speedup at the largest n."""
    rows = []
    keys = ["mode", "dataset", "order", "D", "m"]
    for key, sweep in cells.groupby(keys):
        sweep = sweep.sort_values("n")
        relation, n = _crossing(sweep)
        last = sweep.iloc[-1]
        rows.append({
            **dict(zip(keys, key)),
            "crossing": f"{relation} {n:,.0f}" if relation != "=" else f"{n:,.0f}",
            "crossing_n": n,
            "relation": relation,
            "n_x_m": n * key[-1] if key[-1] else np.nan,
            "speedup_at_max_n": last["shapiq_s"] / last["woodelf_s"],
            "max_n": int(last["n"]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Routing rules
# ---------------------------------------------------------------------------

def _slowdowns(cells: pd.DataFrame, picks_woodelf: np.ndarray) -> np.ndarray:
    picked = np.where(picks_woodelf, cells["woodelf_s"], cells["shapiq_s"])
    best = np.minimum(cells["woodelf_s"], cells["shapiq_s"])
    return picked / best


def _score(cells: pd.DataFrame, picks_woodelf: np.ndarray) -> dict:
    s = _slowdowns(cells, picks_woodelf)
    return {
        "cells": len(cells),
        "geo_mean_slowdown": float(np.exp(np.mean(np.log(s)))),
        "max_slowdown": float(s.max()),
        "wrong_picks": f"{np.mean(s > 1.0 + 1e-12):.0%}",
    }


def _fit(cells: pd.DataFrame, product: Callable[[float], np.ndarray], m0_grid: list[float]) -> tuple:
    """Best (m0, C) of the rule product(m0) >= C by geometric-mean slowdown, then by max."""
    best = None
    log_w, log_s = np.log(cells["woodelf_s"].to_numpy()), np.log(cells["shapiq_s"].to_numpy())
    log_best = np.minimum(log_w, log_s)
    for m0 in m0_grid:
        x = product(m0)
        for c in _C_GRID:
            picked = np.where(x >= c, log_w, log_s) - log_best
            key = (float(np.mean(picked)), float(np.max(picked)))
            if best is None or key < best[0]:
                best = (key, m0, c)
    return best[1], best[2]


def rule_table(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, group in cells.groupby("mode"):
        n = group["n"].to_numpy(dtype=float)
        m = group["m"].to_numpy(dtype=float)
        if mode == "interventional":
            rows.append({"mode": mode, "orders": "1-3", "rule": f"shapiq 1.9.0: n*m >= {SHAPIQ_CUTOFF:,}",
                         **_score(group, n * m >= SHAPIQ_CUTOFF)})
        else:
            rows.append({"mode": mode, "orders": "1-3", "rule": "shapiq 1.9.0: never Woodelf",
                         **_score(group, np.zeros(len(group), dtype=bool))})
        subsets = [("1-3", group)] + [(str(k), g) for k, g in group.groupby("order")]
        for orders, sub in subsets:
            n_s = sub["n"].to_numpy(dtype=float)
            m_s = sub["m"].to_numpy(dtype=float)
            if mode == "interventional":
                m0, c = _fit(sub, lambda m0: n_s * (m_s + m0), _M0_GRID)
                rule = f"fit: n*(m + {m0:,}) >= {c:,.3g}"
                picks = n_s * (m_s + m0) >= c
            else:
                _, c = _fit(sub, lambda m0: n_s, [0])
                rule = f"fit: n >= {c:,.3g}"
                picks = n_s >= c
            rows.append({"mode": mode, "orders": orders, "rule": rule, **_score(sub, picks)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure (for notebooks)
# ---------------------------------------------------------------------------

def plot_interventional_crossings(table: pd.DataFrame, depth: int = 6, ax=None):
    """Crossing n against m at one depth, one line per (dataset, order), with shapiq's cut-off."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    sub = table[(table["mode"] == "interventional") & (table["D"] == depth)]
    for (dataset, order), line in sub.groupby(["dataset", "order"]):
        line = line.sort_values("m")
        exact = line["relation"] == "="
        ax.plot(line["m"], line["crossing_n"], marker="o", alpha=0.85, label=f"{dataset}, order {order}")
        ax.scatter(line.loc[~exact, "m"], line.loc[~exact, "crossing_n"], s=70, facecolors="none",
                   edgecolors="black", zorder=3)
    ms = np.logspace(0, 4.3, 50)
    ax.plot(ms, SHAPIQ_CUTOFF / ms, "k--", label="shapiq 1.9.0 cut-off (n*m = 1e5)")
    ax.set(xscale="log", yscale="log", xlabel="m (background rows)",
           ylabel="n from which Woodelf is faster",
           title=f"Interventional switch point, D = {depth} (circled: beyond the swept n)")
    ax.legend(fontsize=7)
    return ax


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(results_dir: Optional[str] = None) -> None:
    cells = load_cells(Path(results_dir or "results"))
    if cells.empty:
        print("No results found — run the woodelf_vs_shapiq experiments first.")
        return
    table = crossing_table(cells)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        for mode, sub in table.groupby("mode"):
            index = ["dataset", "D", "order"]
            sub = sub.sort_values(index + ["m"])
            print(f"\n=== {mode}: n from which Woodelf is faster ===")
            if mode == "interventional":
                print(sub.pivot_table(index=index, columns="m", values="crossing", aggfunc="first").to_string())
            else:
                print(sub.set_index(index)[["crossing", "speedup_at_max_n", "max_n"]].round(1).to_string())
        print("\n=== routing rules on the measured cells ===")
        print(rule_table(cells).round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
