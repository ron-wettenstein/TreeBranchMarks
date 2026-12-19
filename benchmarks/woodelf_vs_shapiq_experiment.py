"""
Woodelf vs shapiq — interventional SHAP and interaction values.

Goal
----
Find the **switch point**: the data size from which Woodelf is faster than shapiq's own
algorithms.  shapiq >= 1.9.0 makes this choice itself — ``TreeExplainer(backend="auto")``
hands interventional inputs with ``n × m >= 100_000`` to Woodelf — so the crossing measured
here is what that cut-off should be.  Everything here is interventional (background); the
path-dependent sibling is ``woodelf_vs_shapiq_path_dependent_experiment.py``.

Versions: woodelf 0.5.4 and shapiq 1.9.0 (``pip install woodelf_explainer==0.5.4
shapiq==1.9.0``; shapiq 1.9.0 needs Python >= 3.12).

What is compared
----------------
==================================== ============================================ ==========================================
Task                                 Woodelf (``WoodelfIQ``)                      shapiq (``ShapiqApproach``)
==================================== ============================================ ==========================================
Background SHAP (order 1)            ``ShapleyValues()``                          ``max_order=1, index="SV"``
Background interactions (order 2)    ``GeneralShapleyInteractionValues(1, 2)``    ``max_order=2, index="SII"``
Background interactions (order 3)    ``GeneralShapleyInteractionValues(1, 3)``    ``max_order=3, index="SII"``
==================================== ============================================ ==========================================

The Woodelf side runs the metric and the two calls shapiq's own Woodelf backend makes
(parse + ``hybrid_woodelf``), so its time is what shapiq pays after the switch (measured
within noise of ``TreeExplainer(backend="woodelf")``).  The shapiq side forces
``backend="shapiq"`` and includes the lazy explainer build and ``explain_X``'s batch
assembly.  The values agree to 2.5e-08 (orders 1-3, XGBoost, California Housing, ``D=4``,
``T=20``, ``n=2``, ``m=50``).

Calibration (December 2026, laptop, woodelf 0.5.4, shapiq 1.9.0, XGBoost ``T=100``)
-----------------------------------------------------------------------------------
Both libraries changed shape since the August 2026 run.  shapiq's interventional
per-row cost fell by two to three orders of magnitude (shapiq PR #590) and is now a fixed
part plus a part linear in ``m``; Woodelf costs about the same at every ``n`` and ``m`` up
to 1,000 and about twice that at 10,000.  Probes (``-`` = not probed):

============ == ============================ ========================= ===============================
Dataset      D  shapiq per row (order 1)     Woodelf, order 1 / 2 / 3  crossing n (order 1), m = 10 /
                                                                       100 / 1,000 / 10,000
============ == ============================ ========================= ===============================
California   6  0.45 ms + 3.3 us × m         0.9 / 1.5 / 2.5 s         ~2,000 / 1,100 / 240 / 50
Fraud        6  0.45 ms + 7-12 us × m        0.75 / 1.4 / 2.2 s        ~1,500 / 600 / 100 / 12
California   12 4.7 ms + 15 us × m           21 / - / 66-80 s          ~4,000 / - / 1,200 / -
Fraud        12 3.8 ms + 23 us × m           16 / - / 124-217 s        ~4,000 / - / 600 / -
============ == ============================ ========================= ===============================

So the crossing is no longer a curve of constant ``n × m``: at small ``m`` shapiq's fixed
per-row cost decides it (``n`` in the thousands, whatever ``m`` is), at large ``m`` its
``m``-linear part does (``n × m`` around 5e5), and depth moves it up.  shapiq's current
cut-off (``n × m >= 1e5``) is too eager at large ``m`` and too late at small ``m``.

Sweeps
------
One **n-sweep mission** per (dataset, order, ``D``, ``m``): ``n`` is the single free
variable, so each mission reads as "at this ``m`` and depth, Woodelf leads from n = X".

- ``D = 6`` (XGBoost's default depth) gets the half-decade grid
  ``n = 1, 3, 10, ..., 30,000`` and pins the crossing curve down.
- ``D = 4, 9, 12`` get the decade grid ``n = 1, 10, ..., 10,000`` and show how depth moves
  it.  ``D = 12`` runs ``m = 10`` and ``1,000`` only: Woodelf's order-3 runs cost 1-3 min
  there, and the two ``m`` values bracket the curve.
- ``m = 10, 100, 1,000, 10,000``.  ``n + m`` never exceeds the dataset, so California's
  ``n`` stops at 10,000, and Breast Cancer (569 rows) runs ``m = 10, 100, 250`` with
  ``n`` up to 300 at ``D = 4, 6`` only (its trees stop growing at about depth 6).

``python -m benchmarks.woodelf_vs_shapiq_crossings`` reads the results and prints the
interpolated crossing ``n`` of every sweep, and how shapiq's cut-off and the best rule of
the form ``n × (m + m0) >= C`` fare on the measured cells.

Cost control
------------
shapiq explains rows one at a time until ``SHAPIQ_TIME_BUDGET_S`` is spent and then
extrapolates linearly in ``n`` (marked ``is_estimated`` and still scored).  With per-row
costs of 0.5-200 ms, 10 s is tens to thousands of rows, plenty for a stable estimate.
Woodelf is uncapped.  Estimated run time: about 3 h on a laptop (Colab High-RAM CPU is
slower, plan 4-5 h); Fraud at ``D = 12`` is a third of it.

Results depend on the installed woodelf and shapiq.  After upgrading either, delete
``results/woodelf_vs_shapiq_experiment.json`` and
``cache/method_results/woodelf_vs_shapiq_experiment/`` before running locally, or the old
results are served from the cache.

Run from the project root::

    python -m benchmarks.woodelf_vs_shapiq_experiment

    # only re-time one side
    python -m benchmarks.woodelf_vs_shapiq_experiment --method shapiq
"""

from __future__ import annotations

from pathlib import Path

from treebranchmarks import Experiment
from treebranchmarks.core.cli import run_experiment_cli
from treebranchmarks.core.mission import Mission, MissionConfig
from treebranchmarks.core.model import ModelConfig
from treebranchmarks.core.params import EnsembleType
from treebranchmarks.core.task import Task, TaskType
from treebranchmarks.datasets import CaliforniaHousingDataset, FraudDetectionDataset
from treebranchmarks.datasets.sklearn_datasets import BreastCancerDataset
from treebranchmarks.methods.shapiq_method import ShapiqApproach
from treebranchmarks.methods.woodelfiq_method import WoodelfIQ
from treebranchmarks.models.xgboost_model import XGBoostWrapper

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_ROOT  = Path("cache")
RESULTS_DIR = Path("results")

N_TREES = 100
REFERENCE_DEPTH = 6                 # gets the dense n grid
DEPTHS = [4, 6, 9, 12]
#: m values at D = 12, where every Woodelf order-3 run costs minutes.
M_VALUES_AT_DEPTH_12 = [10, 1_000]

HALF_DECADE_N = [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000]
DECADE_N = [1, 10, 100, 1_000, 10_000]

#: Wall-clock budget for shapiq's per-row loop before it extrapolates in n.
SHAPIQ_TIME_BUDGET_S = 10.0
#: Rows explained past the budget before extrapolating (cheap rows only — a row
#: that costs more than the whole budget stops the loop on its own).
SHAPIQ_MIN_INSTANCES = 3

N_REPEATS = 3   # Task skips repeats once a run exceeds 10 s, so slow cells still run once

_ORDER_TASKS = [
    (1, TaskType.BACKGROUND_SHAP),
    (2, TaskType.BACKGROUND_SHAP_INTERACTIONS),
    (3, TaskType.BACKGROUND_SHAP_INTERACTIONS_ORDER_3),
]

# ---------------------------------------------------------------------------
# Shared approach instances (stateless apart from the budget settings)
# ---------------------------------------------------------------------------

_WOODELF = WoodelfIQ()
_SHAPIQ = ShapiqApproach(
    time_budget_s=SHAPIQ_TIME_BUDGET_S,
    min_instances=SHAPIQ_MIN_INSTANCES,
)


# ---------------------------------------------------------------------------
# Dataset specs
# ---------------------------------------------------------------------------

class _DatasetSpec:
    """A dataset plus the depths, m values and row budget its sweeps use."""

    def __init__(
        self,
        label: str,
        dataset,
        task_type: str,
        rows: int,
        depths: list[int],
        m_values: list[int],
        dense_n_at_every_depth: bool = False,
    ) -> None:
        self.label = label
        self.dataset = dataset
        self.task_type = task_type      # "classification" | "regression"
        self.rows = rows
        self.depths = depths
        self.m_values = m_values
        self.dense_n_at_every_depth = dense_n_at_every_depth

    def wrapper(self) -> XGBoostWrapper:
        return XGBoostWrapper(task_type=self.task_type)

    def m_values_at(self, depth: int) -> list[int]:
        if depth == 12:
            return [m for m in self.m_values if m in M_VALUES_AT_DEPTH_12]
        return self.m_values

    def n_values(self, depth: int, m: int) -> list[int]:
        """The n grid of one sweep, kept to n + m <= rows (sampling without replacement)."""
        dense = depth == REFERENCE_DEPTH or self.dense_n_at_every_depth
        grid = HALF_DECADE_N if dense else DECADE_N
        return [n for n in grid if n + m <= self.rows]


def _dataset_specs() -> list[_DatasetSpec]:
    return [
        _DatasetSpec(
            "california_housing", CaliforniaHousingDataset(), "regression",
            rows=20_640, depths=DEPTHS, m_values=[10, 100, 1_000, 10_000],
        ),
        # 569 rows: n + m must stay within the dataset.  XGBoost's trees stop growing at
        # about depth 6 here, so deeper configs would only repeat D = 6.  Cheap enough
        # for the dense n grid at both depths.
        _DatasetSpec(
            "breast_cancer", BreastCancerDataset(), "classification",
            rows=569, depths=[4, 6], m_values=[10, 100, 250],
            dense_n_at_every_depth=True,
        ),
        _DatasetSpec(
            "fraud_detection", FraudDetectionDataset(), "classification",
            rows=590_540, depths=DEPTHS, m_values=[10, 100, 1_000, 10_000],
        ),
    ]


# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------

def _xgb_config(depth: int) -> ModelConfig:
    return ModelConfig(
        ensemble_type=EnsembleType.XGBOOST,
        hyperparams={
            "max_depth": depth,
            "n_estimators": N_TREES,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_jobs": -1,
        },
        random_state=42,
    )


def _task(task_type: TaskType) -> Task:
    return Task(
        task_type=task_type,
        approaches=[_WOODELF, _SHAPIQ],
        n_repeats=N_REPEATS,
        cache_root=CACHE_ROOT,
    )


# ---------------------------------------------------------------------------
# Mission builders
# ---------------------------------------------------------------------------

def _n_sweep_missions(spec: _DatasetSpec) -> list[Mission]:
    """One mission per (depth, interaction order, m), sweeping n across the crossing."""
    missions = []
    for depth in spec.depths:
        model_wrappers = {_xgb_config(depth): spec.wrapper()}
        for order, task_type in _ORDER_TASKS:
            for m in spec.m_values_at(depth):
                missions.append(Mission(MissionConfig(
                    dataset=spec.dataset,
                    model_wrappers=model_wrappers,
                    tasks=[_task(task_type)],
                    n_values=spec.n_values(depth, m),
                    m_values=[m],
                    name=f"{spec.label} order-{order} sweep_n (m={m}, D={depth})",
                    cache_root=CACHE_ROOT,
                )))
    return missions


def build_missions() -> list[Mission]:
    missions: list[Mission] = []
    for spec in _dataset_specs():
        missions += _n_sweep_missions(spec)
    return missions


_SUMMARY_HTML = (
    Path(__file__).parent.parent
    / "treebranchmarks" / "report" / "benchmark_summaries"
    / "woodelf_vs_shapiq_summary.html"
)


def build_experiment() -> Experiment:
    return Experiment(
        name="woodelf_vs_shapiq_experiment",
        missions=build_missions(),
        results_dir=RESULTS_DIR,
        force_rerun=False,
        delete_dataset_cache=False,
        delete_model_cache=False,
        delete_results=False,
        summary_html_path=_SUMMARY_HTML,
    )


if __name__ == "__main__":
    run_experiment_cli(build_experiment)
