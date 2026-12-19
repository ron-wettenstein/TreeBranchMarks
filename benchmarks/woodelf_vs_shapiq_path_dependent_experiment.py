"""
Woodelf vs shapiq — path-dependent SHAP and interaction values.

The path-dependent sibling of ``woodelf_vs_shapiq_experiment.py``.  Same question — from
which ``n`` is Woodelf faster than shapiq's own algorithms? — same datasets, same three
orders, same budget machinery.  There is no ``m``: path-dependent explainers read coverage
off the tree itself and take no background set, so ``n`` is the only data-size axis.

shapiq 1.9.0 never routes path-dependent explanations to Woodelf (``_should_use_woodelf``
returns False outside interventional mode unless ``backend="woodelf"`` is forced).  This
experiment measures whether, and from which ``n``, a path-dependent switch would pay.

Versions: woodelf 0.5.4 and shapiq 1.9.0 (``pip install woodelf_explainer==0.5.4
shapiq==1.9.0``; shapiq 1.9.0 needs Python >= 3.12).

What is compared
----------------
========================================== ============================================== ==========================================
Task                                       Woodelf (``WoodelfIQ``)                        shapiq (``ShapiqApproach``)
========================================== ============================================== ==========================================
Path-dependent SHAP (order 1)              ``ShapleyValues()``                            ``max_order=1, index="SV"``
Path-dependent interactions (order 2)      ``GeneralShapleyInteractionValues(1, 2)``      ``max_order=2, index="SII"``
Path-dependent interactions (order 3)      ``GeneralShapleyInteractionValues(1, 3)``      ``max_order=3, index="SII"``
========================================== ============================================== ==========================================

The values agree to 5.9e-07 (order 1) and 3.2e-08 (orders 2 and 3) on XGBoost, California
Housing, ``D=4``, ``T=20``, ``n=3``.  shapiq runs ``QuadratureTreeSHAP`` (its path-dependent
algorithm since 1.7.0), forced with ``backend="shapiq"``; its lazy explainer build and
``explain_X``'s batch assembly are included.  Woodelf runs the calls shapiq's
``backend="woodelf"`` makes.

Calibration (December 2026, laptop, woodelf 0.5.4, shapiq 1.9.0, XGBoost ``T=100``)
-----------------------------------------------------------------------------------
In August 2026 shapiq's TreeSHAP-IQ cost 1.5-33 s per row at orders 2 and 3, so Woodelf won
from ``n = 1``.  Quadrature costs milliseconds per row at every order, so every order now
has a crossing in the thousands of rows or below:

============ == =========================== ======================== =====================
Dataset      D  shapiq per row, order 1/2/3  Woodelf, order 1 / 2 / 3  crossing n, order 1/2/3
============ == =========================== ======================== =====================
California   6  0.53 / 0.95 / 1.3 ms         0.8 / 1.2 / 2.2 s        ~1,500 / 1,200 / 1,700
Fraud        6  0.44 / 2.9 / 15 ms           1.0 / 1.5 / 2.4 s        ~2,300 / 500 / 150
Breast C.    6  0.12 / - / 0.22 ms           0.08 / - / 0.15 s        ~500 / - / 600
California   12 13.5 / - / 31 ms             21 / - / 73 s            ~1,600 / - / 2,400
Fraud        12 9.5 / - / - ms               17 / - / - s             ~1,700 / - / -
============ == =========================== ======================== =====================

Woodelf's cost is per leaf (Python work for every leaf of every tree), and so is shapiq's
per-row cost, so the crossing ``n`` barely depends on the model's size: it is set by the
depth, the order and the number of features.

Sweeps
------
One **n-sweep mission** per (dataset, order, ``D``).  ``D = 6`` gets the half-decade grid
``n = 1, 3, 10, ..., 30,000``; ``D = 4, 9, 12`` get the decade grid ``n = 1, 10, ..., 10,000``.
California's ``n`` stops at 10,000 (20,640 rows); Breast Cancer runs ``D = 4, 6`` with ``n``
up to its 569 rows, explaining every row in the last point, since its crossing sits near
the dataset size.

``python -m benchmarks.woodelf_vs_shapiq_crossings`` prints the interpolated crossing ``n``
of every sweep.

Cost control
------------
shapiq explains rows until ``SHAPIQ_TIME_BUDGET_S`` is spent and extrapolates linearly in
``n`` (marked ``is_estimated``, still scored).  Estimated run time: about 1 h on a laptop
(Colab High-RAM CPU: plan 1.5 h); Fraud at ``D = 12`` is a third of it.

Results depend on the installed woodelf and shapiq.  After upgrading either, delete
``results/woodelf_vs_shapiq_path_dependent_experiment.json`` and
``cache/method_results/woodelf_vs_shapiq_path_dependent_experiment/`` before running
locally, or the old results are served from the cache.

Run from the project root::

    python -m benchmarks.woodelf_vs_shapiq_path_dependent_experiment

    # only re-time one side
    python -m benchmarks.woodelf_vs_shapiq_path_dependent_experiment --method shapiq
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

HALF_DECADE_N = [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000]
DECADE_N = [1, 10, 100, 1_000, 10_000]

#: Wall-clock budget for shapiq's per-row loop before it extrapolates in n.
SHAPIQ_TIME_BUDGET_S = 10.0
#: Rows explained past the budget before extrapolating (cheap rows only).
SHAPIQ_MIN_INSTANCES = 3

N_REPEATS = 3   # Task skips repeats once a run exceeds 10 s, so slow cells still run once

_ORDER_TASKS = [
    (1, TaskType.PATH_DEPENDENT_SHAP),
    (2, TaskType.PATH_DEPENDENT_INTERACTIONS),
    (3, TaskType.PATH_DEPENDENT_INTERACTIONS_ORDER_3),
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
    """A dataset plus the depths and row budget its sweeps use."""

    def __init__(
        self,
        label: str,
        dataset,
        task_type: str,
        rows: int,
        depths: list[int],
        dense_n_at_every_depth: bool = False,
        explain_every_row: bool = False,
    ) -> None:
        self.label = label
        self.dataset = dataset
        self.task_type = task_type      # "classification" | "regression"
        self.rows = rows
        self.depths = depths
        self.dense_n_at_every_depth = dense_n_at_every_depth
        self.explain_every_row = explain_every_row

    def wrapper(self) -> XGBoostWrapper:
        return XGBoostWrapper(task_type=self.task_type)

    def n_values(self, depth: int) -> list[int]:
        """The n grid of one sweep, kept to the dataset's size."""
        dense = depth == REFERENCE_DEPTH or self.dense_n_at_every_depth
        grid = HALF_DECADE_N if dense else DECADE_N
        n_values = [n for n in grid if n <= self.rows]
        if self.explain_every_row and self.rows not in n_values:
            n_values.append(self.rows)
        return n_values


def _dataset_specs() -> list[_DatasetSpec]:
    return [
        _DatasetSpec(
            "california_housing", CaliforniaHousingDataset(), "regression",
            rows=20_640, depths=DEPTHS,
        ),
        # 569 rows, and the crossing sits near that: the last point explains every row.
        # XGBoost's trees stop growing at about depth 6 here.
        _DatasetSpec(
            "breast_cancer", BreastCancerDataset(), "classification",
            rows=569, depths=[4, 6],
            dense_n_at_every_depth=True, explain_every_row=True,
        ),
        _DatasetSpec(
            "fraud_detection", FraudDetectionDataset(), "classification",
            rows=590_540, depths=DEPTHS,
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
    """One mission per (depth, interaction order), sweeping n across the crossing."""
    missions = []
    for depth in spec.depths:
        model_wrappers = {_xgb_config(depth): spec.wrapper()}
        for order, task_type in _ORDER_TASKS:
            missions.append(Mission(MissionConfig(
                dataset=spec.dataset,
                model_wrappers=model_wrappers,
                tasks=[_task(task_type)],
                n_values=spec.n_values(depth),
                m_values=[0],     # path-dependent: no background set
                name=f"{spec.label} order-{order} sweep_n (D={depth})",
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
    / "woodelf_vs_shapiq_path_dependent_summary.html"
)


def build_experiment() -> Experiment:
    return Experiment(
        name="woodelf_vs_shapiq_path_dependent_experiment",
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
