"""
Woodelf vs shapiq: interventional SHAP and interaction values, orders 1-3.

Finds the n from which Woodelf (``WoodelfIQ``) is faster than shapiq's own algorithms
(``ShapiqApproach``). shapiq 1.9.0 switches to Woodelf when ``n * m >= 100,000``. The
crossings measured here show what that cut-off should be.

One n-sweep mission per (dataset, order, D, m): XGBoost with T = 100, D = 4, 6, 9, 12 and
m = 10 to 10,000. n runs from 1 to 30,000, in half-decades at D = 6 and in decades at the
other depths. shapiq stops after ``SHAPIQ_TIME_BUDGET_S`` and is extrapolated linearly in n.
``python -m benchmarks.woodelf_vs_shapiq_crossings`` prints the crossings.

Needs ``woodelf_explainer==0.5.4`` and ``shapiq==1.9.0`` (Python 3.12+). About 3 h on a
laptop. After upgrading either library, delete ``results/woodelf_vs_shapiq_experiment.json``
and ``cache/method_results/woodelf_vs_shapiq_experiment/``, or the old results are reused.

Run from the project root::

    python -m benchmarks.woodelf_vs_shapiq_experiment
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
