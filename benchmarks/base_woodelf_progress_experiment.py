"""
Base Woodelf progress experiment.

Combines all missions from four experiments to compare the full historical
Woodelf algorithm family against the shap reference:
  - shap (SHAPApproach)
  - Woodelf (WoodelfApproach)
  - Woodelf ECAI (WoodelfECAIApproach)
  - Woodelf AAAI (WoodelfAAAIApproach)
  - WoodelfHD (WoodelfHDHistoricalApproach)

Sources
-------
  fraud_detection_experiment     — XGBoost D=6, T=10 on Fraud Detection
  fraud_depth_experiment         — LightGBM medium/high depth sweep on Fraud Detection
  small_dataset_experiment       — XGBoost D=3 T=10 (California Housing) + DecisionTree D=7 (Breast Cancer)
  intrusion_detection_experiment — HistGradientBoosting D=6, T=10 on Intrusion Detection

Woodelf version
---------------
"Woodelf" and "WoodelfHD" run the installed woodelf package; the depth limits below
are set for woodelf 0.5.4 (``pip install woodelf_explainer==0.5.4``).  ECAI and AAAI
are fixed implementations in ``treebranchmarks/tree_algs`` and do not change with it.

What the configured limits are on woodelf >= 0.5.0, by approach:

- **WoodelfHD** (``woodelf_for_high_depth``): WoodelfHD v2 keeps O(2^D_u) memory per
  leaf, D_u being the unique features on the leaf's path.  The WoodelfHD paper measured
  1.9 GB at D_u = 24 and 9.7 GB at D_u = 27, and over 50 GB at D_u = 30, so every task
  is a memory crash once a path holds 30 unique features, instead of Background SHAP
  from D = 20 and the interaction values from D = 18 on woodelf < 0.5.0.  The high-depth
  fraud trees have D_u = D up to D = 30, so D = 20 and D = 25 now run and D >= 30
  crashes.  Each is one tree: 19-26 s at D = 20 on a laptop with 10 rows, and an
  estimated 10-20 min at D = 25 (27x the 2^D_u * D_u work of D = 20).
- **Woodelf** (``WoodelfExplainer``, which runs ``hybrid_woodelf``): no limits.  Sparse
  WOODELF with the valid-pairs classes of woodelf 0.5.3 grows about linearly in n + m on
  the deep trees (D = 30, Background SHAP: 2,000 x 8,000 rows in 6 s, 8,000 x 32,000 in
  26 s; woodelf 0.4.8 took 62 s on the smaller pair), so the Background SHAP
  ``m = 400k, n = 100k`` cells at D >= 25, which older runs reported as not supported,
  run too.  Interactions still extrapolate from one tree when D > 15 and T > 1, and
  Background SHAP when D > 18 and T > 1.
- **Woodelf ECAI / AAAI**: memory crash when D > 10, as before.

Run time: the run behind ``benchmarks/reports/base_woodelf_progress_experiment.html``
spent about 6.5 h computing (WoodelfHD 2.4 h, Woodelf 2.4 h, SHAP 1.4 h, ECAI and AAAI
0.3 h).  Plan a similar time on a Colab High-RAM CPU: woodelf 0.5.4 is faster on the
medium depths, and the depth-20/25 WoodelfHD cells and the deep Woodelf cells are new.

The method cache is keyed by approach name, not woodelf version: before running
locally after a woodelf upgrade, delete ``results/base_woodelf_progress_experiment.json``
and ``cache/method_results/base_woodelf_progress_experiment/woodelf*.json``, or the old
results are served.

Run from the project root:
    python -m benchmarks.base_woodelf_progress_experiment
"""

from pathlib import Path

from treebranchmarks.core.cli import run_experiment_cli
from treebranchmarks import Experiment, Mission
from treebranchmarks.methods.shap_method import SHAPApproach
from treebranchmarks.methods.woodelf_explainer_method import WoodelfApproach
from treebranchmarks.methods.woodelf_historical_methods import (
    WoodelfECAIApproach,
    WoodelfAAAIApproach,
    WoodelfHDHistoricalApproach,
)
from benchmarks.fraud_detection_experiment import build_missions as fraud_detection_missions
from benchmarks.fraud_depth_experiment import build_missions as fraud_depth_missions
from benchmarks.small_dataset_experiment import build_missions as small_dataset_missions
from benchmarks.intrusion_detection_experiment import build_missions as intrusion_detection_missions

CACHE_ROOT  = Path("cache")
RESULTS_DIR = Path("results")

_APPROACHES = [
    SHAPApproach(),
    WoodelfApproach(),
    WoodelfECAIApproach(),
    WoodelfAAAIApproach(),
    WoodelfHDHistoricalApproach(),
]


def build_missions(cache_root: Path = CACHE_ROOT) -> list[Mission]:
    return (
        fraud_detection_missions(cache_root=cache_root, approaches=_APPROACHES)
        + fraud_depth_missions(cache_root=cache_root, approaches=_APPROACHES)
        + small_dataset_missions(cache_root=cache_root, approaches=_APPROACHES)
        + intrusion_detection_missions(cache_root=cache_root, approaches=_APPROACHES)
    )


def build_experiment() -> Experiment:
    return Experiment(
        name="base_woodelf_progress_experiment",
        missions=build_missions(),
        results_dir=RESULTS_DIR,
        force_rerun=False,
        delete_dataset_cache=False,
        delete_model_cache=False,
        delete_results=False,
    )


if __name__ == "__main__":
    run_experiment_cli(build_experiment)
