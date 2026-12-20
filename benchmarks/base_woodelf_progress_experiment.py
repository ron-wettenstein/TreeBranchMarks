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
Set for woodelf 0.5.4. WoodelfHD runs out of memory once a path has 30 unique features, so
fraud depths 20 and 25 now run and depth 30 and above crash. Woodelf runs every cell; on
the deep fraud trees (D > 25) it is timed on fewer rows and extrapolated
(``time_on_fewer_rows``, at most 20 minutes a cell), as some full runs take hours. ECAI and
AAAI still crash above depth 10. The last full run took about 6.5 h. After a woodelf upgrade, delete
``results/base_woodelf_progress_experiment.json`` and
``cache/method_results/base_woodelf_progress_experiment/woodelf*.json`` before running
locally.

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
