"""
shap experimental experiment.

Compares on the missions of base_woodelf_progress_experiment:
  - SHAP                     (SHAPApproach): the installed shap release, default TreeExplainer
  - SHAP@main (experimental) (ShapExperimentalApproach): shap's main branch with
                             enable_experimental=True, built from git
  - Woodelf                  (WoodelfApproach): the installed woodelf

Building shap from git needs a C++ compiler. Run from the project root:
    python -m benchmarks.shap_experimental_experiment
"""

from pathlib import Path

from treebranchmarks.core.cli import run_experiment_cli
from treebranchmarks import Experiment, Mission
from treebranchmarks.methods.shap_method import SHAPApproach
from treebranchmarks.methods.shap_experimental_method import ShapExperimentalApproach
from treebranchmarks.methods.woodelf_explainer_method import WoodelfApproach
from benchmarks.fraud_detection_experiment import build_missions as fraud_detection_missions
from benchmarks.fraud_depth_experiment import build_missions as fraud_depth_missions
from benchmarks.small_dataset_experiment import build_missions as small_dataset_missions
from benchmarks.intrusion_detection_experiment import build_missions as intrusion_detection_missions

CACHE_ROOT  = Path("cache")
RESULTS_DIR = Path("results")


def build_missions(cache_root: Path = CACHE_ROOT) -> list[Mission]:
    approaches = [
        SHAPApproach(),
        ShapExperimentalApproach("main", cache_root=cache_root),
        WoodelfApproach(),
    ]
    return (
        fraud_detection_missions(cache_root=cache_root, approaches=approaches)
        + fraud_depth_missions(cache_root=cache_root, approaches=approaches)
        + small_dataset_missions(cache_root=cache_root, approaches=approaches)
        + intrusion_detection_missions(cache_root=cache_root, approaches=approaches)
    )


def build_experiment() -> Experiment:
    return Experiment(
        name="shap_experimental_experiment",
        missions=build_missions(),
        results_dir=RESULTS_DIR,
        force_rerun=False,
        delete_dataset_cache=False,
        delete_model_cache=False,
        delete_results=False,
    )


if __name__ == "__main__":
    run_experiment_cli(build_experiment)
