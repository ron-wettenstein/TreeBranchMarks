"""
Woodelf versions experiment: 0.4.8 vs 0.5.4.

The same comparison as ``woodelf_versions_experiment`` (the full
base_woodelf_progress_experiment mission suite, shap as the reference), for the
last 0.4 release against the latest one:

  - SHAP            (SHAPApproach)
  - Woodelf v0.4.8  (WoodelfVersionApproach "v0.4.8", 2026-09-12)
  - Woodelf v0.5.4  (WoodelfVersionApproach "v0.5.4", 2026-12-19)

Between them: WoodelfHD v2, which exploits the symmetry of Shapley values and
computes in place (0.5.0), WoodelfHD v2 for any-order interaction indices (0.5.1),
new WoodelfHD/sparse thresholds by the longest decision pattern (0.5.2, and 0.5.4
with the number of consumers), sparse WOODELF on the valid pairs only (0.5.3).

Each version is installed from its git tag into ``cache/woodelf_versions/{tag}/``
and timed in a subprocess (only the shap_values / shap_interaction_values call is
timed).  Depth limits follow the tag (see ``woodelf_version_method``): v0.4.8 keeps
the BG IV memory crash at D >= 18 and the not-supported mark on the deep
``m = 400k, n = 100k`` Background SHAP cells (D >= 25); v0.5.4 runs every cell, with
BG IV extrapolated from one tree when D > 15 and T > 1.

Sources (same as base_woodelf_progress_experiment)
---------------------------------------------------
  fraud_detection_experiment
  fraud_depth_experiment
  small_dataset_experiment
  intrusion_detection_experiment

Run time: the June 2026 versions run spent about 2.4 h computing SHAP and 1.5-2.4 h
per woodelf version, plus pickling each cell's data for the subprocess.  v0.5.4 adds
the deep cells v0.4.x could not run (Background SHAP m=400k n=100k at D >= 25, BG IV
at D >= 18).

Run from the project root:
    python -m benchmarks.woodelf_versions_0_4_8_vs_0_5_4_experiment
"""

from pathlib import Path

from treebranchmarks.core.cli import run_experiment_cli
from treebranchmarks import Experiment
from treebranchmarks.methods.shap_method import SHAPApproach
from treebranchmarks.methods.woodelf_version_method import WoodelfVersionApproach
from benchmarks.fraud_detection_experiment import build_missions as fraud_detection_missions
from benchmarks.fraud_depth_experiment import build_missions as fraud_depth_missions
from benchmarks.small_dataset_experiment import build_missions as small_dataset_missions
from benchmarks.intrusion_detection_experiment import build_missions as intrusion_detection_missions

CACHE_ROOT  = Path("cache")
RESULTS_DIR = Path("results")

_APPROACHES = [
    SHAPApproach(),
    WoodelfVersionApproach("v0.4.8", cache_root=CACHE_ROOT),
    WoodelfVersionApproach("v0.5.4", cache_root=CACHE_ROOT),
]


def build_missions(cache_root: Path = CACHE_ROOT):
    return (
        fraud_detection_missions(cache_root=cache_root, approaches=_APPROACHES)
        + fraud_depth_missions(cache_root=cache_root, approaches=_APPROACHES)
        + small_dataset_missions(cache_root=cache_root, approaches=_APPROACHES)
        + intrusion_detection_missions(cache_root=cache_root, approaches=_APPROACHES)
    )


def build_experiment() -> Experiment:
    return Experiment(
        name="woodelf_versions_0_4_8_vs_0_5_4_experiment",
        missions=build_missions(),
        results_dir=RESULTS_DIR,
        force_rerun=False,
        delete_dataset_cache=False,
        delete_model_cache=False,
        delete_results=False,
    )


if __name__ == "__main__":
    run_experiment_cli(build_experiment)
