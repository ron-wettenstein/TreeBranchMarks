"""
Woodelf versions experiment: 0.4.8 vs 0.5.4.

The ``woodelf_versions_experiment`` suite (the base_woodelf_progress_experiment missions)
with SHAP, woodelf v0.4.8 and woodelf v0.5.4. Each version is installed from its git tag
into ``cache/woodelf_versions/{tag}/`` and timed in a subprocess. v0.5.4 runs every cell. On
the deep fraud trees (D > 25) both versions are timed on fewer rows and extrapolated, at most
20 minutes a cell.
v0.4.8 keeps its BG IV memory crash at D >= 18 and skips the Background SHAP cells at
D >= 25 with large n and m, which would take hours (see ``woodelf_version_method``).
About 5-7 h.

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
