"""
ShapExperimentalApproach: shap from a git ref (default main) with enable_experimental=True.

The ref is pip-installed into cache/shap_versions/{ref}/, which builds shap's C++ extension
and needs a C++ compiler. Every run goes through ``_shap_runner.py`` in a subprocess with that
directory first on PYTHONPATH, so it can be compared with the installed shap release.

Path-dependent tasks skip the XGBoost / LightGBM native SHAP that TreeExplainer calls by
default and run shap's own C++ code (Quadrature-TreeSHAP). Background SHAP gets every
background row. Above depth 16 (more than 16 features on a path) shap takes its pairwise
traversal, whose time grows with n x m. Then the time is estimated as in SHAPApproach: it
runs on at most 10,000 rows and 100 background rows and is scaled by n / 10,000 and m / 100.
Every cell is timed on fewer rows (``time_on_fewer_rows``) within 20 minutes.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
import shap

from treebranchmarks.core.approach import Approach, ApproachOutput, time_on_fewer_rows
from treebranchmarks.core.model import TrainedModel
from treebranchmarks.methods.builtin import SHAP_EXPERIMENTAL
from treebranchmarks.methods.woodelf_version_method import _call_runner

_SHAP_REPO = "https://github.com/shap/shap.git"
_RUNNER = Path(__file__).parent / "_shap_runner.py"

#: shap's kMaxPatternBits: trees with more distinct features on a path use the pairwise traversal.
_PATTERN_FEATURES = 16


def _uses_patterns(trained_model: TrainedModel) -> bool:
    """Whether no root-to-leaf path has more than 16 distinct features, so shap can use patterns."""
    if trained_model.params.D <= _PATTERN_FEATURES:
        return True
    for tree in shap.TreeExplainer(trained_model.raw_model).model.trees:
        stack = [(0, frozenset())]
        while stack:
            node, used = stack.pop()
            if tree.children_left[node] < 0:
                if len(used) > _PATTERN_FEATURES:
                    return False
                continue
            used = used | {tree.features[node]}
            stack += [(tree.children_left[node], used), (tree.children_right[node], used)]
    return True


class ShapExperimentalApproach(Approach):
    """
    shap.TreeExplainer(enable_experimental=True) from a git ref of shap, in a subprocess.

    Parameters
    ----------
    ref : str
        A git branch, tag or commit of shap (default "main").
    repo : str
        Git URL or local path of the shap repository.
    cache_root : Path
        Root of the treebranchmarks cache (default "cache").
    """

    method = SHAP_EXPERIMENTAL
    _ROWS_BUDGET_S = 1200         # every cell is timed on fewer rows within this budget
    _TRAVERSAL_ROWS = 10_000      # rows of the pairwise traversal, scaled by n / 10,000
    _TRAVERSAL_BACKGROUND = 100   # background rows of the pairwise traversal, scaled by m / 100

    def __init__(self, ref: str = "main", repo: str = _SHAP_REPO, cache_root: Path = Path("cache")) -> None:
        self.ref = ref
        self.repo = repo
        self._cache_root = Path(cache_root)
        self.name = f"SHAP@{ref} (experimental)"
        self.description = (
            f"shap from git ref '{ref}', TreeExplainer(enable_experimental=True); "
            "path-dependent tasks on shap's own C++ code instead of the XGBoost / LightGBM one."
        )
        self._install_dir: Optional[Path] = None

    def _ensure_install(self) -> Path:
        """Return the --target directory for this ref, installing it if needed."""
        if self._install_dir is not None:
            return self._install_dir

        install_dir = (self._cache_root / "shap_versions" / self.ref.replace("/", "_")).resolve()
        marker = install_dir / ".installed"
        if not marker.exists():
            install_dir.mkdir(parents=True, exist_ok=True)
            print(f"[shap_experimental] Building shap@{self.ref} into {install_dir} ...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--target", str(install_dir),
                 "--no-deps", f"git+{self.repo}@{self.ref}"],
                check=True,
            )
            version = next(install_dir.glob("shap-*.dist-info")).name[len("shap-"):-len(".dist-info")]
            marker.write_text(version)
        print(f"[shap_experimental] shap@{self.ref} is version {marker.read_text()}")

        self._install_dir = install_dir
        return install_dir

    def _run(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
        feature_perturbation: str,
        use_interactions: bool,
    ) -> ApproachOutput:
        n = len(X_explain)
        m = 0 if X_background is None else len(X_background)
        n_run, m_run = n, m
        if feature_perturbation == "interventional":
            if X_background is None:
                raise ValueError("ShapExperimentalApproach.background_shap requires X_background.")
            if not _uses_patterns(trained_model):
                # The pairwise traversal takes time n x m: estimate it from fewer rows
                n_run = min(n, self._TRAVERSAL_ROWS)
                if m > self._TRAVERSAL_BACKGROUND:
                    X_background = X_background.sample(self._TRAVERSAL_BACKGROUND, random_state=42)
                    m_run = self._TRAVERSAL_BACKGROUND
        scale = (n / n_run) * (m / m_run if m else 1.0)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(self._ensure_install()) + os.pathsep + env.get("PYTHONPATH", "")

        with tempfile.TemporaryDirectory() as _tmp:
            tmp = Path(_tmp)
            model_path = tmp / "model.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(trained_model.raw_model, f)
            x_explain_path = tmp / "x_explain.pkl"
            x_bg_path = tmp / "x_background.pkl"
            if X_background is not None:
                X_background.to_pickle(x_bg_path)

            args = {
                "model_pickle_path": str(model_path),
                "x_explain_path": str(x_explain_path),
                "x_background_path": str(x_bg_path) if X_background is not None else None,
                "feature_perturbation": feature_perturbation,
                "use_interactions": use_interactions,
            }

            def time_rows(rows: int, timeout_s: Optional[float] = None) -> Optional[float]:
                X_explain.iloc[:rows].to_pickle(x_explain_path)
                result = _call_runner(args, env, timeout_s, self.name, runner=_RUNNER)
                return None if result is None else result["elapsed_s"]

            out = time_on_fewer_rows(time_rows, n_run, self._ROWS_BUDGET_S)

        if out.not_supported or scale == 1.0:
            return out
        notes = [
            f"more than {_PATTERN_FEATURES} features on a path (pairwise traversal, time n x m): ran with "
            f"n={n_run:,}, m={m_run:,}, extrapolated ×{scale:,.1f} to n={n:,}, m={m:,}"
        ]
        if out.is_estimated:
            notes.append(out.estimation_description)
        return ApproachOutput(
            elapsed_s=out.elapsed_s * scale, is_estimated=True, estimation_description="; ".join(notes),
        )

    def path_dependent_shap(self, trained_model, X_explain, X_background) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, "tree_path_dependent", False)

    def path_dependent_interactions(self, trained_model, X_explain, X_background) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, "tree_path_dependent", True)

    def background_shap(self, trained_model, X_explain, X_background) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, "interventional", False)

    # background_shap_interactions: shap has no interventional interaction values (not supported)
