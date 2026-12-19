"""
WoodelfApproach — WoodelfExplainer covering all 4 task types.

On CPU, ``WoodelfExplainer.calc_metric`` dispatches through ``hybrid_woodelf``,
which switches to the sparse (MN/LTS) path once the tree is deeper than the
high-depth thresholds.  The sparse path covers Shapley/Banzhaf values *and*
interaction values, with and without a background, so no depth is out of reach
any more — the depth limits below are purely runtime shortcuts, not capability
limits:

- path_dependent_shap:          no limit
- path_dependent_interactions:  extrapolate when D > 15
- background_shap:              extrapolate when D > 18
- background_shap_interactions: extrapolate when D > 15

(each only when T > 1).  How long the deep background cells take depends on the
woodelf version: from 0.5.3 sparse WOODELF computes the valid pairs only and grows
about linearly in n + m on deep trees, while woodelf 0.4.8's sparse path grows faster
(depth 30: 10.6 s, 23 s, 62 s as n and m double twice), which extrapolates to hours
on the fraud depth-sweep cells with n = 100k, m = 400k.  ``woodelf_version_method``
marks those cells not supported for versions before 0.5.3.

The GPU variant still goes through ``woodelf_for_high_depth`` (calc_metric only
takes the hybrid path when ``GPU=False``), so it keeps the memory-crash depths.
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd

from treebranchmarks.core.approach import Approach, ApproachOutput
from treebranchmarks.core.model import TrainedModel
from treebranchmarks.methods.builtin import WOODELF
from woodelf import WoodelfExplainer


# ---------------------------------------------------------------------------
# WoodelfApproach
# ---------------------------------------------------------------------------

class WoodelfApproach(Approach):
    """WoodelfExplainer implementation covering all 4 task types."""

    name = "Woodelf"
    method = WOODELF
    description = "Woodelf TreeExplainer implementation."

    _BG_SHAP_TREE_LIMIT_DEPTH  = 18   # background_shap: extrapolate when D > this
    _IV_TREE_LIMIT_DEPTH       = 15   # PD/BG interactions: extrapolate when D > this
    # Memory-crash depths — None means "handled by the sparse path at any depth".
    _BG_SHAP_CRASH_DEPTH       = None
    _IV_CRASH_DEPTH            = None
    GPU                        = False

    # ------------------------------------------------------------------
    # Private helper
    # ------------------------------------------------------------------

    def _run(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
        tree_limit_depth: Optional[int],
        memory_crash_depth: Optional[int],
        feature_perturbation: str,
        use_interactions: bool,
    ) -> ApproachOutput:
        D, T = trained_model.params.D, trained_model.params.T

        if memory_crash_depth is not None and D >= memory_crash_depth:
            return ApproachOutput(elapsed_s=0.0, memory_crash=True)

        if feature_perturbation == "interventional":
            if X_background is None:
                raise ValueError("WoodelfApproach interventional tasks require X_background.")
            explainer = WoodelfExplainer(
                trained_model.raw_model,
                data=X_background,
                feature_perturbation="interventional",
                GPU=self.GPU,
            )
        else:
            explainer = WoodelfExplainer(
                trained_model.raw_model,
                feature_perturbation="tree_path_dependent",
                GPU=self.GPU,
            )

        # Extrapolating from one tree is only worth it when there is more than one
        # tree; at T=1 the "extrapolated" run *is* the full run.
        if tree_limit_depth is not None and D > tree_limit_depth and T > 1:
            t0 = time.perf_counter()
            if use_interactions:
                explainer.shap_interaction_values(
                    X_explain, tree_limit=1, include_interaction_with_itself=False,
                    as_df=True, exclude_zero_contribution_features=True
                )
            else:
                explainer.shap_values(X_explain, tree_limit=1)
            elapsed = time.perf_counter() - t0
            return ApproachOutput(
                elapsed_s=elapsed * T,
                is_estimated=True,
                estimation_description=(
                    f"D={D} > {tree_limit_depth}: "
                    f"ran with tree_limit=1, extrapolated ×{T} trees"
                ),
            )

        t0 = time.perf_counter()
        if use_interactions:
            explainer.shap_interaction_values(
                X_explain, include_interaction_with_itself=False,
                as_df=True, exclude_zero_contribution_features=True
            )
        else:
            explainer.shap_values(X_explain)
        return ApproachOutput(elapsed_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Task methods
    # ------------------------------------------------------------------

    def path_dependent_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background,
                         None, None, "tree_path_dependent", False)

    def path_dependent_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background,
                         self._IV_TREE_LIMIT_DEPTH, self._IV_CRASH_DEPTH, "tree_path_dependent", True)

    def background_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background,
                         self._BG_SHAP_TREE_LIMIT_DEPTH, self._BG_SHAP_CRASH_DEPTH, "interventional", False)

    def background_shap_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background,
                         self._IV_TREE_LIMIT_DEPTH, self._IV_CRASH_DEPTH, "interventional", True)


# ---------------------------------------------------------------------------
# GPU variant
# ---------------------------------------------------------------------------

class WoodelfGPUApproach(WoodelfApproach):
    """
    WoodelfApproach with GPU=True (requires CuPy: pip install cupy).

    The GPU path bypasses ``hybrid_woodelf`` and always runs
    ``woodelf_for_high_depth``, so the historical memory-crash depths still apply.
    """

    name = "Woodelf GPU"
    description = "Woodelf TreeExplainer implementation accelerated on GPU (CuPy required)."
    GPU = True

    _BG_SHAP_CRASH_DEPTH = 20   # background_shap: crash when D >= this
    _IV_CRASH_DEPTH      = 18   # PD/BG interactions: crash when D >= this
