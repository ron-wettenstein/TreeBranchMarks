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

Past its limit a task is timed on one tree and multiplied by T. Interactions are also timed
on fewer rows of that tree (``time_on_fewer_rows``, 10 minute budget): on single deep trees
with m = 400,000 the sparse path takes hours. Before woodelf 0.5.3 the deep background cells
take hours, and ``woodelf_version_method`` marks them not supported there.

The GPU variant still goes through ``woodelf_for_high_depth`` (calc_metric only
takes the hybrid path when ``GPU=False``), so it keeps the memory-crash depths.
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd

from treebranchmarks.core.approach import Approach, ApproachOutput, time_on_fewer_rows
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
    _ROWS_BUDGET_S             = 600  # past the limit, interactions are timed on fewer rows in this budget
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

        def time_rows(rows: int, tree_limit: Optional[int] = None) -> float:
            X = X_explain if rows == len(X_explain) else X_explain.iloc[:rows]
            t0 = time.perf_counter()
            if use_interactions:
                explainer.shap_interaction_values(
                    X, tree_limit=tree_limit, include_interaction_with_itself=False,
                    as_df=True, exclude_zero_contribution_features=True
                )
            else:
                explainer.shap_values(X, tree_limit=tree_limit)
            return time.perf_counter() - t0

        if tree_limit_depth is None or D <= tree_limit_depth:
            return ApproachOutput(elapsed_s=time_rows(len(X_explain)))

        # Past the depth limit: one tree, multiplied by T (at T=1 that is the full run).
        # Interactions on that tree are timed on fewer rows.
        tree_limit = 1 if T > 1 else None
        if use_interactions:
            out = time_on_fewer_rows(
                lambda rows: time_rows(rows, tree_limit), len(X_explain), self._ROWS_BUDGET_S
            )
        else:
            out = ApproachOutput(elapsed_s=time_rows(len(X_explain), tree_limit))
        notes = [f"ran with tree_limit=1, extrapolated ×{T} trees"] if T > 1 else []
        if out.is_estimated:
            notes.append(out.estimation_description)
        if not notes:
            return out
        return ApproachOutput(
            elapsed_s=out.elapsed_s * T,
            is_estimated=True,
            estimation_description=f"D={D} > {tree_limit_depth}: " + "; ".join(notes),
        )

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
