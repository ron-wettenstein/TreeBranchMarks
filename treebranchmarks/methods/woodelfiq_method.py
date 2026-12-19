"""
WoodelfIQ — Woodelf across all six any-order tasks, interventional and path-dependent.

The Woodelf counterpart to
:class:`~treebranchmarks.methods.shapiq_method.ShapiqApproach`, and its mirror
image in shape: one class, two feature-perturbation modes, three interaction
orders each.  Used by ``benchmarks/woodelf_vs_shapiq_experiment.py`` and
``benchmarks/woodelf_vs_shapiq_path_dependent_experiment.py``.

============================================ ================== =============================================
Task                                         Mode               Woodelf metric
============================================ ================== =============================================
``background_shap``                          interventional     ``ShapleyValues()``
``background_shap_interactions``             interventional     ``GeneralShapleyInteractionValues(1, 2)``
``background_shap_interactions_order_3``     interventional     ``GeneralShapleyInteractionValues(1, 3)``
``path_dependent_shap``                      path-dependent     ``ShapleyValues()``
``path_dependent_interactions``              path-dependent     ``GeneralShapleyInteractionValues(1, 2)``
``path_dependent_interactions_order_3``      path-dependent     ``GeneralShapleyInteractionValues(1, 3)``
============================================ ================== =============================================

Mode is carried entirely by ``X_background``: present means interventional,
``None`` means path-dependent — the same switch ``WoodelfExplainer`` itself makes
under ``feature_perturbation="auto"``.

The same work shapiq hands to Woodelf
-------------------------------------
shapiq >= 1.9.0 routes large interventional inputs to Woodelf on its own
(``TreeExplainer(backend="auto")``, see ``TreeExplainer._run_woodelf``).  For
``index="SV"`` it asks for ``ShapleyValues()`` and for ``index="SII"`` with
``max_order=k`` for ``GeneralShapleyInteractionValues(1, k)``, then calls exactly the
two functions timed here:

    load_decision_tree_ensemble_model(model, columns)   # parse
    hybrid_woodelf(ensemble, X_explain, X_background, metric)

So the crossing between this approach and ``ShapiqApproach`` (which forces
``backend="shapiq"``) is the switch point of shapiq's own routing.  shapiq's
wrapper around the call adds little: measured on California Housing
(``D=6``, ``T=100``, ``n=1000``, ``m=1000``, order 1), ``backend="woodelf"``
construction + ``explain_X`` took 0.78 s against 0.78 s for the two calls above.

Orders 2 and 3 ask for every order from 1 up, because shapiq's SII with
``max_order=k`` computes every order up to ``k`` — the two then do equal work.  The
August 2026 version of this benchmark used ``ShapleyInteractionValues()`` for order 2
(pairs only, ``shap`` convention), which computes less than both shapiq and shapiq's
Woodelf backend do.

Why not reuse ``WoodelfApproach``?
----------------------------------
``WoodelfApproach`` goes through ``WoodelfExplainer.shap_values`` /
``.shap_interaction_values``, whose output formatter only knows how to build
pair-keyed columns (``woodelf/explainer.py::_output_formatting`` filters on
``(f1, f2)``).  Order-3 keys are 3-tuples, so that formatter silently drops every
column with ``exclude_zero_contribution_features=True`` and raises
``"cannot handle a non-unique multi-index"`` without it.  Calling the two functions
directly keeps all six tasks on one code path and sidesteps the formatter.  Both the
parse and the computation are timed, mirroring ``ShapiqApproach``, which likewise
counts ``TreeExplainer`` construction.

Agreement with shapiq
---------------------
Verified on woodelf 0.5.4 and shapiq 1.9.0 (``backend="shapiq"``), XGBoost, California
Housing, ``D=4``, ``T=20``; the largest absolute difference over all values:

===== ============================ ============================= ====================
order shapiq equivalent            interventional (n=2, m=50)    path-dependent (n=3)
===== ============================ ============================= ====================
1     ``max_order=1, index="SV"``  1.5e-08                       5.9e-07
2     ``max_order=2, index="SII"`` 2.5e-08                       3.2e-08
3     ``max_order=3, index="SII"`` 2.5e-08                       3.2e-08
===== ============================ ============================= ====================

``GeneralShapleyInteractionValues`` reports SII as shapiq does (no ``shap``-package
halving), so the values compare directly.

Routing note (path-dependent orders 2 and 3)
--------------------------------------------
``GeneralShapleyInteractionValues`` is a ``CardinalityInteractionIndicesMetric``, which
``woodelf_sparse`` supports only with a background set.  ``hybrid_woodelf`` therefore
runs path-dependent orders 2 and 3 on ``woodelf_for_high_depth`` at every depth (in
woodelf 0.5.4 ``use_sparse_approach`` has no path-dependent threshold for it), while
path-dependent order 1 switches to the sparse path above depth 15.
"""

from __future__ import annotations

import inspect
import time
from typing import Optional

import pandas as pd

from treebranchmarks.core.approach import Approach, ApproachOutput
from treebranchmarks.core.model import TrainedModel
from treebranchmarks.methods.builtin import WOODELF


class WoodelfIQ(Approach):
    """Woodelf SHAP / interaction values for orders 1, 2 and 3, in either mode."""

    name = "Woodelf"
    method = WOODELF
    description = (
        "Woodelf any-order values via hybrid_woodelf (the call WoodelfExplainer.calc_metric "
        "and shapiq's Woodelf backend make), interventional or path-dependent. Order k >= 2 "
        "computes orders 1..k, as shapiq's SII does. Model parsing is included in the timing."
    )

    GPU = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _metric(order: int):
        from woodelf.core.cube_metric import GeneralShapleyInteractionValues, ShapleyValues

        if order == 1:
            return ShapleyValues()
        return GeneralShapleyInteractionValues(min_order=1, max_order=order)

    def _run(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
        order: int,
    ) -> ApproachOutput:
        """Time parse + compute.  ``X_background=None`` selects path-dependent mode."""
        from woodelf.core.trees.parse_models import load_decision_tree_ensemble_model
        from woodelf.woodelf_sparse import hybrid_woodelf

        metric = self._metric(order)
        # woodelf >= 0.4.8 prints a progress bar and statistics unless told not to.
        quiet = {"verbose": False} if "verbose" in inspect.signature(hybrid_woodelf).parameters else {}

        t0 = time.perf_counter()
        ensemble = load_decision_tree_ensemble_model(
            trained_model.raw_model, list(X_explain.columns)
        )
        hybrid_woodelf(
            ensemble, X_explain, X_background, metric,
            GPU=self.GPU, model_was_loaded=True, **quiet,
        )
        return ApproachOutput(elapsed_s=time.perf_counter() - t0)

    def _run_interventional(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
        order: int,
    ) -> ApproachOutput:
        """
        As ``_run``, but refuses a missing background set.

        Without this guard a background task invoked with ``m = 0`` would fall
        through to path-dependent mode and silently report the wrong quantity's
        runtime under an interventional task name.
        """
        if X_background is None:
            raise ValueError(
                "Interventional Woodelf tasks require X_background; got None "
                "(check the mission's m_values)."
            )
        return self._run(trained_model, X_explain, X_background, order)

    # ------------------------------------------------------------------
    # Task methods — interventional
    # ------------------------------------------------------------------

    def background_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run_interventional(trained_model, X_explain, X_background, order=1)

    def background_shap_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run_interventional(trained_model, X_explain, X_background, order=2)

    def background_shap_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run_interventional(trained_model, X_explain, X_background, order=3)

    # ------------------------------------------------------------------
    # Task methods — path-dependent
    # ------------------------------------------------------------------

    def path_dependent_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, order=1)

    def path_dependent_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, order=2)

    def path_dependent_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, order=3)


class WoodelfIQGPU(WoodelfIQ):
    """WoodelfIQ with GPU=True (requires CuPy: pip install cupy)."""

    name = "Woodelf GPU"
    description = (
        "Woodelf any-order values via hybrid_woodelf, accelerated on GPU (CuPy required)."
    )
    GPU = True
