"""
ShapiqApproach — shapiq.TreeExplainer, interventional and path-dependent.

Covers six tasks, three per mode:

============================================ ================== =============================
Task                                         shapiq ``mode``    settings
============================================ ================== =============================
``background_shap``                          interventional     ``max_order=1, index="SV"``
``background_shap_interactions``             interventional     ``max_order=2, index="SII"``
``background_shap_interactions_order_3``     interventional     ``max_order=3, index="SII"``
``path_dependent_shap``                      pathdependent      ``max_order=1, index="SV"``
``path_dependent_interactions``              pathdependent      ``max_order=2, index="SII"``
``path_dependent_interactions_order_3``      pathdependent      ``max_order=3, index="SII"``
============================================ ================== =============================

What is timed
-------------
shapiq's own algorithms, the way ``TreeExplainer.explain_X`` runs them:

    build   = TreeExplainer(...) construction + the computation explainer it builds
    per row = explain(x) + the row's share of assembling the InteractionValuesBatch

    total   = build + n × per row

Three things changed in shapiq 1.9.0 and are handled here (older versions skip them):

- **Backend switch.**  ``TreeExplainer(backend="auto")`` routes interventional inputs
  with ``n × m >= 100_000`` to Woodelf.  This approach always passes
  ``backend="shapiq"``: it measures shapiq's own algorithms, the other side of that switch.
- **Lazy build.**  The computation explainer (``QuadratureTreeSHAP`` or
  ``InterventionalTreeSHAPIQ``) is built on the first explanation.  It is built here
  explicitly (``_init_explainers``) inside the build timing, so the one-off cost is counted
  once and never multiplied by ``n`` in the extrapolation below.
- **Batch output.**  ``explain_X`` returns an ``InteractionValuesBatch``, assembled from the
  per-row results by a Python loop over rows and interactions.  That cost is linear in ``n``,
  so it is timed on the first ``conversion_sample`` rows and charged per row.

Time budget
-----------
Both modes explain **one instance at a time** — ``explain_X`` is a plain Python loop over
rows — and the per-row cost is stable across rows.  Rather than running cells whose ``n``
is far past the crossing to completion, this approach explains rows until
``time_budget_s`` is spent, then extrapolates linearly in ``n``:

    total = build + (loop_time / rows_done + batch_per_row) × n

and marks the result ``is_estimated=True``.  Extrapolation is linear in the one dimension
that really is linear; ``m`` is never extrapolated, since the full background set is always
passed to the explainer.

Worst-case cost of a single cell is therefore ``build + one instance``: one row must always
be explained to have anything to extrapolate from, and a row that blows the whole budget on
its own stops the loop immediately.  ``min_instances`` only holds the loop open while rows
are *cheap*, where a single sample would be noise.
"""

from __future__ import annotations

import inspect
import time
from typing import Optional

import numpy as np
import pandas as pd

from treebranchmarks.core.approach import Approach, ApproachOutput
from treebranchmarks.core.model import TrainedModel
from treebranchmarks.methods.builtin import SHAPIQ


class ShapiqApproach(Approach):
    """shapiq.TreeExplainer for orders 1, 2 and 3, interventional or path-dependent."""

    name = "shapiq"
    method = SHAPIQ
    description = (
        "shapiq.TreeExplainer with backend='shapiq' (shapiq's own algorithms; the batch "
        "assembly of explain_X is included). Explains one row at a time; runs are capped by "
        "a wall-clock budget and extrapolated linearly in n."
    )

    def __init__(
        self,
        time_budget_s: float = 60.0,
        min_instances: int = 3,
        conversion_sample: int = 256,
    ) -> None:
        """
        Parameters
        ----------
        time_budget_s : float
            Wall-clock budget for the per-row explanation loop.  Once exceeded,
            the remaining rows are extrapolated instead of explained.
        min_instances : int
            Keep explaining rows up to this count even after the budget is spent,
            so extrapolation never rests on a single noisy sample.  Ignored once a
            single row costs more than the whole budget — there, one sample is
            already decisive and a second would only double the bill.
        conversion_sample : int
            Number of explained rows kept to time the ``InteractionValuesBatch``
            assembly of ``explain_X`` (shapiq >= 1.9.0).  Keeping every row would hold
            thousands of interaction dicts in memory for nothing: the assembly is
            linear in the number of rows.
        """
        self.time_budget_s = time_budget_s
        self.min_instances = max(1, min_instances)
        self.conversion_sample = max(1, conversion_sample)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _backend_kwargs(shapiq_module) -> dict:
        """``backend="shapiq"`` where TreeExplainer has the switch (shapiq >= 1.9.0)."""
        params = inspect.signature(shapiq_module.TreeExplainer.__init__).parameters
        return {"backend": "shapiq"} if "backend" in params else {}

    @staticmethod
    def _batch_class():
        """``InteractionValuesBatch`` (shapiq >= 1.9.0), or None where explain_X returns a list."""
        try:
            from shapiq.interaction_values import InteractionValuesBatch
        except ImportError:
            return None
        return InteractionValuesBatch

    def _run(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
        max_order: int,
        mode: str = "interventional",
    ) -> ApproachOutput:
        import shapiq

        if mode == "interventional" and X_background is None:
            raise ValueError("Interventional shapiq tasks require X_background.")

        X_e = np.asarray(X_explain.to_numpy(dtype=np.float64))
        n = len(X_e)

        # Classification models are explained on the positive class, matching the
        # single-output raw margin Woodelf returns.
        class_index = 1 if hasattr(trained_model.raw_model, "predict_proba") else None

        # reference_dataset is meaningful only in interventional mode; path-dependent
        # reads the coverage off the tree itself and takes no background at all.
        reference_dataset = (
            np.asarray(X_background.to_numpy(dtype=np.float64))
            if mode == "interventional"
            else None
        )

        t0 = time.perf_counter()
        explainer = shapiq.TreeExplainer(
            model=trained_model.raw_model,
            mode=mode,
            reference_dataset=reference_dataset,
            max_order=max_order,
            index="SV" if max_order == 1 else "SII",
            class_index=class_index,
            **self._backend_kwargs(shapiq),
        )
        # shapiq >= 1.9.0 builds the computation explainer on the first explanation.
        # Build it now, so the one-off cost lands in build_s and is never multiplied by n.
        if not getattr(explainer, "_explainers_initialized", True):
            explainer._init_explainers()
        build_s = time.perf_counter() - t0

        batch_class = self._batch_class()
        sample = []
        loop_s = 0.0
        done = 0
        for i in range(n):
            t1 = time.perf_counter()
            values = explainer.explain(X_e[i])
            loop_s += time.perf_counter() - t1
            done += 1
            if batch_class is not None and len(sample) < self.conversion_sample:
                sample.append(values)

            # Stop once the budget is spent.  min_instances holds the loop open past
            # that point only while rows are cheap enough that a handful of them still
            # fits the budget — when the average row already costs more than its share
            # (budget / min_instances), further samples just multiply the bill without
            # sharpening an estimate that is already stable.
            if loop_s > self.time_budget_s and (
                done >= self.min_instances
                or loop_s / done > self.time_budget_s / self.min_instances
            ):
                break

        # explain_X's batch assembly: linear in the number of rows, timed on the sample.
        batch_per_row = 0.0
        if sample:
            t2 = time.perf_counter()
            batch_class.from_interaction_values(sample)
            batch_per_row = (time.perf_counter() - t2) / len(sample)

        if done == n:
            return ApproachOutput(elapsed_s=build_s + loop_s + batch_per_row * n)

        total = build_s + (loop_s / done + batch_per_row) * n
        return ApproachOutput(
            elapsed_s=total,
            is_estimated=True,
            estimation_description=(
                f"explained {done} of {n} rows in {loop_s:.1f}s "
                f"(budget {self.time_budget_s:.0f}s), extrapolated linearly in n; "
                f"explainer build ({build_s:.2f}s) counted once; "
                f"batch assembly {batch_per_row * 1e3:.3f} ms/row"
            ),
        )

    # ------------------------------------------------------------------
    # Task methods
    # ------------------------------------------------------------------

    def background_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, max_order=1)

    def background_shap_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, max_order=2)

    def background_shap_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, X_background, max_order=3)

    def path_dependent_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, max_order=1, mode="pathdependent")

    def path_dependent_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, max_order=2, mode="pathdependent")

    def path_dependent_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return self._run(trained_model, X_explain, None, max_order=3, mode="pathdependent")
