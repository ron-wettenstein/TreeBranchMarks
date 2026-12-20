"""
Approach: a single algorithm implementation that can handle one or more benchmark tasks.

An Approach implements any subset of the four task types:
  - path_dependent_shap
  - path_dependent_interactions
  - background_shap
  - background_shap_interactions

Tasks that the approach does not support return ApproachOutput(not_supported=True).
"""

from __future__ import annotations

import time
from abc import ABC
from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from treebranchmarks.core.method import Method
from treebranchmarks.core.model import TrainedModel


# ---------------------------------------------------------------------------
# ApproachOutput
# ---------------------------------------------------------------------------

@dataclass
class ApproachOutput:
    """Raw output of a single approach invocation."""

    elapsed_s: float          # wall-clock time for this invocation
    is_estimated: bool = False    # True if elapsed_s was extrapolated internally
    not_supported: bool = False   # True if the approach cannot handle this input
    memory_crash: bool = False    # True if the approach would exhaust memory on this input
    estimation_description: str = ""  # human-readable note on how estimation was done


def time_on_fewer_rows(
    time_rows: Callable[[int, float], Optional[float]], n: int, budget_s: float, first_rows: int = 10,
) -> ApproachOutput:
    """
    Time a run on n explained rows in at most budget_s seconds.

    ``time_rows(k, timeout_s)`` returns the seconds the approach takes on the first k rows, or
    None when it stopped the run after timeout_s. It is called on 10, 100, 1,000, ... rows while
    the line through the last two runs predicts that the next run fits in what is left of the
    budget, and the run still going when the budget runs out is stopped. Reaching n gives the
    exact time. Otherwise the time is read off that line at n, so the cost that does not grow
    with the rows (the model and the background) is counted once. A stopped run counts as a run
    that took the time it was given. With fewer than two runs the output is not supported.
    """
    def on_line(rows: int) -> float:
        (rows_1, seconds_1), (rows_2, seconds_2) = runs[-2:]
        return seconds_2 + max(0.0, (seconds_2 - seconds_1) / (rows_2 - rows_1)) * (rows - rows_2)

    start = time.perf_counter()
    runs: list[tuple[int, float]] = []
    stopped: Optional[int] = None
    rows = min(n, first_rows)
    while True:
        timeout_s = budget_s - (time.perf_counter() - start)
        seconds = time_rows(rows, timeout_s) if timeout_s > 0 else None
        if seconds is None:
            stopped = rows
            if runs and timeout_s > runs[-1][1]:
                runs.append((rows, timeout_s))
            break
        runs.append((rows, seconds))
        if rows == n:
            return ApproachOutput(elapsed_s=seconds)
        next_rows = min(n, 10 * rows)
        if len(runs) > 1 and time.perf_counter() - start + on_line(next_rows) > budget_s:
            break
        rows = next_rows

    finished = [r for r, _ in runs if r != stopped]
    done = [f"ran {', '.join(f'{r:,}' for r in finished)} of {n:,} rows"] if finished else []
    if stopped is not None:
        done.append(f"stopped the {stopped:,}-row run at the {budget_s / 60:.3g} min budget")
    if len(runs) < 2:
        return ApproachOutput(
            elapsed_s=0.0,
            not_supported=True,
            estimation_description=f"{' and '.join(done)}, too few runs to extrapolate",
        )
    return ApproachOutput(
        elapsed_s=on_line(n),
        is_estimated=True,
        estimation_description=f"{' and '.join(done)}, extrapolated linearly in n",
    )


# ---------------------------------------------------------------------------
# Approach ABC
# ---------------------------------------------------------------------------

class Approach(ABC):
    """
    Base class for a benchmarked algorithm implementation.

    Subclasses override any of the four task methods they support.
    Unsupported tasks automatically return not_supported=True.

    Attributes
    ----------
    name : str
        Unique identifier shown in reports.
    description : str
        Human-readable description shown in the HTML report.
    method : Method | None
        The Method this approach belongs to (drives scoring).
    """

    name: str
    description: str = ""
    method: Optional[Method] = None

    # ------------------------------------------------------------------
    # Task methods (override those you support)
    # ------------------------------------------------------------------

    def path_dependent_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def path_dependent_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def path_dependent_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def background_shap(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def background_shap_interactions(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def background_shap_interactions_order_3(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        return ApproachOutput(elapsed_s=0.0, not_supported=True)

    def model_parsing(
        self,
        trained_model: TrainedModel,
        X_explain: pd.DataFrame,
        X_background: Optional[pd.DataFrame],
    ) -> ApproachOutput:
        """
        Time turning ``trained_model.raw_model`` into an in-memory tree structure.

        Unlike the Shapley tasks this measures setup rather than explanation, so it does
        not use X_background and reads X_explain only for its column names.
        """
        return ApproachOutput(elapsed_s=0.0, not_supported=True)
