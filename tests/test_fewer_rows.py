"""Tests for time_on_fewer_rows and its use by WoodelfApproach on deep trees."""

import pandas as pd
import pytest

from treebranchmarks.core.approach import time_on_fewer_rows
from treebranchmarks.core.model import ModelConfig, TrainedModel
from treebranchmarks.core.params import EnsembleType, TreeParameters
import treebranchmarks.methods.woodelf_explainer_method as woodelf_method


def _affine(fixed_s, per_row_s, calls):
    def time_rows(rows):
        calls.append(rows)
        return fixed_s + per_row_s * rows
    return time_rows


def test_cheap_run_reaches_all_rows():
    calls = []
    out = time_on_fewer_rows(_affine(1.0, 0.001, calls), 10_000, budget_s=600)
    assert calls == [10, 100, 1_000, 10_000]
    assert not out.is_estimated
    assert out.elapsed_s == pytest.approx(11.0)


def test_expensive_run_is_extrapolated_with_the_fixed_cost_counted_once():
    calls = []
    out = time_on_fewer_rows(_affine(100.0, 1.0, calls), 10_000, budget_s=600)
    assert calls == [10, 100]  # 1,000 rows would take 1,100 s
    assert out.is_estimated
    assert out.elapsed_s == pytest.approx(100.0 + 10_000)
    assert out.estimation_description == "ran 10, 100 of 10,000 rows, extrapolated linearly in n"


def test_few_rows_run_once():
    calls = []
    out = time_on_fewer_rows(_affine(5.0, 1.0, calls), 7, budget_s=0)
    assert calls == [7]
    assert not out.is_estimated


def test_noise_never_makes_the_line_decrease():
    times = iter([50.0, 40.0])
    out = time_on_fewer_rows(lambda rows: next(times), 10_000, budget_s=0)
    assert out.is_estimated
    assert out.elapsed_s == pytest.approx(40.0)


class _FakeExplainer:
    """Stands in for WoodelfExplainer and records the rows and tree_limit of every call."""
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def shap_interaction_values(self, X, tree_limit=None, **kwargs):
        _FakeExplainer.calls.append((len(X), tree_limit))


def _trained(D, T):
    params = TreeParameters(T=T, D=D, L=100.0, F=3, ensemble_type=EnsembleType.LIGHTGBM)
    config = ModelConfig(ensemble_type=EnsembleType.LIGHTGBM, hyperparams={"max_depth": D})
    return TrainedModel(raw_model=None, config=config, params=params, train_time_s=0.0, dataset_name="test")


@pytest.mark.parametrize("T, tree_limit, note", [
    (1, None, "D=30 > 15: ran 10, 100 of 1,000 rows, extrapolated linearly in n"),
    (10, 1, "D=30 > 15: ran with tree_limit=1, extrapolated ×10 trees; "
            "ran 10, 100 of 1,000 rows, extrapolated linearly in n"),
])
def test_woodelf_times_deep_interactions_on_fewer_rows(monkeypatch, T, tree_limit, note):
    monkeypatch.setattr(woodelf_method, "WoodelfExplainer", _FakeExplainer)
    monkeypatch.setattr(woodelf_method.WoodelfApproach, "_ROWS_BUDGET_S", 0)
    _FakeExplainer.calls = []
    X = pd.DataFrame({"a": range(1_000), "b": range(1_000), "c": range(1_000)})
    out = woodelf_method.WoodelfApproach().background_shap_interactions(_trained(D=30, T=T), X, X)
    assert _FakeExplainer.calls == [(10, tree_limit), (100, tree_limit)]
    assert out.is_estimated
    assert out.estimation_description == note


def test_woodelf_version_times_deep_interactions_on_fewer_rows(monkeypatch, tmp_path):
    from treebranchmarks.methods.woodelf_version_method import WoodelfVersionApproach

    rows_per_run = []

    def fake_runner(self, args, env):  # the runner multiplies one tree by T itself
        rows_per_run.append(len(pd.read_pickle(args["x_explain_path"])))
        return {"elapsed_s": 10.0 * args["T"], "is_estimated": args["T"] > 1}

    monkeypatch.setattr(WoodelfVersionApproach, "_ensure_install", lambda self: tmp_path)
    monkeypatch.setattr(WoodelfVersionApproach, "_call_runner", fake_runner)
    monkeypatch.setattr(WoodelfVersionApproach, "_ROWS_BUDGET_S", 0)
    X = pd.DataFrame({"a": range(1_000), "b": range(1_000), "c": range(1_000)})
    out = WoodelfVersionApproach("v0.5.4").background_shap_interactions(_trained(D=30, T=10), X, X)
    assert rows_per_run == [10, 100]
    assert out.is_estimated
    assert out.elapsed_s == pytest.approx(100.0)
    assert out.estimation_description == (
        "D=30 > 15: ran with tree_limit=1, extrapolated ×10 trees; "
        "ran 10, 100 of 1,000 rows, extrapolated linearly in n"
    )


def test_woodelf_shallow_interactions_run_every_row(monkeypatch):
    monkeypatch.setattr(woodelf_method, "WoodelfExplainer", _FakeExplainer)
    _FakeExplainer.calls = []
    X = pd.DataFrame({"a": range(1_000), "b": range(1_000), "c": range(1_000)})
    out = woodelf_method.WoodelfApproach().background_shap_interactions(_trained(D=6, T=10), X, X)
    assert _FakeExplainer.calls == [(1_000, None)]
    assert not out.is_estimated
