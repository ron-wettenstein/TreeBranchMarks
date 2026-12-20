"""
Subprocess runner for ShapExperimentalApproach.

Run with another shap first on PYTHONPATH. Reads a JSON task spec from stdin, runs
shap.TreeExplainer(enable_experimental=True) and writes a JSON result to stdout. Only the
shap_values / shap_interaction_values call is timed.
"""

import inspect
import json
import os
import pickle
import sys
import time

import pandas as pd
import shap


def main() -> None:
    args = json.loads(sys.stdin.read())
    if "enable_experimental" not in inspect.signature(shap.TreeExplainer).parameters:
        raise RuntimeError(f"shap {shap.__version__} ({shap.__file__}) has no enable_experimental option")

    with open(args["model_pickle_path"], "rb") as f:
        raw_model = pickle.load(f)
    X_explain: pd.DataFrame = pd.read_pickle(args["x_explain_path"])

    if args["feature_perturbation"] == "interventional":
        X_background: pd.DataFrame = pd.read_pickle(args["x_background_path"])
        # A plain DataFrame would be cut to 100 rows by shap's Independent masker.
        data = shap.maskers.Independent(X_background, max_samples=len(X_background))
        explainer = shap.TreeExplainer(
            raw_model, data=data, feature_perturbation="interventional", enable_experimental=True,
        )
    else:
        explainer = shap.TreeExplainer(
            raw_model, feature_perturbation="tree_path_dependent", enable_experimental=True,
        )
        # TreeExplainer sends XGBoost and LightGBM models to their own SHAP code. As an internal
        # model they go through shap's C++ code, where enable_experimental runs Quadrature-TreeSHAP.
        explainer.model.model_type = "internal"

    t0 = time.perf_counter()
    if args["use_interactions"]:
        explainer.shap_interaction_values(X_explain)
    else:
        explainer.shap_values(X_explain, check_additivity=False)
    elapsed = time.perf_counter() - t0

    os.write(1, ("TREEBRANCHMARKS_RESULT:" + json.dumps({"elapsed_s": elapsed}) + "\n").encode())


if __name__ == "__main__":
    main()
