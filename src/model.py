"""The seven classifiers of the course, wrapped in scikit-learn pipelines."""

from __future__ import annotations

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = (
    "knn",
    "logistic_regression",
    "lda",
    "qda",
    "decision_tree",
    "random_forest",
    "adaboost",
)


def build_model(name: str, params: dict, seed: int) -> Pipeline:
    """Return an unfitted pipeline for one model of the study.

    Distances, the ridge penalty and covariance regularisation all depend on
    feature scale, so those models are standardised. Trees are scale-invariant.
    """
    if name == "majority":
        return make_pipeline(DummyClassifier(strategy="most_frequent"))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(algorithm="brute", **params))
    if name == "logistic_regression":
        # scikit-learn 1.10 replaces C by its inverse, alpha.
        binary_model = LogisticRegression(max_iter=2000, alpha=1 / params["C"])
        return make_pipeline(StandardScaler(), OneVsRestClassifier(binary_model))
    if name == "lda":
        solver = "svd" if params["shrinkage"] is None else "lsqr"
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver=solver, **params))
    if name == "qda":
        # Some folds leave fewer windows than features in a class, which makes its
        # covariance singular: only the shrunk estimator is defined there.
        model = QuadraticDiscriminantAnalysis(solver="eigen", **params)
        return make_pipeline(StandardScaler(), model)
    if name == "decision_tree":
        return make_pipeline(DecisionTreeClassifier(random_state=seed, **params))
    if name == "random_forest":
        return make_pipeline(RandomForestClassifier(random_state=seed, **params))
    if name == "adaboost":
        boosting = {key: params[key] for key in ("n_estimators", "learning_rate")}
        weak_learner = DecisionTreeClassifier(max_depth=params["max_depth"], random_state=seed)
        return make_pipeline(AdaBoostClassifier(weak_learner, random_state=seed, **boosting))
    raise ValueError(f"Unknown model: {name}")
