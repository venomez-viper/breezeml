"""
BreezeML: a beginner-friendly, production-aware ML workflow layer for
students, analysts, and AI agents. Train, compare, explain, export, and
deploy scikit-learn models without drowning in boilerplate.
"""

__version__ = "2.0.0"
__author__ = "Akash Anipakalu Giridhar"

from . import (
    active,
    anomaly,
    autofeat,
    causal,
    classifiers,
    clustering,
    conformal,
    drift,
    explain,
    fairness,
    features,
    imbalance,
    multi,
    plot,
    recommend,
    regressors,
    semisupervised,
    significance,
    survival,
    text,
    timeseries,
    track,
)
from ._fun import fortune, haiku, sensei, zen
from ._guide import guide
from .audit import audit, contamination
from .automl import automl
from .blend import blend
from .breezeml import (
    EasyModel,
    Model,
    auto,
    classify,
    creator,
    datasets,
    fit,
    from_csv,
    load,
    predict,
    regress,
    save,
)
from .card import card
from .deploy import deploy
from .export import export
from .report import Report, report

__all__ = [
    "EasyModel",
    "Model",
    "Report",
    "active",
    "anomaly",
    "audit",
    "auto",
    "autofeat",
    "automl",
    "blend",
    "card",
    "causal",
    "classifiers",
    "classify",
    "clustering",
    "conformal",
    "contamination",
    "creator",
    "datasets",
    "deploy",
    "drift",
    "explain",
    "export",
    "fairness",
    "features",
    "fit",
    "fortune",
    "from_csv",
    "guide",
    "haiku",
    "imbalance",
    "load",
    "multi",
    "plot",
    "predict",
    "recommend",
    "regress",
    "regressors",
    "report",
    "save",
    "semisupervised",
    "sensei",
    "significance",
    "survival",
    "text",
    "timeseries",
    "track",
    "zen",
]
