"""Detectors: Random Forest, XGBoost and an MLP. All take raw features (the MLP scales internally)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_model(name: str, seed: int, n_jobs: int = -1):
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                      n_jobs=n_jobs, random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=n_jobs,
                             random_state=seed, eval_metric="logloss")
    if name == "mlp":
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p)),
            ("scale", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200,
                                  random_state=seed)),
        ])
    raise ValueError(name)


def is_tree(name: str) -> bool:
    return name in ("rf", "xgb")


def evaluate(model, X, y) -> dict:
    p = model.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
    }


def proba_fn(model):
    """P(attack) as a 1-D function, as KernelSHAP and the faithfulness tests need."""
    return lambda X: model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
