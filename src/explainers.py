"""Uniform wrappers around TreeSHAP, KernelSHAP and LIME.

Every explainer returns an (n_instances, n_features) array of attributions for the ATTACK class.
Signs follow the usual convention: positive = pushes the prediction towards "attack".
"""
from __future__ import annotations

import warnings

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from models import proba_fn

warnings.filterwarnings("ignore", category=UserWarning)


class TreeShap:
    name = "TreeSHAP"
    stochastic = False

    def __init__(self, model, background):
        # Interventional TreeSHAP w.r.t. the same background as KernelSHAP keeps the two comparable.
        self.ex = shap.TreeExplainer(model, data=background, feature_perturbation="interventional",
                                     model_output="probability")

    def explain(self, X, seed=0):
        sv = self.ex.shap_values(np.asarray(X, dtype=np.float64), check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv


class KernelShap:
    name = "KernelSHAP"
    stochastic = True

    def __init__(self, model, background, nsamples=500):
        self.f = proba_fn(model)
        self.background = background
        self.nsamples = nsamples

    def explain(self, X, seed=0):
        np.random.seed(seed)  # KernelSHAP samples coalitions with the global NumPy RNG
        ex = shap.KernelExplainer(self.f, self.background)
        out = ex.shap_values(np.asarray(X, dtype=np.float64), nsamples=self.nsamples, silent=True,
                             l1_reg=False)  # estimate every feature; no Lasso pre-selection
        return np.asarray(out).reshape(len(X), -1)


class Lime:
    name = "LIME"
    stochastic = True

    def __init__(self, model, X_train, feature_names, categorical_idx=(), num_samples=1000):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.categorical_idx = list(categorical_idx)
        self.num_samples = num_samples

    def explain(self, X, seed=0):
        ex = LimeTabularExplainer(self.X_train, mode="classification", feature_names=self.feature_names,
                                  categorical_features=self.categorical_idx, discretize_continuous=True,
                                  random_state=seed)
        d = X.shape[1]
        out = np.zeros((len(X), d))
        predict = lambda Z: self.model.predict_proba(np.asarray(Z, dtype=np.float32))
        for i, x in enumerate(X):
            e = ex.explain_instance(x, predict, labels=(1,), num_features=d, num_samples=self.num_samples)
            for j, w in e.as_map()[1]:
                out[i, j] = w
        return out


def build_explainers(model_name, model, ds, background, cfg):
    exps = []
    if model_name in ("rf", "xgb"):
        exps.append(TreeShap(model, background))
    exps.append(KernelShap(model, background, nsamples=cfg["kernel_nsamples"]))
    exps.append(Lime(model, ds.X_train[: cfg["lime_train_rows"]], ds.feature_names, ds.categorical_idx,
                     num_samples=cfg["lime_num_samples"]))
    return exps
