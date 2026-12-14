"""Two manipulation experiments.

A) Scaffolding / audit evasion (Slack et al., 2020), adapted to NIDS. A dishonest detector relies on a
   set H of features (e.g. shortcut or privacy-sensitive features). An out-of-distribution (OOD)
   detector recognises the synthetic points that LIME and KernelSHAP query; on those points the
   scaffold answers with an innocuous model trained WITHOUT H. Real traffic still gets the dishonest
   model, so accuracy is unchanged but post-hoc explanations stop pointing at H.

B) Explanation-shifting traffic manipulation. An attacker who controls part of a malicious flow adds
   bounded, increase-only changes (padding, delays, extra packets; cf. Apruzzese et al., 2022) to the
   features it can influence, searching for a variant that is STILL detected as an attack but whose
   explanation points the analyst to different features.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from metrics import ranking, topk_jaccard
from models import build_model


# ============================================================================ A) scaffolding

def _lime_like(X, X_train, rng):
    """Mimic LIME's discretised sampling: each feature independently kept or redrawn from the marginal."""
    Z = X.copy()
    mask = rng.random(X.shape) < 0.5
    cols = rng.integers(0, len(X_train), size=X.shape)
    redraw = X_train[cols, np.arange(X.shape[1])[None, :].repeat(X.shape[0], 0)]
    Z[mask] = redraw[mask]
    return Z


def _shap_like(X, background, rng):
    """Mimic KernelSHAP masking: a random coalition keeps x, the rest comes from a background row."""
    Z = X.copy()
    mask = rng.random(X.shape) < rng.random((X.shape[0], 1))
    bg = background[rng.integers(0, len(background), size=X.shape[0])]
    Z[mask] = bg[mask]
    return Z


class Scaffold:
    """f(x) = biased(x) if x looks real, innocuous(x) otherwise."""

    def __init__(self, biased, innocuous, ood, keep_idx):
        self.biased, self.innocuous, self.ood, self.keep_idx = biased, innocuous, ood, keep_idx
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        real = self.ood.predict(X) == 1
        P = self.innocuous.predict_proba(X[:, self.keep_idx])
        if real.any():
            P[real] = self.biased.predict_proba(X[real])
        return P

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_scaffold(model_name, biased, ds, hidden_idx, background, seed=0, n_ood=20000):
    rng = np.random.default_rng(seed)
    keep_idx = [j for j in range(ds.X_train.shape[1]) if j not in set(hidden_idx)]
    innocuous = build_model(model_name, seed)
    innocuous.fit(ds.X_train[:, keep_idx], ds.y_train)
    real = ds.X_train[rng.choice(len(ds.X_train), size=min(n_ood, len(ds.X_train)), replace=False)]
    half = len(real) // 2
    fake = np.vstack([_lime_like(real[:half], ds.X_train, rng), _shap_like(real[half:], background, rng)])
    Xo = np.vstack([real, fake]).astype(np.float32)
    yo = np.r_[np.ones(len(real)), np.zeros(len(fake))]
    ood = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed).fit(Xo, yo)
    return Scaffold(biased, innocuous, ood, keep_idx), innocuous, ood


def hidden_hit_rate(attr, hidden_idx, k=3) -> float:
    """Share of explanations whose top-k contains at least one hidden feature."""
    H = set(hidden_idx)
    return float(np.mean([len(H & set(ranking(a)[:k])) > 0 for a in attr]))


# ============================================================================ B) traffic manipulation

def mutable_mask(feature_names, patterns):
    pats = [p.lower() for p in patterns]
    return np.array([any(p in f.lower() for p in pats) for f in feature_names])


def shift_explanation(model, explain_fn, X, base_attr, mutable, eps, n_iter=20, batch=16, k=5, seed=0):
    """Random search over increase-only perturbations |dx| <= eps * |x| (+ eps * feature std for zeros).

    Keeps the best candidate that is still classified as attack and minimises top-k Jaccard with the
    original explanation. Returns per-instance Jaccard, whether the top-1 feature changed, and success.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    std = X.std(axis=0) + 1e-6
    best_j = np.ones(n)
    best_top1 = np.zeros(n, dtype=bool)
    base_top1 = np.array([ranking(a)[0] for a in base_attr])
    X64 = X.astype(np.float64)
    for _ in range(n_iter):
        owner = np.repeat(np.arange(n), batch)
        x = X64[owner]
        step = rng.random(x.shape) * eps * (np.abs(x) + std * (x == 0))
        Z = (x + step * mutable).astype(np.float32)  # increase-only, mutable features only
        alive = model.predict(Z) == 1
        if not alive.any():
            continue
        A = explain_fn(Z[alive])
        for o, z_attr in zip(owner[alive], A):
            j = topk_jaccard(base_attr[o], z_attr, k)
            if j < best_j[o]:
                best_j[o] = j
                best_top1[o] = ranking(z_attr)[0] != base_top1[o]
    success = (best_j <= 0.5) & best_top1
    return {"mean_jaccard": float(best_j.mean()), "top1_changed": float(best_top1.mean()),
            "success_rate": float(success.mean())}
