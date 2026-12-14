"""Reliability metrics for feature-attribution explanations.

Ranking similarity (stability, agreement):  top-k Jaccard, rank-biased overlap (Webber et al., 2010),
Kendall's tau-b over all features, and top-k sign agreement.
Faithfulness: deletion curves vs random order, comprehensiveness / sufficiency (DeYoung et al., 2020),
and faithfulness correlation (Bhatt et al., 2020).
Robustness: top-k Jaccard and local Lipschitz estimate under small, label-preserving input noise
(Alvarez-Melis & Jaakkola, 2018).
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import kendalltau, pearsonr


# ----------------------------------------------------------------------------- ranking similarity

def ranking(a: np.ndarray) -> np.ndarray:
    """Feature indices sorted by decreasing |attribution| (ties broken by index)."""
    return np.lexsort((np.arange(len(a)), -np.abs(a)))


def topk_jaccard(a, b, k=5) -> float:
    sa, sb = set(ranking(a)[:k]), set(ranking(b)[:k])
    return len(sa & sb) / len(sa | sb)


def rbo(a, b, p=0.9, depth=None) -> float:
    """Extrapolated rank-biased overlap of the |attribution| rankings."""
    ra, rb = ranking(a), ranking(b)
    depth = depth or len(ra)
    sa, sb, overlap, s = set(), set(), 0, 0.0
    for d in range(1, depth + 1):
        x, y = ra[d - 1], rb[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in sb) + (y in sa)
        sa.add(x)
        sb.add(y)
        s += overlap / d * p ** d
    return float((1 - p) / p * s + (overlap / depth) * p ** depth)


def kendall(a, b) -> float:
    t = kendalltau(np.abs(a), np.abs(b)).statistic
    return float(0.0 if np.isnan(t) else t)


def sign_agreement(a, b, k=5) -> float:
    """Among features in both top-k sets, share with the same sign."""
    common = set(ranking(a)[:k]) & set(ranking(b)[:k])
    if not common:
        return float("nan")
    return float(np.mean([np.sign(a[j]) == np.sign(b[j]) for j in common]))


def pair_scores(A, B, k=5) -> dict:
    """Row-wise similarity between two attribution matrices; returns means."""
    rows = [(topk_jaccard(a, b, k), rbo(a, b), kendall(a, b), sign_agreement(a, b, k)) for a, b in zip(A, B)]
    r = np.array(rows, dtype=float)
    return {f"jaccard@{k}": np.nanmean(r[:, 0]), "rbo": np.nanmean(r[:, 1]),
            "kendall": np.nanmean(r[:, 2]), f"sign@{k}": np.nanmean(r[:, 3])}


def repeat_stability(runs: list[np.ndarray], k=5) -> dict:
    """Mean pairwise similarity across repeated runs (different explainer seeds)."""
    scores = [pair_scores(a, b, k) for a, b in itertools.combinations(runs, 2)]
    out = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    out["per_instance_jaccard"] = per_instance_jaccard(runs, k)
    return out


def per_instance_jaccard(runs, k=5) -> np.ndarray:
    n = runs[0].shape[0]
    return np.array([np.mean([topk_jaccard(a[i], b[i], k) for a, b in itertools.combinations(runs, 2)])
                     for i in range(n)])


# ----------------------------------------------------------------------------- faithfulness

def deletion_curve(f, X, attr, baseline, steps, order="attr", rng=None) -> np.ndarray:
    """Replace features with the baseline one at a time and record P(attack).

    order="attr": most positive attribution first (the evidence for "attack");
    order="random": random order (reference). Returns an (n, steps+1) matrix.
    """
    n, d = X.shape
    rng = rng or np.random.default_rng(0)
    curves = np.zeros((n, steps + 1))
    Z = X.astype(np.float64).copy()
    orders = (np.argsort(-attr, axis=1) if order == "attr"
              else np.array([rng.permutation(d) for _ in range(n)]))
    curves[:, 0] = f(Z)
    for s in range(steps):
        idx = orders[:, s]
        Z[np.arange(n), idx] = baseline[idx]
        curves[:, s + 1] = f(Z)
    return curves


def faithfulness(f, X, attr, baseline, k=5, steps=10, n_random=5, n_subsets=50, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    steps = min(steps, X.shape[1])
    p0 = f(X)
    cur = deletion_curve(f, X, attr, baseline, steps, "attr")
    rnd = np.mean([deletion_curve(f, X, attr, baseline, steps, "random", rng) for _ in range(n_random)], axis=0)
    auc = lambda c: np.trapezoid(c, dx=1.0 / steps, axis=1)
    # Comprehensiveness: drop when the top-k evidence is removed. Sufficiency: drop when ONLY top-k is kept.
    top = np.argsort(-attr, axis=1)[:, :k]
    Xc = X.astype(np.float64).copy()
    Xs = np.tile(baseline, (len(X), 1)).astype(np.float64)
    for i in range(len(X)):
        Xc[i, top[i]] = baseline[top[i]]
        Xs[i, top[i]] = X[i, top[i]]
    comp, suff = p0 - f(Xc), p0 - f(Xs)
    # Faithfulness correlation: does the sum of attributions of a random subset predict its effect?
    corrs = []
    d = X.shape[1]
    for i in range(len(X)):
        sums, drops = [], []
        Zi = np.tile(X[i].astype(np.float64), (n_subsets, 1))
        subsets = [rng.choice(d, size=k, replace=False) for _ in range(n_subsets)]
        for r, S in enumerate(subsets):
            Zi[r, S] = baseline[S]
            sums.append(attr[i, S].sum())
        drops = p0[i] - f(Zi)
        if np.std(sums) > 0 and np.std(drops) > 0:
            corrs.append(pearsonr(sums, drops).statistic)
    return {
        "deletion_auc": float(np.mean(auc(cur))),
        "deletion_auc_random": float(np.mean(auc(rnd))),
        "deletion_gain": float(np.mean(auc(rnd) - auc(cur))),  # > 0 = better than random
        f"comprehensiveness@{k}": float(np.mean(comp)),
        f"sufficiency@{k}": float(np.mean(suff)),  # lower = better
        "faithfulness_corr": float(np.mean(corrs)) if corrs else float("nan"),
        "curve_attr": cur.mean(axis=0).tolist(),
        "curve_random": rnd.mean(axis=0).tolist(),
    }


# ----------------------------------------------------------------------------- robustness

def noisy_neighbours(model, X, scale, sigma, n_draws, cont_mask, seed=0):
    """Small multiplicative jitter x * (1 + sigma * N(0,1)) on continuous features (e.g. 5% timing/size jitter).

    Multiplicative noise respects the heavy-tailed scale of flow statistics; zeros stay zero.
    Only label-preserving draws are kept.
    """
    rng = np.random.default_rng(seed)
    y0 = model.predict(X)
    out = []
    for _ in range(n_draws):
        Xn = X * (1.0 + sigma * rng.normal(size=X.shape) * cont_mask)
        Xn = np.where(X >= 0, np.maximum(Xn, 0), Xn)  # non-negative flow statistics stay non-negative
        keep = model.predict(Xn.astype(np.float32)) == y0
        out.append((Xn.astype(np.float32), keep))
    return out


def robustness(explainer, model, X, attr, scale, sigma, n_draws, cont_mask, k=5, seed=0) -> dict:
    jac, lips = [], []
    for t, (Xn, keep) in enumerate(noisy_neighbours(model, X, scale, sigma, n_draws, cont_mask, seed)):
        if not keep.any():
            continue
        An = explainer.explain(Xn[keep], seed=seed + 1000 + t)
        A0 = attr[keep]
        jac += [topk_jaccard(a, b, k) for a, b in zip(A0, An)]
        dx = np.linalg.norm((Xn[keep] - X[keep]) / scale, axis=1)
        da = np.linalg.norm(An - A0, axis=1) / (np.linalg.norm(A0, axis=1) + 1e-12)
        lips += list(da / np.maximum(dx, 1e-12))
    return {f"noise_jaccard@{k}": float(np.mean(jac)) if jac else float("nan"),
            "local_lipschitz_median": float(np.median(lips)) if lips else float("nan"),
            "noise_pairs": len(jac)}
