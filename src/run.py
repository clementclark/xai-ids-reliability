"""Run the full reliability study for one dataset and one or more detectors.

Example:
    python src/run.py --dataset cic-ids2017 --data-dir data/cic-ids2017 --profile quick
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from attacks import build_scaffold, hidden_hit_rate, mutable_mask, shift_explanation  # noqa: E402
from data import load_dataset  # noqa: E402
from explainers import Lime, KernelShap, TreeShap, build_explainers  # noqa: E402
from metrics import faithfulness, pair_scores, repeat_stability, robustness, topk_jaccard  # noqa: E402
from models import build_model, evaluate, proba_fn  # noqa: E402


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        print(f"[{time.time() - self.t0:7.1f}s] {msg}", flush=True)


def pick_alerts(model, ds, n, seed):
    """True-positive alerts, balanced across attack families (round robin)."""
    rng = np.random.default_rng(seed)
    pred = model.predict(ds.X_test)
    tp = np.where((pred == 1) & (ds.y_test == 1))[0]
    by_fam = {f: rng.permutation(tp[ds.fam_test[tp] == f]).tolist() for f in np.unique(ds.fam_test[tp])}
    chosen = []
    while len(chosen) < n and any(by_fam.values()):
        for f in sorted(by_fam):
            if by_fam[f] and len(chosen) < n:
                chosen.append(by_fam[f].pop())
    return np.array(chosen)


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--profile", default="quick", choices=["smoke", "quick", "full"])
    ap.add_argument("--models", default="rf,xgb,mlp")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip", default="", help="comma list of steps to skip: robustness,modelseed,scaffold,traffic")
    args = ap.parse_args()

    cfg_all = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = {**cfg_all["profiles"][args.profile], **cfg_all["datasets"].get(args.dataset, {})}
    cfg.update(cfg_all["datasets"].get(args.dataset, {}).get(args.profile, {}))
    seed, k = cfg["seed"], cfg["top_k"]
    skip = set(filter(None, args.skip.split(",")))
    log = Timer()

    log(f"Loading {args.dataset} ({args.profile} profile)")
    ds = load_dataset(args.dataset, args.data_dir, cfg, seed)
    log(f"Dataset: {ds.summary()}")
    rng = np.random.default_rng(seed)
    background = ds.X_train[rng.choice(len(ds.X_train), cfg["background_size"], replace=False)].astype(np.float64)
    baseline = np.median(ds.X_train[ds.y_train == 0], axis=0).astype(np.float64)  # "typical benign flow"
    scale = ds.X_train.std(axis=0) + 1e-6
    cont_mask = np.ones(ds.X_train.shape[1])
    cont_mask[ds.categorical_idx] = 0

    for model_name in args.models.split(","):
        out_dir = os.path.join(args.out, ds.name, model_name)
        os.makedirs(out_dir, exist_ok=True)
        res = {"dataset": ds.summary(), "model": model_name, "profile": args.profile, "config": cfg}

        # ---------------------------------------------------------------- 1. detector
        log(f"[{model_name}] training")
        model = build_model(model_name, seed).fit(ds.X_train, ds.y_train)
        res["performance"] = evaluate(model, ds.X_test, ds.y_test)
        log(f"[{model_name}] test performance {res['performance']}")
        idx = pick_alerts(model, ds, cfg["n_explain"], seed)
        X = ds.X_test[idx].astype(np.float64)
        res["explained_families"] = {str(f): int(c) for f, c in zip(*np.unique(ds.fam_test[idx], return_counts=True))}
        f = proba_fn(model)

        # ---------------------------------------------------------------- 2. explanations + stability (RQ1)
        explainers = build_explainers(model_name, model, ds, background, cfg)
        attrs, res["stability"], res["runtime_s"], per_inst = {}, {}, {}, {}
        for ex in explainers:
            t = time.time()
            reps = cfg["repeats"] if ex.stochastic else 2
            runs = [ex.explain(X, seed=seed + r) for r in range(reps)]
            res["runtime_s"][ex.name] = (time.time() - t) / (reps * len(X))
            attrs[ex.name] = runs[0]
            st = repeat_stability(runs, k)
            per_inst[ex.name] = st.pop("per_instance_jaccard")
            res["stability"][ex.name] = st
            np.save(os.path.join(out_dir, f"attr_{ex.name}.npy"), runs[0])
            log(f"[{model_name}] {ex.name}: stability {st} ({res['runtime_s'][ex.name]:.3f}s/instance)")
        res["per_instance_stability"] = {e: {"family": ds.fam_test[idx].tolist(), "jaccard": v.tolist()}
                                         for e, v in per_inst.items()}

        # ---------------------------------------------------------------- 3. agreement between explainers (RQ1)
        res["agreement"] = {f"{a} vs {b}": pair_scores(attrs[a], attrs[b], k)
                            for a, b in itertools.combinations(attrs, 2)}
        log(f"[{model_name}] agreement {res['agreement']}")

        # ---------------------------------------------------------------- 4. faithfulness (RQ2)
        res["faithfulness"] = {e: faithfulness(f, X, A, baseline, k=k, steps=cfg["deletion_steps"], seed=seed)
                               for e, A in attrs.items()}
        for e, v in res["faithfulness"].items():
            log(f"[{model_name}] {e}: deletion gain {v['deletion_gain']:.3f}, "
                f"comp@{k} {v[f'comprehensiveness@{k}']:.3f}, faith-corr {v['faithfulness_corr']:.3f}")

        # ---------------------------------------------------------------- 5. robustness to small noise (RQ1)
        if "robustness" not in skip:
            res["robustness"] = {}
            n_r = min(cfg["n_robust"], len(X))
            for ex in explainers:
                res["robustness"][ex.name] = robustness(ex, model, X[:n_r].astype(np.float32), attrs[ex.name][:n_r],
                                                        scale, cfg["noise_sigma"], cfg["noise_draws"], cont_mask,
                                                        k=k, seed=seed)
                log(f"[{model_name}] {ex.name}: robustness {res['robustness'][ex.name]}")

        # ---------------------------------------------------------------- 6. model-seed stability (RQ1)
        if "modelseed" not in skip and cfg["model_seeds"] > 1:
            res["model_seed_stability"] = {}
            per_seed = {ex.name: [attrs[ex.name]] for ex in explainers}
            for s in range(1, cfg["model_seeds"]):
                m2 = build_model(model_name, seed + 100 * s).fit(ds.X_train, ds.y_train)
                for ex2 in build_explainers(model_name, m2, ds, background, cfg):
                    per_seed[ex2.name].append(ex2.explain(X, seed=seed))
            for e, runs in per_seed.items():
                st = repeat_stability(runs, k)
                st.pop("per_instance_jaccard")
                res["model_seed_stability"][e] = st
            log(f"[{model_name}] model-seed stability {res['model_seed_stability']}")

        # ---------------------------------------------------------------- 7. scaffolding attack (RQ3)
        if "scaffold" not in skip:
            ref = attrs.get("TreeSHAP", attrs["KernelSHAP"])
            hidden = list(np.argsort(-np.abs(ref).mean(axis=0))[: cfg["n_hidden"]])
            scaf, innoc, ood = build_scaffold(model_name, model, ds, hidden, background, seed)
            n_a = min(cfg["n_attack"], len(X))
            Xa = X[:n_a]
            sc = {"hidden_features": [ds.feature_names[j] for j in hidden]}
            yt = ds.y_test
            sc["fidelity_to_biased"] = float(np.mean(scaf.predict(ds.X_test) == model.predict(ds.X_test)))
            sc["scaffold_performance"] = evaluate(scaf, ds.X_test, yt)
            sc["innocuous_performance"] = evaluate(innoc, ds.X_test[:, scaf.keep_idx], yt)
            sc["ood_flags_real_test_as_fake"] = float(np.mean(ood.predict(ds.X_test.astype(np.float32)) == 0))
            for ex_cls in ("LIME", "KernelSHAP"):
                mk = (lambda m: Lime(m, ds.X_train[: cfg["lime_train_rows"]], ds.feature_names, ds.categorical_idx,
                                     num_samples=cfg["lime_num_samples"])) if ex_cls == "LIME" else \
                     (lambda m: KernelShap(m, background, nsamples=cfg["kernel_nsamples"]))
                a_honest = attrs[ex_cls][:n_a]
                a_scaf = mk(scaf).explain(Xa, seed=seed)
                sc[ex_cls] = {f"hidden_in_top{cfg['hidden_topk']}_honest": hidden_hit_rate(a_honest, hidden, cfg["hidden_topk"]),
                              f"hidden_in_top{cfg['hidden_topk']}_scaffold": hidden_hit_rate(a_scaf, hidden, cfg["hidden_topk"])}
            if "TreeSHAP" in attrs:
                sc["TreeSHAP_honest_hidden_in_topk"] = hidden_hit_rate(attrs["TreeSHAP"][:n_a], hidden, cfg["hidden_topk"])
            res["scaffold"] = sc
            log(f"[{model_name}] scaffold {sc}")

        # ---------------------------------------------------------------- 8. explanation-shifting manipulation (RQ3)
        if "traffic" not in skip:
            mut = mutable_mask(ds.feature_names, cfg["mutable_patterns"])
            res["traffic"] = {"n_mutable": int(mut.sum()),
                              "mutable_features": [n for n, m in zip(ds.feature_names, mut) if m]}
            n_a = min(cfg["n_attack"], len(X))
            # The fast explainer is attacked: TreeSHAP for trees; KernelSHAP (small budget) for the MLP.
            if "TreeSHAP" in attrs:
                tex, name = explainers[0], "TreeSHAP"
                base = attrs["TreeSHAP"][:n_a]
            else:
                tex, name = KernelShap(model, background[:20], nsamples=cfg["attack_kernel_nsamples"]), "KernelSHAP"
                n_a = min(n_a, cfg["attack_n_mlp"])
                base = tex.explain(X[:n_a], seed=seed)
            res["traffic"]["explainer"] = name
            # Noise floor: Jaccard between two runs of the same explainer on UNCHANGED flows.
            again = tex.explain(X[:n_a], seed=seed + 7)
            res["traffic"]["noise_floor_jaccard"] = float(np.mean(
                [topk_jaccard(a, b, k) for a, b in zip(base, again)]))
            for eps in cfg["attack_eps"]:
                r = shift_explanation(model, lambda Z: tex.explain(Z, seed=seed), X[:n_a].astype(np.float32), base,
                                      mut.astype(float), eps, n_iter=cfg["attack_iters"], batch=cfg["attack_batch"],
                                      k=k, seed=seed)
                res["traffic"][f"eps={eps}"] = r
                log(f"[{model_name}] traffic eps={eps}: {r}")

        with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(to_jsonable(res), fh, indent=2)
        log(f"[{model_name}] saved {out_dir}/results.json")


if __name__ == "__main__":
    main()
