"""Collect every results/<dataset>/<model>/results.json into the paper's tables and figures.

Writes results/report/tables.md (paste into the draft), tables.tex (for the LaTeX version)
and figures fig_*.png / .pdf.
Usage:  python src/make_report.py --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODEL_ORDER = {"rf": "RF", "xgb": "XGBoost", "mlp": "MLP"}
EXPL_ORDER = ["TreeSHAP", "KernelSHAP", "LIME"]
COLORS = {"TreeSHAP": "#1f77b4", "KernelSHAP": "#ff7f0e", "LIME": "#2ca02c"}


def load(results_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "*", "results.json"))):
        r = json.load(open(p, encoding="utf-8"))
        r["_ds"] = r["dataset"]["dataset"]
        out.append(r)
    return out


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def bootstrap_ci(v, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(pis):
    from scipy.stats import wilcoxon
    a, b = np.array(pis["KernelSHAP"]["jaccard"]), np.array(pis["LIME"]["jaccard"])
    if np.allclose(a, b):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


LATEX_SPECIALS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text: str) -> str:
    out = "".join(LATEX_SPECIALS.get(ch, ch) for ch in str(text))
    return out.replace("->", r"$\rightarrow$")


def to_latex_safe(df):
    """LaTeX table with escaped headers/cells (underscores, %, &) and arrows as \\rightarrow."""
    d = df.copy()
    d.columns = [tex_escape(c) for c in d.columns]
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):  # object or pandas "str" dtype
            d[c] = d[c].map(lambda v: v if v is None or isinstance(v, float) else tex_escape(v))
    return d.to_latex(index=False, float_format="%.3f", na_rep="-", escape=False)


def write_tables(R, k, out):
    tabs = {}

    rows = [{"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], **{m: r["performance"][m] for m in
            ("accuracy", "precision", "recall", "macro_f1", "roc_auc")}} for r in R]
    tabs["Table 2. Detection performance on the held-out test split"] = pd.DataFrame(rows)

    rows = []
    for r in R:
        for e in EXPL_ORDER:
            if e not in r["stability"]:
                continue
            st, ms = r["stability"][e], r.get("model_seed_stability", {}).get(e, {})
            rb = r.get("robustness", {}).get(e, {})
            rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], "Explainer": e,
                         f"Seed Jaccard@{k}": st[f"jaccard@{k}"], "Seed RBO": st["rbo"], "Seed Kendall": st["kendall"],
                         f"Noise Jaccard@{k}": rb.get(f"noise_jaccard@{k}"),
                         "Local Lipschitz (median)": rb.get("local_lipschitz_median"),
                         f"Model-seed Jaccard@{k}": ms.get(f"jaccard@{k}"),
                         "s/instance": r["runtime_s"][e]})
    tabs["Table 3. Stability: explainer seed, input noise and model retraining"] = pd.DataFrame(rows)

    rows = []
    for r in R:
        for pair, v in r["agreement"].items():
            rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], "Pair": pair,
                         f"Jaccard@{k}": v[f"jaccard@{k}"], "RBO": v["rbo"], "Kendall": v["kendall"],
                         f"Sign agreement@{k}": v[f"sign@{k}"]})
    tabs["Table 4. Agreement between explainers on the same alerts"] = pd.DataFrame(rows)

    rows = []
    for r in R:
        for e in EXPL_ORDER:
            if e in r["faithfulness"]:
                v = r["faithfulness"][e]
                rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], "Explainer": e,
                             "Deletion AUC (lower=better)": v["deletion_auc"], "Random AUC": v["deletion_auc_random"],
                             "Deletion gain": v["deletion_gain"], f"Comprehensiveness@{k}": v[f"comprehensiveness@{k}"],
                             f"Sufficiency@{k} (lower=better)": v[f"sufficiency@{k}"],
                             "Faithfulness corr.": v["faithfulness_corr"]})
    tabs["Table 5. Faithfulness of explanations to the detector"] = pd.DataFrame(rows)

    rows = []
    for r in R:
        sc = r.get("scaffold")
        if not sc:
            continue
        ht = [key for key in sc["LIME"] if key.endswith("_honest")][0].split("_")[2]
        rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]],
                     "Hidden features": ", ".join(sc["hidden_features"]),
                     "Fidelity to biased": sc["fidelity_to_biased"],
                     "Scaffold macro-F1": sc["scaffold_performance"]["macro_f1"],
                     f"LIME hidden in {ht} (honest->scaffold)":
                         f"{sc['LIME'][f'hidden_in_{ht}_honest']:.2f} -> {sc['LIME'][f'hidden_in_{ht}_scaffold']:.2f}",
                     f"KernelSHAP hidden in {ht} (honest->scaffold)":
                         f"{sc['KernelSHAP'][f'hidden_in_{ht}_honest']:.2f} -> {sc['KernelSHAP'][f'hidden_in_{ht}_scaffold']:.2f}",
                     "Real flows flagged OOD": sc["ood_flags_real_test_as_fake"]})
    tabs["Table 6. Scaffolding attack: hiding the features a detector really uses"] = pd.DataFrame(rows)

    rows = []
    for r in R:
        tr = r.get("traffic")
        if not tr:
            continue
        for key, v in tr.items():
            if key.startswith("eps="):
                rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], "Explainer": tr["explainer"],
                             "eps": float(key[4:]), "Mutable features": tr["n_mutable"],
                             f"Mean Jaccard@{k} after": v["mean_jaccard"],
                             "Noise floor Jaccard": tr.get("noise_floor_jaccard"),
                             "Top-1 changed": v["top1_changed"], "Success rate": v["success_rate"]})
    tabs["Table 7. Explanation-shifting traffic manipulation (prediction stays 'attack')"] = pd.DataFrame(rows)

    # Uncertainty: 95% bootstrap CI of per-alert seed Jaccard, and paired Wilcoxon KernelSHAP vs LIME.
    rows = []
    for r in R:
        pis = r["per_instance_stability"]
        for e in EXPL_ORDER:
            if e in pis:
                lo, hi = bootstrap_ci(np.array(pis[e]["jaccard"]))
                rows.append({"Dataset": r["_ds"], "Model": MODEL_ORDER[r["model"]], "Explainer": e,
                             f"Seed Jaccard@{k} mean": float(np.mean(pis[e]["jaccard"])), "95% CI low": lo,
                             "95% CI high": hi,
                             "Alerts with any top-k change": float(np.mean(np.array(pis[e]["jaccard"]) < 1.0)),
                             "Wilcoxon p (KernelSHAP vs LIME)": wilcoxon_p(pis) if e == "LIME" else None})
    tabs["Table 3b. Per-alert seed stability with 95% bootstrap CIs"] = pd.DataFrame(rows)

    md, tex = [], []
    for title, df in tabs.items():
        if df.empty:
            continue
        md.append(f"### {title}\n\n" + df.to_markdown(index=False, floatfmt=".3f") + "\n")
        tex.append(f"% {title}\n" + to_latex_safe(df) + "\n")
        df.to_csv(os.path.join(out, title.split(".")[0].replace(" ", "_").lower() + ".csv"), index=False)
        print(f"  {title}: {len(df)} rows")
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8").write("\n".join(md))
    open(os.path.join(out, "tables.tex"), "w", encoding="utf-8").write("\n".join(tex))
    return tabs


def fig_deletion(R, out):
    n = len(R)
    cols = min(3, n)
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.2 * cols, 3.2 * ((n + cols - 1) // cols)),
                             squeeze=False)
    for ax, r in zip(axes.flat, R):
        for e in EXPL_ORDER:
            if e in r["faithfulness"]:
                c = r["faithfulness"][e]["curve_attr"]
                ax.plot(range(len(c)), c, label=e, color=COLORS[e])
        c = next(iter(r["faithfulness"].values()))["curve_random"]
        ax.plot(range(len(c)), c, "--", color="grey", label="Random order")
        ax.set_title(f"{r['_ds']} / {MODEL_ORDER[r['model']]}", fontsize=9)
        ax.set_xlabel("Features replaced by benign median")
        ax.set_ylabel("P(attack)")
        ax.set_ylim(0, 1.02)
    for ax in axes.flat[n:]:
        ax.axis("off")
    handles = {}
    for ax in axes.flat[:n]:
        ax.xaxis.get_major_locator().set_params(integer=True)
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [l for l in EXPL_ORDER + ["Random order"] if l in handles]
    fig.legend([handles[l] for l in order], order, loc="lower center", ncol=len(order), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_deletion_curves.{ext}"), dpi=200)
    plt.close(fig)


def fig_family_stability(R, k, out):
    rows = []
    for r in R:
        for e, v in r["per_instance_stability"].items():
            if e == "TreeSHAP":
                continue
            for fam, j in zip(v["family"], v["jaccard"]):
                rows.append({"ds": r["_ds"], "model": MODEL_ORDER[r["model"]], "explainer": e, "family": fam, "j": j})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    g = df.groupby(["ds", "family", "explainer"])["j"].mean().unstack("explainer")
    one_ds = g.index.get_level_values(0).nunique() == 1
    g.index = [f if one_ds else f"{d}: {f}" for d, f in g.index]
    ax = g.plot.barh(figsize=(7, max(3, 0.28 * len(g))), color=[COLORS.get(c) for c in g.columns])
    ax.set_xlabel(f"Mean seed-to-seed Jaccard@{k} (1 = identical top-{k})")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    # legend above the plot so it never hides bars
    ax.legend(title=None, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(out, f"fig_stability_by_family.{ext}"), dpi=200)
    plt.close()


def fig_traffic(tab, out):
    if tab.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for (ds, m), g in tab.groupby(["Dataset", "Model"]):
        ax.plot(g["eps"], g["Success rate"], marker="o", label=f"{ds} / {m}")
    ax.set_xlabel("Perturbation budget eps (relative, increase-only)")
    ax.set_ylabel("Explanation-shift success rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_traffic_manipulation.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    R = load(a.results)
    if not R:
        raise SystemExit(f"No results.json found under {a.results}")
    k = R[0]["config"]["top_k"]
    out = os.path.join(a.results, "report")
    os.makedirs(out, exist_ok=True)
    tabs = write_tables(R, k, out)
    fig_deletion(R, out)
    fig_family_stability(R, k, out)
    fig_traffic(tabs["Table 7. Explanation-shifting traffic manipulation (prediction stays 'attack')"], out)
    print(f"Wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
