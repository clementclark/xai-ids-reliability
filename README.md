# How Reliable Are SHAP and LIME Explanations for Network Intrusion Detection?

**Stability, Faithfulness and Manipulability**

[Clement Amisi Fataki](https://clementclark.github.io) and Pierre Kasengedia Motumbe
· University of Kinshasa and CICRA (Congolese Institute for Cybersecurity Research and Advisory)

![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![No GPU needed](https://img.shields.io/badge/GPU-not%20needed-success)
[![arXiv](https://img.shields.io/badge/arXiv-2612.24426-b31b1b)](https://arxiv.org/abs/2612.24426)
![Status: under review](https://img.shields.io/badge/paper-under%20review%20(Computers%20%26%20Security)-orange)

[Paper page](https://clementclark.github.io/publications/shap-lime-nids-reliability/) ·
[arXiv:2612.24426](https://arxiv.org/abs/2612.24426) ·
[PDF](https://arxiv.org/pdf/2612.24426) ·
[Detailed setup guide](docs/SETUP.md) ·
[Cite](#citation)

---

## Overview

Security analysts increasingly see a SHAP or LIME explanation next to each intrusion alert. This repository
audits whether those explanations can be trusted. It trains three detectors (**Random Forest, XGBoost, MLP**)
on three flow-based benchmarks (**CIC-IDS2017, CSE-CIC-IDS2018, UNSW-NB15**), explains true-positive alerts
with **TreeSHAP, KernelSHAP and LIME**, and measures:

| Research question | What is measured | Output |
| --- | --- | --- |
| **RQ1 Stability** | explainer-seed repeats, small input jitter, model retraining, SHAP–LIME agreement | Tables 3, 3b, 4 · Fig. 2 |
| **RQ2 Faithfulness** | deletion curves against a random order, comprehensiveness, sufficiency, faithfulness correlation | Table 5 · Fig. 1 |
| **RQ3 Manipulability** | *scaffolding* (a dishonest detector hides its real features) and *explanation shifting* (an attacker's increase-only traffic changes) | Tables 6, 7 · Fig. 3 |

## Key findings

- **Unstable.** LIME's top-5 features change between two random seeds on **87–100%** of alerts.
- **Inconsistent.** SHAP and LIME agree poorly on the same alerts (top-5 Jaccard **0.12–0.47**).
- **Unfaithful.** LIME is the least faithful explainer in **all nine** detector–dataset pairs.
- **Hideable.** A scaffolded detector keeps exactly the original macro-F1 while its hidden features reach the
  top-3 of at most **1%** of LIME and **64%** of KernelSHAP explanations.
- **Steerable.** Bounded, increase-only changes to the attacker's own traffic shift the TreeSHAP explanation
  of up to **47%** of still-detected XGBoost alerts.

<p align="center">
  <img src="docs/fig_deletion_curves.png" width="820" alt="Deletion curves for nine detector and dataset pairs">
  <br><sub><b>Figure 1.</b> Deletion curves: P(attack) as the highest-attributed features are replaced by the benign
  median, against a random order (dashed). Lower is more faithful.</sub>
</p>

## Quick start

Python 3.11 or 3.12, any laptop (8 GB RAM is enough, 16 GB recommended), no GPU.

**Windows (PowerShell)**

```powershell
git clone https://github.com/clementclark/xai-ids-reliability.git
cd xai-ids-reliability
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

# 1-2 minute smoke test on synthetic data, no download needed
python src/run.py --dataset synthetic --profile smoke --out results_smoke
python src/make_report.py --results results_smoke
```

**Linux / macOS**

```bash
git clone https://github.com/clementclark/xai-ids-reliability.git
cd xai-ids-reliability
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/run.py --dataset synthetic --profile smoke --out results_smoke
python src/make_report.py --results results_smoke
```

If the smoke test ends with `Wrote tables and figures to results_smoke/report`, the installation works.
For the exact versions used in the paper, install `requirements_frozen.txt` instead.

### Reproduce the paper

```powershell
# one dataset (10-30 min with the quick profile)
python src/run.py --dataset unsw-nb15 --data-dir data/unsw-nb15 --profile quick --out results_quick

# everything, full profile (overnight), then tables and figures
.\scripts\run_all.ps1 -RunProfile full -Out results_full      # Windows
bash scripts/run_all.sh full results_full                      # Linux / macOS
```

Use `--models rf,xgb` to run a subset and `--skip traffic,modelseed` to skip the slowest steps while
experimenting. All settings (sample sizes, budgets, attacker-controllable features) are in
[`configs/config.yaml`](configs/config.yaml). Step-by-step instructions, timings and troubleshooting are in
[docs/SETUP.md](docs/SETUP.md).

## Datasets

The datasets are not redistributed here. Put the CSV files in this layout (sub-folders are searched):

```
data/
  cic-ids2017/        8 CSV files from MachineLearningCSV.zip
  cse-cic-ids2018/    *_TrafficForML_CICFlowMeter.csv files
  unsw-nb15/          UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv
```

| Dataset | Source | How to get it |
| --- | --- | --- |
| CIC-IDS2017 | [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) | manual download of `MachineLearningCSV.zip` (≈230 MB) |
| CSE-CIC-IDS2018 | [CSE / CIC on AWS](https://www.unb.ca/cic/datasets/ids-2018.html) | `python scripts/download_cse2018.py --out data/cse-cic-ids2018` (≈2.9 GB; `--all` adds the 4 GB DDoS-LOIC day) |
| UNSW-NB15 | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | manual download of the training and testing sets (≈100 MB) |

Please cite the original dataset papers when you use them (see the paper's references).

## Results

The full run (3 datasets × 3 detectors) took about 17 hours on a laptop (Intel i7-1185G7, 16 GB RAM,
Windows 11, no GPU) with Python 3.12, shap 0.54.1, lime 0.2.0.1, scikit-learn 1.10.0 and xgboost 3.4.1
(`requirements_frozen.txt`). Run logs are included (`results_full-*.log`), and
[`pilot_results_cse2018_quick/`](pilot_results_cse2018_quick/) shows the exact table and figure format the
report script writes. `python src/make_report.py --results <folder>` produces:

| File | Content |
| --- | --- |
| `report/tables.md`, `report/tables.tex`, `report/table_*.csv` | Tables 2–7 (performance, stability, agreement, faithfulness, scaffolding, traffic manipulation) |
| `report/fig_deletion_curves.pdf` | Figure 1, faithfulness |
| `report/fig_stability_by_family.pdf` | Figure 2, stability per attack family |
| `report/fig_traffic_manipulation.pdf` | Figure 3, explanation-shifting success vs budget |

## Repository layout

```
configs/config.yaml          all experiment settings (smoke | quick | full profiles)
src/data.py                  loading, cleaning, de-duplication, stratified sampling
src/models.py                Random Forest, XGBoost, MLP; evaluation
src/explainers.py            TreeSHAP, KernelSHAP, LIME wrappers (attack-class attributions)
src/metrics.py               stability, agreement, faithfulness and robustness metrics
src/attacks.py               scaffolding attack and explanation-shifting traffic manipulation
src/run.py                   runs the whole study for one dataset
src/make_report.py           builds the tables and figures
scripts/download_cse2018.py  downloads CSE-CIC-IDS2018
scripts/run_all.ps1 / .sh    runs all datasets, then the report
docs/SETUP.md                detailed Windows-first guide and troubleshooting
```

## Citation

If you use this code or the reporting protocol, please cite:

```bibtex
@misc{fataki2026reliable,
  title  = {How Reliable Are {SHAP} and {LIME} Explanations for Network Intrusion
            Detection? Stability, Faithfulness and Manipulability},
  author = {Fataki, Clement Amisi and Kasengedia Motumbe, Pierre},
  year   = {2026},
  eprint        = {2612.24426},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  doi    = {10.48550/arXiv.2612.24426},
  url    = {https://arxiv.org/abs/2612.24426},
  note   = {Submitted to Computers \& Security}
}
```

## Contact

Clement Amisi Fataki · [clement.amisi@unikin.ac.cd](mailto:clement.amisi@unikin.ac.cd) ·
[clementclark.github.io](https://clementclark.github.io). Issues and pull requests are welcome.
