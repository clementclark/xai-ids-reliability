# How reliable are SHAP and LIME explanations for intrusion detection?

Code for the paper *"How Reliable Are SHAP and LIME Explanations for Network Intrusion Detection?
Stability, Faithfulness and Manipulability"*. It trains three detectors (Random Forest, XGBoost, MLP)
on CIC-IDS2017, CSE-CIC-IDS2018 and UNSW-NB15, explains true-positive alerts with TreeSHAP,
KernelSHAP and LIME, and measures:

| Paper section | What is measured | Output table |
| --- | --- | --- |
| RQ1 stability | explainer-seed repeats, small input jitter, model retraining, explainer agreement | Tables 3, 3b, 4 |
| RQ2 faithfulness | deletion curves vs random order, comprehensiveness, sufficiency, faithfulness correlation | Table 5, Fig. 1 |
| RQ3 manipulability | scaffolding attack (dishonest detector) and explanation-shifting traffic manipulation | Tables 6, 7, Fig. 3 |

Everything runs on an ordinary laptop or desktop: **no GPU needed**, 8 GB RAM is enough
(16 GB recommended), about 15 GB of free disk for the three datasets.

---

## Step-by-step guide (Windows 10/11; Linux/macOS notes at the end)

### Step 1. Install Python 3.11

1. Download **Python 3.11** (64-bit) from <https://www.python.org/downloads/windows/>.
   Python 3.11 or 3.12 is the safest choice: every library here ships ready-made wheels for them.
2. In the installer, tick **"Add python.exe to PATH"**, then click *Install Now*.
3. Open **PowerShell** (Start menu, type `powershell`) and check:

   ```powershell
   py -3.11 --version
   ```

   It should print `Python 3.11.x`.

### Step 2. Put the project on your computer

Unzip `xai-ids-reliability.zip` into a folder without spaces, for example
`C:\Users\<you>\PythonProjects\xai-ids-reliability`, then:

```powershell
cd $HOME\PythonProjects\xai-ids-reliability
```

(If you use PyCharm or VS Code, open this folder as a project; the commands below work in their terminal too.)

### Step 3. Create a virtual environment and install the libraries (about 5 minutes)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), run this once and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Your prompt now starts with `(.venv)`. **Activate the environment again every time you open a new
terminal** (`.\.venv\Scripts\Activate.ps1`).

### Step 4. Smoke test on synthetic data (1-2 minutes, no download)

```powershell
python src/run.py --dataset synthetic --profile smoke --out results_smoke
python src/make_report.py --results results_smoke
```

You should see log lines such as `[rf] TreeSHAP: stability {...}` and finally
`Wrote tables and figures to results_smoke\report`. Open `results_smoke\report\tables.md` to see the
table format. If this works, your installation is correct.

### Step 5. Download the datasets

Create this folder layout inside the project (the loaders search sub-folders, so extra nesting is fine):

```
data\
  cic-ids2017\        <- the 8 CSV files from MachineLearningCSV.zip
  cse-cic-ids2018\    <- the *_TrafficForML_CICFlowMeter.csv files
  unsw-nb15\          <- UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv
```

**CSE-CIC-IDS2018 (script, about 2.9 GB):**

```powershell
python scripts/download_cse2018.py --out data/cse-cic-ids2018
```

This fetches 9 of the 10 daily files from the dataset's public AWS bucket over plain HTTPS (no AWS
account needed). Add `--all` to also fetch the 4 GB `Thuesday-20-02-2018` file (DDoS-LOIC attacks) for
the final paper run.

**CIC-IDS2017 (manual, about 230 MB zipped):**

1. Open <https://www.unb.ca/cic/datasets/ids-2017.html> and click *Download this dataset*
   (it leads to <http://cicresearch.ca/CICDataset/CIC-IDS-2017/>).
2. Download **MachineLearningCSV.zip** (not the PCAPs).
3. Extract the 8 `*.pcap_ISCX.csv` files into `data\cic-ids2017\`.

**UNSW-NB15 (manual, about 100 MB):**

1. Open <https://research.unsw.edu.au/projects/unsw-nb15-dataset> and follow the download link
   (a SharePoint folder).
2. In the folder with the training and testing sets, download **UNSW_NB15_training-set.csv** and
   **UNSW_NB15_testing-set.csv**.
3. Put both in `data\unsw-nb15\`.

The dataset licences ask you to cite their papers; the citations are in the paper's reference list.

### Step 6. Quick run (about 10-30 minutes per dataset)

Run one dataset at a time first, so a problem shows up early:

```powershell
python src/run.py --dataset unsw-nb15       --data-dir data/unsw-nb15       --profile quick --out results_quick
python src/run.py --dataset cse-cic-ids2018 --data-dir data/cse-cic-ids2018 --profile quick --out results_quick
python src/run.py --dataset cic-ids2017     --data-dir data/cic-ids2017     --profile quick --out results_quick
python src/make_report.py --results results_quick
```

Measured on a 4-core cloud machine (no GPU) with 3 of the 2018 files: loading took 10 s and the
Random Forest block about 6 minutes (KernelSHAP 0.14 s per alert, LIME 0.06 s, TreeSHAP 0.04 s).
A typical laptop is 1.5-3 times slower. The traffic-manipulation step is the slowest part; skip it
while experimenting with `--skip traffic`.

### Step 7. Full run for the paper (overnight)

```powershell
.\scripts\run_all.ps1 -RunProfile full -Out results_full
```

Expect roughly 2-6 hours per dataset on a laptop. Tips:

- Plug in the laptop and set *Power mode* to *Best performance*; disable sleep
  (*Settings > System > Power > Screen and sleep > Never*) for the night.
- You can split work across nights: `--models rf,xgb` one night, `--models mlp` the next.
  Each detector writes its own `results\<dataset>\<model>\results.json`, and the report merges them.
- If a run stops, rerun only the missing dataset/model; finished ones are kept.

### Step 8. Fill the paper

`python src/make_report.py --results results_full` writes `results_full\report\`:

| File | Goes into the paper |
| --- | --- |
| `tables.md` / `tables.tex` | Tables 2-7 (Markdown for Word/Docs, LaTeX for Overleaf) |
| `table_*.csv` | the same tables for Excel |
| `fig_deletion_curves.pdf` | Figure 1 (faithfulness) |
| `fig_stability_by_family.pdf` | Figure 2 (stability per attack family) |
| `fig_traffic_manipulation.pdf` | Figure 3 (manipulation success vs budget) |

Then replace every `[RESULT: ...]` and `[FILL: ...]` placeholder in the draft with the numbers from
these tables. Record your hardware and library versions for Section 4:

```powershell
pip freeze > results_full\environment.txt
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores
```

---

## Configuration

All settings live in `configs/config.yaml`:

- `profiles.smoke | quick | full`: sample sizes, number of alerts, repeats, KernelSHAP/LIME budgets,
  attack budgets.
- `datasets.<name>.mutable_patterns`: which features the attacker may increase in the traffic
  manipulation (forward-direction sizes, counts and timings). Matching is case-insensitive substring.
- `drop_ports: true` removes destination ports (a known shortcut feature).

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `MemoryError` or the PC freezes while loading | lower `read_fraction` and `max_rows` in the profile you use |
| `pip install shap` tries to compile and fails | use Python 3.11 or 3.12 (ready-made wheels), then `pip install -r requirements.txt` again |
| `No CSV files found under data/...` | check the folder names in Step 5; `--data-dir` must point to the folder holding the CSVs |
| Run is too slow | `--skip traffic,modelseed` while experimenting; reduce `n_explain`, `kernel_nsamples` |
| MLP traffic manipulation is slow | it uses KernelSHAP; reduce `attack_n_mlp` |
| Different numbers on another PC | small differences come from library versions and multithreading; keep `seed: 42` and report versions |

## Project layout

```
configs/config.yaml        all experiment settings
src/data.py                loading, cleaning, de-duplication, stratified sampling
src/models.py              RF, XGBoost, MLP; evaluation
src/explainers.py          TreeSHAP, KernelSHAP, LIME wrappers (attack-class attributions)
src/metrics.py             stability, agreement, faithfulness, robustness metrics
src/attacks.py             scaffolding attack and explanation-shifting traffic manipulation
src/run.py                 runs the whole study for one dataset
src/make_report.py         builds the paper tables and figures
scripts/download_cse2018.py  downloads CSE-CIC-IDS2018 CSVs
scripts/run_all.ps1 / .sh  runs all datasets, then the report
```

## Linux / macOS

Same steps, with `python3 -m venv .venv`, `source .venv/bin/activate`, and
`bash scripts/run_all.sh full results_full`.
