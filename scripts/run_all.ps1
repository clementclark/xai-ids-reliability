# Windows PowerShell: run every dataset with one profile, then build the report.
# Usage (from the project folder, with the virtual environment active):
#   .\scripts\run_all.ps1 -RunProfile quick
param([string]$RunProfile = "quick", [string]$Out = "results")
foreach ($d in @("cic-ids2017", "cse-cic-ids2018", "unsw-nb15")) {
    Write-Host "=== $d ($RunProfile) ==="
    python src/run.py --dataset $d --data-dir "data/$d" --profile $RunProfile --out $Out | Tee-Object -FilePath "$Out-$d.log"
}
python src/make_report.py --results $Out
