"""Download CSE-CIC-IDS2018 'Processed Traffic Data for ML Algorithms' CSVs from the public AWS bucket.

No AWS account or CLI is needed: the files are served over plain HTTPS.
By default the 4 GB 'Thuesday-20-02-2018' file is skipped (it only adds DDoS-LOIC variants);
pass --all to download it too. Total: ~2.9 GB default, ~6.9 GB with --all.

Usage:  python scripts/download_cse2018.py --out data/cse-cic-ids2018 [--all]
"""
import argparse
import os
import urllib.request

BASE = ("https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
        "Processed%20Traffic%20Data%20for%20ML%20Algorithms/")
DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018", "Wednesday-21-02-2018",
        "Thursday-22-02-2018", "Friday-23-02-2018", "Wednesday-28-02-2018", "Thursday-01-03-2018",
        "Friday-02-03-2018"]
BIG = "Thuesday-20-02-2018"  # (sic) the file name on the server is misspelled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "cse-cic-ids2018"))
    ap.add_argument("--all", action="store_true", help="also download the 4 GB Thuesday-20-02-2018 file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for day in DAYS + ([BIG] if a.all else []):
        name = f"{day}_TrafficForML_CICFlowMeter.csv"
        dst = os.path.join(a.out, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"already have {name}")
            continue
        print(f"downloading {name} ...", flush=True)
        tmp = dst + ".part"
        urllib.request.urlretrieve(BASE + name, tmp,
                                   reporthook=lambda b, bs, t: print(f"\r  {min(b * bs, t) / 1e6:8.1f} / {t / 1e6:.1f} MB",
                                                                     end="", flush=True))
        os.replace(tmp, dst)
        print()
    print("done")


if __name__ == "__main__":
    main()
