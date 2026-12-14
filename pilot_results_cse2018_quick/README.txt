Pilot run produced while testing the code (NOT the paper's final numbers).
Dataset: CSE-CIC-IDS2018, only 3 of 10 day files (Wed-14-02, Thu-01-03, Fri-02-03), quick profile
(40,000 flows, 60 alerts, 3 seeds). Machine: 4-core cloud VM, no GPU. Total time: 8 min 19 s.
Command: python src/run.py --dataset cse-cic-ids2018 --data-dir data/cse-cic-ids2018 --profile quick
