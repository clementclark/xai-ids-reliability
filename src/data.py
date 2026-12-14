"""Dataset loading, cleaning and subsampling for CIC-IDS2017, CSE-CIC-IDS2018 and UNSW-NB15.

All loaders return a `Dataset` with numeric float32 feature matrices in the ORIGINAL feature
space (no scaling), a binary label (1 = attack) and the attack family for each row.
Every model scales internally, so explanations are always expressed over raw features.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Identifier / leakage-prone columns removed from every CIC file (see Engelen et al., 2021; Arp et al., 2022).
CIC_ID_COLS = {
    "flow id", "source ip", "src ip", "destination ip", "dst ip", "source port", "src port",
    "timestamp", "fwd header length.1",
}
CIC_PORT_COLS = {"destination port", "dst port"}
UNSW_ID_COLS = {"id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"}
UNSW_CATEGORICAL = ["proto", "service", "state"]


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    fam_train: np.ndarray
    fam_test: np.ndarray
    feature_names: list[str]
    categorical_idx: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "dataset": self.name,
            "n_features": len(self.feature_names),
            "n_train": int(len(self.y_train)),
            "n_test": int(len(self.y_test)),
            "attack_rate_train": float(self.y_train.mean()),
            "attack_rate_test": float(self.y_test.mean()),
            "families_test": int(len(np.unique(self.fam_test))),
        }


# ----------------------------------------------------------------------------- helpers

def _read_csv_sampled(path: str, frac: float, seed: int, chunksize: int = 250_000) -> pd.DataFrame:
    """Read a (possibly multi-GB) CSV in chunks and keep a uniform random fraction of rows."""
    rng = np.random.default_rng(seed)
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False, encoding="latin-1"):
        chunk.columns = [c.strip() for c in chunk.columns]
        if frac < 1.0:
            chunk = chunk[rng.random(len(chunk)) < frac]
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _clean_numeric(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    # Repeated header rows exist inside some CSE-CIC-IDS2018 files.
    df = df[df[label_col].astype(str).str.strip().str.lower() != label_col.lower()]
    feats = [c for c in df.columns if c != label_col]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def _stratified_cap(df: pd.DataFrame, ycol: str, n_max: int, min_per_class: int, seed: int) -> pd.DataFrame:
    """Cap the number of rows while keeping every attack family with at least `min_per_class` rows."""
    if len(df) <= n_max:
        return df
    frac = n_max / len(df)
    out = []
    for _, g in df.groupby(ycol):
        k = max(min(len(g), min_per_class), int(round(len(g) * frac)))
        out.append(g.sample(n=min(k, len(g)), random_state=seed))
    return pd.concat(out).sample(frac=1.0, random_state=seed)


def _finalize(name, df, feat_cols, cfg, seed, cat_idx=None) -> Dataset:
    df = df.drop_duplicates(subset=feat_cols + ["family"])  # Duplicates inflate scores and leak across splits.
    # Drop constant features (zero information, break LIME discretisation).
    nunique = df[feat_cols].nunique()
    feat_cols = [c for c in feat_cols if nunique[c] > 1]
    df = _stratified_cap(df, "family", cfg["max_rows"], cfg.get("min_per_family", 200), seed)
    X = df[feat_cols].to_numpy(np.float32)
    y = (df["family"] != "BENIGN").to_numpy(np.int64)
    fam = df["family"].to_numpy()
    # Families with <2 rows cannot be stratified: drop them (they are too rare to evaluate anyway).
    keep = pd.Series(fam).map(pd.Series(fam).value_counts()).to_numpy() >= 2
    X, y, fam = X[keep], y[keep], fam[keep]
    strat = fam
    Xtr, Xte, ytr, yte, ftr, fte = train_test_split(
        X, y, fam, test_size=cfg.get("test_size", 0.3), random_state=seed, stratify=strat)
    if cat_idx is not None:
        cat_idx = [feat_cols.index(c) for c in cat_idx if c in feat_cols]
    return Dataset(name, Xtr, ytr, Xte, yte, ftr, fte, list(feat_cols), cat_idx or [])


# ----------------------------------------------------------------------------- loaders

def load_cic(name: str, data_dir: str, cfg: dict, seed: int) -> Dataset:
    """CIC-IDS2017 (MachineLearningCVE/*.csv) or CSE-CIC-IDS2018 (Processed Traffic Data CSVs)."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")
    frames = []
    for f in files:
        print(f"  reading {os.path.basename(f)} (keeping {cfg['read_fraction']:.0%})", flush=True)
        df = _read_csv_sampled(f, cfg["read_fraction"], seed)
        if df.empty:
            continue
        drop = [c for c in df.columns if c.lower() in CIC_ID_COLS]
        if cfg.get("drop_ports", True):
            drop += [c for c in df.columns if c.lower() in CIC_PORT_COLS]
        df = df.drop(columns=drop)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True, join="inner")  # inner: keep the columns shared by all days
    df = _clean_numeric(df, "Label")
    # Non-ASCII dashes in CIC-IDS2017 web-attack labels decode differently per platform: normalise them.
    df["family"] = df.pop("Label").astype(str).str.strip().str.replace(r"[^\x20-\x7e]+", "-", regex=True)
    df.loc[df["family"].str.upper() == "BENIGN", "family"] = "BENIGN"
    feat_cols = [c for c in df.columns if c != "family"]
    return _finalize(name, df, feat_cols, cfg, seed)


def load_unsw(data_dir: str, cfg: dict, seed: int) -> Dataset:
    """UNSW-NB15 official partition files: UNSW_NB15_training-set.csv + UNSW_NB15_testing-set.csv.

    The two files are pooled, de-duplicated and re-split so that every dataset follows the same
    protocol (stratified random split after de-duplication).
    """
    tr = glob.glob(os.path.join(data_dir, "**", "*training-set*.csv"), recursive=True)
    te = glob.glob(os.path.join(data_dir, "**", "*testing-set*.csv"), recursive=True)
    if not tr or not te:
        raise FileNotFoundError("Expected UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv")
    df = pd.concat([pd.read_csv(tr[0]), pd.read_csv(te[0])], ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in UNSW_ID_COLS])
    fam = df.pop("attack_cat").fillna("Normal").astype(str).str.strip()
    lab = df.pop("label")
    fam = np.where(lab.to_numpy() == 0, "BENIGN", fam)
    for c in UNSW_CATEGORICAL:  # ordinal-encode the 20 most frequent values, rest -> "other"
        top = df[c].value_counts().index[:20]
        df[c] = pd.Categorical(df[c].where(df[c].isin(top), "other")).codes
    df = df.apply(pd.to_numeric, errors="coerce")
    df["family"] = fam
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    feat_cols = [c for c in df.columns if c != "family"]
    return _finalize("unsw-nb15", df, feat_cols, cfg, seed, cat_idx=UNSW_CATEGORICAL)


def load_synthetic(cfg: dict, seed: int) -> Dataset:
    """Small synthetic flow-like dataset, only for smoke-testing the pipeline (no download)."""
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=cfg.get("max_rows", 6000), n_features=24, n_informative=8,
                               n_redundant=6, weights=[0.7, 0.3], class_sep=1.2, random_state=seed)
    X = np.exp(X / 2.0).astype(np.float32)  # positive, skewed like flow statistics
    names = [f"feat_{i:02d}" for i in range(X.shape[1])]
    rng = np.random.default_rng(seed)
    fam = np.where(y == 1, rng.choice(["DoS", "PortScan", "BruteForce"], size=len(y)), "BENIGN")
    df = pd.DataFrame(X, columns=names)
    df["family"] = fam
    return _finalize("synthetic", df, names, cfg, seed)


def load_dataset(name: str, data_dir: str, cfg: dict, seed: int) -> Dataset:
    name = name.lower()
    if name in ("cic-ids2017", "cicids2017"):
        return load_cic("cic-ids2017", data_dir, cfg, seed)
    if name in ("cse-cic-ids2018", "cicids2018"):
        return load_cic("cse-cic-ids2018", data_dir, cfg, seed)
    if name in ("unsw-nb15", "unsw"):
        return load_unsw(data_dir, cfg, seed)
    if name == "synthetic":
        return load_synthetic(cfg, seed)
    raise ValueError(f"Unknown dataset {name}")
