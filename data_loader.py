"""
data_loader.py
==============
Memory-bounded loaders for N-BaIoT, Edge-IIoTset and CIC-IDS2017.

How the size problem is solved
------------------------------
CSVs are streamed in chunks (never fully loaded). A *streaming per-class
reservoir* keeps at most `max_per_class` rows of every class: each row gets a
random key and only the rows with the smallest keys per class survive, which
is an exact uniform sample without replacement regardless of how the classes
are spread over files/chunks. Peak RAM ≈ n_classes × max_per_class × n_features
× 4 B (e.g. 11 × 30k × 78 × 4 ≈ 100 MB) plus one chunk.
Classes smaller than the cap (Bot, Web Attack, …) are kept in full.
`max_per_class=0` disables the cap (still chunked, but needs RAM for all rows).

Logic fixes vs. the previous version
------------------------------------
* Scaler / imputation statistics are fit on the TRAIN split only (the old code
  fit the MinMaxScaler on the whole dataset → test-set leakage).
* Inf is replaced by NaN *before* means are computed (old code: mean was inf).
* CIC-IDS2017 CSVs are cp1252/latin-1; utf-8 decoding failed on the Thursday
  file, so the whole Web-Attack class was silently dropped.
* Edge-IIoTset: `Attack_label` (a binary copy of the target) leaked into the
  features; identifier / free-text columns are dropped as in the dataset
  authors' preprocessing; string columns are label-encoded as in the paper
  instead of being thrown away; only the single ML/DNN csv is read instead of
  concatenating every capture file with a different schema.
* N-BaIoT: gafgyt.tcp / gafgyt.udp were merged into Gafgyt_combo (wrong
  labels). Files outside the paper's 8 classes are now skipped.
* Dedup uses features + label (old code dropped label-conflicting rows).
* Feature names are returned so SHAP plots are readable.
"""

import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger("data_loader")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
LABEL = "__label__"

NBAIOT_CLASSES = ["Benign", "Mirai_udp", "Mirai_syn", "Mirai_ack", "Mirai_scan",
                  "Gafgyt_combo", "Gafgyt_junk", "Gafgyt_scan"]
EDGE_CLASSES = ["Normal", "DDoS_UDP", "DDoS_ICMP", "SQL_injection", "DDoS_TCP",
                "Vulnerability_scanner", "DDoS_HTTP", "Backdoor"]
CIC_CLASSES = ["BENIGN", "DoS Hulk", "DDoS", "PortScan", "DoS GoldenEye",
               "FTP-Patator", "DoS slowloris", "DoS Slowhttptest",
               "SSH-Patator", "Web Attack", "Bot"]

# Identifier / free-text columns removed from Edge-IIoTset (dataset authors' list)
EDGE_DROP = {
    "Attack_label", "Attack_type", "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "http.file_data",
    "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
    "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port",
    "mqtt.msg",
}
CIC_DROP = {"Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
            "Timestamp", "Source Port", "Src Port", "Label"}

MIN_CLASS_SAMPLES = 10   # need ≥2 per split stage; tiny classes are dropped


# ═══════════════════════════════════════════════════════════════════════════════
#  Streaming per-class reservoir
# ═══════════════════════════════════════════════════════════════════════════════

class ClassReservoir:
    """Uniform random sample of ≤ cap rows per class from a stream of chunks."""

    def __init__(self, cap: int, seed: int):
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.keys: Dict[str, np.ndarray] = {}
        self.rows: Dict[str, pd.DataFrame] = {}
        self.seen: Dict[str, int] = {}

    def add(self, df: pd.DataFrame, labels: pd.Series):
        keys = self.rng.random(len(df))
        lab = labels.to_numpy()
        for cls in pd.unique(lab):
            m = lab == cls
            k, d = keys[m], df[m]
            self.seen[cls] = self.seen.get(cls, 0) + int(m.sum())
            if cls in self.rows:
                k = np.concatenate([self.keys[cls], k])
                d = pd.concat([self.rows[cls], d], ignore_index=True)
            if self.cap and len(k) > self.cap:
                keep = np.argpartition(k, self.cap)[: self.cap]
                k, d = k[keep], d.iloc[keep]
            self.keys[cls], self.rows[cls] = k, d.reset_index(drop=True)

    def frame(self) -> pd.DataFrame:
        parts = []
        for cls, d in self.rows.items():
            d = d.copy()
            d[LABEL] = cls
            parts.append(d)
        return pd.concat(parts, ignore_index=True)


def _canon_map(classes: List[str]) -> Dict[str, str]:
    return {re.sub(r"[\s\-]+", "_", c.lower()): c for c in classes}


def _canon(series: pd.Series, cmap: Dict[str, str]) -> pd.Series:
    key = series.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)
    return key.map(cmap)          # NaN for classes we do not use


# ═══════════════════════════════════════════════════════════════════════════════
#  Generic streaming sampler
# ═══════════════════════════════════════════════════════════════════════════════

def _stream_sample(
    files: List[Path],
    classes: List[str],
    cap: int,
    chunksize: int,
    seed: int,
    label_col: Optional[str] = None,
    file_label: Optional[Callable[[Path], Optional[str]]] = None,
    label_fix: Optional[Callable[[pd.Series], pd.Series]] = None,
    drop_cols: Optional[set] = None,
) -> pd.DataFrame:
    res = ClassReservoir(cap, seed)
    cmap = _canon_map(classes)
    drop_cols = drop_cols or set()

    for f in files:
        fixed = None
        if file_label is not None:
            fixed = file_label(f)
            if fixed is None:
                log.info(f"  skip {f.name} (not one of the selected classes)")
                continue
        log.info(f"  reading {f.name}")
        # cp1252 is what the CIC-IDS2017 csvs use; harmless for plain ASCII files
        for chunk in pd.read_csv(f, chunksize=chunksize, encoding="latin-1",
                                 low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if fixed is not None:
                lab = pd.Series(fixed, index=chunk.index)
            else:
                lab = chunk[label_col].astype(str).str.strip()
                if label_fix:
                    lab = label_fix(lab)
                lab = _canon(lab, cmap)
            ok = lab.notna().to_numpy()
            if not ok.any():
                continue
            chunk, lab = chunk[ok], lab[ok]
            chunk = chunk.drop(columns=[c for c in chunk.columns if c in drop_cols],
                               errors="ignore")
            num = chunk.select_dtypes(include=[np.number]).columns
            chunk[num] = chunk[num].astype(np.float32)          # halve memory
            dup = chunk.assign(**{LABEL: lab.to_numpy()}).duplicated().to_numpy()
            res.add(chunk[~dup], lab[~dup])

    if not res.rows:
        raise ValueError("No rows of the requested classes were found.")
    log.info("  rows seen / kept per class: " + ", ".join(
        f"{c}={res.seen[c]:,}/{len(res.rows[c]):,}" for c in sorted(res.rows)))
    return res.frame()


# ═══════════════════════════════════════════════════════════════════════════════
#  Finalise: encode → split → impute → scale   (all statistics from TRAIN only)
# ═══════════════════════════════════════════════════════════════════════════════

def _to_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric-looking strings → numbers, remaining strings → integer codes."""
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            s = df[c]
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() >= 0.95 * max(1, s.notna().sum()):
                df[c] = num.astype(np.float32)
            else:                                           # LabelEncoder equivalent
                df[c] = pd.factorize(s.astype(str))[0].astype(np.float32)
    return df


def _finalise(df: pd.DataFrame, name: str, test_size: float, seed: int) -> Dict:
    df = df.drop_duplicates().reset_index(drop=True)
    y_raw = df.pop(LABEL).to_numpy()

    # drop sparse columns, make everything numeric
    df = df.loc[:, df.isna().mean() <= 0.5]
    df = _to_numeric_frame(df)
    feature_names = [str(c) for c in df.columns]
    X = np.array(df.to_numpy(dtype=np.float32), dtype=np.float32, copy=True)  # writable (pandas CoW)
    del df
    X[~np.isfinite(X)] = np.nan

    # drop classes that are too small to split
    names, counts = np.unique(y_raw, return_counts=True)
    small = names[counts < MIN_CLASS_SAMPLES]
    if len(small):
        log.warning(f"[{name}] dropping classes with <{MIN_CLASS_SAMPLES} rows: {list(small)}")
        keep = ~np.isin(y_raw, small)
        X, y_raw = X[keep], y_raw[keep]
    class_names, y = np.unique(y_raw, return_inverse=True)
    y = y.astype(np.int64)

    tr, te = train_test_split(np.arange(len(y)), test_size=test_size,
                              random_state=seed, stratify=y)
    X_train, X_test, y_train, y_test = X[tr], X[te], y[tr], y[te]
    del X

    # impute with TRAIN column means (finite values only)
    finite = np.isfinite(X_train)
    fill = (np.where(finite, X_train, 0).sum(0, dtype=np.float64) /
            np.maximum(finite.sum(0), 1)).astype(np.float32)
    for A in (X_train, X_test):
        r, c = np.nonzero(~np.isfinite(A))
        A[r, c] = fill[c]
    del finite

    # min-max scale with TRAIN statistics; clip test to the train range
    mn = X_train.min(0)
    rg = X_train.max(0) - mn
    rg[rg == 0] = 1.0
    for A in (X_train, X_test):
        A -= mn
        A /= rg
    np.clip(X_test, 0.0, 1.0, out=X_test)

    log.info(f"[{name}] train {X_train.shape}  test {X_test.shape}")
    log.info(f"[{name}] train class counts: " + ", ".join(
        f"{c}={n:,}" for c, n in zip(class_names, np.bincount(y_train))))
    return dict(
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        scaler=dict(min=mn, range=rg, fill=fill),
        class_names=list(class_names), feature_names=feature_names,
        n_features=X_train.shape[1], n_classes=len(class_names), name=name,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Dataset-specific loaders
# ═══════════════════════════════════════════════════════════════════════════════

_NBAIOT_MAP = {
    "mirai_udp": "Mirai_udp", "mirai_syn": "Mirai_syn", "mirai_ack": "Mirai_ack",
    "mirai_scan": "Mirai_scan", "gafgyt_combo": "Gafgyt_combo",
    "gafgyt_junk": "Gafgyt_junk", "gafgyt_scan": "Gafgyt_scan",
}


def _nbaiot_label(path: Path) -> Optional[str]:
    """Works for UCI names (1.mirai.ack.csv) and Kaggle layout (mirai_attacks/ack.csv)."""
    stem = path.stem.lower()
    full = "/".join(path.parts).lower()
    if "benign" in stem:
        return "Benign"
    fam = "mirai" if "mirai" in full else "gafgyt" if "gafgyt" in full else None
    if fam is None:
        return None
    return _NBAIOT_MAP.get(f"{fam}_{re.split(r'[._-]', stem)[-1]}")


def load_nbaiot(data_path: Optional[Path] = None, test_size: float = 0.30,
                seed: int = 42, max_per_class: int = 30_000,
                chunksize: int = 200_000) -> Dict:
    d = Path(data_path) if data_path else DATA_DIR / "nbaiot"
    if not d.exists():
        raise FileNotFoundError(
            f"N-BaIoT directory not found at {d}. Download from "
            "https://archive.ics.uci.edu/dataset/442 and extract there.")
    files = sorted(d.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {d}")
    df = _stream_sample(files, NBAIOT_CLASSES, max_per_class, chunksize, seed,
                        file_label=_nbaiot_label)
    return _finalise(df, "N-BaIoT", test_size, seed)


def _has_column(path: Path, col: str) -> bool:
    try:
        return col in pd.read_csv(path, nrows=0, encoding="latin-1").columns.str.strip()
    except Exception:
        return False


def load_edge_iiotset(data_path: Optional[Path] = None, test_size: float = 0.30,
                      seed: int = 42, max_per_class: int = 30_000,
                      chunksize: int = 200_000) -> Dict:
    d = Path(data_path) if data_path else DATA_DIR / "edge_iiotset"
    if not d.exists():
        raise FileNotFoundError(
            f"Edge-IIoTset directory not found at {d}. Download from Kaggle "
            "(mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot).")
    files = [f for f in sorted(d.rglob("*.csv")) if _has_column(f, "Attack_type")]
    if not files:
        raise FileNotFoundError(f"No CSV with an 'Attack_type' column in {d}")
    # the DNN and ML csv hold the same rows – read only one of them
    for tag in ("dnn-edgeiiot", "ml-edgeiiot"):
        pick = [f for f in files if tag in f.name.lower()]
        if pick:
            files = pick[:1]
            break
    log.info(f"Edge-IIoTset files: {[f.name for f in files]}")
    df = _stream_sample(files, EDGE_CLASSES, max_per_class, chunksize, seed,
                        label_col="Attack_type", drop_cols=EDGE_DROP)
    return _finalise(df, "Edge-IIoTset", test_size, seed)


def _cic_fix(s: pd.Series) -> pd.Series:
    # "Web Attack \x96 Brute Force" / XSS / Sql Injection → "Web Attack"
    return s.mask(s.str.startswith("Web Attack"), "Web Attack")


def load_cicids2017(data_path: Optional[Path] = None, test_size: float = 0.30,
                    seed: int = 42, max_per_class: int = 30_000,
                    chunksize: int = 200_000) -> Dict:
    d = Path(data_path) if data_path else DATA_DIR / "cicids2017"
    if not d.exists():
        raise FileNotFoundError(
            f"CIC-IDS2017 directory not found at {d}. Download MachineLearningCSV.zip "
            "from https://www.unb.ca/cic/datasets/ids-2017.html and extract there.")
    files = sorted(d.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {d}")
    df = _stream_sample(files, CIC_CLASSES, max_per_class, chunksize, seed,
                        label_col="Label", label_fix=_cic_fix, drop_cols=CIC_DROP)
    return _finalise(df, "CIC-IDS2017", test_size, seed)
