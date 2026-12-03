"""
evaluator.py
============
Standard evaluation metrics (§4.3) and visualisation:
  • Accuracy, Precision, Recall, F1-score (class-wise + macro average)
  • False Positive Rate (FPR)
  • ROC curves + AUC (Fig. 6)
  • Confusion matrix (Fig. 7)
  • Training curves Acc vs Loss (Figs. 3-5)
  • Comparison table (Table 7)
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

log = logging.getLogger("evaluator")

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Core metric computation (Eq. 17-20)
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> pd.DataFrame:
    """
    Class-wise PRE, REC, F1, FPR + macro averages + overall ACC.
    Returns a DataFrame with one row per class plus summary rows.
    """
    n_classes = len(class_names)
    rows = []

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    for i, cname in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1  = (2 * pre * rec / (pre + rec)) if (pre + rec) > 0 else 0.0
        fpr = fp / (fp + tn)  if (fp + tn) > 0 else 0.0

        rows.append({
            "Class": cname,
            "PRE":   round(pre * 100, 2),
            "REC":   round(rec * 100, 2),
            "F1":    round(f1  * 100, 2),
            "FPR":   round(fpr, 7),
        })

    df = pd.DataFrame(rows)

    # macro averages
    acc  = accuracy_score(y_true, y_pred) * 100
    mpre = precision_score(y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0) * 100
    mrec = recall_score(   y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0) * 100
    mf1  = f1_score(       y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0) * 100

    summary = pd.DataFrame([
        {"Class": "Macro avg PRE",  "PRE": round(mpre, 2), "REC": "",          "F1": "",          "FPR": ""},
        {"Class": "Macro avg REC",  "PRE": "",             "REC": round(mrec, 2), "F1": "",        "FPR": ""},
        {"Class": "Macro avg F1",   "PRE": "",             "REC": "",           "F1": round(mf1, 2), "FPR": ""},
        {"Class": f"Accuracy",      "PRE": round(acc, 2),  "REC": "",           "F1": "",          "FPR": ""},
    ])
    df = pd.concat([df, summary], ignore_index=True)
    return df


def print_metrics(df: pd.DataFrame, dataset_name: str):
    log.info(f"\n{'═'*70}")
    log.info(f"  {dataset_name} – Classification Report")
    log.info(f"{'═'*70}")
    log.info(df.to_string(index=False))
    log.info(f"{'═'*70}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Confusion matrix plot (Fig. 7)
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    save_dir: Path = PLOTS_DIR,
):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(7, len(class_names) - 1)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=f"Confusion Matrix – {dataset_name}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=6 if len(class_names) > 8 else 9,
            )

    fig.tight_layout()
    out = save_dir / f"cm_{dataset_name.replace(' ', '_').replace('-', '_')}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved confusion matrix → {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  ROC curve plot (Fig. 6)
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    save_dir: Path = PLOTS_DIR,
):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab20")   # plt.cm.get_cmap was removed in matplotlib 3.9

    auc_scores = {}
    for i, cname in enumerate(class_names):
        if y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[cname] = roc_auc
        ax.plot(fpr, tpr, color=cmap(i % 20), lw=1.2,
                label=f"ROC {cname} (AUC={roc_auc:.4f})")

    # micro-average
    fpr_m, tpr_m, _ = roc_curve(y_bin.ravel(), y_prob.ravel())
    micro_auc = auc(fpr_m, tpr_m)
    ax.plot(fpr_m, tpr_m, "k--", lw=1.5, label=f"micro-avg (AUC={micro_auc:.4f})")

    ax.set(
        xlim=[0, 1], ylim=[0, 1.05],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"ROC Curves – {dataset_name}",
    )
    ax.legend(loc="lower right", fontsize=6 if n_classes > 8 else 8)
    ax.plot([0, 1], [0, 1], "gray", lw=0.8, linestyle=":")

    fig.tight_layout()
    out = save_dir / f"roc_{dataset_name.replace(' ', '_').replace('-', '_')}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved ROC curves → {out}")
    return auc_scores


# ─────────────────────────────────────────────────────────────────────────────
#  Training curves (Figs. 3-5)
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    history: Dict,
    dataset_name: str,
    save_dir: Path = PLOTS_DIR,
):
    """
    Plot Accuracy vs Epoch and Loss vs Epoch side by side for both
    the AE and classifier training phases.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"Training Curves – {dataset_name}", fontsize=13)

    # ── AE Loss ──────────────────────────────────────────────────────────────
    ae_hist = history.get("ae", {})
    ax = axes[0, 0]
    if ae_hist.get("train_loss"):
        ax.plot(ae_hist["train_loss"], marker="o", ms=4, label="Training Loss")
    if ae_hist.get("val_loss"):
        ax.plot(ae_hist["val_loss"],   marker="^", ms=4, label="Validation Loss")
    ax.set(title="LSTM-AE – Reconstruction Loss", xlabel="Epoch", ylabel="MSE Loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── AGRU Acc ─────────────────────────────────────────────────────────────
    clf_hist = history.get("clf", {})
    ax = axes[0, 1]
    if clf_hist.get("train_acc"):
        ax.plot([a * 100 for a in clf_hist["train_acc"]], marker="o", ms=4, label="Training Accuracy")
    if clf_hist.get("val_acc"):
        ax.plot([a * 100 for a in clf_hist["val_acc"]],   marker="^", ms=4, label="Validation Accuracy")
    ax.set(title="AGRU – Model Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── AGRU Loss ────────────────────────────────────────────────────────────
    ax = axes[1, 0]
    if clf_hist.get("train_loss"):
        ax.plot(clf_hist["train_loss"], marker="o", ms=4, label="Training Loss")
    if clf_hist.get("val_loss"):
        ax.plot(clf_hist["val_loss"],   marker="^", ms=4, label="Validation Loss")
    ax.set(title="AGRU – Model Loss", xlabel="Epoch", ylabel="CCE Loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Detection time bar (placeholder for Fig. 8) ───────────────────────────
    axes[1, 1].axis("off")

    fig.tight_layout()
    out = save_dir / f"curves_{dataset_name.replace(' ', '_').replace('-', '_')}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved training curves → {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  Detection time bar chart (Fig. 8)
# ─────────────────────────────────────────────────────────────────────────────

def plot_detection_times(
    times_ms: Dict[str, float],
    save_dir: Path = PLOTS_DIR,
):
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(times_ms.keys())
    vals  = list(times_ms.values())
    bars = ax.bar(names, vals, color=["#2196F3", "#4CAF50", "#FF9800"])
    ax.bar_label(bars, fmt="%.3f ms", padding=3, fontsize=9)
    ax.set(
        title="Proposed IDS – Average Detection Time per Sample",
        ylabel="Avg Detection Time (ms)",
        ylim=[0, max(vals) * 1.35],
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = save_dir / "detection_times.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved detection time plot → {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  Comparison table (Table 7 replica)
# ─────────────────────────────────────────────────────────────────────────────

SOTA_TABLE = pd.DataFrame([
    # N-BaIoT
    {"Dataset": "N-BaIoT",      "Authors": "Taher et al. (2023)",        "Framework": "IHHO-NN",        "ACC": 98.07, "REC": 98.73, "PRE": 97.04, "F1": 97.87},
    {"Dataset": "N-BaIoT",      "Authors": "Santhadevi & Janet (2023)",   "Framework": "CNN-SLSTM",      "ACC": 97.39, "REC": 97.83, "PRE": 95.77, "F1": 96.79},
    # Edge-IIoTset
    {"Dataset": "Edge-IIoTset", "Authors": "Ferrag et al. (2022)",        "Framework": "DNN",            "ACC": 96.01, "REC": None,  "PRE": None,  "F1": None},
    {"Dataset": "Edge-IIoTset", "Authors": "Tareq et al. (2022)",         "Framework": "Inception Time", "ACC": 94.94, "REC": 92.40, "PRE": 98.30, "F1": 95.30},
    {"Dataset": "Edge-IIoTset", "Authors": "Ding et al. (2023)",          "Framework": "DeepAK-IoT",     "ACC": 94.96, "REC": None,  "PRE": 95.40, "F1": 94.72},
    {"Dataset": "Edge-IIoTset", "Authors": "Friha et al. (2023)",         "Framework": "2DF-IDS",        "ACC": 94.37, "REC": 91.00, "PRE": 88.00, "F1": 89.00},
    # CIC-IDS2017
    {"Dataset": "CIC-IDS2017",  "Authors": "Zhang et al. (2024)",         "Framework": "HPPELM",         "ACC": 94.67, "REC": 82.25, "PRE": 89.59, "F1": 85.83},
])


def build_comparison_table(
    our_results: Dict[str, Dict],   # dataset_name → {acc, rec, pre, f1}
    save_dir: Path = PLOTS_DIR,
) -> pd.DataFrame:
    """
    Append our results to the SoTA table and save as CSV.
    """
    our_rows = []
    for dataset, metrics in our_results.items():
        our_rows.append({
            "Dataset":   dataset,
            "Authors":   "Proposed (XDLTDS)",
            "Framework": "XDLTDS",
            "ACC":  metrics.get("acc"),
            "REC":  metrics.get("rec"),
            "PRE":  metrics.get("pre"),
            "F1":   metrics.get("f1"),
        })
    full_table = pd.concat(
        [SOTA_TABLE, pd.DataFrame(our_rows)], ignore_index=True
    )
    out = save_dir / "comparison_table7.csv"
    full_table.to_csv(out, index=False)
    log.info(f"Saved comparison table → {out}")
    log.info(f"\n{full_table.to_string(index=False)}")
    return full_table


# ─────────────────────────────────────────────────────────────────────────────
#  Single-dataset evaluation entry point
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_dataset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    avg_detection_ms: float,
    history: Dict,
    save_dir: Path = PLOTS_DIR,
) -> Dict:
    """
    Full evaluation for one dataset: metrics, plots, timing.
    Returns a summary dict suitable for build_comparison_table().
    """
    df_metrics = compute_metrics(y_true, y_pred, class_names)
    print_metrics(df_metrics, dataset_name)
    df_metrics.to_csv(save_dir / f"metrics_{dataset_name.replace(' ','_')}.csv", index=False)

    plot_confusion_matrix(y_true, y_pred, class_names, dataset_name, save_dir)
    plot_roc_curves(y_true, y_prob, class_names, dataset_name, save_dir)
    plot_training_curves(history, dataset_name, save_dir)

    log.info(f"[{dataset_name}] Avg detection time: {avg_detection_ms:.4f} ms/sample")

    # extract headline numbers for comparison table
    acc_row  = df_metrics[df_metrics["Class"] == "Accuracy"]
    mpre_row = df_metrics[df_metrics["Class"] == "Macro avg PRE"]
    mrec_row = df_metrics[df_metrics["Class"] == "Macro avg REC"]
    mf1_row  = df_metrics[df_metrics["Class"] == "Macro avg F1"]

    def _val(row, col):
        v = row[col].values
        return float(v[0]) if len(v) and v[0] != "" else None

    return {
        "acc": _val(acc_row, "PRE"),   # stored in PRE column for Accuracy row
        "pre": _val(mpre_row, "PRE"),
        "rec": _val(mrec_row, "REC"),
        "f1":  _val(mf1_row, "F1"),
        "detection_ms": avg_detection_ms,
    }
