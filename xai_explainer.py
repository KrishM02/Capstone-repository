"""
xai_explainer.py
================
SHAP interpretation of XDLTDS (§3.1.5, §6) → Fig. 9 / 10 / 11 analogues.

Why the old output was uneven, and what changed
-----------------------------------------------
1. Background was a *random* train sample, i.e. ~70 % majority class
   (Normal/Benign) → every attribution was measured against "looks like normal
   traffic". Now: class-balanced (stratified) background.
2. Only ONE instance per class was explained (8-11 points) → the "summary" was
   not a distribution. Now: `per_class` instances per class, equal for all.
3. The summary used `shap_values[0]` = Benign output only; waterfall/decision
   explained class index 1 for an instance of class 0. Now every instance is
   explained for the class the model predicted for it, and the global bar chart
   averages class-conditional importances with EQUAL weight per class.
4. SHAP ≥ 0.45 returns an (n, F, C) ndarray instead of a list → old code
   silently took the wrong axis. Both layouts are normalised.
5. Feature names were f_0 … f_n; real names are now passed in.
6. nsamples=100 for 115 features is very noisy. Default is now 500. A shape/axis
   sanity check (Σφ + E[f] == f(x), which KernelExplainer enforces by
   construction) is logged; a non-zero value means the class axis was mixed up.
   It does NOT measure estimator noise – raise --shap-samples for that.
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from models import AGRU, LSTMAE, DEVICE

warnings.filterwarnings("ignore")
log = logging.getLogger("xai")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class XDLTDSPredictor:
    """numpy (n, F) → softmax probabilities (n, C), for shap.KernelExplainer."""

    def __init__(self, ae: LSTMAE, clf: AGRU, batch_size: int = 4096):
        self.ae, self.clf = ae.to(DEVICE).eval(), clf.to(DEVICE).eval()
        self.bs = batch_size

    @torch.no_grad()
    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = []
        for s in range(0, len(X), self.bs):
            logits, _ = self.clf(self.ae.encode(torch.from_numpy(X[s:s + self.bs]).to(DEVICE)))
            out.append(torch.softmax(logits, -1).cpu().numpy())
        return np.vstack(out)


def stratified_pick(y: np.ndarray, per_class: int, rng: np.random.Generator,
                    n_classes: int) -> np.ndarray:
    """Up to `per_class` random indices of every class (equal weight per class)."""
    picks = []
    for c in range(n_classes):
        ci = np.flatnonzero(y == c)
        if len(ci):
            picks.append(rng.choice(ci, min(per_class, len(ci)), replace=False))
    return np.concatenate(picks)


def _as_3d(sv, n_classes: int) -> np.ndarray:
    """Normalise shap output (list of (n,F) or ndarray) to (n, F, C)."""
    if isinstance(sv, list):
        return np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv[..., None] if sv.ndim == 2 else sv


def _safe(fn, what: str):
    try:
        fn()
    except Exception as e:                      # plotting must never kill the run
        log.warning(f"Could not render {what}: {e}")
    finally:
        plt.close("all")


def run_xai(
    ae: LSTMAE, clf: AGRU,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    feature_names: List[str], class_names: List[str], dataset_name: str,
    nsamples: int = 500, per_class: int = 10, bg_per_class: int = 5,
    max_display: int = 20, seed: int = 42, save_dir: Path = Path("plots"),
):
    if not SHAP_AVAILABLE:
        log.warning("shap not installed (pip install shap) – skipping XAI.")
        return
    C = len(class_names)
    tag = dataset_name.replace(" ", "_").replace("-", "_")
    out = Path(save_dir) / "xai" / tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    predictor = XDLTDSPredictor(ae, clf)

    # ── balanced background and balanced explanation set ─────────────────────
    bg = X_train[stratified_pick(y_train, bg_per_class, rng, C)]
    ex_idx = stratified_pick(y_test, per_class, rng, C)
    Xe, ye = X_test[ex_idx], y_test[ex_idx]
    prob = predictor(Xe)
    yp = prob.argmax(1)
    log.info(f"[{dataset_name}] SHAP: {len(Xe)} instances ({per_class}/class) × "
             f"{len(bg)} background rows, nsamples={nsamples}")

    # ── SHAP values (chunked so progress is visible) ─────────────────────────
    explainer = shap.KernelExplainer(predictor, bg)
    parts = []
    for s in range(0, len(Xe), 20):
        parts.append(_as_3d(explainer.shap_values(Xe[s:s + 20], nsamples=nsamples,
                                                  silent=True), C))
        log.info(f"  SHAP {min(s + 20, len(Xe))}/{len(Xe)}")
    S = np.concatenate(parts, axis=0)                       # (n, F, C)
    ev = np.atleast_1d(np.asarray(explainer.expected_value, dtype=np.float64))

    # ── sanity: efficiency property (catches wrong axis / class mix-ups) ─────
    err = np.abs(S.sum(1) + ev[None, :] - prob).mean()
    log.info(f"[{dataset_name}] SHAP efficiency check (mean |Σφ+E−f|, should be ~0): {err:.5f}")

    n = len(Xe)
    own = S[np.arange(n), :, yp]                            # φ for each instance's predicted class

    # ── class-conditional importance, equal weight per class ─────────────────
    imp = np.zeros((C, len(feature_names)))
    present = []
    for c in range(C):
        m = ye == c
        if m.any():
            imp[c] = np.abs(S[m, :, c]).mean(0)
            present.append(c)
    global_imp = imp[present].mean(0)

    rows = []
    for c in present:
        for r, f in enumerate(np.argsort(imp[c])[::-1][:10], 1):
            rows.append(dict(cls=class_names[c], rank=r, feature=feature_names[f],
                             mean_abs_shap=imp[c, f]))
    pd.DataFrame(rows).to_csv(out / "top_features_per_class.csv", index=False)
    pd.Series(global_imp, index=feature_names).sort_values(ascending=False) \
        .to_csv(out / "global_importance.csv", header=["mean_abs_shap"])

    # ── Fig. 9 analogues ─────────────────────────────────────────────────────
    def _bar():
        top = np.argsort(global_imp)[::-1][:max_display][::-1]
        plt.figure(figsize=(9, max(5, max_display * 0.33)))
        plt.barh([feature_names[i] for i in top], global_imp[top], color="#1f77b4")
        plt.xlabel("mean |SHAP|  (class-balanced: every class has equal weight)")
        plt.title(f"Global feature importance – {dataset_name}")
        plt.tight_layout()
        plt.savefig(out / "summary_bar.png", dpi=150, bbox_inches="tight")
    _safe(_bar, "summary bar")

    def _bee():
        shap.summary_plot(own, Xe, feature_names=feature_names,
                          max_display=max_display, show=False)
        plt.title(f"SHAP summary (predicted-class attributions) – {dataset_name}")
        plt.savefig(out / "summary_beeswarm.png", dpi=150, bbox_inches="tight")
    _safe(_bee, "summary beeswarm")

    # ── Fig. 10 / 11 analogues: one local explanation per class ──────────────
    for c in present:
        cand = np.flatnonzero((ye == c) & (yp == c))        # prefer correctly classified
        i = int(cand[0] if len(cand) else np.flatnonzero(ye == c)[0])
        pc = int(yp[i])
        cname = class_names[c].replace(" ", "_")

        def _wf():
            ex = shap.Explanation(values=S[i, :, pc], base_values=float(ev[pc]),
                                  data=Xe[i], feature_names=feature_names)
            shap.plots.waterfall(ex, max_display=max_display, show=False)
            plt.title(f"{class_names[c]} (predicted {class_names[pc]}) – waterfall", fontsize=10)
            plt.savefig(out / f"waterfall_{cname}.png", dpi=150, bbox_inches="tight")
        _safe(_wf, f"waterfall {cname}")

        def _dec():
            shap.decision_plot(float(ev[pc]), S[i:i + 1, :, pc], features=Xe[i:i + 1],
                               feature_names=feature_names,
                               feature_display_range=slice(-1, -max_display - 1, -1),
                               show=False)
            plt.title(f"{class_names[c]} (predicted {class_names[pc]}) – decision", fontsize=10)
            plt.savefig(out / f"decision_{cname}.png", dpi=150, bbox_inches="tight")
        _safe(_dec, f"decision {cname}")

    log.info(f"[{dataset_name}] XAI outputs → {out}")
