"""
trainer.py
==========
Two-phase training of XDLTDS:  Phase 1 LSTM-AE (MSE)  →  Phase 2 AGRU (CCE).

Memory / speed
--------------
* No DataLoader / TensorDataset: mini-batches are gathered straight from the
  float32 numpy array (`X[idx]`) → no (N,1,F) tensor copy of the dataset.
* Train/val split is an index split (no array copies).
* Loss/accuracy accumulate on-device and sync once per epoch (a `.item()` per
  step stalls the MPS/CUDA queue).

Logic fixes
-----------
* Class imbalance is handled by class-balanced epochs (every class contributes
  the same number of samples per epoch; rare classes are oversampled, big ones
  are re-subsampled every epoch; epoch length = N_train). The old inverse-frequency weights could reach
  100×+ for tiny classes and are no longer needed.
* Best AGRU checkpoint is selected on validation *macro-F1*, not accuracy
  (accuracy is dominated by the majority class).
* Best weights are restored from memory, so it also works without save_dir.
* Removed the `verbose=` argument of ReduceLROnPlateau (removed in new torch).
"""

import copy
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models import AGRU, LSTMAE, DEVICE, count_parameters

log = logging.getLogger("trainer")


def _t(X: np.ndarray, idx: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(X[idx]).to(DEVICE)


def _chunks(n: int, bs: int):
    for s in range(0, n, bs):
        yield s, min(s + bs, n)


# ─────────────────────────────────────────────────────────────────────────────
#  Epoch sampler (class-balanced or plain shuffle)
# ─────────────────────────────────────────────────────────────────────────────

class EpochSampler:
    def __init__(self, y: np.ndarray, idx: np.ndarray, balance: bool,
                 seed: int, max_per_class: int = 25_000):
        self.idx, self.balance = idx, balance
        self.rng = np.random.default_rng(seed)
        if balance:
            self.by_class = [idx[y[idx] == c] for c in np.unique(y[idx])]
            # same epoch length as a plain epoch (≈ N_train samples) so the number of
            # optimiser steps is unchanged; every class gets an equal share
            self.m = int(np.clip(np.ceil(len(idx) / len(self.by_class)), 1, max_per_class))

    def epoch(self) -> np.ndarray:
        if not self.balance:
            return self.rng.permutation(self.idx)
        parts = [self.rng.choice(a, self.m, replace=len(a) < self.m)
                 for a in self.by_class]
        out = np.concatenate(parts)
        self.rng.shuffle(out)
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 1: LSTM-AE
# ─────────────────────────────────────────────────────────────────────────────

def train_lstmae(ae: LSTMAE, X, y, tr_idx, val_idx, epochs, batch_size, lr,
                 balance, seed, save_path: Optional[Path] = None) -> Dict[str, List[float]]:
    ae.to(DEVICE)
    opt = Adam(ae.parameters(), lr=lr)
    sched = ReduceLROnPlateau(opt, patience=2, factor=0.5)
    sampler = EpochSampler(y, tr_idx, balance, seed)
    hist = {"train_loss": [], "val_loss": []}
    best, best_state = float("inf"), None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        ae.train()
        order = sampler.epoch()
        run = torch.zeros((), device=DEVICE)
        for s, e in _chunks(len(order), batch_size):
            xb = _t(X, order[s:e])
            recon, tgt = ae(xb)
            loss = F.mse_loss(recon, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.detach() * (e - s)
        tr_loss = run.item() / len(order)

        ae.eval()
        v = torch.zeros((), device=DEVICE)
        with torch.no_grad():
            for s, e in _chunks(len(val_idx), 2048):
                recon, tgt = ae(_t(X, val_idx[s:e]))
                v += F.mse_loss(recon, tgt) * (e - s)
        va_loss = v.item() / len(val_idx)
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        sched.step(va_loss)
        if va_loss < best:
            best = va_loss
            best_state = copy.deepcopy({k: v_.cpu() for k, v_ in ae.state_dict().items()})
            if save_path:
                torch.save(best_state, save_path / "lstmae_best.pt")
        log.info(f"[LSTM-AE] {ep:>2}/{epochs}  train={tr_loss:.6f}  val={va_loss:.6f}  "
                 f"({time.time() - t0:.1f}s)")

    if best_state:
        ae.load_state_dict(best_state)
    return hist


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 2: AGRU
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _eval_clf(ae, clf, X, y, idx, bs=2048):
    clf.eval()
    loss, preds = torch.zeros((), device=DEVICE), []
    for s, e in _chunks(len(idx), bs):
        xb, yb = _t(X, idx[s:e]), torch.from_numpy(y[idx[s:e]]).to(DEVICE)
        logits, _ = clf(ae.encode(xb))
        loss += F.cross_entropy(logits, yb, reduction="sum")
        preds.append(logits.argmax(1).cpu())
    preds = torch.cat(preds).numpy()
    return loss.item() / len(idx), preds


def train_agru(ae: LSTMAE, clf: AGRU, X, y, tr_idx, val_idx, epochs, batch_size,
               lr, balance, seed, save_path: Optional[Path] = None):
    ae.to(DEVICE).eval()
    for p in ae.parameters():
        p.requires_grad = False
    clf.to(DEVICE)
    opt = Adam(clf.parameters(), lr=lr)
    sched = ReduceLROnPlateau(opt, patience=2, factor=0.5)
    sampler = EpochSampler(y, tr_idx, balance, seed + 1)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        clf.train()
        order = sampler.epoch()
        run = torch.zeros((), device=DEVICE)
        correct = torch.zeros((), device=DEVICE)
        for s, e in _chunks(len(order), batch_size):
            b = order[s:e]
            xb, yb = _t(X, b), torch.from_numpy(y[b]).to(DEVICE)
            with torch.no_grad():
                enc = ae.encode(xb)
            logits, _ = clf(enc)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.detach() * (e - s)
            correct += (logits.argmax(1) == yb).sum()
        tr_loss, tr_acc = run.item() / len(order), correct.item() / len(order)

        va_loss, va_pred = _eval_clf(ae, clf, X, y, val_idx)
        yv = y[val_idx]
        va_acc = float((va_pred == yv).mean())
        va_f1 = f1_score(yv, va_pred, average="macro", zero_division=0)
        for k, v_ in zip(hist, (tr_loss, tr_acc, va_loss, va_acc, va_f1)):
            hist[k].append(v_)
        sched.step(va_loss)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = copy.deepcopy({k: v_.cpu() for k, v_ in clf.state_dict().items()})
            if save_path:
                torch.save(best_state, save_path / "agru_best.pt")
        log.info(f"[AGRU]    {ep:>2}/{epochs}  loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                 f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macroF1={va_f1:.4f} "
                 f"({time.time() - t0:.1f}s)")

    if best_state:
        clf.load_state_dict(best_state)
    return hist


# ─────────────────────────────────────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(ae: LSTMAE, clf: AGRU, X: np.ndarray, batch_size: int = 2048
            ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Returns (y_pred, y_prob float32, avg ms/sample – amortised over the batch)."""
    ae.to(DEVICE).eval()
    clf.to(DEVICE).eval()
    preds, probs = [], []
    t0 = time.perf_counter()
    for s, e in _chunks(len(X), batch_size):
        logits, _ = clf(ae.encode(torch.from_numpy(X[s:e]).to(DEVICE)))
        p = torch.softmax(logits, -1)
        preds.append(p.argmax(1).cpu())
        probs.append(p.cpu())
    ms = (time.perf_counter() - t0) / len(X) * 1000
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), ms


# ─────────────────────────────────────────────────────────────────────────────
#  Full pipeline for one dataset
# ─────────────────────────────────────────────────────────────────────────────

def train_xdltds_for_dataset(
    data: Dict, epochs_ae: int = 10, epochs_clf: int = 10, batch_size: int = 64,
    lr: float = 1e-3, save_dir: Optional[Path] = None, balance: bool = True,
    seq_len: int = 4, val_fraction: float = 0.10, seed: int = 42,
) -> Tuple[LSTMAE, AGRU, Dict]:
    name, X, y = data["name"], data["X_train"], data["y_train"]
    nf, nc = data["n_features"], data["n_classes"]

    ckpt = None
    if save_dir:
        ckpt = Path(save_dir) / name.replace(" ", "_")
        ckpt.mkdir(parents=True, exist_ok=True)

    tr_idx, val_idx = train_test_split(np.arange(len(y)), test_size=val_fraction,
                                       random_state=seed, stratify=y)
    log.info("═" * 60)
    log.info(f"  {name}: features={nf} classes={nc} seq_len={seq_len} "
             f"train={len(tr_idx):,} val={len(val_idx):,} test={len(data['y_test']):,}")
    log.info("═" * 60)

    torch.manual_seed(seed)
    ae = LSTMAE(nf, seq_len=seq_len)
    clf = AGRU(input_size=ae.latent_dim, n_classes=nc)
    log.info(f"params  LSTM-AE={count_parameters(ae):,}  AGRU={count_parameters(clf):,}")

    log.info(f"[{name}] ▶ Phase 1: LSTM-AE")
    h_ae = train_lstmae(ae, X, y, tr_idx, val_idx, epochs_ae, batch_size, lr,
                        balance, seed, ckpt)
    log.info(f"[{name}] ▶ Phase 2: AGRU")
    h_clf = train_agru(ae, clf, X, y, tr_idx, val_idx, epochs_clf, batch_size, lr,
                       balance, seed, ckpt)
    return ae, clf, {"ae": h_ae, "clf": h_clf}
