"""
main.py – XDLTDS (Shoukat et al., Computers & Security 149 (2025) 104191)

  python main.py --datasets edge cic --max-per-class 30000

Datasets are processed ONE AT A TIME and freed afterwards, so peak memory is
that of the largest single (sampled) dataset, not the sum of all three.

Default directories:  data/nbaiot  data/edge_iiotset  data/cicids2017
"""

import argparse
import gc
import logging
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from data_loader import load_cicids2017, load_edge_iiotset, load_nbaiot
from evaluator import build_comparison_table, evaluate_dataset, plot_detection_times
from models import DEVICE
from trainer import predict, train_xdltds_for_dataset
from xai_explainer import run_xai

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("xdltds.log")],
)
log = logging.getLogger("main")

PLOTS_DIR, CKPT_DIR = Path("plots"), Path("checkpoints")
PLOTS_DIR.mkdir(exist_ok=True, parents=True)
CKPT_DIR.mkdir(exist_ok=True, parents=True)


def parse_args():
    p = argparse.ArgumentParser(description="XDLTDS – XAI IDS for industrial networks")
    p.add_argument("--datasets", nargs="+", default=["nbaiot", "edge", "cic"],
                   choices=["nbaiot", "edge", "cic"])
    p.add_argument("--nbaiot-path", type=Path)
    p.add_argument("--edge-path", type=Path)
    p.add_argument("--cic-path", type=Path)
    # data / memory
    p.add_argument("--max-per-class", type=int, default=30_000,
                   help="cap rows per class while streaming the CSVs (0 = no cap)")
    p.add_argument("--chunksize", type=int, default=200_000, help="CSV rows per chunk")
    p.add_argument("--test-size", type=float, default=0.30)
    # training
    p.add_argument("--epochs-ae", type=int, default=10)
    p.add_argument("--epochs-clf", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seq-len", type=int, default=4,
                   help="time-steps the feature vector is split into (1 = old behaviour, "
                        "attention becomes a no-op)")
    p.add_argument("--no-balance", action="store_true",
                   help="disable class-balanced epochs")
    p.add_argument("--seed", type=int, default=42)
    # XAI
    p.add_argument("--no-xai", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--shap-samples", type=int, default=500)
    p.add_argument("--shap-per-class", type=int, default=10,
                   help="instances explained per class (equal for every class)")
    p.add_argument("--shap-bg-per-class", type=int, default=5)
    return p.parse_args()


def free_memory():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE.type == "mps":
        torch.mps.empty_cache()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    loaders = {
        "nbaiot": (load_nbaiot, args.nbaiot_path),
        "edge": (load_edge_iiotset, args.edge_path),
        "cic": (load_cicids2017, args.cic_path),
    }
    log.info(f"device={DEVICE}  datasets={args.datasets}  max_per_class={args.max_per_class}  "
             f"seq_len={args.seq_len}  balanced_epochs={not args.no_balance}")

    t_all = time.time()
    summaries: Dict[str, Dict] = {}
    det_times: Dict[str, float] = {}

    for key in args.datasets:
        fn, path = loaders[key]
        try:
            data = fn(path, test_size=args.test_size, seed=args.seed,
                      max_per_class=args.max_per_class, chunksize=args.chunksize)
        except FileNotFoundError as e:
            log.error(f"✗ {key}: {e}")
            continue
        name = data["name"]

        ae, clf, hist = train_xdltds_for_dataset(
            data, args.epochs_ae, args.epochs_clf, args.batch_size, args.lr,
            save_dir=CKPT_DIR, balance=not args.no_balance,
            seq_len=args.seq_len, seed=args.seed)

        y_pred, y_prob, ms = predict(ae, clf, data["X_test"])
        log.info(f"[{name}] inference: {ms:.4f} ms/sample (batched)")

        summaries[name] = evaluate_dataset(
            data["y_test"], y_pred, y_prob, data["class_names"], name, ms, hist, PLOTS_DIR)
        det_times[name] = ms
        del y_pred, y_prob

        if not args.no_xai:
            run_xai(ae, clf, data["X_train"], data["y_train"],
                    data["X_test"], data["y_test"],
                    data["feature_names"], data["class_names"], name,
                    nsamples=args.shap_samples, per_class=args.shap_per_class,
                    bg_per_class=args.shap_bg_per_class, seed=args.seed,
                    save_dir=PLOTS_DIR)

        del data, ae, clf, hist
        free_memory()

    if summaries:
        build_comparison_table(summaries, save_dir=PLOTS_DIR)
    if det_times and not args.no_plots:
        plot_detection_times(det_times, save_dir=PLOTS_DIR)
    log.info(f"✓ done in {(time.time() - t_all) / 60:.1f} min – outputs in plots/ checkpoints/")


if __name__ == "__main__":
    main()
