import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models import LSTMAE, AGRU
from data_loader import load_cicids2017, load_edge_iiotset


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "deployment" / "models"


class DeploymentModel(nn.Module):
    def __init__(self, ae, clf, scaler):
        super().__init__()

        self.ae = ae
        self.clf = clf

        self.register_buffer(
            "feature_min",
            torch.tensor(scaler["min"], dtype=torch.float32)
        )

        self.register_buffer(
            "feature_range",
            torch.tensor(scaler["range"], dtype=torch.float32)
        )

        self.register_buffer(
            "feature_fill",
            torch.tensor(scaler["fill"], dtype=torch.float32)
        )

    def forward(self, x):
        x = x.float()

        x = torch.where(
            torch.isfinite(x),
            x,
            self.feature_fill
        )

        x = (x - self.feature_min) / self.feature_range

        encoded = self.ae.encode(x)
        logits, _ = self.clf(encoded)

        return torch.softmax(logits, dim=1)


def export_dataset(
    dataset,
    checkpoint_name,
    output_name,
    seq_len
):
    n_features = int(dataset["n_features"])
    n_classes = int(dataset["n_classes"])

    checkpoint_dir = (
        BASE_DIR / "checkpoints" / checkpoint_name
    )

    ae = LSTMAE(
        n_features=n_features,
        seq_len=seq_len,
        enc_h1=80,
        enc_h2=50
    )

    clf = AGRU(
        input_size=50,
        n_classes=n_classes,
        gru_h1=80,
        gru_h2=50,
        dropout=0.2
    )

    ae.load_state_dict(
        torch.load(
            checkpoint_dir / "lstmae_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    clf.load_state_dict(
        torch.load(
            checkpoint_dir / "agru_best.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    ae.eval()
    clf.eval()

    deployment_model = DeploymentModel(
        ae,
        clf,
        dataset["scaler"]
    )

    deployment_model.eval()

    sample = torch.zeros(
        (1, n_features),
        dtype=torch.float32
    )

    with torch.inference_mode():
        exported_model = torch.jit.trace(
            deployment_model,
            sample
        )

        exported_model = torch.jit.freeze(exported_model)

    metadata = {
        "dataset": checkpoint_name,
        "feature_names": [
            str(x) for x in dataset["feature_names"]
        ],
        "class_names": [
            str(x) for x in dataset["class_names"]
        ],
        "n_features": n_features,
        "n_classes": n_classes,
        "seq_len": seq_len,
        "preprocessing_verified": False
    }

    output_path = OUTPUT_DIR / f"{output_name}.pt"

    torch.jit.save(
        exported_model,
        str(output_path),
        _extra_files={
            "metadata.json": json.dumps(metadata)
        }
    )

    print(f"\nExported: {output_path}")
    print(f"Features: {n_features}")
    print(f"Classes: {metadata['class_names']}")
    print(
        f"Size: {output_path.stat().st_size / 1024**2:.2f} MB"
    )

    print("\nRequired features:")

    for feature in metadata["feature_names"]:
        print(f"  {feature}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cic-path", default=None)
    parser.add_argument("--edge-path", default=None)
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--max-per-class", type=int, default=30000)

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading CIC-IDS2017...")

    cic = load_cicids2017(
        data_path=args.cic_path,
        seed=args.seed,
        test_size=args.test_size,
        max_per_class=args.max_per_class
    )

    export_dataset(
        cic,
        "CIC-IDS2017",
        "cic_ids2017",
        args.seq_len
    )

    del cic

    print("\nLoading Edge-IIoTset...")

    edge = load_edge_iiotset(
        data_path=args.edge_path,
        seed=args.seed,
        test_size=args.test_size,
        max_per_class=args.max_per_class
    )

    export_dataset(
        edge,
        "Edge-IIoTset",
        "edge_iiotset",
        args.seq_len
    )

    print("\nModel export completed.")


if __name__ == "__main__":
    main()