import argparse
import ipaddress
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from feature_extractor import FeatureExtractor


BASE_DIR = Path(__file__).resolve().parent


class Firewall:
    def __init__(self, config):
        self.config = config

        self.mode = config["firewall"]["mode"]

        self.threshold = config["firewall"][
            "confidence_threshold"
        ]

        self.block_duration = int(
            config["firewall"]["block_duration"]
        )

        self.whitelist = [
            ipaddress.ip_network(address, strict=False)
            for address in config["firewall"]["whitelist"]
        ]

        self.log_path = (
            BASE_DIR / config["logging"]["file"]
        )

        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model_name = config["model"]["active"]

        model_path = (
            BASE_DIR / config["model"][self.model_name]
        )

        extra = {"metadata.json": ""}

        self.model = torch.jit.load(
            str(model_path),
            map_location="cpu",
            _extra_files=extra
        )

        self.model.eval()

        self.metadata = json.loads(
            extra["metadata.json"]
        )

        self.feature_names = self.metadata["feature_names"]
        self.class_names = self.metadata["class_names"]

        if self.mode not in ("monitor", "block"):
            raise ValueError("Invalid firewall mode")

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid confidence threshold")

        if self.block_duration <= 0:
            raise ValueError("Invalid block duration")

        if self.mode == "block":
            if not self.metadata.get(
                "preprocessing_verified", False
            ):
                raise RuntimeError(
                    "Blocking disabled: model preprocessing "
                    "has not been verified."
                )

            if not config["firewall"].get(
                "feature_extractor_verified", False
            ):
                raise RuntimeError(
                    "Blocking disabled: feature extractor "
                    "has not been verified."
                )

            self.setup_firewall()

        print(f"Model: {self.metadata['dataset']}")
        print(f"Features: {len(self.feature_names)}")
        print(f"Classes: {self.class_names}")
        print(f"Mode: {self.mode}")

    def nft(self, args):
        return subprocess.run(
            ["nft", *args],
            check=True,
            capture_output=True,
            text=True
        )

    def setup_firewall(self):
        existing = subprocess.run(
            ["nft", "list", "table", "inet", "ml_firewall"],
            capture_output=True,
            text=True
        )

        if existing.returncode == 0:
            raise RuntimeError(
                "ml_firewall table already exists. "
                "Inspect or remove it before restarting."
            )

        rules = """
table inet ml_firewall {
    set blocked_ipv4 {
        type ipv4_addr
        flags timeout
    }

    chain forward {
        type filter hook forward priority -10;
        policy accept;
        ip saddr @blocked_ipv4 counter drop
    }
}
"""

        subprocess.run(
            ["nft", "-f", "-"],
            input=rules,
            text=True,
            check=True
        )

    def whitelisted(self, address):
        ip = ipaddress.ip_address(address)

        return any(
            ip in network for network in self.whitelist
        )

    def block(self, address):
        ip = ipaddress.IPv4Address(address)

        if self.whitelisted(str(ip)):
            return False

        self.nft([
            "add", "element",
            "inet", "ml_firewall", "blocked_ipv4",
            "{", str(ip),
            "timeout", f"{self.block_duration}s",
            "}"
        ])

        return True

    def predict(self, vector):
        tensor = torch.tensor(
            vector,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.inference_mode():
            probabilities = self.model(tensor)

        confidence, index = torch.max(
            probabilities,
            dim=1
        )

        return (
            self.class_names[index.item()],
            confidence.item()
        )

    def log(self, event):
        event["timestamp"] = datetime.now(
            timezone.utc
        ).isoformat()

        with open(self.log_path, "a") as file:
            file.write(json.dumps(event) + "\n")

        print(json.dumps(event))

    def process(self, flow, vector, missing):
        event = {
            "source": flow.src,
            "destination": flow.dst,
            "source_port": flow.src_port,
            "destination_port": flow.dst_port,
            "protocol": flow.protocol,
            "packets": len(flow.packets),
            "model": self.model_name,
            "missing_features": missing
        }

        if missing:
            event["action"] = "SKIPPED"
            event["reason"] = "Incomplete feature vector"
            self.log(event)
            return

        label, confidence = self.predict(vector)

        malicious = label.lower() not in {
            "benign",
            "normal"
        }

        event["prediction"] = label
        event["confidence"] = round(confidence, 6)
        event["malicious"] = malicious
        event["action"] = "ALLOW"

        if malicious and confidence >= self.threshold:
            event["action"] = "ALERT"

            if self.mode == "block":
                try:
                    if self.block(flow.src):
                        event["action"] = "BLOCK"
                    else:
                        event["action"] = "WHITELISTED"

                except subprocess.CalledProcessError as error:
                    event["action"] = "BLOCK_FAILED"
                    event["error"] = error.stderr

        self.log(event)

    def run(self):
        if self.model_name != "cic_ids2017":
            raise RuntimeError(
                "Edge-IIoTset live feature extraction "
                "has not been implemented yet."
            )

        extractor = FeatureExtractor(
            interface=self.config["capture"]["interface"],
            idle_timeout=self.config["capture"]["idle_timeout"],
            max_packets=self.config["capture"]["max_packets"]
        )

        print("Starting network monitoring...")

        try:
            for flow in extractor.stream():
                vector, missing = extractor.build_vector(
                    flow,
                    self.feature_names
                )

                self.process(flow, vector, missing)

        except KeyboardInterrupt:
            print("\nFirewall stopped.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=str(BASE_DIR / "config.json")
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    with open(args.config) as file:
        config = json.load(file)

    firewall = Firewall(config)
    firewall.run()


if __name__ == "__main__":
    main()