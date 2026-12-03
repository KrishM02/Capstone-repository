import math
import subprocess
import time

import numpy as np


FIELDS = [
    "frame.time_epoch",
    "frame.len",
    "ip.src",
    "ip.dst",
    "ip.proto",
    "ip.len",
    "tcp.srcport",
    "tcp.dstport",
    "udp.srcport",
    "udp.dstport",
    "tcp.len",
    "tcp.hdr_len",
    "tcp.flags.syn",
    "tcp.flags.ack",
    "tcp.flags.fin",
    "tcp.flags.rst",
    "tcp.flags.push",
    "tcp.flags.urg",
    "tcp.window_size_value"
]


def normalize(name):
    return "".join(
        c.lower() for c in name if c.isalnum()
    )


def number(value, default=0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def statistics(values):
    if not values:
        return {
            "min": 0,
            "max": 0,
            "mean": 0,
            "std": 0,
            "variance": 0,
            "total": 0
        }

    a = np.asarray(values, dtype=np.float64)

    return {
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0,
        "variance": float(a.var(ddof=1)) if len(a) > 1 else 0,
        "total": float(a.sum())
    }


def packet_stream(interface):
    command = [
        "tshark",
        "-l",
        "-n",
        "-i", interface,
        "-f", "ip",
        "-T", "fields",
        "-E", "occurrence=f"
    ]

    for field in FIELDS:
        command.extend(["-e", field])

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    try:
        for line in process.stdout:
            values = line.rstrip("\n").split("\t")

            values += [""] * (len(FIELDS) - len(values))

            packet = dict(zip(FIELDS, values))

            if packet["ip.src"] and packet["ip.dst"]:
                yield packet

    finally:
        process.terminate()
        process.wait()


class Flow:
    def __init__(self, packet):
        self.src = packet["ip.src"]
        self.dst = packet["ip.dst"]

        self.src_port = int(number(
            packet["tcp.srcport"] or packet["udp.srcport"]
        ))

        self.dst_port = int(number(
            packet["tcp.dstport"] or packet["udp.dstport"]
        ))

        self.protocol = int(number(packet["ip.proto"]))

        self.packets = []
        self.last_seen = time.monotonic()

    def add(self, packet):
        self.packets.append(packet)
        self.last_seen = time.monotonic()

    def features(self):
        forward = [
            p for p in self.packets
            if p["ip.src"] == self.src
        ]

        backward = [
            p for p in self.packets
            if p["ip.src"] != self.src
        ]

        timestamps = [
            number(p["frame.time_epoch"])
            for p in self.packets
        ]

        duration = max(timestamps) - min(timestamps)
        duration_us = duration * 1_000_000

        lengths = [
            number(p["tcp.len"])
            if self.protocol == 6
            else max(number(p["ip.len"]) - 28, 0)
            if self.protocol == 17
            else number(p["ip.len"])
            for p in self.packets
        ]

        fwd_lengths = [
            length for p, length in zip(self.packets, lengths)
            if p["ip.src"] == self.src
        ]

        bwd_lengths = [
            length for p, length in zip(self.packets, lengths)
            if p["ip.src"] != self.src
        ]

        fs = statistics(fwd_lengths)
        bs = statistics(bwd_lengths)
        ps = statistics(lengths)

        fwd_times = [
            number(p["frame.time_epoch"]) * 1_000_000
            for p in forward
        ]

        bwd_times = [
            number(p["frame.time_epoch"]) * 1_000_000
            for p in backward
        ]

        iat = statistics(
            np.diff(timestamps).tolist()
            if len(timestamps) > 1 else []
        )

        for key in ["min", "max", "mean", "std", "total"]:
            iat[key] *= 1_000_000

        fi = statistics(np.diff(fwd_times).tolist())
        bi = statistics(np.diff(bwd_times).tolist())

        def flags(name, packets):
            return sum(
                number(p[f"tcp.flags.{name}"])
                for p in packets
            )

        features = {
            "Destination Port": self.dst_port,
            "Source Port": self.src_port,
            "Protocol": self.protocol,
            "Flow Duration": duration_us,
            "Total Fwd Packets": len(forward),
            "Total Backward Packets": len(backward),
            "Total Length of Fwd Packets": fs["total"],
            "Total Length of Bwd Packets": bs["total"],
            "Fwd Packet Length Max": fs["max"],
            "Fwd Packet Length Min": fs["min"],
            "Fwd Packet Length Mean": fs["mean"],
            "Fwd Packet Length Std": fs["std"],
            "Bwd Packet Length Max": bs["max"],
            "Bwd Packet Length Min": bs["min"],
            "Bwd Packet Length Mean": bs["mean"],
            "Bwd Packet Length Std": bs["std"],
            "Flow Bytes/s": ps["total"] / duration if duration else 0,
            "Flow Packets/s": len(self.packets) / duration if duration else 0,
            "Flow IAT Mean": iat["mean"],
            "Flow IAT Std": iat["std"],
            "Flow IAT Max": iat["max"],
            "Flow IAT Min": iat["min"],
            "Fwd IAT Total": fi["total"],
            "Fwd IAT Mean": fi["mean"],
            "Fwd IAT Std": fi["std"],
            "Fwd IAT Max": fi["max"],
            "Fwd IAT Min": fi["min"],
            "Bwd IAT Total": bi["total"],
            "Bwd IAT Mean": bi["mean"],
            "Bwd IAT Std": bi["std"],
            "Bwd IAT Max": bi["max"],
            "Bwd IAT Min": bi["min"],
            "Fwd PSH Flags": flags("push", forward),
            "Bwd PSH Flags": flags("push", backward),
            "Fwd URG Flags": flags("urg", forward),
            "Bwd URG Flags": flags("urg", backward),
            "Fwd Header Length": sum(
                number(p["tcp.hdr_len"]) for p in forward
            ),
            "Bwd Header Length": sum(
                number(p["tcp.hdr_len"]) for p in backward
            ),
            "Fwd Packets/s": len(forward) / duration if duration else 0,
            "Bwd Packets/s": len(backward) / duration if duration else 0,
            "Min Packet Length": ps["min"],
            "Max Packet Length": ps["max"],
            "Packet Length Mean": ps["mean"],
            "Packet Length Std": ps["std"],
            "Packet Length Variance": ps["variance"],
            "FIN Flag Count": flags("fin", self.packets),
            "SYN Flag Count": flags("syn", self.packets),
            "RST Flag Count": flags("rst", self.packets),
            "PSH Flag Count": flags("push", self.packets),
            "ACK Flag Count": flags("ack", self.packets),
            "URG Flag Count": flags("urg", self.packets),
            "Down/Up Ratio": len(backward) / max(len(forward), 1),
            "Average Packet Size": ps["mean"],
            "Avg Fwd Segment Size": fs["mean"],
            "Avg Bwd Segment Size": bs["mean"],
            "Subflow Fwd Packets": len(forward),
            "Subflow Fwd Bytes": fs["total"],
            "Subflow Bwd Packets": len(backward),
            "Subflow Bwd Bytes": bs["total"],
            "Init_Win_bytes_forward": number(
                forward[0]["tcp.window_size_value"], -1
            ) if forward else -1,
            "Init_Win_bytes_backward": number(
                backward[0]["tcp.window_size_value"], -1
            ) if backward else -1,
            "act_data_pkt_fwd": sum(x > 0 for x in fwd_lengths),
            "min_seg_size_forward": min(
                [number(p["tcp.hdr_len"]) for p in forward],
                default=0
            )
        }

        return {
            normalize(k): v for k, v in features.items()
        }


class FeatureExtractor:
    def __init__(
        self,
        interface,
        idle_timeout=10,
        max_packets=1000
    ):
        self.interface = interface
        self.idle_timeout = idle_timeout
        self.max_packets = max_packets
        self.flows = {}

    def key(self, packet):
        src = (
            packet["ip.src"],
            packet["tcp.srcport"] or packet["udp.srcport"]
        )

        dst = (
            packet["ip.dst"],
            packet["tcp.dstport"] or packet["udp.dstport"]
        )

        return (
            tuple(sorted([src, dst])),
            packet["ip.proto"]
        )

    def build_vector(self, flow, feature_names):
        available = flow.features()

        missing = [
            name for name in feature_names
            if normalize(name) not in available
        ]

        vector = np.asarray([
            available.get(normalize(name), math.nan)
            for name in feature_names
        ], dtype=np.float32)

        return vector, missing

    def stream(self):
        for packet in packet_stream(self.interface):
            now = time.monotonic()

            expired = [
                key for key, flow in self.flows.items()
                if now - flow.last_seen >= self.idle_timeout
            ]

            for key in expired:
                yield self.flows.pop(key)

            key = self.key(packet)

            if key not in self.flows:
                self.flows[key] = Flow(packet)

            flow = self.flows[key]
            flow.add(packet)

            finished = (
                number(packet["tcp.flags.fin"]) == 1
                or number(packet["tcp.flags.rst"]) == 1
                or len(flow.packets) >= self.max_packets
            )

            if finished:
                yield self.flows.pop(key)