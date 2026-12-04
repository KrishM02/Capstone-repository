# Capstone-repository
# XDLTDS: Explainable Deep Learning-Based Threat Detection System

An Explainable AI-based Intrusion Detection System (IDS) that leverages deep learning to identify malicious network traffic and cyberattacks in Industrial Internet of Things (IIoT) environments.

## Overview

Industrial IoT networks are increasingly exposed to sophisticated cyberattacks. Traditional intrusion detection systems often struggle with complex traffic patterns, class imbalance, and the lack of interpretability in their predictions.

**XDLTDS** addresses these challenges through a hybrid deep learning architecture combining an LSTM Autoencoder (LSTM-AE) and an Attention-based Gated Recurrent Unit (AGRU) classifier. The system also integrates SHAP (SHapley Additive exPlanations) to explain model predictions and identify influential network traffic features.

The project uses two benchmark datasets: **Edge-IIoTset** and **CIC-IDS2017**.

## Key Features

- **Hybrid Deep Learning:** Combines LSTM-based feature representation learning with an attention-based GRU classifier.
- **Multiclass Intrusion Detection:** Identifies different categories of malicious network traffic.
- **Explainable AI:** Uses SHAP to understand feature contributions to model predictions.
- **Class Imbalance Handling:** Implements class-balanced training to improve minority-class detection.
- **Efficient Data Processing:** Uses chunk-based CSV loading and per-class reservoir sampling.
- **Hardware Acceleration:** Supports Apple Silicon (MPS), NVIDIA CUDA, and CPU.
- **Model Checkpointing:** Saves trained model weights for evaluation and deployment.
- **Testing Environment:** Tests trained models in a separate testing environment prepared using `prepare.sh`.
- **Model Export:** Supports exporting trained models into TorchScript format.

## System Architecture

The project follows a multi-stage workflow:


flowchart TD
    A["Network Traffic Datasets"] --> B["Data Preprocessing"]

    B --> C["LSTM Autoencoder"]
    C --> D["Feature Representations"]
    D --> E["Attention-based GRU Classifier"]

    E --> F["Model Evaluation"]
    E --> G["SHAP Explainability"]

    F --> H["Model Checkpoints"]
    G --> H

    H --> I["Testing Environment<br/>(prepare.sh)"]
    I --> J["Model Export / Deployment"]

         

### Deep Learning Models

**1. LSTM Autoencoder**

Learns compact representations of network traffic features through an encoder-decoder architecture. The trained encoder is used to extract feature representations for classification.

**2. Attention-based GRU Classifier**

Uses stacked GRU layers and an additive attention mechanism to classify the learned representations into different network traffic categories.

**3. SHAP Explainability**

Provides insights into model predictions through:
- Global feature importance.
- Class-specific feature contributions.
- SHAP summary plots.
- Individual prediction explanations.
- Waterfall and decision plots.

## Datasets

The project utilizes the following intrusion detection datasets:

| Dataset | Description |
|---|---|
| Edge-IIoTset | IIoT network traffic containing benign activities and multiple cyberattack categories. |
| CIC-IDS2017 | Network traffic containing benign activities and various contemporary cyberattacks. |

### Data Preprocessing

The preprocessing pipeline includes:

- Chunk-based CSV loading.
- Per-class reservoir sampling.
- Handling missing and infinite values.
- Removal of identifier and potentially target-leaking columns.
- Categorical feature encoding where required.
- Train-test splitting.
- Feature scaling using training-set statistics.

The default maximum number of retained samples per class is 30,000.

## Project Structure

```text
Capstone-repository/
│
├── checkpoints/
│   ├── Edge-IIoTset/
│   └── CIC-IDS2017/
│
├── deployment/
│   └── models/
│
├── data/
│   ├── edge_iiotset/
│   └── cicids2017/
│
├── plots/
│
├── data_loader.py
├── models.py
├── trainer.py
├── evaluator.py
├── xai_explainer.py
├── export_models.py
├── main.py
├── prepare.sh
│
├── xdltds.log
├── LICENSE
└── README.md
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Deep learning and model training |
| NumPy | Numerical computations |
| Pandas | Dataset processing |
| Scikit-learn | Preprocessing and evaluation |
| SHAP | Model explainability |
| Matplotlib | Visualization |

## Installation

Download the assets from the [Releases section](https://github.com/KrishM02/Capstone-repository/releases).

| Asset | Purpose |
| --- | --- |
| `deployment.zip` | Portable inference code, configuration and exported models for a fresh Linux installation. |
| `firewall-rootfs.tar.gz` | Experimental Linux root filesystem bundle for a quick, isolated environment smoke test. |
| `torch-2.6.0+cpu-cp312-cp312-linux_x86_64.whl` (if provided) | Optional CPU-only PyTorch wheel for Python 3.12 on x86-64 Linux. |

## Method 1 — Deploy using `deployment.zip`

### Prerequisites

- Ubuntu 24.04 or a compatible x86-64 Linux VM with Python 3.12.
- Administrative access for network namespaces and packet capture.
- Recommended: 4 GB RAM and 20 GB free disk space for a fresh lab installation.
- Windows users: use a Linux VM, or a Linux-capable environment that supports network namespaces and capture privileges.

### 1. Install system dependencies

```bash
sudo apt update
sudo apt install -y python3 python3-venv unzip iproute2 iputils-ping tshark nftables tcpdump curl socat
```

### 2. Extract the release and install CPU dependencies

Download `deployment.zip` into your Linux home directory. Inspect the ZIP layout before extracting:

```bash
cd "$HOME"
unzip -l deployment.zip
unzip deployment.zip
cd "$HOME/deployment"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --no-cache-dir numpy
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch, numpy; print(torch.__version__)'
```

If the ZIP contains files directly rather than a `deployment/` directory, extract it using `unzip deployment.zip -d "$HOME/deployment"` instead. Review `requirements.txt` for additional dependencies if the release changes.

If the PyTorch CPU index is unavailable, download the compatible CPU wheel from Releases (if provided), then install it using:

```bash
.venv/bin/python -m pip install --no-cache-dir "$HOME/torch-2.6.0+cpu-cp312-cp312-linux_x86_64.whl"
```

Avoid installing unrestricted `torch` from the default PyPI index on a storage-limited CPU lab: CUDA dependencies can consume several gigabytes. This caused a disk-space failure during the original cloud deployment.

### 3. Create the isolated network test lab

```text
host-a                 router                         host-b
10.10.1.2/24           10.10.1.1 | 10.10.2.1          10.10.2.2/24
veth-a <-------------> veth-ra   | veth-rb <--------> veth-b
                        ML IDS                         HTTP :8080
```

Save the following as `setup_network.sh` in your home directory. Run it only in a dedicated lab where these namespace and interface names are unused.

```bash
#!/usr/bin/env bash
set -euo pipefail
ip netns add host-a
ip netns add host-b
ip netns add router
ip link add veth-a type veth peer name veth-ra
ip link add veth-b type veth peer name veth-rb
ip link set veth-a netns host-a
ip link set veth-ra netns router
ip link set veth-b netns host-b
ip link set veth-rb netns router
ip -n host-a addr add 10.10.1.2/24 dev veth-a
ip -n router addr add 10.10.1.1/24 dev veth-ra
ip -n host-b addr add 10.10.2.2/24 dev veth-b
ip -n router addr add 10.10.2.1/24 dev veth-rb
for ns in host-a host-b router; do
    ip -n "$ns" link set lo up
done
ip -n host-a link set veth-a up
ip -n host-b link set veth-b up
ip -n router link set veth-ra up
ip -n router link set veth-rb up
ip -n host-a route add default via 10.10.1.1
ip -n host-b route add default via 10.10.2.1
ip netns exec router sysctl -w net.ipv4.ip_forward=1
```

```bash
sudo bash "$HOME/setup_network.sh"
sudo ip netns exec host-a ping -c 3 10.10.2.2
```

### 4. Configure and start the firewall

From the deployment directory, inspect `config.json`. Set the active model to `cic_ids2017`, capture interface to `veth-ra`, and firewall mode to `monitor`. Retain the existing model paths and keep `feature_extractor_verified` false. Do not override the model's preprocessing validation metadata.

For older releases, correct the TShark reset flag if necessary:

```bash
sed -i 's/tcp\.flags\.rst/tcp.flags.reset/g; s/flags("rst",/flags("reset",/g' feature_extractor.py
```

Start the firewall in terminal 1:

```bash
cd "$HOME/deployment"
sudo ip netns exec router "$PWD/.venv/bin/python" -u "$PWD/firewall.py"
```

Use a dedicated lab VM; this command runs the deployment code with administrative privileges.

## Method 2 — Quick smoke test using `firewall-rootfs.tar.gz`

The root filesystem bundle contains selected Linux directories, installed Python libraries, deployment artifacts and lab scripts from the original Prepare.sh environment. It is not a complete VM image, a Docker image export or a snapshot of running processes. Network namespaces must be recreated.

**Publisher prerequisite:** publish only a reviewed, sanitized archive. The original filesystem backup includes `/etc` and may contain password hashes, host keys, tokens or other sensitive files. Do not publish the original unsanitized archive to a public release. Verify that the sanitized artifact still imports and runs before distributing it.

### 1. Import into Docker

Use Docker Engine in a disposable Linux VM (x86-64). Docker Desktop may have additional namespace or privileged-container limitations. Import only a trusted archive; do not extract it over your host filesystem.

```bash
gzip -t firewall-rootfs.tar.gz
tar -tzf firewall-rootfs.tar.gz | head -30
docker import --platform linux/amd64 firewall-rootfs.tar.gz ml-firewall-lab:quicktest
```

### 2. Start an isolated test container

```bash
docker run -dit --privileged --network none --name ml-firewall-lab ml-firewall-lab:quicktest /bin/bash
docker exec -it ml-firewall-lab /bin/bash
```

Privileged mode is used here for namespace creation and capture. It substantially reduces container isolation; use only a trusted image inside a disposable VM. Do not mount host directories or the Docker socket.

Inside the container:

```bash
export HOME=/home/preparesh
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"
mkdir -p /run/netns /tmp
chmod 1777 /tmp
python3 -c 'import torch, numpy; print(torch.__version__)'
command -v ip tshark nft
bash "$HOME/setup_network.sh"
ip netns exec host-a ping -c 3 10.10.2.2
cd "$HOME/deployment"
```

Check that `config.json` uses monitor mode and `veth-ra`. Then start the firewall:

```bash
ip netns exec router python3 -u firewall.py
```

### 3. Run the HTTP smoke test

In a second host terminal:

```bash
docker exec -it ml-firewall-lab /bin/bash
```

Inside it:

```bash
mkdir -p /home/preparesh/target-server
printf 'ML Firewall Test - Connection Successful\n' > /home/preparesh/target-server/index.html
ip netns exec host-b python3 -m http.server 8080 --bind 10.10.2.2 --directory /home/preparesh/target-server
```

In a third host terminal:

```bash
docker exec ml-firewall-lab ip netns exec host-a curl -v http://10.10.2.2:8080
```

Inspect the firewall output in the first terminal. If the imported filesystem lacks required files, libraries or namespace support, use Method 1 instead. The archive-import workflow is experimental and requires validation against the published asset.


## Configuration

The training pipeline supports configurable parameters:

| Argument | Default | Description |
|---|---:|---|
| `--datasets` | Both datasets | Datasets to process |
| `--max-per-class` | 30000 | Maximum samples per class |
| `--chunksize` | 200000 | CSV processing chunk size |
| `--test-size` | 0.30 | Test dataset proportion |
| `--epochs-ae` | 10 | Autoencoder training epochs |
| `--epochs-clf` | 10 | Classifier training epochs |
| `--batch-size` | 64 | Training batch size |
| `--lr` | 0.001 | Learning rate |
| `--no-balance` | False | Disable class-balanced training |
| `--no-xai` | False | Disable SHAP explainability |
| `--no-plots` | False | Disable visualization generation |

Example:

```bash
python main.py \
    --datasets edge cic \
    --max-per-class 10000 \
    --epochs-ae 15 \
    --epochs-clf 15
```

## Evaluation Metrics

The trained models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- Inference time

Macro-F1 is also used for model selection to account for class imbalance.

## Outputs

**Checkpoints (`checkpoints/`)**
- Best LSTM Autoencoder weights.
- Best AGRU classifier weights.

**Visualizations (`plots/`)**
- Training and validation loss curves.
- Confusion matrices.
- ROC curves.
- Classification performance comparisons.
- SHAP feature importance plots.

**Logs (`xdltds.log`)**

Contains training progress, validation metrics, evaluation results, and explainability logs.

**Deployment (`deployment/models/`)**

Contains exported TorchScript models and associated preprocessing metadata.

## Future Improvements

- Real-time network traffic monitoring.
- Integration with industrial network monitoring systems.
- Optimization for resource-constrained edge devices.
- Cross-dataset generalization and robustness testing.
- Lightweight API-based deployment.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

We acknowledge the researchers and organizations responsible for providing the Edge-IIoTset and CIC-IDS2017 datasets and the research that inspired the XDLTDS architecture.

---

**Project:** XDLTDS – Explainable Deep Learning-Based Threat Detection System

**Repository:** [KrishM02/Capstone-repository](https://github.com/KrishM02/Capstone-repository)
