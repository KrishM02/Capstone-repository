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

### 1. Clone the Repository

```bash
git clone https://github.com/KrishM02/Capstone-repository.git

cd Capstone-repository
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn torch matplotlib shap
```

## Dataset Setup

Download the datasets from their respective sources:

- [Edge-IIoTset](https://www.kaggle.com/datasets/mohamedamineferrag/edge-iiotset-dataset)
- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

Place the extracted datasets in their corresponding directories:

```text
data/
├── edge_iiotset/
└── cicids2017/
```

## Usage

### 1. Model Training and Evaluation

Train the models on both datasets:

```bash
python main.py
```

To select specific datasets:

```bash
python main.py --datasets edge cic
```

For Edge-IIoTset only:

```bash
python main.py --datasets edge
```

### 2. Testing Environment

After training the models, the trained checkpoints are tested in a separate testing environment.

The `prepare.sh` script is used to prepare this environment before executing the testing workflow.

```bash
chmod +x prepare.sh
./prepare.sh
```

This stage allows the trained models to be tested separately from the training pipeline.

### 3. Model Export

The repository also provides `export_models.py` to export trained models into TorchScript format.

```bash
python export_models.py
```

Exported models are stored under:

```text
deployment/models/
```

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
