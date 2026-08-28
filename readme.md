Here is the complete English `README.md` along with the matching `requirements.txt` for your project repository.

### `README.md`

```markdown
# Dual-Channel GNN for Social Link Prediction 🚀

A PyTorch Geometric implementation of a **Dual-Channel Graph Neural Network (GNN)** for link prediction and friend recommendation in social networks. This framework combines explicit user interaction networks with topic-based sentiment similarity extracted from textual content.

---

## 📌 Project Overview

Traditional link prediction models often rely solely on structural topology or textual features. This project implements a hybrid dual-channel architecture:

1. **Structural Channel (GCN):** Processes explicit interaction networks (e.g., reply graphs) to capture topological patterns.
2. **Content & Sentiment Channel (GAT):** Computes topic-wise sentiment vectors using NLTK VADER and leverages Graph Attention Networks (GAT) to weight users with aligned mindsets and interests.

The extracted representations from both channels are concatenated and decoded via a Multi-Layer Perceptron (MLP) to output link formation probabilities.

---

## 📁 Repository Structure

```text
link_prediction_gnn/
├── config.py          # Centralized configuration and hyperparameters
├── data_loader.py     # Data processing, sentiment extraction, and graph construction
├── model.py           # DualChannelGNNPredictor architecture (GCN + GAT + MLP)
├── train.py           # Model training and evaluation loops (AUC-ROC & AP)
├── recommender.py     # Inference module for link prediction and Top-K recommendations
├── main.py            # Main entry point executing the full pipeline
└── requirements.txt   # Required Python libraries

```

---

## ⚡ Installation & Setup

1. **Clone the repository:**
```bash
git clone [https://github.com/your-username/dual-channel-link-prediction.git](https://github.com/your-username/dual-channel-link-prediction.git)
cd dual-channel-link-prediction

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```



---

## 🚀 Usage

### 1. Run Full Training & Evaluation Pipeline

To train the model across 100 epochs and evaluate performance on the test split:

```bash
python main.py

```

### 2. Predict Link Probability Between Two Users

```python
from recommender import predict_link_probability

predict_link_probability(
    user_id1="U0017",
    user_id2="U0042",
    model=model,
    data=data,
    user_to_idx=user_to_idx,
    device=config.DEVICE
)

```

### 3. Generate Top-K Friend Recommendations

```python
from recommender import recommend_top_k_friends

recommend_top_k_friends(
    target_user_id="U0017",
    model=model,
    data=data,
    user_to_idx=user_to_idx,
    device=config.DEVICE,
    k=5
)

```

---

## 📊 Evaluation Metrics

Model performance is measured on unseen link splits using:

* **AUC-ROC (Area Under Receiver Operating Characteristic Curve)**
* **AP (Average Precision)**

---

## 🛠️ Model Architecture

* **Node Features:** 8-dimensional sentiment polarity vector across defined topics (extracted via NLTK VADER).
* **Structural Encoder:** 2-layer `GCNConv`.
* **Content Encoder:** 2-layer multi-head `GATConv`.
* **Decoder:** 3-layer `MLP` with ReLU activation and Dropout regularization.

```

---

### `requirements.txt`

```text
torch>=2.0.0
torch-geometric>=2.3.0
pandas>=2.0.0
numpy>=1.24.0
nltk>=3.8.0
scikit-learn>=1.2.0
tqdm>=4.65.0
networkx>=3.0

```