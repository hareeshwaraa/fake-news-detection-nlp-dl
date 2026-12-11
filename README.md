<div align="center">

# 📰 Fake News Detection Using Deep Learning & NLP

**End-to-End Misinformation Classification Pipeline with GloVe Embeddings, Stacked LSTM Networks, Modular Python CLI, and Project Deliverables**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![NLP](https://img.shields.io/badge/NLP-GloVe%20%2B%20NLTK-6D28D9?style=for-the-badge)](https://www.nltk.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks/Fake_News_Detection_NLP.ipynb)

</div>

---

## 📖 Table of Contents

- [✨ Overview](#-overview)
- [🧠 Model Architecture & Workflow](#-model-architecture--workflow)
- [📊 Experimental Results](#-experimental-results)
- [📁 Repository Structure](#-repository-structure)
- [💻 Getting Started](#-getting-started)
  - [1. Install Dependencies](#1-install-dependencies)
  - [2. Train via CLI (`src/train.py`)](#2-train-via-cli-srctrainpy)
  - [3. Run Inference (`src/predict.py`)](#3-run-inference-srcpredictpy)
  - [4. Explore the Jupyter Notebook](#4-explore-the-jupyter-notebook)
- [🧪 Unit Tests](#-unit-tests)
- [📑 Presentation & Project Report](#-presentation--report)

---

## ✨ Overview

This project classifies news articles as **Real** or **Fake** using **Natural Language Processing (NLP)** and **Deep Learning**. It combines HTML/URL sanitization, stopword and punctuation filtering, Keras tokenization (`max_features=10000`, `maxlen=300`), pre-trained **GloVe Twitter 100d** word embeddings, and a **stacked 2-layer LSTM** classifier—packaged both as an interactive exploration notebook and clean, modular Python CLI scripts.

---

## 🧠 Model Architecture & Workflow

```mermaid
flowchart LR
    A[True.csv & Fake.csv] --> B[Text Cleaning<br/>BeautifulSoup · Regex · NLTK Stopwords]
    B --> C[Keras Tokenizer & Padding<br/>max_features=10000 · maxlen=300]
    C --> D[Pre-trained GloVe Embedding<br/>100d · Frozen Weights]
    D --> E[LSTM 128<br/>dropout=0.25 · recurrent_dropout=0.25]
    E --> F[LSTM 64<br/>dropout=0.25 · recurrent_dropout=0.25]
    F --> G[Dense 32 ReLU → Dense 1 Sigmoid]
    G --> H[Real / Fake Classification + Metrics]
```

- **Preprocessing** (`src/preprocess.py`): Strips HTML tags via `BeautifulSoup`, removes URLs, and filters English stopwords and punctuation.
- **Embeddings** (`src/model.py`): Loads 100-dimensional pre-trained GloVe vectors (`glove.twitter.27B.100d.txt`) aligned with the training vocabulary (with fallback trainable embeddings if no GloVe file is supplied).
- **Classifier** (`src/model.py`):
  - `Embedding` → `LSTM(128, return_sequences=True, dropout=0.25, recurrent_dropout=0.25)` → `LSTM(64, dropout=0.25, recurrent_dropout=0.25)` → `Dense(32, activation='relu')` → `Dense(1, activation='sigmoid')`
  - Compiled with **Adam** and **Binary Cross-Entropy**, scheduled with `ReduceLROnPlateau` (`factor=0.5`, `patience=2`).

---

## 📊 Experimental Results

Evaluated in [`notebooks/Fake_News_Detection_NLP.ipynb`](notebooks/Fake_News_Detection_NLP.ipynb) on **11,225** held-out test articles:

| Metric | Value |
| :--- | :--- |
| **Training Accuracy** | `96.82%` (loss: `0.0976`) |
| **Test Accuracy** | `96.74%` (loss: `0.1062`) |
| **Fake — Precision / Recall / F1** | `0.98` / `0.96` / `0.97` (`5,858` samples) |
| **Not Fake — Precision / Recall / F1** | `0.95` / `0.98` / `0.97` (`5,367` samples) |

**Confusion Matrix (Test Split):**

| Actual \ Predicted | Fake | Original |
| :--- | :---: | :---: |
| **Fake** | `5,603` | `255` |
| **Original** | `111` | `5,256` |

---

## 📁 Repository Structure

```text
fake-news-detection-nlp-dl/
├── notebooks/
│   └── Fake_News_Detection_NLP.ipynb                                  # EDA, WordClouds, training curves & evaluation
├── src/
│   ├── __init__.py
│   ├── preprocess.py                                                  # HTML/URL/stopword cleaning utilities
│   ├── model.py                                                       # GloVe loader & stacked LSTM builder
│   ├── train.py                                                       # Configurable CLI training & evaluation script
│   └── predict.py                                                     # CLI inference script for single articles
├── tests/
│   └── test_preprocess.py                                             # Unit tests for preprocessing & prediction formatting
├── Fake-News-Detection-Using-Deep-Learning-and-Natural-Language-Processing(1).pptx
├── mini project format (2).doc
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 💻 Getting Started

### 1. Install Dependencies

```bash
git clone https://github.com/hareeshwaraa/fake-news-detection-nlp-dl.git
cd fake-news-detection-nlp-dl
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train via CLI (`src/train.py`)

Provide paths to `True.csv`, `Fake.csv`, and optionally `glove.twitter.27B.100d.txt`:

```bash
python -m src.train \
  --true-csv data/True.csv \
  --fake-csv data/Fake.csv \
  --glove-path data/glove.twitter.27B.100d.txt \
  --epochs 3 \
  --batch-size 256 \
  --output-dir artifacts
```

This saves `artifacts/fake_news_weights.h5` and `artifacts/tokenizer.json` and prints the classification report and confusion matrix.

### 3. Run Inference (`src/predict.py`)

```bash
python -m src.predict \
  --text "Breaking news: central bank announces quarterly policy update." \
  --model-path artifacts/fake_news_weights.h5 \
  --tokenizer-path artifacts/tokenizer.json
```

### 4. Explore the Jupyter Notebook

```bash
jupyter notebook notebooks/Fake_News_Detection_NLP.ipynb
```

---

## 🧪 Unit Tests

```bash
pytest tests/
```

---

## 📑 Presentation & Project Report

- [`Fake-News-Detection-Using-Deep-Learning-and-Natural-Language-Processing(1).pptx`](Fake-News-Detection-Using-Deep-Learning-and-Natural-Language-Processing(1).pptx) — 9-slide presentation covering introduction, literature survey, problem statement, objectives, proposed work, and architecture diagrams.
- [`mini project format (2).doc`](mini%20project%20format%20(2).doc) — Technical project report detailing system analysis, architecture, methodology, and evaluation.
