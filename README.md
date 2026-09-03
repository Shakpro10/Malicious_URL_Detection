# Malicious URL Detection

**A production-style machine-learning pipeline for detecting malicious URLs using structural URL analysis, TF-IDF lexical features, deep learning, XGBoost, and lightweight TensorFlow Lite inference.**

![System status](https://img.shields.io/badge/status-active-brightgreen) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![TensorFlow](https://img.shields.io/badge/ML-TensorFlow-orange) ![XGBoost](https://img.shields.io/badge/ML-XGBoost-blue)

---

## ✨ Features

- **Dual feature extraction** — combines hand-crafted structural URL features with TF-IDF lexical features for richer malicious URL classification.
- **Structural URL analysis** — extracts URL/domain/path length, special-character counts, entropy, suspicious keywords, suspicious and high-trust TLD signals, IP-address usage, URL-shortener detection, file-extension indicators, and more.
- **TF-IDF lexical analysis** — builds character/word n-gram representations from normalized URLs and reduces features using chi-squared selection.
- **Multiple deep-learning architectures** — trains and compares Dense, LSTM, GRU, and Conv1D models with TensorFlow/Keras.
- **Alternative XGBoost pipeline** — provides a separate gradient-boosted tree training path with custom preprocessing, class balancing, early stopping, and decision-threshold optimization.
- **Class imbalance handling** — uses class weights in the Keras training track and SMOTE support in the XGBoost track.
- **Fine-tuned final model** — exports the selected model in both native Keras (`.keras`) and lightweight TensorFlow Lite (`.tflite`) formats.
- **Reusable feature pipelines** — serializes fitted preprocessing pipelines so inference uses the same feature transformation as training.
- **Evaluation and inference scripts** — scores test URLs, prints classification metrics, and saves predictions to CSV files.
- **EDA and feature-engineering notebooks** — includes dataset preparation, exploratory analysis, word clouds, class-distribution analysis, and feature construction workflows.

---

## 🖥️ What the project does

The project classifies URLs into two categories:

- **Benign**
- **Malicious**

It approaches the problem through two complementary modelling tracks:

| Track | Pipeline | Models |
|---|---|---|
| **Deep Learning** | `feature_pipeline.py` | Dense, LSTM, GRU, Conv1D |
| **Gradient Boosting** | `preprocessing.py` | XGBoost (`XGBClassifier`) |

The deep-learning workflow compares multiple neural architectures and fine-tunes the strongest model. The final selected model is exported as both a Keras model and a TensorFlow Lite model for lightweight inference.

The XGBoost workflow provides an alternative classical machine-learning approach using structural features, lexical features, class balancing, and threshold optimization.

---

## 🏗️ Architecture

```text
                         Raw URL Datasets
                                │
                                ▼
                  dataset_preprocessed.ipynb
                    Merge + Clean + Deduplicate
                                │
                                ▼
                     cleaned_dataset.csv
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
       Deep Learning Track              XGBoost Track
                 │                             │
                 ▼                             ▼
        feature_engineering.ipynb       preprocessing.py
                 │                             │
                 ▼                             ▼
          feature_pipeline.py          URLFeatureExtractor
                 │                    + FeatureSelector
                 ▼                             │
      Structural + TF-IDF Features             ▼
                 │                       SMOTE / Balancing
                 ▼                             │
      train.ipynb                              ▼
 Dense / LSTM / GRU / Conv1D         XGBClassifier Training
                 │                             │
                 ▼                             ▼
     Best Model Comparison              Threshold Optimization
                 │                             │
                 ▼                             ▼
      fine_tuned_train.ipynb          XGBoost Model Artifacts
                 │
          ┌──────┴──────┐
          ▼             ▼
      model.keras   model.tflite
          │             │
          └──────┬──────┘
                 ▼
      model_test.py / tflite_test.py
                 │
                 ▼
        Predictions + Evaluation
```

---

## 📁 Project structure

```text
Malicious_URL_Detection/
├── dataset_preprocessed.ipynb   # Merge and clean raw URL datasets
├── feature_engineering.ipynb    # EDA + structural and TF-IDF feature engineering
├── feature_pipeline.py          # Reusable sklearn feature pipeline for the Keras track
├── preprocessing.py             # Alternate preprocessing pipeline for the XGBoost track
├── xgb_model_training.py        # XGBoost training, SMOTE, thresholding, artifact export
├── train.ipynb                  # Train and compare Dense/LSTM/GRU/Conv1D models
├── fine_tuned_train.ipynb       # Fine-tune the selected model and export Keras/TFLite
├── model_test.py                # Keras model inference and evaluation
├── tflite_test.py               # TensorFlow Lite inference and evaluation
├── requirements.txt
├── .gitignore
│
├── model_artifact/              # Multi-architecture training outputs
│   ├── Conv1D_best_weights.h5
│   ├── Dense_best_model.h5
│   ├── Dense_best_model.tflite
│   ├── Dense_best_weights.h5
│   ├── GRU_best_weights.h5
│   ├── LSTM_best_weights.h5
│   ├── feature_pipeline.pkl
│   ├── features_metadata.json
│   ├── train_metrics.json
│   └── test_metrics.json
│
├── model_artifact_fine_tuned/   # Final selected model artifacts
│   ├── model.keras
│   ├── model.tflite
│   ├── feature_pipeline.pkl
│   ├── features_metadata.json
│   └── metrics.json
│
├── prediction/                  # Standard model prediction outputs
│   ├── model_url.csv
│   └── test_urls.csv
│
└── predictions_tuned/           # Fine-tuned model prediction outputs
    └── model_url.csv
```

> **Note:** The local `dataset/` directory is expected by the notebooks and scripts but is not committed to the repository. See the [Data](#-data) section below.

---

## ⚙️ Setup

### 1. Clone and create an environment

```bash
git clone https://github.com/Shakpro10/Malicious_URL_Detection.git
cd Malicious_URL_Detection

python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Core dependencies include:

`tensorflow`, `xgboost`, `scikit-learn`, `imbalanced-learn`, `tldextract`, `pandas`, `numpy`, `scipy`, `joblib`, `matplotlib`, `seaborn`, and `wordcloud`.

---

## 📊 Data

The project expects a local `dataset/` directory containing the datasets required by the different training workflows.

| File | Used by | Purpose |
|---|---|---|
| `dataset/site_1.csv` … `site_10.csv` | `dataset_preprocessed.ipynb` | Raw per-source URL datasets merged and cleaned into one dataset |
| `dataset/cleaned_dataset.csv` | `feature_engineering.ipynb`, `feature_pipeline.py` | Cleaned dataset containing `url` and `label` columns |
| `dataset/preprocessed_features.csv` | `feature_engineering.ipynb`, `train.ipynb`, `fine_tuned_train.ipynb` | Fully featurized dataset used for deep-learning training |
| `dataset/URL_dataset.csv` | `xgb_model_training.py` | Source dataset for the XGBoost training track |
| `dataset/Phishing_URLs.csv` | `xgb_model_training.py` | Additional malicious/phishing URL dataset for the XGBoost track |

The deep-learning pipeline expects labels such as:

```text
benign
malicious
```

Supply your own labeled URL datasets using this layout, or adjust the dataset paths inside the notebooks and scripts.

---

## 🧭 Usage

### 1. Clean and merge raw datasets

Run:

```text
dataset_preprocessed.ipynb
```

This notebook:

- Loads `dataset/site_1.csv` through `dataset/site_10.csv`
- Concatenates the datasets
- Removes duplicates and missing values
- Produces `dataset/cleaned_dataset.csv`

---

### 2. Feature engineering and exploratory analysis

Run:

```text
feature_engineering.ipynb
```

The notebook performs:

- Exploratory data analysis
- URL and label inspection
- Class-balance analysis
- Word-cloud generation
- Structural feature extraction
- TF-IDF feature generation
- Chi-squared feature selection
- Feature standardization and metadata generation

For the reusable production-style feature pipeline, run:

```bash
python feature_pipeline.py
```

This fits the `StructuralFeatureExtractor` and `TfidfURLTransformer` pipeline on:

```text
dataset/cleaned_dataset.csv
```

and saves the fitted pipeline to:

```text
model_artifact_fine_tuned/feature_pipeline.pkl
```

---

## 🧠 Deep Learning Training

### 3. Train and compare multiple architectures

Run:

```text
train.ipynb
```

The notebook trains and compares:

- Dense Neural Network
- LSTM
- GRU
- Conv1D

The training workflow uses computed class weights to help address class imbalance.

The best weights, models, feature metadata, and evaluation metrics are saved to:

```text
model_artifact/
```

### Fine-tune the selected model

After identifying the strongest architecture, run:

```text
fine_tuned_train.ipynb
```

This workflow fine-tunes the selected model and exports:

```text
model.keras
model.tflite
feature_pipeline.pkl
features_metadata.json
metrics.json
```

The final artifacts are stored in:

```text
model_artifact_fine_tuned/
```

---

## 🌳 XGBoost Training

The project also provides an alternative gradient-boosting pipeline.

Run:

```bash
python xgb_model_training.py
```

The workflow:

1. Loads `dataset/URL_dataset.csv` and `dataset/Phishing_URLs.csv`
2. Applies the custom preprocessing pipeline
3. Extracts structural and TF-IDF-based features
4. Supports SMOTE for class imbalance
5. Trains an `XGBClassifier`
6. Uses early stopping during training
7. Determines an optimized decision threshold
8. Exports the trained model and supporting artifacts

The preprocessing logic includes:

- Structural URL analysis
- Lexical URL features
- TF-IDF transformation
- Feature selection
- Trusted-domain weighting
- Custom decision-threshold handling

---

## 🔍 Feature Engineering

### Structural features

The structural feature extractors analyze characteristics such as:

- URL length
- Domain length
- Path length
- Number of dots
- Number of dashes
- Number of slashes
- URL entropy
- Suspicious TLDs
- High-trust TLDs such as `.gov` and `.edu`
- Suspicious keywords such as `login`, `verify`, and `admin`
- IP-address usage
- URL-shortener usage
- PHP/HTML file-extension indicators
- Additional URL and domain patterns

### Lexical features

The lexical pipeline:

```text
Raw URL
   │
   ▼
Normalization / Tokenization
   │
   ▼
Character and Word N-gram TF-IDF
   │
   ▼
Chi-Squared Feature Selection
   │
   ▼
Selected Feature Vector
```

The structural and lexical features are combined to create the feature representation used by the machine-learning models.

---

## 🚀 Run Inference

### Keras model

Run:

```bash
python model_test.py
```

The script:

- Loads the saved Keras model
- Loads the matching `feature_pipeline.pkl`
- Transforms raw URLs into the expected feature vector
- Generates predictions
- Prints evaluation metrics when labels are available
- Saves prediction results to CSV

### TensorFlow Lite model

Run:

```bash
python tflite_test.py
```

The TensorFlow Lite workflow provides lightweight inference using the exported `.tflite` model.

Both inference scripts use the `urls_to_test` list defined inside the script.

You can also adapt the scripts to load your own labeled CSV using the existing commented `pd.read_csv(test_csv)` workflow.

---

## 📦 Model Artifacts

### Deep-learning comparison artifacts

Stored in:

```text
model_artifact/
```

Important outputs include:

- `feature_pipeline.pkl` — fitted feature transformation pipeline
- `Dense_best_model.h5` — saved Dense model
- `Dense_best_model.tflite` — TensorFlow Lite version of the Dense model
- `*_best_weights.h5` — best model weights for each architecture
- `features_metadata.json` — feature information and metadata
- `train_metrics.json` — training metrics
- `test_metrics.json` — evaluation metrics

### Final fine-tuned artifacts

Stored in:

```text
model_artifact_fine_tuned/
```

Includes:

- `model.keras` — final native Keras model
- `model.tflite` — lightweight TensorFlow Lite model
- `feature_pipeline.pkl` — fitted preprocessing pipeline
- `features_metadata.json` — feature metadata
- `metrics.json` — final evaluation metrics

> **Important:** Always use the same fitted feature pipeline during inference that was used during training. A model expects the exact feature order and transformation used to create its training data.

---

## 🧪 Evaluation

The inference scripts can report:

- Accuracy
- Confusion matrix
- Classification report
- URL-level predictions

Predictions are saved to:

```text
prediction/
```

or:

```text
predictions_tuned/
```

depending on the model artifacts being used.

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **Gradient Boosting:** XGBoost
- **Machine Learning:** Scikit-learn
- **Class Balancing:** Imbalanced-learn / SMOTE
- **Feature Extraction:** TF-IDF, custom URL structural features
- **Domain Parsing:** TLDExtract
- **Data Processing:** Pandas, NumPy, SciPy
- **Model Serialization:** Joblib
- **Visualization / EDA:** Matplotlib, Seaborn, WordCloud
- **Deployment-Friendly Inference:** TensorFlow Lite

---

## 🐛 Important Notes & Gotchas

1. **Two feature pipelines exist.**  
   `feature_pipeline.py` and `preprocessing.py` implement overlapping but distinct feature-extraction approaches. They should not be treated as interchangeable without verifying the model that was trained with each pipeline.

2. **Training and inference pipelines must match.**  
   The inference scripts `model_test.py` and `tflite_test.py` use `feature_pipeline.py`, while `xgb_model_training.py` uses `preprocessing.py`. Always load the preprocessing pipeline that matches the model artifact.

3. **TLDExtract creates a local cache.**  
   `feature_pipeline.py` uses TLDExtract, which may create a local:

   ```text
   tld_cache/
   ```

   directory on first use.

4. **Datasets are not included.**  
   The expected `dataset/` directory is local and should be supplied before running the full training workflow.

---

## 📋 Requirements

Install all project dependencies with:

```bash
pip install -r requirements.txt
```

The exact dependency versions are defined in:

```text
requirements.txt
```

---

## 📄 License

This project is licensed under the **MIT License**.

```text
MIT License

Copyright (c) 2026 Shakiru Sikiru

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 🙋 Acknowledgements

This project combines URL structural analysis, lexical TF-IDF feature engineering, deep-learning architectures, gradient boosting, class-imbalance techniques, and TensorFlow Lite export to explore practical malicious URL detection.

