# RBI Digital Currency (CBDC) — ML-based Fraud Detection

> Detect fraudulent CBDC transactions in real time using machine learning by analyzing transaction behavior, user patterns, and device/location anomalies.

Badges:  
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](#) [![Notebook-ready](https://img.shields.io/badge/notebooks-Jupyter-orange.svg)](#)

---

## 🎯 Problem Statement

Detect fraudulent CBDC transactions in real time using ML by analyzing:
- Transaction behavior
- User patterns
- Device/location anomalies

Objective
- Classify each CBDC transaction as:
  - `0` → Legitimate
  - `1` → Fraudulent

Key challenges
- Highly imbalanced data (fraud < 1–2%)
- Need for high recall (do not miss fraud)
- Low latency (real-time scoring / streaming use)

---

## 🔹 Problem Framing, Data Understanding & Preprocessing

### 1️⃣ Define the Fraud Detection Use Case
- Problem type: Binary classification (imbalanced)
- Primary business requirement: Maximize recall (capture as many frauds as possible) while keeping false positives manageable.
- Operational requirement: Score transactions within strict latency budget (e.g., < 50 ms per request or as defined by stakeholders).
- Success criteria (example):
  - Recall ≥ 95% on hold-out / streaming test
  - Precision and false positive rate monitored and tuned per SLA
  - End-to-end latency within target in production

### 2️⃣ Simulated CBDC Transaction Dataset (Realistic)
Since real RBI CBDC data isn’t public, we simulate realistic data.

Features

| Feature | Description |
|---|---|
| transaction_id | Unique transaction identifier |
| user_id | Wallet holder identifier |
| amount | Transaction value |
| hour | Hour of transaction (0–23) |
| day_of_week | Day of week (0–6) |
| merchant_category | Merchant type / industry |
| device_type | Device used (Mobile / POS / Web) |
| geo_distance_km | Distance from last transaction (km) |
| txn_velocity | Number of transactions in last 1 hour |
| balance_before | Wallet balance before transaction |
| is_fraud | Target label (0: legitimate, 1: fraud) |

Notes on simulation
- Simulate realistic behavioral patterns: user spending profiles, typical merchant categories, time-of-day patterns, device usage frequency, and geographic movement constraints.
- Inject realistic fraud patterns: sudden spike in amount, high geo_distance_km, unusual merchant_category for user, high txn_velocity, low balance anomalies, or device mismatch.
- Maintain class imbalance similar to production (< 1–2% fraud).

---

## Approach Overview

1. Data simulation → Exploratory Data Analysis (EDA) → Preprocessing & feature engineering  
2. Baseline models (logistic regression, random forest) → Tree-based ensemble (XGBoost / LightGBM / CatBoost) → Advanced methods (autoencoders, sequence models, graph models)  
3. Sampling & imbalance handling: stratified sampling, SMOTE/ADASYN (careful for time series), class-weighting, focal loss  
4. Evaluation using time-based splits, not random sampling (simulate real-time)  
5. Deployment: low-latency model serving (REST/gRPC), streaming scoring (Kafka/Flink), monitoring & alerting

---

## Data Understanding & Preprocessing checklist

- Read and validate simulated dataset schema (nulls, types, unique IDs)
- Temporal splitting: use time-based holdout (e.g., last 7 days as validation/test)
- Feature cleaning:
  - Handle missing values (domain-specific imputations)
  - Normalize / log-transform skewed features (amount, geo_distance_km)
  - Categorical encoding (target encoding with careful leakage prevention, one-hot for low-cardinality)
- Feature engineering:
  - Rolling features: txn_count_1h, txn_count_24h, avg_amount_24h
  - Velocity features: amount_diversity, device_change_flag
  - Location features: geo_velocity, distance_from_home
  - Behavioral profiles: merchant_category_histogram, preferred_device
- Leakage prevention:
  - Ensure no future information leaks into training features (strict time ordering)
- Imbalance handling:
  - Use class weights or specialized loss (focal loss)
  - Use careful resampling only on training partitions

---

## Baseline Modeling & Evaluation

Baseline models
- Logistic Regression (with class weights) — interpretability baseline
- Random Forest — robust, fast to iterate
- XGBoost / LightGBM / CatBoost — strong tabular performance
- Anomaly detection baselines: Isolation Forest, Autoencoder, Local Outlier Factor (for unsupervised or semi-supervised setups)

Evaluation metrics (priority order)
- Recall (True Positive Rate) — highest priority
- Precision — to manage analyst workload
- F1-score — harmonic mean
- PR-AUC (precision-recall AUC) — more informative than ROC-AUC on imbalanced data
- ROC-AUC — for model comparison (but interpret with care)
- Confusion matrix at operational threshold(s)
- Latency and memory footprint for inference

Validation strategy
- Time-based rolling cross-validation (simulate training on past, validating on future)
- Production-like simulation: replay transactions at scale and measure throughput & false positives over time

Thresholding
- Tune decision threshold based on recall/precision trade-off and business cost matrix (cost of missed fraud vs cost of false alarm).
- Consider adaptive thresholds by user segments or risk scores.

---

## Real-time & Production Considerations

- Model serving:
  - Batch scoring for offline analysis
  - Real-time scoring using low-latency model servers (TorchServe, BentoML, Triton, or simple FastAPI + Uvicorn for light models)
  - Stream processors: Kafka Streams / Flink / Spark Structured Streaming for continuous scoring
- Latency & throughput:
  - Optimize model complexity and input feature extraction time
  - Precompute heavy user-level features and store in fast key-value store (Redis)
- Feature store:
  - Use a feature store (Feast or internal) for consistent offline/online features
- Monitoring:
  - Data drift (feature distribution changes)
  - Model drift (performance degradation)
  - Alerting for sudden increase in false positives or missed frauds
- Human-in-the-loop:
  - Flag suspicious transactions for manual review with score + explanation (SHAP or feature importance)
- Explainability:
  - Use SHAP/LIME for interpretable signals when flagging transactions
- Security & privacy:
  - Encrypt PII, follow RBI and legal guidelines for data handling and retention
  - Access controls and logging for model decisions

---

## Experiment Tracking & Reproducibility

- Use MLFlow / Weights & Biases for metrics, artifacts, and model registry
- Store seeds, package versions, dataset versions, and simulation parameters
- Dockerize environment for reproducible experiments

---

## Folder structure (recommended)

- data/
  - simulated/ (raw simulated datasets)
  - processed/
- notebooks/
  - 01-eda.ipynb
  - 02-feature-engineering.ipynb
  - 03-baselines.ipynb
- src/
  - data_simulation.py
  - preprocess.py
  - features.py
  - train.py
  - serve.py
- models/
  - checkpoints/
  - registry/
- tests/
- docs/
- Dockerfile
- requirements.txt
- README.md

---

## Quickstart — Run locally (example)

1. Create and activate virtualenv (or use conda)
   - pip install -r requirements.txt
2. Generate simulated dataset
   - python src/data_simulation.py --n-users 50000 --n-txns 1000000 --fraud-rate 0.01
3. Run EDA notebook
   - jupyter lab notebooks/01-eda.ipynb
4. Train baseline model
   - python src/train.py --config configs/baseline.yaml
5. Evaluate on holdout (time-based)
   - python src/evaluate.py --model models/checkpoint.pkl --data data/processed/test.parquet

(Provide scripts and config templates in the repo to automate this.)

---

## Next steps & Roadmap

- Advanced feature engineering (user embeddings, graph features linking merchants and users)
- Unsupervised/semi-supervised detection (autoencoders, graph anomaly detection)
- Online learning for concept drift (partial_fit or streaming algorithms)
- Integrate feature store and low-latency caches
- Build alerting workflow & analyst UI for triage
- End-to-end benchmark: throughput, latency, recall/precision in simulated production

---

## Contributing

Contributions welcome — please open issues for bugs, feature requests, or proposed experiments. Follow the repository's code style, add tests for pipeline components, and document new simulation knobs.

---

## Contact

Project owner: sachin gaikwad  
Email: sachinm.gaikwad185@gmail.com
LinkedIn / Website / Twitter: (add links)

---

If you want, I can:
- Generate the simulation script (data_simulation.py) used above.
- Produce starter notebooks for EDA, feature engineering, and baseline models.
- Create CI configuration, Dockerfile, and a simple API server for model serving.
- Add templates for MLFlow/W&B experiment tracking.

