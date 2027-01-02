🛡️ Fraud Shield – AI-Powered Fraud Detection System

Fraud Shield is an end-to-end AI-driven fraud detection system designed to identify and prevent fraudulent financial transactions in both batch and real-time environments.
The project combines machine learning, deep learning, and real-time streaming for fraud detection.

This repository includes notebooks, trained model artifacts, Python batch utilities, and Apache Kafka producer/consumer scripts. A React dashboard and chatbot are not present in the current repository.

🚀 Project Highlights

🔍 Dual-Model Strategy

Logistic Regression for interpretability & baseline comparison

Random Forest & Deep Neural Network (DNN) for high-accuracy detection

⚡ Real-Time Fraud Detection

Apache Kafka Producer–Consumer architecture for live transaction monitoring

🧠 Advanced ML Techniques

SMOTE for handling class imbalance

Feature importance & hyperparameter tuning

Cross-validation & ROC-AUC analysis

📦 Kafka Event Processing

Producer and consumer scripts for build metadata, model deployments,
fraud-model versions, and dead-letter queue inspection

📈 Trained on 70,000+ Transactions

Optimized for precision, recall, F1-score & ROC-AUC

📂 Project Structure
AI-FraudProtection-Service/
├── backend/          # Training, preprocessing, and batch detection scripts
├── notebooks/        # Jupyter notebooks for EDA and model experiments
├── models/           # Saved anomaly detection model artifacts
├── Kafka/            # Kafka producers and consumers
├── docker/           # Kafka Docker Compose configuration
├── k8s/              # Example Kubernetes manifests
├── dashboard/        # Dashboard/build utility
├── cicd/             # CI/CD workflow example
└── build_info.json   # Example build metadata

📘 Notebooks Overview
📓 Notebook 1: Credit Card Fraud Detection (Logistic Regression)

A baseline model focused on interpretability and simplicity.

Key Steps

Data preprocessing & feature scaling

Exploratory Data Analysis (EDA)

Logistic Regression training

Evaluation using Accuracy, Precision, Recall, F1-Score

Confusion Matrix analysis

📓 Notebook 2: Synthetic Financial Fraud Detection (Random Forest)

A robust ensemble-based model for improved fraud detection.

Key Steps

Advanced preprocessing & feature importance analysis

Deeper EDA to uncover complex patterns

Random Forest training with hyperparameter tuning

Cross-validation & ROC-AUC evaluation

Performance comparison with Logistic Regression

🧠 Deep Learning Model

Architecture: Deep Neural Network (DNN)

Frameworks: TensorFlow & Keras

Optimization: SMOTE, dropout, batch normalization

Goal: High recall and precision for rare fraud cases

🛠️ Tech Stack
Backend & ML

Python, Pandas, NumPy

Scikit-learn, Imbalanced-learn

TensorFlow, Keras

Real-Time Streaming

Apache Kafka (Producer–Consumer model)

AI & Tools

Matplotlib, Seaborn

⚙️ Installation & Setup
Prerequisites

- Python 3.8+
- Docker with the Compose plugin (recommended for Kafka)
- Jupyter Notebook

1️⃣ Clone the Repository
git clone https://github.com/kartikgurnani/AI-FraudProtection-Service.git
cd AI-FraudProtection-Service

2️⃣ Install Python Dependencies
```bash
python3 -m pip install -r requirements.txt
```

For the FastAPI service, install its dependencies (including the core ML
dependencies):
```bash
python3 -m pip install -r requirements-api.txt
```

For Kafka producers and consumers, install:
```bash
python3 -m pip install -r requirements-kafka.txt
```

3️⃣ Start Apache Kafka
docker compose -f docker/docker-compose-kafka.yml up -d

4️⃣ Train a Logistic Regression Model
cd backend
python log_test3.py <path-to-credit-card-csv>

The CSV must contain a `Class` column. `log_test3.py` trains a balanced
logistic-regression model and writes `scaler.pkl` and
`logistic_model_test3.pkl` in the current directory.

5️⃣ Run Kafka Producers and Consumers
From the repository root:

```bash
# Send build metadata
python Kafka/build_metadata_producer.py

# Consume build metadata
python Kafka/consumer.py

# Send model deployment events
python Kafka/model_deployment_producer.py

# Consume fraud model version events
python Kafka/fraud_model_consumer.py

# Inspect dead-letter queue events
python Kafka/dlq_consumer.py
```

Install Kafka's Python client with:
```bash
python3 -m pip install -r requirements-kafka.txt
```
Set `KAFKA_BROKER` to override the default `localhost:9092` broker. The shared
topic names are defined in `Kafka/schemas/kafka_config.py`.

6️⃣ Run Batch Fraud Detection CLI
```bash
python backend/main.py \
  --input backend/creditcard_sample.csv \
  --model backend/logistic_model_test3.pkl \
  --scaler backend/scaler.pkl \
  --threshold 0.5 \
  --output flagged_transactions.csv
```

7️⃣ Run the FastAPI Service (New Real-Time Endpoints)
```bash
python3 -m pip install -r requirements-api.txt
uvicorn backend.api:app --reload
```
Key endpoints:
- `GET /health` – service liveness and artifact readiness summary
- `GET /models/status` – availability of each loaded model and scaler artifact
- `POST /predict/transaction/` – real-time single-transaction scoring returning fraud prediction, probability, risk tier (`low`/`medium`/`high`/`critical`), risk score (0–100), and explainable rule flags

8️⃣ Run Unit Tests
```bash
pytest
```

📊 Model Evaluation Metrics

Accuracy

Precision

Recall

F1-Score

ROC-AUC

Confusion Matrix

## Documentation

See [CHANGELOG.md](CHANGELOG.md) for release and documentation updates.

🤝 Contributing

Contributions are welcome!
Feel free to fork the repository, open issues, or submit pull requests to enhance the system.

📜 License

This project is licensed under the MIT License.
See the LICENSE file for details.

👤 Author & Profile

GitHub:
🔗 https://github.com/kartikgurnani

LinkedIn:
🔗 https://in.linkedin.com/in/kartikgurnani

⭐ Acknowledgments

Special thanks to TensorFlow, Apache Kafka, and Scikit-learn for providing the
tools that made this project possible.


## Optional fraud assessment persistence

The real-time `POST /predict/transaction/` endpoint can persist assessment
metadata to PostgreSQL, MongoDB, or PostgreSQL hosted on Google Cloud SQL.
Persistence is disabled by default. When enabled, database write failures are
logged and do not interrupt the scoring response. Raw transaction feature
payloads are not stored.

Install only the driver requirements for the backend you use:

```bash
# PostgreSQL
python3 -m pip install -r requirements-postgres.txt

# Google Cloud SQL for PostgreSQL
python3 -m pip install -r requirements-cloudsql.txt

# MongoDB
python3 -m pip install -r requirements-mongodb.txt
```

Choose exactly one backend with `STORAGE_BACKEND`:

- **PostgreSQL:** set `STORAGE_BACKEND=postgres` and
  `POSTGRES_URL=postgresql+pg8000://user:password@host:5432/database`.
- **MongoDB:** set `STORAGE_BACKEND=mongodb`, `MONGODB_URI`, and
  `MONGODB_DATABASE`. Optionally set `MONGODB_COLLECTION`
  (default: `fraud_risk_assessments`).
- **Google Cloud SQL (PostgreSQL):** set `STORAGE_BACKEND=cloudsql`,
  `CLOUD_SQL_INSTANCE=project:region:instance`, `CLOUD_SQL_DATABASE`,
  `CLOUD_SQL_USER`, and `CLOUD_SQL_PASSWORD`. The Cloud SQL Python
  Connector uses the `pg8000` driver. Configure Application Default
  Credentials and grant the runtime identity the Cloud SQL Client role.

For PostgreSQL and Cloud SQL, the service creates the
`fraud_risk_assessments` table on first write. The MongoDB collection is
created automatically on first insert. Keep credentials in a secret manager
or deployment environment; never commit them to source control.

The API health response reports the selected persistence backend. This is a
configuration indicator, not a database connectivity check.


### Upload safety limit

Tabular prediction, evaluation, and model-training endpoints reject uploads larger than 10 MiB by default. Set `MAX_UPLOAD_BYTES` to a positive integer (bytes) to change this limit. Oversized uploads receive HTTP 413. The limit is applied while reading the upload, before parsing it into a DataFrame.
