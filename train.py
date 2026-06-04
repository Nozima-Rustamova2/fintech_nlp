import pandas as pd
import re
import os
from dotenv import load_dotenv

import mlflow
import mlflow.sklearn
import dagshub
import joblib
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

# Load .env file (if present) and fall back to sensible defaults to preserve
# backwards compatibility when running locally.
load_dotenv()

# DagsHub / MLflow settings (move sensitive values into environment)
DAGSHUB_USERNAME = os.getenv("DAGSHUB_USERNAME")
REPO_NAME = os.getenv("REPO_NAME")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME")

print("🔗 Connecting environment to DagsHub MLflow Remote Server...")
dagshub.init(repo_owner=DAGSHUB_USERNAME, repo_name=REPO_NAME, mlflow=True)
mlflow.set_experiment(EXPERIMENT_NAME)

df = pd.read_csv("labeled_reviews.csv")

print("Dataset size:", df.shape)
print(df.head())
print(df['sentiment'].value_counts())


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    # Preserve Cyrillic, Latin, and Uzbek Latin characters
    text = re.sub(r'[^a-zа-яёoʻgʼ\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


df['review'] = df['review'].apply(clean_text)
df = df.dropna(subset=['sentiment'])

x = df['review']
y = df['sentiment']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", len(x_train))
print("Test size:", len(x_test))

# --- Multilingual sentence embeddings ---
# paraphrase-multilingual-MiniLM-L12-v2 supports 50+ languages including
# Russian and Uzbek, capturing semantic meaning TF-IDF cannot.
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
print(f"\n🌐 Loading multilingual embedding model: {MODEL_NAME} ...")
embedder = SentenceTransformer(MODEL_NAME)

print("🔢 Encoding training reviews into dense vectors...")
x_train_vec = embedder.encode(
    x_train.tolist(),
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
)

print("🔢 Encoding test reviews...")
x_test_vec = embedder.encode(
    x_test.tolist(),
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
)

# =====================================================================
# 🚀 MLFLOW LOGGING
# =====================================================================
with mlflow.start_run(run_name="multilingual_embedding_pipeline"):

    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(x_train_vec, y_train)

    predicted = model.predict(x_test_vec)

    accuracy = accuracy_score(y_test, predicted)
    report = classification_report(
        y_test, predicted, target_names=['negative', 'positive'], output_dict=True
    )
    print("\nAccuracy:", accuracy)
    print(classification_report(y_test, predicted, target_names=['negative', 'positive']))

    # 1. Log parameters
    print("📝 Tracking parameters to DagsHub...")
    mlflow.log_param("embedding_model", MODEL_NAME)
    mlflow.log_param("embedding_dim", x_train_vec.shape[1])
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("class_weight", "balanced")

    # 2. Log metrics — accuracy + per-class precision, recall, F1
    print("📉 Tracking evaluation metrics...")
    mlflow.log_metric("accuracy", accuracy)

    for label in ['negative', 'positive']:
        mlflow.log_metric(f"{label}_precision", report[label]['precision'])
        mlflow.log_metric(f"{label}_recall",    report[label]['recall'])
        mlflow.log_metric(f"{label}_f1",        report[label]['f1-score'])

    mlflow.log_metric("macro_f1",    report['macro avg']['f1-score'])
    mlflow.log_metric("weighted_f1", report['weighted avg']['f1-score'])

    # 3. Log the classifier
    print("📦 Logging model...")
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="logistic_regression_model",
    )
    joblib.dump(model, "logistic_regression_model.pkl")

    # 4. Save embedder name so monitor.py loads the same model
    joblib.dump(MODEL_NAME, "embedder_name.pkl")
    mlflow.log_artifact("embedder_name.pkl", artifact_path="preprocessing")

    print("\n✨ All metrics, params, model, and embedder successfully synced to DagsHub!")
    print("📁 Archiving training dataset...")
    mlflow.log_artifact("labeled_reviews.csv", artifact_path="dataset")


def predict_sentiment(text):
    cleaned = clean_text(text)
    vec = embedder.encode([cleaned], convert_to_numpy=True)
    pred = model.predict(vec)[0]
    return "Positive 😊" if pred == 1 else "Negative 😡"