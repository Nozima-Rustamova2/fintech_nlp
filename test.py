import pandas as pd
import re
import mlflow
import mlflow.sklearn
import dagshub
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report

# 1. Connect to your DagsHub remote MLflow server
DAGSHUB_USERNAME = "Nozima-Rustamova2"
REPO_NAME = "fintech_review_nlp"
EXPERIMENT_NAME = "uzbek_fintech_sentiment"

print("🔗 Connecting to DagsHub MLflow Server...")
dagshub.init(repo_owner=DAGSHUB_USERNAME, repo_name=REPO_NAME, mlflow=True)
mlflow.set_experiment(EXPERIMENT_NAME)

# 2. Programmatically search for your 94% accuracy model run
print("🔍 Searching for your best-performing run based on accuracy...")
experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.accuracy DESC"] # Sorts highest accuracy to the top
)

if runs.empty:
    raise ValueError(f"No runs found in experiment '{EXPERIMENT_NAME}'")

# Pick the best run
best_run = runs.iloc[0]
best_run_id = best_run["run_id"]
best_accuracy = best_run["metrics.accuracy"]

print(f"🏆 Found Best Run! ID: {best_run_id} | Stored Accuracy: {best_accuracy:.4f}")

# 3. Download and load the model directly from DagsHub
print("📦 Loading model directly from DagsHub artifacts...")
model_uri = f"runs:/{best_run_id}/logistic_regression_model"
model = mlflow.sklearn.load_model(model_uri)

# 4. Load your text embedding backbone
# (If you tracked embedder_name in artifacts, you can fetch it, or load it directly here)
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
print(f"🌐 Initializing embedding model: {MODEL_NAME} ...")
embedder = SentenceTransformer(MODEL_NAME)

# 5. Process your local test dataset
print("\n📂 Processing test dataset...")
df_test = pd.read_csv("test.csv")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zа-яёoʻgʼ\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df_test['review'] = df_test['review'].apply(clean_text)
df_test = df_test.dropna(subset=['sentiment'])

# 6. Generate Embeddings & Predict
print("🔢 Encoding test reviews into dense vectors...")
X_test_vec = embedder.encode(df_test['review'].tolist(), convert_to_numpy=True)

print("🚀 Testing model predictions...")
y_pred = model.predict(X_test_vec)

# 7. Print Final Metrics
print(f"\n🎯 Accuracy on test.csv: {accuracy_score(df_test['sentiment'], y_pred):.4f}")
print(classification_report(df_test['sentiment'], y_pred, target_names=['negative', 'positive']))