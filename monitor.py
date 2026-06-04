import pandas as pd
import joblib
import sys
import re
import os
from dotenv import load_dotenv
from datetime import datetime, timezone
from google_play_scraper import Sort, reviews
from sentence_transformers import SentenceTransformer

# Shared text cleaner (same as train.py)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zа-яёoʻgʼ\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


load_dotenv()

# Configurable values via environment variables
MAIN_DATASET_PATH = os.getenv("MAIN_DATASET_PATH", "labeled_reviews.csv")
APPS = {
    "Payme": os.getenv("APP_PAYME", "uz.doda.payme"),
    "Click":  os.getenv("APP_CLICK", "uz.click.uz"),
    "Uzum":   os.getenv("APP_UZUM", "uz.uzum.app"),
}

try:
    df          = pd.read_csv(MAIN_DATASET_PATH)

    model       = joblib.load("logistic_regression_model.pkl")
    # Load the same multilingual embedder used during training
    embedder_name = joblib.load("embedder_name.pkl")
    embedder    = SentenceTransformer(embedder_name)
except FileNotFoundError as e:
    print(f"⚠️ Required file not found: {e}")
    print("Please run train.py first to generate model and dataset artifacts.")
    sys.exit(1)

print("\n📡 Polling Google Play Store for fresh comments...")
new_reviews_collected = []

for company_name, app_id in APPS.items():
    scraped, _ = reviews(
        app_id,
        lang='ru',
        country='uz',
        sort=Sort.NEWEST,
        count=50
    )
    scrape_time = datetime.now(timezone.utc).isoformat()
    for item in scraped:
        new_reviews_collected.append({
            'review':     item['content'],
            'app':        company_name,
            'at':         pd.to_datetime(item['at']),
            'userName':   item['userName'],   # real username from Google Play
            'scraped_at': scrape_time,        # exact time this poll was run
            'sentiment':  None
        })

incoming_df = pd.DataFrame(new_reviews_collected)

if not df.empty and 'review' in df.columns:
    # Deduplicate by exact text match (see improvement suggestions for better dedup)
    unique_new_df = incoming_df[~incoming_df['review'].isin(df['review'])].copy()
else:
    unique_new_df = incoming_df.copy()

print(f"✨ Deduplication verified: {len(unique_new_df)} genuinely new reviews found.")

if not unique_new_df.empty:
    print("🧠 Encoding reviews with multilingual embedder...")

    cleaned_texts = unique_new_df['review'].apply(clean_text).tolist()
    vectors       = embedder.encode(cleaned_texts, batch_size=64, show_progress_bar=True)
    predictions   = model.predict(vectors)

    unique_new_df['sentiment'] = [1 if p == 1 else -1 for p in predictions]

    df = pd.concat([df, unique_new_df], ignore_index=True)
    df.to_csv(MAIN_DATASET_PATH, index=False)
    print(f"💾 Dataset updated. Total rows: {len(df)}")
else:
    print("😴 No fresh feedback detected since last check cycle.")


print("\n🧮 Recalculating Real-Time Trustworthiness Metrics...")

metrics_report = df.groupby('app').agg(
    Total_Feedback_Volume=('sentiment', 'count'),
    Positive_Reviews=('sentiment', lambda x: (x == 1).sum()),
    Negative_Reviews=('sentiment', lambda x: (x == -1).sum())
).reset_index()

metrics_report['Trust_Index'] = (
    (metrics_report['Positive_Reviews'] - metrics_report['Negative_Reviews']) /
    metrics_report['Total_Feedback_Volume']
) * 100

metrics_report['Trust_Index'] = metrics_report['Trust_Index'].round(2)
metrics_report = metrics_report.sort_values(by='Trust_Index', ascending=False).reset_index(drop=True)

print("\n" + "="*50 + "\n👑 REAL-TIME FINTECH TRUSTWORTHINESS DASHBOARD\n" + "="*50)
for index, row in metrics_report.iterrows():
    medal = "🥇" if index == 0 else "🥈" if index == 1 else "🥉"
    print(f"{medal} Rank {index+1}: {row['app'].upper()}")
    print(f"   • Net Trust Index:  {row['Trust_Index']} points")
    print(f"   • Sample Size:      {row['Total_Feedback_Volume']} reviews "
          f"({row['Positive_Reviews']} 👍 / {row['Negative_Reviews']} 👎)")
print("="*50)