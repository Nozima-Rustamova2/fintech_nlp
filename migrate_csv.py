import pandas as pd
from datetime import datetime, timezone

MAIN_DATASET_PATH = "test.csv"

print(f"Loading {MAIN_DATASET_PATH} ...")
df = pd.read_csv(MAIN_DATASET_PATH)
print(f"   Rows loaded: {len(df)}")
print(f"   Columns before migration: {df.columns.tolist()}")

now = datetime.now(timezone.utc).isoformat()

if 'userName' not in df.columns:
    df['userName'] = 'unknown'
    print("Added 'userName' column -> filled with 'unknown' for all existing rows")
else:
    missing = df['userName'].isna().sum()
    df['userName'] = df['userName'].fillna('unknown')
    print(f"'userName' already exists -> filled {missing} missing values with 'unknown'")

if 'scraped_at' not in df.columns:
    df['scraped_at'] = now
    print(f"Added 'scraped_at' column -> filled with current time ({now})")
else:
    missing = df['scraped_at'].isna().sum()
    df['scraped_at'] = df['scraped_at'].fillna(now)
    print(f"'scraped_at' already exists -> filled {missing} missing values with current time")

df.to_csv(MAIN_DATASET_PATH, index=False)
print(f"Saved. Columns after migration: {df.columns.tolist()}")
print(df[['review', 'userName', 'scraped_at']].head(3).to_string(index=False))
