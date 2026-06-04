import pandas as pd
df = pd.read_csv('labeled_reviews.csv')
print('Unique app values before fix:', df['app'].unique())
df['app'] = df['app'].str.strip().str.title()
print('Unique app values after fix:', df['app'].unique())
df.to_csv('labeled_reviews.csv', index=False)
print('Saved.')
