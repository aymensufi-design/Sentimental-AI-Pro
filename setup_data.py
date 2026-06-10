import pandas as pd
import os

# Data folder create karna
if not os.path.exists('data'): os.makedirs('data')

# Training ke liye sample data
data = {
    'review': [
        'I loved the movie amazing', 'best film ever', 'great acting', 'fantastic story',
        'worst movie ever', 'horrible acting', 'so boring and bad', 'waste of time'
    ],
    'sentiment': ['positive', 'positive', 'positive', 'positive', 'negative', 'negative', 'negative', 'negative']
}

df = pd.DataFrame(data)
df.to_csv('data/imdb_reviews.csv', index=False)
print("✅ Dataset is ready !")