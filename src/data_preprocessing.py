import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


df = pd.read_csv("fake_news_detector/data/cleaned_dataset.csv", on_bad_lines='skip')

# lowercase string converting
df['text'] = df['text'].str.lower()

# removing puntuations
df['text'] = df['text'].str.replace(r'[^a-zA-Z0-9\s]','', regex=True)

# removing extra spaces
df['text'] = df['text'].str.replace(r'\s+',' ', regex=True).str.strip()

# removing stopwords
nltk.download('stopwords')

# remove rows where text is empty
df = df.dropna(subset=['text'])

stop_words = set(stopwords.words('english'))
df['text'] = df['text'].apply(
    lambda x: " ".join(word for word in x.split() if word not in stop_words)
)

#stemming -- reduces word to thier root form
stemmer = PorterStemmer()
df['text'] = df['text'].apply(
    lambda x: " ".join(stemmer.stem(word) for word in x.split())
)

df.to_csv("fake_news_detector/data/processed_news.csv", index=False)

print("Preprocessing completed and dataset saved.")

