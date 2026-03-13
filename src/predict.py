import pickle
import os
import re

# get project base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "models", "model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# load model and vectorizer
model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text


def predict_news(news_text):
    cleaned_text = clean_text(news_text)

    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]

    confidence = max(probability) * 100

    if prediction == 0:
        label = "Fake News"
    else:
        label = "Real News"

    return label, confidence
