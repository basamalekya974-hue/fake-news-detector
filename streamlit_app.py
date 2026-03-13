import streamlit as st
import pickle
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    return text

model = pickle.load(open("models/model.pkl","rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl","rb"))

st.title("Fake News Detector")

news = st.text_area("Enter News Text")

if st.button("Predict"):

    news = clean_text(news)

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)
    probability = model.predict_proba(news_vector)

    confidence = max(probability[0]) * 100

    if prediction[0] == 1:
        st.success("Real News ✅")
    else:
        st.error("Fake News ❌")

    st.write(f"Confidence: {confidence:.2f}%")