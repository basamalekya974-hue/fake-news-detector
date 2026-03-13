from flask import Flask, render_template, request
import pickle
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    return text

app = Flask(__name__)

# load trained model and vectorizer
model = pickle.load(open("fake_news_detector/models/model.pkl", "rb"))
vectorizer = pickle.load(open("fake_news_detector/models/vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    news = clean_text(news)
    news_vector = vectorizer.transform([news])
    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        result = "Real News"
    else:
        result = "Fake News"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)