# Fake News Detection using Machine Learning

## Overview

This project builds a **machine learning model to classify news articles as Fake or Real** using Natural Language Processing (NLP).
The system converts text into numerical features using **TF-IDF vectorization** and trains a **Logistic Regression classifier**.

A **Streamlit web interface** allows users to enter news text and get predictions with confidence scores.

---

## Technologies Used

* Python
* Pandas
* Scikit-learn
* NLTK
* Streamlit

---

## Dataset

The dataset contains labeled news articles.

Label meaning:

* **0 → Fake News**
* **1 → Real News**

Main columns:

* title
* text
* subject
* date
* label

---

## Model

Two models were trained and compared:

* Logistic Regression
* Naive Bayes

**Logistic Regression performed better (~98% accuracy) and is used for prediction.**

---

## Application Interface

![Streamlit App](images/streamlit_app.png)

Users can paste any news content into the text box and click **Predict** to see whether the article is likely Fake or Real.

---

## Project Structure

```
fake_news_project
│
├── data
│   └── cleaned_dataset.csv
│
├── models
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── images
│   └── streamlit_app.png
│
├── train_model.py
├── predict.py
├── streamlit.py
└── README.md
```

---

## How to Run

Install dependencies

```
pip install pandas scikit-learn nltk streamlit
```

Train the model

```
python train_model.py
```

Run the application

```
streamlit run streamlit.py
```

The app will open in your browser where you can test news predictions.

---

## Example

Input:

```
Saudi Arabia says Saudi citizen kidnapped in Lebanon
```

Output:

```
Prediction: Real News
Confidence: 87%
```

---

## Author

Alekya Basam
B.Tech Computer Science Engineering
