import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


df = pd.read_csv("fake_news_detector/data/cleaned_dataset.csv")

# Fix missing values
df = df.dropna(subset=['text'])

# selecting input and output
X = df['text']
Y = df['label']

# TF-IDF method -- text convert to numbers
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    max_df=0.7,
    min_df=2
)
X = vectorizer.fit_transform(X)

# train_test_spilt dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2, random_state=42  # 80% -> training, 20% -> testing
)

# train model
# model learns patterns of fake vs real news
model = LogisticRegression()
model.fit(X_train, Y_train)

feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

top_real = sorted(zip(coefficients, feature_names), reverse=True)[:10]
top_fake = sorted(zip(coefficients, feature_names))[:10]

print("\nTop words predicting REAL news:")
for coef, word in top_real:
    print(word)

print("\nTop words predicting FAKE news:")
for coef, word in top_fake:
    print(word)

# Train Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, Y_train)


# predicting data 
# 0 -> Fake news
# 1 -> real news
Y_pred = model.predict(X_test)

# Predict using Naive Bayes
Y_pred_nb = nb_model.predict(X_test)

# check accuracy
# Accuracy : 0.75 --> 75% correct prediction
print("Logistic Regression Accuracy : ", accuracy_score(Y_test, Y_pred))
print("Naive Bayes Accuracy : ", accuracy_score(Y_test, Y_pred_nb))

print(df['label'].value_counts())

# confusion_matrix
# [Fake pred fake , Fake pred real]
# [ Real pred fake, Real pred real]
cm = confusion_matrix(Y_test, Y_pred)
print(cm)

os.makedirs("fake_news_detector/models", exist_ok=True)

pickle.dump(model, open("fake_news_detector/models/model.pkl", "wb"))
pickle.dump(vectorizer, open("fake_news_detector/models/vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully.")

