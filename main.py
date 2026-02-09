import pandas as pd
import numpy as np
import nltk
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
from nltk.corpus import stopwords


# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")


# Add labels
fake['label'] = 0   # Fake = 0
true['label'] = 1   # Real = 1


# Combine datasets
data = pd.concat([fake, true])

# Shuffle data
data = data.sample(frac=1).reset_index(drop=True)


# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


data['text'] = data['text'].apply(clean_text)


# Features and Labels
x = data['text']
y = data['label']


# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)


# Convert text to numbers (TF-IDF)
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)


x_train = vectorizer.fit_transform(x_train)
x_test = vectorizer.transform(x_test)


# Train ML Model (Random Forest)
model = RandomForestClassifier(
    n_estimators=50,
    n_jobs=-1
)

model.fit(x_train, y_train)


# Test Model
y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# User Input System
while True:

    news = input("\nEnter News (or type exit): ")

    if news.lower() == "exit":
        break

    news = clean_text(news)
    news = vectorizer.transform([news])

    result = model.predict(news)

    if result[0] == 1:
        print("✅ This News is REAL")
    else:
        print("❌ This News is FAKE")
