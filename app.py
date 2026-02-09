from flask import Flask, render_template, request
import pandas as pd
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

nltk.download('stopwords')
from nltk.corpus import stopwords


app = Flask(__name__)


# Load Dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake['label'] = 0
true['label'] = 1

data = pd.concat([fake, true])
data = data.sample(frac=1).reset_index(drop=True)


# Clean Text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


data['text'] = data['text'].apply(clean_text)


# Split Data
x = data['text']
y = data['label']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)


# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

x_train = vectorizer.fit_transform(x_train)


# Train Model
model = RandomForestClassifier(
    n_estimators=50,
    n_jobs=-1
)

model.fit(x_train, y_train)


@app.route("/", methods=["GET", "POST"])
def index():

    result = ""

    if request.method == "POST":

        news = request.form["news"]

        cleaned = clean_text(news)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        if prediction[0] == 1:
            result = "REAL"
        else:
            result = "FAKE"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
