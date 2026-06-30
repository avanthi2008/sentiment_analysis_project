import pandas as pd
import re
import string
import joblib
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download("stopwords")

# ==========================
# Load Dataset
# ==========================

print("Loading dataset...")

df = pd.read_csv("Reviews.csv")

print(df.head())

# Keep only required columns
df = df[['Score', 'Text']]

# Remove missing values
df.dropna(inplace=True)

print("Dataset Size:", len(df))

# ==========================
# Convert Score to Sentiment
# ==========================

def sentiment(score):

    if score <= 2:
        return "Negative"

    elif score == 3:
        return "Neutral"

    else:
        return "Positive"

df["Sentiment"] = df["Score"].apply(sentiment)

print(df["Sentiment"].value_counts())

# ==========================
# Text Cleaning
# ==========================

stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

df["Clean_Text"] = df["Text"].apply(clean_text)

print("Cleaning Completed")

# ==========================
# TF-IDF
# ==========================

print("Vectorizing Text...")

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["Clean_Text"])

y = df["Sentiment"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Train Model
# ==========================

print("Training Model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("\nAccuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(y_test, pred))

# ==========================
# Save Files
# ==========================

joblib.dump(model, "model.pkl")

joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel Saved Successfully!")

print("vectorizer.pkl Saved Successfully!")