import streamlit as st
import pandas as pd
import joblib
import nltk
import re
import string

from nltk.corpus import stopwords

nltk.download("stopwords")

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="🛒",
    layout="wide"
)

# -----------------------------------
# Load Model
# -----------------------------------

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

stop_words = set(stopwords.words("english"))

# -----------------------------------
# Clean Text
# -----------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# -----------------------------------
# Predict Function
# -----------------------------------

def predict_review(review):

    cleaned = clean_text(review)

    vector = vectorizer.transform([cleaned])

    sentiment = model.predict(vector)[0]

    probability = model.predict_proba(vector)[0]

    confidence = max(probability) * 100

    return sentiment, confidence

# -----------------------------------
# Convert Sentiment to Stars
# -----------------------------------

def get_rating(sentiment):

    if sentiment == "Positive":
        return "⭐⭐⭐⭐⭐"

    elif sentiment == "Neutral":
        return "⭐⭐⭐"

    else:
        return "⭐"

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Page",
    (
        "🏠 Home",
        "🔍 Analyze Review",
        "📂 Bulk Analysis",
        "📊 Dashboard",
        "ℹ About"
    )
)

# -----------------------------------
# HOME PAGE
# -----------------------------------

if page == "🏠 Home":

    st.title("🛒 Product Review Sentiment Analyzer")

    st.write("---")

    st.markdown("""
### Project Description

This project predicts whether a customer review is:

- 😊 Positive
- 😐 Neutral
- 😞 Negative

using Machine Learning.

---

### Technologies Used

- Python
- Pandas
- Scikit-Learn
- TF-IDF
- Logistic Regression
- Streamlit
""")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "Logistic Regression")
    col2.metric("Features", "TF-IDF")
    col3.metric("Prediction", "3 Classes")

# -----------------------------------
# ANALYZE PAGE
# -----------------------------------

elif page == "🔍 Analyze Review":

    st.title("🔍 Analyze Product Review")

    review = st.text_area(
        "Enter Product Review",
        height=180
    )

    if st.button("Analyze Sentiment"):

        if review.strip() == "":
            st.warning("Please enter a review.")

        else:

            sentiment, confidence = predict_review(review)

            rating = get_rating(sentiment)

            st.write("---")

            if sentiment == "Positive":
                st.success("😊 Positive Review")

            elif sentiment == "Neutral":
                st.warning("😐 Neutral Review")

            else:
                st.error("😞 Negative Review")

            st.metric(
                label="Confidence",
                value=f"{confidence:.2f}%"
            )

            st.subheader("Predicted Rating")

            st.markdown(
                f"# {rating}"
            )

            st.write("---")

            st.subheader("Review")

            st.info(review)