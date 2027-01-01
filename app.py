import streamlit as st
import pandas as pd
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")

st.title("💬 Feedback Sentiment Analyzer")
st.write("Analyze student feedback and product reviews.")

analyzer = SentimentIntensityAnalyzer()

def predict_sentiment(review):
    score = analyzer.polarity_scores(str(review))["compound"]

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"

st.header("Single Review Analysis")

review = st.text_area("Enter your review")

if st.button("Analyze"):
    if review.strip():
        result = predict_sentiment(review)

        if result == "Positive":
            st.success("Positive 😊")
        elif result == "Negative":
            st.error("Negative 😞")
        else:
            st.info("Neutral 😐")
    else:
        st.warning("Please enter a review.")

st.divider()

st.header("Bulk Review Analysis")

file = st.file_uploader("Upload CSV file", type=["csv"])

if file:
    df = pd.read_csv(file)

    column = st.selectbox("Select review column", df.columns)

    df["Sentiment"] = df[column].fillna("").apply(predict_sentiment)

    st.dataframe(df)

    counts = df["Sentiment"].value_counts()

    st.bar_chart(counts)

    st.download_button(
        "Download Results",
        df.to_csv(index=False),
        "sentiment_results.csv",
        "text/csv"
    )
