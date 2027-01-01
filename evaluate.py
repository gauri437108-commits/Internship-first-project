import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score, classification_report

analyzer = SentimentIntensityAnalyzer()

def predict_sentiment(review):
    score = analyzer.polarity_scores(str(review))["compound"]

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# Load test dataset
df = pd.read_csv("test_data.csv")

# Generate predictions
df["predicted_label"] = df["review"].apply(predict_sentiment)

# Calculate accuracy
accuracy = accuracy_score(
    df["expected_label"],
    df["predicted_label"]
)

print("SENTIMENT ANALYSIS EVALUATION")
print("--------------------------------")
print("Total reviews:", len(df))
print("Correct predictions:",
      (df["expected_label"] == df["predicted_label"]).sum())
print("Accuracy: {:.2f}%".format(accuracy * 100))

print("\nClassification Report:")
print(classification_report(
    df["expected_label"],
    df["predicted_label"],
    zero_division=0
))

# Save predictions
df.to_csv("predicted_results.csv", index=False)

print("\nPredictions saved successfully!")
