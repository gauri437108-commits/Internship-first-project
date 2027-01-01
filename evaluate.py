import os
import json
import re
import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import accuracy_score, classification_report

# 1. Connect Gemini API using GitHub Codespaces Secret
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API key not found. Check GitHub Codespaces Secrets "
        "and restart your Codespace."
    )

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash"

# 2. Clean review text
def clean_text(text):
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 3. Load test dataset
df = pd.read_csv("test_data.csv")

if not {"review", "expected_label"}.issubset(df.columns):
    raise ValueError("CSV must contain review and expected_label columns.")

df["review"] = df["review"].fillna("").apply(clean_text)

valid_labels = {"Positive", "Negative", "Neutral"}

df["expected_label"] = df["expected_label"].astype(str).str.strip()

if not set(df["expected_label"]).issubset(valid_labels):
    raise ValueError("Invalid expected sentiment labels.")

if df.empty or (df["review"] == "").any():
    raise ValueError("Dataset is empty or contains blank reviews.")

# 4. Request fixed JSON output from Gemini
response_schema = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "predicted_label": {
                "type": "STRING",
                "enum": ["Positive", "Negative", "Neutral"]
            }
        },
        "required": ["id", "predicted_label"]
    }
}

# 5. Classify reviews in small batches
all_predictions = {}

for start in range(0, len(df), 10):
    batch = df.iloc[start:start + 10]

    reviews = [
        {"id": int(i), "review": row["review"]}
        for i, row in batch.iterrows()
    ]

    prompt = f"""
    Classify each review into exactly one label:
    Positive, Negative, or Neutral.

    Positive: clearly expresses satisfaction or approval.
    Negative: clearly expresses dissatisfaction or criticism.
    Neutral: factual or without a clear positive or negative opinion.

    Return one prediction for each ID.
    Do not invent IDs.

    Reviews:
    {json.dumps(reviews, ensure_ascii=False)}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    results = json.loads(response.text)

    for item in results:
        review_id = item["id"]
        label = item["predicted_label"]

        if review_id not in batch.index:
            raise ValueError("Gemini returned an unexpected review ID.")

        if review_id in all_predictions:
            raise ValueError("Duplicate review ID returned.")

        if label not in valid_labels:
            raise ValueError("Invalid predicted sentiment.")

        all_predictions[review_id] = label

# 6. Compare expected and predicted labels
if set(all_predictions) != set(df.index):
    raise ValueError("Some reviews did not receive predictions.")

df["predicted_label"] = [
    all_predictions[i] for i in df.index
]

df["correct"] = (
    df["expected_label"] == df["predicted_label"]
)

# 7. Calculate accuracy
accuracy = accuracy_score(
    df["expected_label"],
    df["predicted_label"]
)

print("\n===== GEMINI SENTIMENT ANALYSIS =====")
print("Total reviews:", len(df))
print("Correct predictions:", int(df["correct"].sum()))
print("Incorrect predictions:", int((~df["correct"]).sum()))
print(f"Accuracy: {accuracy * 100:.2f}%")

# 8. Count each sentiment
print("\n===== SENTIMENT COUNTS =====")
print(df["predicted_label"].value_counts().reindex(
    ["Positive", "Negative", "Neutral"],
    fill_value=0
))

# 9. Classification report
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    df["expected_label"],
    df["predicted_label"],
    labels=["Positive", "Negative", "Neutral"],
    zero_division=0
))

# 10. Save expected and predicted labels
df.to_csv("predicted_results.csv", index=False)

print("\nSaved successfully: predicted_results.csv")
print("\n===== REVIEW PREDICTIONS =====")
print(df[[
    "review",
    "expected_label",
    "predicted_label",
    "correct"
]].to_string(index=False))