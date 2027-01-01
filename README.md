# Student Feedback & Product Review Sentiment Analysis

## Project Overview
This project is a Python-based Natural Language Processing
(NLP) application that analyzes student feedback and
product reviews.

It automatically classifies reviews into:
- Positive
- Negative
- Neutral

## Technologies Used
- Python
- Natural Language Processing (NLP)
- VADER Sentiment Analyzer
- Pandas
- Streamlit
- Scikit-learn
- Plotly

## Features
1. Single review sentiment prediction.
2. Bulk CSV review analysis.
3. Positive, Negative and Neutral classification.
4. Sentiment distribution visualization.
5. Download predicted results.
6. Accuracy evaluation using test data.

## Test Dataset
The project includes 15 sample reviews with manually
assigned expected sentiment labels.

## Model Evaluation
Accuracy is calculated using:

Accuracy = (Correct Predictions / Total Predictions) * 100

Actual accuracy: To be filled after running evaluate.py.

## Weak Cases and Limitations
- Sarcasm may be classified incorrectly.
- Complex sentences can produce incorrect predictions.
- Mixed positive and negative opinions may be difficult
  to classify.
- VADER works best with English-language text.
- Negation and context-dependent expressions can cause
  prediction errors.
- The model is rule-based and does not learn from
  the test dataset.

## How to Run

1. Install required packages:
   pip install -r requirements.txt

2. Run evaluation:
   python evaluate.py

3. Run the application:
   streamlit run app.py

## Future Improvements
- Train a machine learning model.
- Add multilingual sentiment analysis.
- Improve sarcasm detection.
- Add more real-world feedback datasets.

## Author
Gauri Yadav
B.Tech - Artificial Intelligence & Data Science
