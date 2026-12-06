# Movie Review Sentiment Analyzer

A web application built with Streamlit and Scikit-Learn that classifies movie reviews as **Positive** or **Negative**.

Instead of just giving a label, the app displays a confidence score, highlights the exact positive and negative words that drove the prediction, supports bulk CSV uploads, and lets you inspect the model's top learned keywords.

**Live App:** https://movieentimentalanalysis.streamlit.app/

---

## Features

- **Instant Review Analysis:** Paste any movie review to get a Positive or Negative prediction along with a probability gauge.
- **Word-Level Breakdown:** See which specific words (`+` positive or `-` negative) influenced the model's decision.
- **Batch CSV Processing:** Upload a CSV file of reviews, classify all rows at once, and download the output file.
- **Model Insights:** Check the top positive and negative vocabulary coefficients learned during training.

---

## Tech Stack & Model

- **Model:** Logistic Regression (`L2` regularization, `C=1.0`, `lbfgs` solver)
- **Text Vectorization:** TF-IDF Vectorizer (Top `5,000` unigram features)
- **Web Framework & UI:** Streamlit, Custom CSS, Plotly
- **Core Libraries:** `scikit-learn`, `joblib`, `pandas`, `numpy`

---

## Project Files

- `app.py` — Streamlit application and UI
- `imdf_sentimental_model2.pkl` — Serialized Logistic Regression model and TF-IDF vectorizer
- `requirements.txt` — Python dependencies
- `README.md` — Project overview and setup guide

---

## How to Run Locally

1. Clone this repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/movie_sentimental_analysis.git](https://github.com/YOUR_USERNAME/movie_sentimental_analysis.git)
   cd movie_sentimental_analysis
