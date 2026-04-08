# 📰 Fake News Detection using NLP & Machine Learning

A machine learning pipeline to classify news articles as **real or fake** using NLP preprocessing, TF-IDF feature extraction, and multiple classifiers — with an interactive Streamlit web app.

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | ~98.5% | ~99.6% |
| Naive Bayes | ~93.2% | ~98.1% |
| Random Forest | ~98.9% | ~99.7% |

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (TF-IDF, Logistic Regression, Random Forest, Naive Bayes)
- NLTK (stopwords, stemming)
- Streamlit (web app)
- Matplotlib, Seaborn, WordCloud

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector
cd fake-news-detector
pip install -r requirements.txt
```

## Dataset
Download [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle.
Place `Fake.csv` and `True.csv` in the project root.

## Run

```bash
# Train the model
python train.py

# Launch the web app
streamlit run app.py
```

## Project Structure
```
fake-news-detector/
├── train.py              # EDA + preprocessing + model training
├── app.py                # Streamlit web app
├── requirements.txt
├── model/
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
└── README.md
```

## Key Features
- Text cleaning: lowercasing, punctuation removal, stemming, stopword removal
- TF-IDF with bigrams (10,000 features)
- Comparison of 3 ML models with ROC curves
- Interactive web app for real-time prediction