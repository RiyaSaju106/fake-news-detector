import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

@st.cache_resource
def load_model():
    model = joblib.load('model/best_model.pkl')
    tfidf = joblib.load('model/tfidf_vectorizer.pkl')
    return model, tfidf

model, tfidf = load_model()
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

st.title("📰 Fake News Detector")
st.markdown("Paste a news article below to check if it's **real or fake** using ML.")

article = st.text_area("Article text", height=200,
    placeholder="Paste the full news article here...")

if st.button("Analyze"):
    if not article.strip():
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(article)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]

        if pred == 1:
            st.success(f"✅ REAL NEWS — Confidence: {prob[1]*100:.1f}%")
        else:
            st.error(f"🚨 FAKE NEWS — Confidence: {prob[0]*100:.1f}%")

        st.markdown("---")
        col1, col2 = st.columns(2)
        col1.metric("Real probability", f"{prob[1]*100:.1f}%")
        col2.metric("Fake probability", f"{prob[0]*100:.1f}%")

st.markdown("---")
st.caption("Built with Scikit-learn · TF-IDF · Logistic Regression · Random Forest")