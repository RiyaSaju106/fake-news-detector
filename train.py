import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve)
import joblib
import warnings
warnings.filterwarnings('ignore')

nltk.download('stopwords')
nltk.download('punkt')

# ── 1. LOAD DATA ──────────────────────────────────────────────
# Download from Kaggle: Fake.csv and True.csv
# Place them in the same folder as this script

fake = pd.read_csv('Fake.csv')
true = pd.read_csv('True.csv')

fake['label'] = 0   # 0 = Fake
true['label'] = 1   # 1 = Real

df = pd.concat([fake, true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"Dataset shape: {df.shape}")
print(df['label'].value_counts())

# ── 2. EDA ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Class distribution
df['label'].value_counts().plot(kind='bar', ax=axes[0], color=['#e74c3c','#2ecc71'])
axes[0].set_title('Class Distribution (0=Fake, 1=Real)')
axes[0].set_xticklabels(['Fake', 'Real'], rotation=0)

# Article length distribution
df['text_len'] = df['text'].apply(lambda x: len(str(x).split()))
df.groupby('label')['text_len'].plot(kind='hist', ax=axes[1], alpha=0.6, bins=50)
axes[1].set_title('Article Length Distribution')
axes[1].legend(['Fake', 'Real'])

plt.tight_layout()
plt.savefig('eda_plot.png', dpi=150)
plt.show()

# Word Cloud — Fake News
fake_text = ' '.join(fake['text'].astype(str).tolist())
wc_fake = WordCloud(width=800, height=400, background_color='white',
                    colormap='Reds').generate(fake_text[:500000])
plt.figure(figsize=(10, 5))
plt.imshow(wc_fake, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words — Fake News', fontsize=14)
plt.savefig('wordcloud_fake.png', dpi=150)
plt.show()

# Word Cloud — Real News
real_text = ' '.join(true['text'].astype(str).tolist())
wc_real = WordCloud(width=800, height=400, background_color='white',
                    colormap='Greens').generate(real_text[:500000])
plt.figure(figsize=(10, 5))
plt.imshow(wc_real, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words — Real News', fontsize=14)
plt.savefig('wordcloud_real.png', dpi=150)
plt.show()

# ── 3. PREPROCESSING ──────────────────────────────────────────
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

print("Cleaning text... (takes ~1 min)")
df['clean_text'] = df['text'].apply(clean_text)
print("Done!")

# ── 4. FEATURE ENGINEERING — TF-IDF ──────────────────────────
X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print(f"Training set: {X_train_tfidf.shape}")
print(f"Test set:     {X_test_tfidf.shape}")

# ── 5. MODEL TRAINING & COMPARISON ───────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Naive Bayes':         MultinomialNB(),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc   = accuracy_score(y_test, preds)
    auc   = roc_auc_score(y_test, model.predict_proba(X_test_tfidf)[:, 1])
    results[name] = {'accuracy': acc, 'roc_auc': auc, 'model': model}
    print(f"{name}: Accuracy={acc:.4f}  ROC-AUC={auc:.4f}")

# ── 6. BEST MODEL — DETAILED EVALUATION ──────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
print(f"\nBest model: {best_name}")

y_pred = best_model.predict(X_test_tfidf)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Fake', 'Real'],
            yticklabels=['Fake', 'Real'])
plt.title(f'Confusion Matrix — {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# ROC Curves — all models
plt.figure(figsize=(8, 6))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['model'].predict_proba(X_test_tfidf)[:, 1])
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — Model Comparison')
plt.legend()
plt.savefig('roc_curves.png', dpi=150)
plt.show()

# Model comparison bar chart
names = list(results.keys())
accs  = [results[n]['accuracy'] for n in names]
aucs  = [results[n]['roc_auc']  for n in names]

x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - 0.2, accs, 0.35, label='Accuracy', color='#3498db')
bars2 = ax.bar(x + 0.2, aucs, 0.35, label='ROC-AUC',  color='#2ecc71')
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0.8, 1.0)
ax.set_title('Model Comparison')
ax.legend()
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

# ── 7. SAVE MODEL ─────────────────────────────────────────────
import os
os.makedirs('model', exist_ok=True)
joblib.dump(best_model, 'model/best_model.pkl')
joblib.dump(tfidf,      'model/tfidf_vectorizer.pkl')
print("Model saved to model/")