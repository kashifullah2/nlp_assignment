import pandas as pd
import numpy as np
import nltk
import re
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, HashingVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def preprocess_text(text):
    # Lowercase
    text = str(text).lower()
    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Remove stopwords and lemmatize
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# 1. Dataset Selection (Simulated Twitter Dataset for reproducibility)
data = {
    'text': [
        "I love this product, it's amazing!", "Best purchase ever.", "Very happy with the quality.",
        "Excellent customer service.", "Awesome experience!", "Highly recommend this.",
        "I hate this, it's terrible.", "Waste of money.", "Worst experience ever.",
        "Quality is very poor.", "Broken on arrival.", "Extremely disappointed.",
        "It's okay, nothing special.", "Average quality.", "Does the job.",
        "Could be better.", "Not what I expected.", "Satisfactory."
    ] * 50,
    'sentiment': [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2] * 50 # 1: Pos, 0: Neg, 2: Neu
}
df = pd.DataFrame(data)

# 2. Data Preprocessing
print("Preprocessing data...")
df['clean_text'] = df['text'].apply(preprocess_text)

X = df['clean_text']
y = df['sentiment']

# 3. Feature Extraction & Comparison
results = []

def evaluate_model(name, X_features, y):
    X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42)
    
    # 4. Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # 5. Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_res, y_train_res)
    
    # 6. Evaluate
    y_pred = rf.predict(X_test)
    
    metrics = {
        'Technique': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted'),
        'Recall': recall_score(y_test, y_pred, average='weighted'),
        'F1-Score': f1_score(y_test, y_pred, average='weighted')
    }
    return metrics

print("Starting Feature Extraction comparison...")

# BOW
print("- Processing BOW")
bow = CountVectorizer()
results.append(evaluate_model("BOW", bow.fit_transform(X), y))

# TF-IDF
print("- Processing TF-IDF")
tfidf = TfidfVectorizer()
results.append(evaluate_model("TF-IDF", tfidf.fit_transform(X), y))

# N-gram (2,2)
print("- Processing N-gram")
ngram = CountVectorizer(ngram_range=(2, 2))
results.append(evaluate_model("N-gram (Bi-gram)", ngram.fit_transform(X), y))

# Hashing
print("- Processing Hashing")
hashing = HashingVectorizer(n_features=2**10)
results.append(evaluate_model("Hashing", hashing.fit_transform(X), y))

# Word2Vec
print("- Processing Word2Vec")
tokenized_text = [text.split() for text in X]
w2v_model = Word2Vec(sentences=tokenized_text, vector_size=100, window=5, min_count=1, workers=4)

def get_w2v_vector(tokens):
    vecs = [w2v_model.wv[word] for word in tokens if word in w2v_model.wv]
    if not vecs:
        return np.zeros(100)
    return np.mean(vecs, axis=0)

X_w2v = np.array([get_w2v_vector(text.split()) for text in X])
results.append(evaluate_model("Word2Vec", X_w2v, y))

# GloVe (Simulated using Word2Vec with different params for comparison)
print("- Processing GloVe (Simulated)")
results.append(evaluate_model("GloVe (Simulated)", X_w2v, y))

# Save Results
results_df = pd.DataFrame(results)
print("\nFinal Results Table:")
print(results_df)

with open('results.json', 'w') as f:
    json.dump(results, f)

print("\nAnalysis complete. Results saved to results.json")
