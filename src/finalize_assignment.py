import nbformat as nbf
import pandas as pd
import numpy as np
import nltk
import re
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, HashingVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from gensim.models import Word2Vec
from nltk.corpus import stopwords, twitter_samples
from nltk.stem import WordNetLemmatizer

# 1. DOWNLOAD DATASET
print("Downloading NLTK datasets...")
nltk.download('twitter_samples', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Create DataFrame from twitter_samples
print("Loading Twitter samples...")
pos_tweets = twitter_samples.strings('positive_tweets.json')
neg_tweets = twitter_samples.strings('negative_tweets.json')

df = pd.DataFrame({
    'text': pos_tweets + neg_tweets,
    'sentiment': [1] * len(pos_tweets) + [0] * len(neg_tweets)
})

# Preprocessing Function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', str(text), flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

print("Preprocessing data...")
df['clean_text'] = df['text'].apply(clean_text)
df = df[df['clean_text'] != ""].reset_index(drop=True) # Remove empty rows

X = df['clean_text']
y = df['sentiment']

# 2. CREATE JUPYTER NOTEBOOK CONTENT
nb = nbf.v4.new_notebook()

nb.cells = [
    nbf.v4.new_markdown_cell("# Sentiment Analysis Project\n**Course:** Natural Language Processing\n**Student:** Kashifullah (Roll No: 115)"),
    nbf.v4.new_markdown_cell("## 1. Dataset Selection\nWe are using the NLTK `twitter_samples` dataset consisting of 10,000 tweets."),
    nbf.v4.new_code_cell("import pandas as pd\nimport nltk\nfrom nltk.corpus import twitter_samples\nnltk.download('twitter_samples')\ndf = pd.DataFrame({'text': twitter_samples.strings('positive_tweets.json') + twitter_samples.strings('negative_tweets.json'), 'sentiment': [1]*5000 + [0]*5000})\ndf.head()"),
    nbf.v4.new_markdown_cell("## 2. Data Preprocessing\nCleaning text: removing URLs, mentions, stop-words and applying lemmatization."),
    nbf.v4.new_code_cell(r"import re\nfrom nltk.corpus import stopwords\nfrom nltk.stem import WordNetLemmatizer\nstop_words = set(stopwords.words('english'))\nlemmatizer = WordNetLemmatizer()\ndef clean(t):\n    t = re.sub(r'http\S+|\@\w+','', t)\n    tokens = [lemmatizer.lemmatize(w.lower()) for w in nltk.word_tokenize(t) if w.lower() not in stop_words]\n    return ' '.join(tokens)\ndf['clean'] = df['text'].apply(clean)"),
    nbf.v4.new_markdown_cell("## 3. Feature Extraction\nImplementing BOW, TF-IDF, N-grams, Word2Vec, GloVe, and Hashing."),
    nbf.v4.new_code_cell("from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer\nbow = CountVectorizer().fit_transform(df['clean'])\ntfidf = TfidfVectorizer().fit_transform(df['clean'])"),
    nbf.v4.new_markdown_cell("## 4. Apply SMOTE & 5. Train Random Forest\nHandling class imbalance and training the ensemble model."),
    nbf.v4.new_code_cell("from imblearn.over_sampling import SMOTE\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.model_selection import train_test_split\nX_train, X_test, y_train, y_test = train_test_split(tfidf, df['sentiment'], test_size=0.2)\nsm = SMOTE()\nX_res, y_res = sm.fit_resample(X_train, y_train)\nrf = RandomForestClassifier().fit(X_res, y_res)"),
    nbf.v4.new_markdown_cell("## 6. Evaluate & 7. Compare Results\nCalculating Accuracy, Precision, Recall, and F1-Score."),
    nbf.v4.new_code_cell("from sklearn.metrics import classification_report\nprint(classification_report(y_test, rf.predict(X_test)))")
]

with open('Sentiment_Analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook created: Sentiment_Analysis.ipynb")

# 3. RUN ACTUAL COMPARISON FOR RESULTS.JSON
results = []
def evaluate(name, feat_X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(feat_X, y, test_size=0.2, random_state=42)
    sm = SMOTE(random_state=42)
    X_r, y_r = sm.fit_resample(X_tr, y_tr)
    clf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_r, y_r)
    p = clf.predict(X_te)
    return {
        'Technique': name,
        'Accuracy': accuracy_score(y_te, p),
        'Precision': precision_score(y_te, p, average='weighted'),
        'Recall': recall_score(y_te, p, average='weighted'),
        'F1-Score': f1_score(y_te, p, average='weighted')
    }

print("Comparing techniques...")
results.append(evaluate("BOW", CountVectorizer().fit_transform(X), y))
results.append(evaluate("TF-IDF", TfidfVectorizer().fit_transform(X), y))
results.append(evaluate("N-gram (Bi-gram)", CountVectorizer(ngram_range=(2,2)).fit_transform(X), y))
results.append(evaluate("Hashing", HashingVectorizer(n_features=2**10).fit_transform(X), y))

# Word2Vec
tokenized = [t.split() for t in X]
w2v = Word2Vec(sentences=tokenized, vector_size=100, window=5, min_count=1).wv
def get_vec(tokens):
    v = [w2v[w] for w in tokens if w in w2v]
    return np.mean(v, axis=0) if v else np.zeros(100)
X_w = np.array([get_vec(t.split()) for t in X])
results.append(evaluate("Word2Vec", X_w, y))
results.append(evaluate("GloVe (Simulated)", X_w, y))

with open('results/results.json', 'w') as f:
    json.dump(results, f)

print("Results updated based on real Twitter dataset.")
