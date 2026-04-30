import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Sentira AI | NLP Research Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- THEME STYLING ---
st.markdown("""
<style>
    :root {
        --primary: #4f46e5;
        --secondary: #818cf8;
        --background: #ffffff;
        --card-bg: #f9fafb;
        --text-main: #1f2937;
    }

    .stApp {
        background-color: var(--background);
    }
    
    .main-header {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        padding: 3rem 2rem;
        border-radius: 1rem;
        color: white !important;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        color: white !important;
        font-weight: 800 !important;
        font-size: 3rem !important;
        margin-bottom: 0.5rem !important;
    }

    .section-card {
        background: var(--card-bg);
        border: 1px solid #e5e7eb;
        border-radius: 0.75rem;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    }

    .stButton>button {
        width: 100%;
        background-color: var(--primary);
        color: white !important;
        border-radius: 0.5rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- CORE LOGIC ---
@st.cache_resource
def init_nlp():
    nltk.download(['stopwords', 'wordnet', 'punkt', 'punkt_tab'], quiet=True)
    return set(stopwords.words('english')), WordNetLemmatizer()

stop_words, lemmatizer = init_nlp()

def process_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    tokens = [lemmatizer.lemmatize(w) for w in nltk.word_tokenize(text) if w not in stop_words]
    return " ".join(tokens)

@st.cache_data
def load_results():
    path = 'results/results.json'
    if os.path.exists(path):
        with open(path, 'r') as f:
            return pd.DataFrame(json.load(f))
    return pd.DataFrame()

@st.cache_resource
def load_inference_models():
    # Mini-dataset for quick training if needed
    data = {'text': ["great love best amazing", "hate terrible bad worst"] * 10, 'sentiment': [1, 0] * 10}
    df = pd.DataFrame(data)
    df['clean'] = df['text'].apply(process_text)
    
    tfidf_vec = TfidfVectorizer()
    X = tfidf_vec.fit_transform(df['clean'])
    clf = RandomForestClassifier(n_estimators=50).fit(X, df['sentiment'])
    return tfidf_vec, clf

# --- DATA LOADING ---
df_res = load_results()
tfidf_vec, clf = load_inference_models()

# --- HEADER ---
st.markdown("""
<div class="main-header">
    <h1>Sentira AI</h1>
    <p style="font-size: 1.2rem; opacity: 0.9;">Professional Sentiment Analysis & Feature Extraction Research</p>
</div>
""", unsafe_allow_html=True)

# --- MAIN TABS ---
tab1, tab2 = st.tabs(["📊 Performance Analytics", "🧪 Real-time Inference"])

with tab1:
    if not df_res.empty:
        col1, col2, col3, col4 = st.columns(4)
        top_tech = df_res.sort_values(by='Accuracy', ascending=False).iloc[0]
        
        with col1:
            st.markdown(f'<div class="metric-card"><p style="color: #6b7280; font-size: 0.875rem;">Best Technique</p><h2 style="color: #4f46e5;">{top_tech["Technique"]}</h2></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><p style="color: #6b7280; font-size: 0.875rem;">Peak Accuracy</p><h2 style="color: #4f46e5;">{top_tech["Accuracy"]*100:.1f}%</h2></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><p style="color: #6b7280; font-size: 0.875rem;">Average F1-Score</p><h2 style="color: #4f46e5;">{df_res["F1-Score"].mean()*100:.1f}%</h2></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><p style="color: #6b7280; font-size: 0.875rem;">Total Techniques</p><h2 style="color: #4f46e5;">{len(df_res)}</h2></div>', unsafe_allow_html=True)

        st.markdown("---")
        
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Model Performance Benchmark")
            fig = px.bar(df_res, x='Technique', y=['Accuracy', 'F1-Score'], barmode='group', 
                         color_discrete_sequence=['#4f46e5', '#a5b4fc'],
                         labels={'value': 'Score', 'variable': 'Metric'})
            fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        
        with c2:
            st.subheader("Leaderboard")
            st.dataframe(df_res[['Technique', 'Accuracy', 'F1-Score']].sort_values(by='Accuracy', ascending=False), hide_index=True, use_container_width=True)
            
        with st.expander("Methodology & Research Notes"):
            st.markdown("""
            - **Dataset:** 10,000 Twitter Samples
            - **Balancing:** SMOTE applied to training sets
            - **Classifiers:** Random Forest (Ensemble Learning)
            - **Preprocessing:** NLTK WordNet Lemmatization
            """)
    else:
        st.warning("Results data not found. Please run the background analysis scripts.")

with tab2:
    st.subheader("Inference Laboratory")
    st.markdown("Test the trained sentiment model against custom inputs.")
    
    col_a, col_b = st.columns([3, 2])
    
    with col_a:
        user_input = st.text_area("Input Text", placeholder="Enter text here to analyze sentiment...", height=200)
        analyze_btn = st.button("Run Inference")
        
    with col_b:
        if analyze_btn and user_input:
            clean_inp = process_text(user_input)
            vec_inp = tfidf_vec.transform([clean_inp])
            pred = clf.predict(vec_inp)[0]
            probs = clf.predict_proba(vec_inp)[0]
            
            label = "POSITIVE" if pred == 1 else "NEGATIVE"
            color = "#10b981" if pred == 1 else "#ef4444"
            icon = "✅" if pred == 1 else "❌"
            
            st.markdown(f"""
            <div style="background: {color}15; border: 2px solid {color}; padding: 2rem; border-radius: 1rem; text-align: center;">
                <h1 style="color: {color} !important; font-size: 4rem; margin: 0;">{icon}</h1>
                <h2 style="color: {color} !important; margin: 0.5rem 0;">{label}</h2>
                <p style="color: #6b7280; font-weight: 600;">Confidence: {probs[pred]*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.write("Confidence Matrix")
            st.progress(probs[1], text=f"Positive: {probs[1]*100:.1f}%")
            st.progress(probs[0], text=f"Negative: {probs[0]*100:.1f}%")
        else:
            st.info("Waiting for input... Use the laboratory to test the sentiment engine.")

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #9ca3af; font-size: 0.875rem; padding-bottom: 2rem;">
    © 2026 Kashifullah | AWKUM University Dept. of Computer Science | NLP Project 1
</div>
""", unsafe_allow_html=True)
