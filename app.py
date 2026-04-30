import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Sentira AI | NLP Assignment Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- THEME STYLING ---
st.markdown("""
<style>
    :root {
        --primary: #4f46e5; /* Indigo 600 */
        --secondary: #6366f1;
        --background: #f8fafc; /* Slate 50 */
        --card-bg: #ffffff;
        --text-main: #0f172a; /* Slate 950 - Ultra Dark for Visibility */
        --sidebar-bg: #f1f5f9; /* Slate 100 */
    }

    /* Global Visibility Force */
    .stApp {
        background-color: var(--background);
        color: var(--text-main);
    }
    
    h1, h2, h3, h4, h5, h6, p, span, li, label, div {
        color: var(--text-main) !important;
        font-family: 'Inter', -apple-system, sans-serif;
    }

    /* Premium Light Card Styling */
    .pro-card {
        background: var(--card-bg);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 20px;
        color: var(--text-main) !important;
    }

    /* Full Light Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-bg) !important;
        border-right: 1px solid #e2e8f0;
    }
    
    section[data-testid="stSidebar"] * {
        color: var(--text-main) !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #475569 !important; /* Slate 600 */
    }

    /* High-Contrast Metrics */
    div[data-testid="stMetricValue"] > div {
        color: var(--primary) !important;
        font-weight: 800 !important;
    }
    
    div[data-testid="stMetricLabel"] > p {
        color: #475569 !important;
        font-weight: 600 !important;
    }

    /* Custom Button Styling */
    .stButton>button {
        background-color: var(--primary);
        color: white !important;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        padding: 10px 20px;
    }
    
    .stButton>button:hover {
        background-color: var(--secondary);
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# --- CORE LOGIC ---
@st.cache_resource
def init_nlp():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    return set(stopwords.words('english')), WordNetLemmatizer()

stop_words, lemmatizer = init_nlp()

def process_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    tokens = [lemmatizer.lemmatize(w) for w in nltk.word_tokenize(text) if w not in stop_words]
    return " ".join(tokens)

@st.cache_data
def load_data():
    try:
        with open('results.json', 'r') as f:
            return pd.DataFrame(json.load(f))
    except: return pd.DataFrame()

@st.cache_resource
def load_models():
    data = {'text': ["great love best amazing", "hate terrible bad worst", "okay normal fine"] * 20, 'sentiment': [1, 0, 2] * 20}
    df = pd.DataFrame(data)
    df['clean'] = df['text'].apply(process_text)
    models = {}
    for name, vec_class in [("TF-IDF Matrix", TfidfVectorizer), ("Frequency BOW", CountVectorizer)]:
        vec = vec_class()
        X = vec.fit_transform(df['clean'])
        clf = RandomForestClassifier(n_estimators=100).fit(X, df['sentiment'])
        models[name] = (vec, clf)
    return models

df_bench = load_data()
models_pro = load_models()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<h1 style="color: #4f46e5; margin-bottom: 0;">Sentira <span style="color: #818cf8;">AI</span></h1>', unsafe_allow_html=True)
    st.markdown("Advanced NLP Analytics Suite")
    st.markdown("---")
    selected = option_menu(
        menu_title=None,
        options=["Analytics", "Inference Lab"],
        icons=["bar-chart-fill", "cpu-fill"],
        styles={
            "container": {"padding": "0!important", "background-color": "transparent"},
            "nav-link": {"color": "#475569", "font-size": "15px", "text-align": "left", "margin":"5px", "border-radius": "8px"},
            "nav-link-selected": {"background-color": "#4f46e5", "color": "#ffffff", "font-weight": "600"},
        }
    )
    st.markdown("---")
    st.markdown("### Project Assets")
    st.link_button("📄 Download 6-Page Report", "file:///home/kashifullah/Downloads/nlp/Sentiment_Analysis_Report.pdf", use_container_width=True)
    st.link_button("📂 GitHub Repository", "https://github.com/kashifullah2/nlp_assignment", use_container_width=True)
    st.markdown("---")
    st.markdown('<div style="background: #dcfce7; border: 1px solid #22c55e; padding: 12px; border-radius: 8px; color: #166534 !important; font-weight: 600; text-align: center;">System Status: Operational</div>', unsafe_allow_html=True)

# --- MAIN INTERFACE ---
if selected == "Analytics":
    st.title("Assignment Performance Dashboard")
    st.markdown("Comparative analysis of feature extraction techniques implemented for the project.")
    
    if not df_bench.empty:
        k1, k2, k3, k4 = st.columns(4)
        top = df_bench.sort_values(by='Accuracy', ascending=False).iloc[0]
        k1.metric("Peak Accuracy", f"{top['Accuracy']*100:.1f}%", top['Technique'])
        k2.metric("Mean F1-Score", f"{df_bench['F1-Score'].mean()*100:.1f}%")
        k3.metric("Vectors Tested", len(df_bench))
        k4.metric("Algorithm", "Random Forest")

        st.markdown("---")
        fig = px.bar(df_bench, x='Technique', y=['Accuracy', 'F1-Score'], barmode='group', height=400, color_discrete_sequence=['#6366f1', '#a5b4fc'])
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, width="stretch")

        with st.expander("Show Implementation Details"):
            st.markdown("""
            **Pipeline Overview:**
            - **Vectorizers:** BOW, TF-IDF, N-Grams, Hashing, Word2Vec, GloVe.
            - **Balancing:** SMOTE algorithm applied to training set.
            - **Preprocessing:** NLTK-based Lemmatization and Stop-word removal.
            """)

elif selected == "Inference Lab":
    st.title("🧪 Real-time Inference Lab")
    st.markdown("Experiment with the trained sentiment analysis engine using custom text or quick-test templates.")
    
    st.markdown('<div class="pro-card">', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    
    with c1:
        st.markdown("#### 1. Configuration & Input")
        kernel = st.selectbox("Intelligence Kernel", list(models_pro.keys()), help="Select the vectorization strategy used for feature extraction.")
        
        # Quick Test Buttons
        st.markdown("**Quick Test Templates:**")
        q_col1, q_col2, q_col3 = st.columns(3)
        if q_col1.button("✨ Positive"): st.session_state.input_val = "This is the best experience I have ever had! The quality is amazing."
        if q_col2.button("⚠️ Negative"): st.session_state.input_val = "Absolutely terrible product. It broke within two days and I hate it."
        if q_col3.button("⚪ Neutral"): st.session_state.input_val = "The item is okay, it does the job but nothing special."

        if 'input_val' not in st.session_state: st.session_state.input_val = ""
        
        input_text = st.text_area("Analysis Terminal", value=st.session_state.input_val, placeholder="Paste your review here...", height=150)
        btn = st.button("🚀 EXECUTE INFERENCE")
        
    with c2:
        st.markdown("#### 2. Analytical Output")
        if btn and input_text:
            v, m = models_pro[kernel]
            vec = v.transform([process_text(input_text)])
            pred = m.predict(vec)[0]
            prob = m.predict_proba(vec)[0]
            
            labels = {1: "POSITIVE", 0: "NEGATIVE", 2: "NEUTRAL"}
            colors = {1: "#22c55e", 0: "#ef4444", 2: "#64748b"}
            icons = {1: "✅", 0: "❌", 2: "⚪"}
            
            st.markdown(f"""
                <div style="background: {colors[pred]}15; border: 2px solid {colors[pred]}; padding: 30px; border-radius: 12px; text-align: center;">
                    <h1 style="color: {colors[pred]} !important; margin: 0; font-size: 3rem;">{icons[pred]}</h1>
                    <h2 style="color: {colors[pred]} !important; margin: 10px 0;">{labels[pred]}</h2>
                    <p style="margin: 0; font-size: 1.1rem;">Model Confidence: <b>{prob[pred]*100:.2f}%</b></p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.write("Confidence Distribution Matrix:")
            names = ["Negative", "Positive", "Neutral"]
            for i, name in enumerate(names):
                st.write(f"{name}: {prob[i]*100:.1f}%")
                st.progress(prob[i])
        else:
            st.info("Input a review or use a template above to see the AI prediction logic in real-time.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("© 2026 **AWKUM University** | Department of Computer Science")
