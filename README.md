# Sentira AI: Sentiment Analysis Research Project

## 🧠 Project Overview
Sentira AI is a comprehensive NLP research project designed to evaluate and compare multiple feature extraction techniques for sentiment analysis. This project was developed as part of the BS Artificial Intelligence curriculum (8th Semester) at AWKUM University.

The system analyzes Twitter data using six different vectorization methods and classifies sentiment using a Random Forest ensemble model.

## 🚀 Key Features
- **Multi-Vector Support**: Compare BOW, TF-IDF, N-grams, Hashing, Word2Vec, and GloVe.
- **Data Balancing**: Implemented SMOTE (Synthetic Minority Over-sampling Technique) to handle class imbalance.
- **Interactive Dashboard**: A premium Streamlit-based web interface for real-time analytics and inference.
- **Professional Reporting**: Automated generation of comprehensive research reports in PDF format.

## 📂 Project Structure
```text
├── src/                # Core implementation (Analytics, Report Gen, Frontend)
├── notebooks/          # Research and experimentation notebooks
├── data/               # Twitter datasets (CSV)
├── results/            # Computed performance metrics (JSON)
├── reports/            # Professional PDF Research Reports
├── assets/             # Visualizations and project screenshots
├── README.md           # Project documentation
└── requirements.txt    # Python dependencies
```

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kashifullah2/nlp_assignment.git
   cd nlp_assignment
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Analysis Pipeline**:
   ```bash
   python src/finalize_assignment.py
   ```

4. **Launch the Dashboard**:
   ```bash
   streamlit run src/app.py
   ```

## 📊 Performance Benchmark
The system achieved a peak accuracy of **96.19%** using the **TF-IDF** vectorization technique.

---
**Developer:** Kashifullah (Roll No: 115)  
**University:** AWKUM University - Dept. of Computer Science  
**Date:** April 2026
