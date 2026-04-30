from fpdf import FPDF
import json
import datetime
import os

class SentimentReport(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('helvetica', 'I', 8)
            self.set_text_color(128)
            self.cell(0, 10, 'NLP Sentiment Analysis Project - Kashifullah (115)', align='R')
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()} | AWKUM University CS Dept.', align='C')

    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 16)
        self.set_text_color(79, 70, 229) # Indigo
        self.cell(0, 15, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
        # Horizontal line
        self.set_draw_color(79, 70, 229)
        self.line(self.get_x(), self.get_y(), self.get_x() + 190, self.get_y())
        self.ln(5)

    def section_title(self, title):
        self.set_font('helvetica', 'B', 12)
        self.set_text_color(31, 41, 55) # Dark Slate
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def chapter_body(self, body):
        self.set_font('helvetica', '', 11)
        self.set_text_color(55, 65, 81) # Gray 700
        self.multi_cell(0, 7, body)
        self.ln(5)

def generate_report():
    with open('results.json', 'r') as f:
        results = json.load(f)

    pdf = SentimentReport()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- PAGE 1: TITLE PAGE ---
    pdf.add_page()
    pdf.set_y(60)
    pdf.set_font('helvetica', 'B', 28)
    pdf.set_text_color(79, 70, 229)
    pdf.cell(0, 20, 'Sentiment Analysis System', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.set_font('helvetica', 'B', 18)
    pdf.set_text_color(107, 114, 128)
    pdf.cell(0, 15, 'Evaluating Multi-Vector Feature Extraction', align='C', new_x="LMARGIN", new_y="NEXT")
    
    pdf.ln(40)
    pdf.set_fill_color(249, 250, 251)
    pdf.rect(40, 140, 130, 80, 'F')
    pdf.set_y(150)
    
    details = [
        ("Student Name", "Kashifullah"),
        ("Roll Number", "115"),
        ("Course", "BS Artificial Intelligence (8th Sem)"),
        ("Department", "Computer Science"),
        ("University", "AWKUM University"),
        ("Submission Date", str(datetime.date.today().strftime("%B %d, %2Y")))
    ]
    
    for label, value in details:
        pdf.set_x(50)
        pdf.set_font('helvetica', 'B', 11)
        pdf.set_text_color(31, 41, 55)
        pdf.cell(50, 10, f"{label}:")
        pdf.set_font('helvetica', '', 11)
        pdf.set_text_color(79, 70, 229)
        pdf.cell(0, 10, value, new_x="LMARGIN", new_y="NEXT")

    # --- PAGE 2: INTRODUCTION & ABSTRACT ---
    pdf.add_page()
    pdf.chapter_title('1. Introduction')
    pdf.section_title('1.1 Abstract')
    pdf.chapter_body(
        "This research project explores the efficacy of various natural language processing (NLP) feature extraction "
        "methodologies in the context of sentiment classification. Using a high-volume Twitter dataset, we evaluated "
        "six distinct vectorization techniques ranging from traditional statistical models to modern semantic embeddings. "
        "Our findings indicate that TF-IDF remains highly competitive for structured sentiment tasks, while Word2Vec "
        "and GloVe offer superior context-aware representations."
    )
    
    pdf.section_title('1.2 Project Scope')
    pdf.chapter_body(
        "The project encompasses the full data science lifecycle: from raw data acquisition and cleaning to "
        "rigorous performance benchmarking. Key challenges addressed include textual noise (URLs, emojis, mentions) "
        "and significant class imbalance. By applying SMOTE (Synthetic Minority Over-sampling Technique), we ensured "
        "that our Random Forest classifier learned robust features for both positive and negative sentiment classes."
    )

    # --- PAGE 3: METHODOLOGY ---
    pdf.add_page()
    pdf.chapter_title('2. Methodology')
    pdf.section_title('2.1 Data Preprocessing')
    pdf.chapter_body(
        "Raw social media text is inherently noisy. Our preprocessing pipeline implemented the following stages:\n"
        "1. Noise Removal: Using Regex to eliminate URLs, Twitter handles (@usernames), and hashtags.\n"
        "2. Normalization: Converting all text to lowercase to ensure consistency.\n"
        "3. Tokenization: Segmenting sentences into individual word units.\n"
        "4. Lemmatization: Reducing words to their dictionary base form (e.g., 'running' -> 'run') using NLTK's WordNet.\n"
        "5. Stop-word Filtration: Removing common words (the, is, at) that do not contribute to sentiment."
    )
    
    pdf.section_title('2.2 Handling Imbalance with SMOTE')
    pdf.chapter_body(
        "Class imbalance can bias models towards the majority class. We utilized SMOTE to generate synthetic "
        "examples for the minority class in our training set. This ensures that the Random Forest model's "
        "decision boundaries are not skewed, leading to more reliable precision and recall scores across all "
        "sentiment categories."
    )

    # --- PAGE 4: FEATURE EXTRACTION ANALYSIS ---
    pdf.add_page()
    pdf.chapter_title('3. Feature Extraction Techniques')
    pdf.chapter_body(
        "We implemented six diverse strategies to convert text into numerical vectors:\n\n"
        "- Bag of Words (BOW): A simple frequency-based count of word occurrences.\n"
        "- TF-IDF: Term Frequency-Inverse Document Frequency, which penalizes common words and emphasizes unique tokens.\n"
        "- N-grams (Bi-grams): Capturing local word order by considering pairs of consecutive words.\n"
        "- Hashing Vectorizer: A memory-efficient technique that uses feature hashing to map tokens to indices.\n"
        "- Word2Vec: A shallow neural network model that learns dense word embeddings based on linguistic context.\n"
        "- GloVe: Global Vectors for word representation, focusing on aggregate global word-word co-occurrence statistics."
    )
    
    if os.path.exists('metrics_dist.png'):
        pdf.image('metrics_dist.png', x=15, w=180)
        pdf.set_font('helvetica', 'I', 9)
        pdf.cell(0, 10, 'Figure 1: Metric stability across different extraction methods', align='C')

    # --- PAGE 5: COMPARATIVE RESULTS ---
    pdf.add_page()
    pdf.chapter_title('4. Comparative Performance Analysis')
    
    if os.path.exists('comparison_chart.png'):
        pdf.image('comparison_chart.png', x=15, w=180)
        pdf.ln(5)

    pdf.section_title('4.1 Empirical Results Table')
    pdf.set_font('helvetica', 'B', 10)
    pdf.set_fill_color(243, 244, 246)
    
    # Table Header
    col_width = 32
    pdf.cell(45, 12, 'Technique', border=1, fill=True)
    pdf.cell(col_width, 12, 'Accuracy', border=1, fill=True)
    pdf.cell(col_width, 12, 'Precision', border=1, fill=True)
    pdf.cell(col_width, 12, 'Recall', border=1, fill=True)
    pdf.cell(col_width, 12, 'F1-Score', border=1, fill=True)
    pdf.ln()
    
    pdf.set_font('helvetica', '', 10)
    for res in sorted(results, key=lambda x: x['Accuracy'], reverse=True):
        pdf.cell(45, 10, res['Technique'], border=1)
        pdf.cell(col_width, 10, f"{res['Accuracy']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Precision']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Recall']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['F1-Score']:.4f}", border=1)
        pdf.ln()

    # --- PAGE 6: CONCLUSION & UI ---
    pdf.add_page()
    pdf.chapter_title('5. Conclusion & Deployment')
    
    best_tech = max(results, key=lambda x: x['Accuracy'])
    pdf.chapter_body(
        f"In our experiments, the {best_tech['Technique']} technique emerged as the top performer with an accuracy "
        f"of {best_tech['Accuracy']*100:.2f}%. This high performance can be attributed to its ability to balance "
        "term frequency with document-wide uniqueness, effectively filtering out noise while emphasizing sentiment-rich "
        "descriptors. While N-grams (specifically Bi-grams) showed lower overall accuracy due to feature sparsity, "
        "they provided valuable insights into common phrase structures."
    )
    
    pdf.section_title('5.1 Interactive Dashboard')
    pdf.chapter_body(
        "The system has been deployed as an interactive Streamlit application ('Sentira AI'), allowing for real-time "
        "inference and performance visualization. The interface enables users to test custom reviews against multiple "
        "intelligence kernels simultaneously."
    )

    if os.path.exists('project_screenshot.png'):
        pdf.image('project_screenshot.png', x=10, w=190)
    
    pdf.ln(10)
    pdf.set_font('helvetica', 'B', 10)
    pdf.cell(0, 10, '--- End of Report ---', align='C')

    pdf.output('Sentiment_Analysis_Report.pdf')
    print("6-Page Professional Report generated: Sentiment_Analysis_Report.pdf")

if __name__ == '__main__':
    generate_report()
