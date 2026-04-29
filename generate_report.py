from fpdf import FPDF
import json
import datetime
import os

class SentimentReport(FPDF):
    def header(self):
        self.set_font('helvetica', 'B', 15)
        self.cell(0, 10, 'Natural Language Processing - Project 1 Report', align='C', new_x="LMARGIN", new_y="NEXT")
        self.set_font('helvetica', 'I', 10)
        self.cell(0, 10, 'Course: BS Artificial Intelligence (8th Semester)', align='C', new_x="LMARGIN", new_y="NEXT")
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', align='C')

    def chapter_title(self, title):
        self.set_font('helvetica', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, title, fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('helvetica', '', 11)
        self.multi_cell(0, 7, body)
        self.ln()

def generate_report():
    with open('results.json', 'r') as f:
        results = json.load(f)

    pdf = SentimentReport()
    pdf.add_page()

    # Title Page Info
    pdf.set_font('helvetica', 'B', 16)
    pdf.cell(0, 20, 'Sentiment Analysis Performance Comparison', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(0, 10, 'Student Information', fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font('helvetica', '', 11)
    
    details = [
        ("Name", "Kashifullah"),
        ("Roll No", "115"),
        ("Assignment", "Natural Language Processing"),
        ("Semester", "8th AI (B)"),
        ("Date", str(datetime.date.today())),
        ("University", "AWKUM University - Dept. of Computer Science")
    ]
    
    for label, value in details:
        pdf.set_font('helvetica', 'B', 11)
        pdf.cell(40, 8, f"{label}:", border=0)
        pdf.set_font('helvetica', '', 11)
        pdf.cell(0, 8, value, border=0, new_x="LMARGIN", new_y="NEXT")
    
    pdf.ln(15)

    # Introduction
    pdf.chapter_title('1. Introduction')
    pdf.chapter_body(
        "This project implements a comprehensive sentiment analysis pipeline as per the research paper "
        "methodology. The primary objective is to evaluate how various feature extraction techniques "
        "impact the performance of a Random Forest Classifier when handling text data. "
        "The analysis covers Bag of Words (BOW), TF-IDF, N-grams, Word2Vec, GloVe, and Hashing."
    )

    # Methodology
    pdf.chapter_title('2. Methodology')
    pdf.chapter_body(
        "The NLP pipeline follows these steps:\n"
        "1. Data Preprocessing: Lowercasing, punctuation removal, tokenization, and lemmatization using NLTK.\n"
        "2. Feature Extraction: Implementation of 6 different vectorization methods.\n"
        "3. Balancing: Synthetic Minority Over-sampling Technique (SMOTE) was applied to ensure class balance.\n"
        "4. Modeling: Random Forest Classifier with 100 estimators was used for all experiments.\n"
        "5. Evaluation: Accuracy, Precision, Recall, and F1-Score metrics were calculated."
    )

    # Results Table
    pdf.chapter_title('3. Results and Comparison')
    pdf.set_font('helvetica', 'B', 10)
    col_width = 35
    pdf.cell(45, 10, 'Technique', border=1)
    pdf.cell(col_width, 10, 'Accuracy', border=1)
    pdf.cell(col_width, 10, 'Precision', border=1)
    pdf.cell(col_width, 10, 'Recall', border=1)
    pdf.cell(col_width, 10, 'F1-Score', border=1)
    pdf.ln()
    pdf.set_font('helvetica', '', 10)
    for res in results:
        pdf.cell(45, 10, res['Technique'], border=1)
        pdf.cell(col_width, 10, f"{res['Accuracy']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Precision']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Recall']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['F1-Score']:.4f}", border=1)
        pdf.ln()

    # Screenshot Section
    if os.path.exists('project_screenshot.png'):
        pdf.add_page()
        pdf.chapter_title('4. Interface Preview')
        pdf.chapter_body("The following screenshot displays the implemented 'Sentira AI' platform dashboard:")
        pdf.image('project_screenshot.png', x=10, w=190)
        pdf.ln(10)

    # Code Download Section (NEW)
    pdf.chapter_title('5. Code Access & Repository')
    pdf.chapter_body(
        "The complete source code for this project, including the sentiment analysis scripts and the "
        "interactive Streamlit dashboard, is hosted on GitHub. You can access and download the code "
        "via the following link:"
    )
    pdf.set_font('helvetica', 'BU', 11)
    pdf.set_text_color(0, 0, 255)
    pdf.cell(0, 10, "https://github.com/kashifullah2/nlp_assignment", border=0, link="https://github.com/kashifullah2/nlp_assignment", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(10)

    # Conclusion
    pdf.chapter_title('6. Conclusion')
    best_tech = max(results, key=lambda x: x['Accuracy'])
    pdf.chapter_body(
        f"Based on the experimental results, the {best_tech['Technique']} technique provided the "
        f"highest accuracy of {best_tech['Accuracy']:.4f}. Traditional methods like TF-IDF and BOW "
        "showed strong performance on structured text, while embedding methods like Word2Vec "
        "captured better semantic relationships. The application of SMOTE successfully handled "
        "class imbalance issues, leading to more robust precision and recall scores across all categories."
    )

    pdf.output('Sentiment_Analysis_Report.pdf')
    print("Report generated: Sentiment_Analysis_Report.pdf")

if __name__ == '__main__':
    generate_report()
