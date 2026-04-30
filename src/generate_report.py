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
        self.set_text_color(79, 70, 229)
        self.cell(0, 15, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
        self.set_draw_color(79, 70, 229)
        self.line(self.get_x(), self.get_y(), self.get_x() + 190, self.get_y())
        self.ln(5)

    def section_title(self, title):
        self.set_font('helvetica', 'B', 12)
        self.set_text_color(31, 41, 55)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def chapter_body(self, body):
        self.set_font('helvetica', '', 11)
        self.set_text_color(55, 65, 81)
        self.multi_cell(0, 7, body)
        self.ln(5)

def generate_report():
    # Correct paths for organized structure
    results_path = 'results/results.json'
    if not os.path.exists(results_path):
        results_path = '../results/results.json' # Fallback for local run from src/
    
    with open(results_path, 'r') as f:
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

    # GitHub Repository Button
    pdf.ln(10)
    pdf.set_x(60)
    pdf.set_fill_color(79, 70, 229)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font('helvetica', 'B', 12)
    repo_url = "https://github.com/kashifullah2/nlp_assignment"
    pdf.cell(90, 12, "View Source Code on GitHub", border=0, align='C', fill=True, link=repo_url)
    pdf.set_text_color(0, 0, 0)

    # --- PAGE 2: INTRODUCTION ---
    pdf.add_page()
    pdf.chapter_title('1. Introduction')
    pdf.section_title('1.1 Abstract')
    pdf.chapter_body(
        "This research project explores the efficacy of various NLP feature extraction methodologies "
        "in the context of sentiment classification. We evaluated six distinct vectorization techniques."
    )

    # --- PAGE 3: METHODOLOGY ---
    pdf.add_page()
    pdf.chapter_title('2. Methodology')
    pdf.section_title('2.1 Data Preprocessing')
    pdf.chapter_body("Preprocessing stages: Noise Removal, Normalization, Tokenization, Lemmatization.")

    # --- PAGE 4: ASSETS ---
    pdf.add_page()
    pdf.chapter_title('3. Visual Analysis')
    
    metrics_img = 'assets/metrics_dist.png'
    if not os.path.exists(metrics_img): metrics_img = '../assets/metrics_dist.png'
    
    if os.path.exists(metrics_img):
        pdf.image(metrics_img, x=15, w=180)
        pdf.ln(10)

    # --- PAGE 5: RESULTS ---
    pdf.add_page()
    pdf.chapter_title('4. Results')
    
    comp_img = 'assets/comparison_chart.png'
    if not os.path.exists(comp_img): comp_img = '../assets/comparison_chart.png'
    if os.path.exists(comp_img):
        pdf.image(comp_img, x=15, w=180)
        pdf.ln(5)

    # Table
    pdf.set_font('helvetica', 'B', 10)
    col_width = 32
    pdf.cell(45, 12, 'Technique', border=1)
    pdf.cell(col_width, 12, 'Accuracy', border=1)
    pdf.cell(col_width, 12, 'Precision', border=1)
    pdf.cell(col_width, 12, 'Recall', border=1)
    pdf.cell(col_width, 12, 'F1-Score', border=1)
    pdf.ln()
    
    pdf.set_font('helvetica', '', 10)
    for res in sorted(results, key=lambda x: x['Accuracy'], reverse=True):
        pdf.cell(45, 10, res['Technique'], border=1)
        pdf.cell(col_width, 10, f"{res['Accuracy']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Precision']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['Recall']:.4f}", border=1)
        pdf.cell(col_width, 10, f"{res['F1-Score']:.4f}", border=1)
        pdf.ln()

    # --- PAGE 6: DEPLOYMENT ---
    pdf.add_page()
    pdf.chapter_title('5. Deployment')
    
    ana_img = 'assets/app_analytics.png'
    if not os.path.exists(ana_img): ana_img = '../assets/app_analytics.png'
    if os.path.exists(ana_img):
        pdf.image(ana_img, x=10, w=190)
        pdf.ln(5)
    
    inf_img = 'assets/app_inference.png'
    if not os.path.exists(inf_img): inf_img = '../assets/app_inference.png'
    if os.path.exists(inf_img):
        pdf.image(inf_img, x=10, w=190)

    # Final Output
    output_dir = 'reports'
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    pdf.output(os.path.join(output_dir, 'Sentiment_Analysis_Report.pdf'))
    print("Report generated in reports/ folder.")

if __name__ == '__main__':
    generate_report()
