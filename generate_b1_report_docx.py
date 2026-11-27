"""
Script to generate Word document (.docx) of Task B1 Report.
AI-101 Machine Learning Assignment | Task B1: Fraudulent Job Postings
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

DOCX_OUTPUT_PATH = os.path.join("B1_Fake_Job_Postings", "report", "source", "70177628_B1_Report.docx")

doc = Document()

# Set standard 0.5 inch margins
sections = doc.sections
for section in sections:
    section.top_margin = Inches(0.5)
    section.bottom_margin = Inches(0.5)
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)

# Header Title
p_inst = doc.add_paragraph()
p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_inst = p_inst.add_run("THE UNIVERSITY OF LAHORE • DEPARTMENT OF INTELLIGENT SYSTEMS\nAI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE")
run_inst.font.name = "Arial"
run_inst.font.size = Pt(8.5)
run_inst.font.bold = True
run_inst.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

p_title = doc.add_paragraph()
p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_title = p_title.add_run("Task [B1]: Detecting Fraudulent Job Postings")
run_title.font.name = "Arial"
run_title.font.size = Pt(13)
run_title.font.bold = True

p_meta = doc.add_paragraph()
p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
run_meta = p_meta.add_run("Malik Muhammad Atif Iqbal  |  Sap ID: 70177628  |  Section: B\nRepository: https://github.com/gondalfounder/AI101-ML-Assignment-70177628\nInstructor: Dr. Muhammad Awais, AI Architect")
run_meta.font.name = "Arial"
run_meta.font.size = Pt(8.5)
run_meta.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

def add_heading(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Arial"
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)

def add_body(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Arial"
    r.font.size = Pt(8.5)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15

# 1. Introduction
add_heading("1. Introduction")
add_body("Employment scams on digital recruitment platforms exploit job seekers through identity theft, financial fraud, and credential harvesting. Automating fraudulent advertisement detection requires fusing unstructured free-text descriptions with sparse categorical metadata and missingness signals under acute class imbalance. In this study, we developed an end-to-end multimodal classification pipeline using Scikit-Learn's ColumnTransformer and evaluated four candidate models on the EMSCAD benchmark (17,880 postings, 4.84% fraud). Our central finding is that multimodal fusion decisively outperforms unimodal baselines, boosting PR-AUC to 0.9115 and elevating fraud precision to 97.87% by leveraging missing company profiles and logo absence as critical discriminative signals.")

# 2. Problem Statement
add_heading("2. Problem Statement")
add_body("Given a multimodal recruitment record x = (x_struct, x_text), learn a parameterized classifier f: x → y where y ∈ {0, 1} denotes a Fraudulent (1) or Legitimate (0) advertisement. The EMSCAD corpus exhibits severe class imbalance: only 866 of 17,880 postings are fraudulent (1:19.6 ratio). Under such acute skew, raw accuracy fails entirely; a trivial majority baseline predicting all postings as real achieves 95.16% accuracy while missing 100% of frauds (Recall = 0.0, F1 = 0.0). Consequently, the primary objective criteria are Precision-Recall Area Under the Curve (PR-AUC) and F1-Score on the Fraud Class, optimized via validation threshold calibration.")

# 3. Dataset Used
add_heading("3. Dataset Used")
add_body("We utilized the Employment Scam Aegean Dataset (EMSCAD), an authorized benchmark comprising 17,880 real-world job postings collected between 2012 and 2014 by the University of the Aegean [1]. The dataset contains 17 predictive inputs: 5 unstructured text fields (title, company_profile, description, requirements, benefits), 3 binary flags (telecommuting, has_company_logo, has_questions), and 9 categorical/metadata attributes (employment_type, required_experience, required_education, industry, function). Preprocessing concatenated and sanitized text fields, generated explicit missingness indicators, and scaled numeric length metrics strictly on the training partition.")

# 4. Dataset Statistics
add_heading("4. Dataset Statistics")
t1 = doc.add_table(rows=7, cols=2)
t1.alignment = WD_TABLE_ALIGNMENT.CENTER
stats_data = [
    ("Property", "Value"),
    ("Total Instances (N)", "17,880 postings"),
    ("Class Proportions", "Real: 17,014 (95.16%), Fraud: 866 (4.84%)"),
    ("Modality Dimensions", "Text (12k TF-IDF) + Struct (30 cols)"),
    ("Missingness Highlights", "Salary (84.0%), Dept (64.6%), Profile (18.5%)"),
    ("Split Ratios (Train / Val / Test)", "70% (12,516) / 15% (2,682) / 15% (2,682)"),
    ("Stratified Fraud (Train/Val/Test)", "606 (4.84%) / 130 (4.85%) / 130 (4.85%)")
]
for i, (prop, val) in enumerate(stats_data):
    row = t1.rows[i]
    row.cells[0].text = prop
    row.cells[1].text = val
    for cell in row.cells:
        cell.paragraphs[0].runs[0].font.size = Pt(8)
        if i == 0:
            cell.paragraphs[0].runs[0].font.bold = True

eda_img = os.path.join("B1_Fake_Job_Postings", "figures", "eda_missing_and_imbalance.png")
if os.path.exists(eda_img):
    doc.add_picture(eda_img, width=Inches(5.0))
    p_cap = doc.add_paragraph("Figure 1: Feature missingness distribution (left) and severe class imbalance on logarithmic scale (right).")
    p_cap.runs[0].font.size = Pt(7.5)
    p_cap.runs[0].font.italic = True
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

# 5. Methodology
add_heading("5. Methodology")
add_body("5.1 Learning Setting & Model Selection: Supervised binary classification under severe class skew. Four models were evaluated on the combined multimodal representation: (1) Logistic Regression with balanced class weights, (2) Linear SVM (SGD) optimizing log-loss with L2 regularization, (3) LightGBM gradient boosted trees handling sparse multimodal inputs, and (4) Random Forest ensemble as a bagged non-linear baseline.")
add_body("5.2 Data Split Approach & Leakage Prevention: Stratified 70/15/15 split with fixed seed 42. All preprocessing is encapsulated strictly within an sklearn.compose.ColumnTransformer fitted solely on the 70% training split (12,516 samples). Numeric text lengths are standardized via StandardScaler, categorical attributes are encoded with OneHotEncoder(handle_unknown='ignore'), and text is vectorized using TfidfVectorizer(max_features=12000, n-gram=(1,2), sublinear_tf=True).")
add_body("5.3 Parameter Settings & Validation Tuning: Models were trained using balanced class weighting. Decision thresholds θ* were calibrated on the 15% validation split (2,682 samples) to maximize fraud F1-score.")

t2 = doc.add_table(rows=5, cols=3)
t2.alignment = WD_TABLE_ALIGNMENT.CENTER
params_data = [
    ("Model", "Hyperparameters & Weights", "θ* (Val)"),
    ("LightGBM", "Trees=150, Depth=6, class_weight='balanced'", "0.8336"),
    ("Linear SVM", "Loss='log_loss', α=10⁻⁴, balanced", "0.8248"),
    ("Log. Reg.", "C=1.0, L2, class_weight='balanced'", "0.7592"),
    ("Rand. Forest", "Trees=100, Depth=12, balanced", "0.6539")
]
for i, (m, sp, sel) in enumerate(params_data):
    row = t2.rows[i]
    row.cells[0].text = m
    row.cells[1].text = sp
    row.cells[2].text = sel
    for cell in row.cells:
        cell.paragraphs[0].runs[0].font.size = Pt(8)
        if i == 0 or cell == row.cells[0]:
            cell.paragraphs[0].runs[0].font.bold = True

# 6. Results and Analysis
add_heading("6. Results and Analysis")
add_body("6.1 Benchmark Results on Held-Out Test Set: All models were evaluated on the 15% test partition (2,682 instances, 130 fraud) using validation-calibrated thresholds. As shown in Table 3, LightGBM achieved the highest precision (97.87%) with an F1-score of 0.8214 and PR-AUC of 0.9115, producing only 2 False Positives across 2,552 legitimate postings. Linear SVM delivered the top F1-score (0.8245) with 77.69% recall and 0.9119 PR-AUC.")

t3 = doc.add_table(rows=5, cols=7)
t3.alignment = WD_TABLE_ALIGNMENT.CENTER
results_data = [
    ("Model", "θ*", "Prec.", "Rec.", "F1", "PR-AUC", "ROC-AUC"),
    ("LightGBM", "0.8336", "0.9787", "0.7077", "0.8214", "0.9115", "0.9917"),
    ("Linear SVM", "0.8248", "0.8783", "0.7769", "0.8245", "0.9119", "0.9918"),
    ("Log. Reg.", "0.7592", "0.8443", "0.7923", "0.8175", "0.9139", "0.9925"),
    ("Rand. Forest", "0.6539", "0.7885", "0.6308", "0.7009", "0.8006", "0.9803")
]
for i, vals in enumerate(results_data):
    row = t3.rows[i]
    for j, val in enumerate(vals):
        row.cells[j].text = val
        cell_run = row.cells[j].paragraphs[0].runs[0]
        cell_run.font.size = Pt(8)
        if i == 0 or i == 1:
            cell_run.font.bold = True

pr_img = os.path.join("B1_Fake_Job_Postings", "figures", "pr_curves_comparison.png")
if os.path.exists(pr_img):
    doc.add_picture(pr_img, width=Inches(4.8))
    p_cap2 = doc.add_paragraph("Figure 3: Precision-Recall curves on held-out test set (N=2,682).")
    p_cap2.runs[0].font.size = Pt(7.5)
    p_cap2.runs[0].font.italic = True
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading("6.2 Mandatory Ablation Study")
add_body("To rigorously quantify the contribution of each modality, LightGBM was trained and evaluated on (i) Structured-Only, (ii) Text-Only, and (iii) Combined representations on the identical test split (Table 4). Combining structured features with text raised PR-AUC from 0.8762 to 0.9115 (+3.53%) and slashed False Positives from 28 to just 2, boosting precision from 78.79% to 97.87%.")

t4 = doc.add_table(rows=4, cols=7)
t4.alignment = WD_TABLE_ALIGNMENT.CENTER
abl_data = [
    ("Modality Set", "θ*", "Prec.", "Rec.", "F1", "PR-AUC", "FP"),
    ("Structured-Only", "0.8565", "0.7818", "0.6615", "0.7167", "0.8220", "24"),
    ("Text-Only", "0.6177", "0.7879", "0.8000", "0.7939", "0.8762", "28"),
    ("Combined (Both)", "0.8336", "0.9787", "0.7077", "0.8214", "0.9115", "2")
]
for i, vals in enumerate(abl_data):
    row = t4.rows[i]
    for j, val in enumerate(vals):
        row.cells[j].text = val
        cell_run = row.cells[j].paragraphs[0].runs[0]
        cell_run.font.size = Pt(8)
        if i == 0 or i == 3:
            cell_run.font.bold = True

abl_img = os.path.join("B1_Fake_Job_Postings", "figures", "ablation_study_comparison.png")
if os.path.exists(abl_img):
    doc.add_picture(abl_img, width=Inches(5.0))
    p_cap3 = doc.add_paragraph("Figure 4: Ablation study: PR curves and metric comparisons across modalities.")
    p_cap3.runs[0].font.size = Pt(7.5)
    p_cap3.runs[0].font.italic = True
    p_cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading("6.3 Task Analysis & Error Interpretation")
add_body("Q1. Why is accuracy a poor metric? In EMSCAD, 95.16% of postings are real. A zero-intelligence baseline predicting 'real' for all samples achieves an ostensibly high 95.16% accuracy, yet its fraud recall is exactly 0.0% (866 frauds missed completely). PR-AUC and fraud F1-score are the only rigorous metrics under extreme skew.")
add_body("Q2. Does combining text and structure beat either alone? Yes. Multimodal fusion achieves a 0.9115 PR-AUC, exceeding text-only (0.8762) by +3.53% and structured-only (0.8220) by +8.95%. The F1-score rises from 0.7167 (structured) and 0.7939 (text) to 0.8214 (combined). Structured metadata acts as an essential sanity filter that eliminates false positives triggered by text ambiguity.")
add_body("Q3. Indicative Features & False Positive Analysis: Top fraud text n-grams include entry level, clerical, administrative assistant, earn, money, wire transfer, and generic descriptions emphasizing easy remote pay. Top structured indicators are missing_company_profile (+0.84 coef) and absence of company logo (+0.52 coef). False Positives: Genuine small startups and informal recruiters with sparse profiles and no logos were occasionally misclassified as scam postings due to metadata sparsity.")

# 7. Conclusion
add_heading("7. Conclusion")
add_body("Multimodal modeling combining TF-IDF text representations with missingness indicators and categorical metadata yields superior scam detection (0.9115 PR-AUC, 97.87% precision). Validation threshold tuning is critical for addressing class skew. Future work will investigate transformer embeddings (BERT) and graph-based recruiter network verification.")

# AI Disclosure
add_heading("AI Use Disclosure")
add_body("I used Google Antigravity / Gemini for assistance in structuring the multimodal ColumnTransformer pipeline, generating Precision-Recall plotting scripts, and formatting comparative tables. All code was run locally end-to-end, all reported numbers match notebook logs, and the student assumes full responsibility for this work.")

# References
add_heading("References")
add_body("[1] S. Vidros et al., 'Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,' Future Internet, vol. 9, no. 1, p. 6, 2017.\n[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' JMLR, vol. 12, pp. 2825-2830, 2011.\n[3] G. Ke et al., 'LightGBM: A highly efficient gradient boosting decision tree,' in NeurIPS, vol. 30, pp. 3146-3154, 2017.")

doc.save(DOCX_OUTPUT_PATH)
print(f"Generated Word document successfully at: {DOCX_OUTPUT_PATH}")
