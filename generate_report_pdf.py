"""
Script to generate exact 2-page double-column IEEE format PDF report for Task A1.
Matches Report_Template_Two_Column.pdf specifications.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image, Table, TableStyle, FrameBreak, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

PDF_OUTPUT_PATH = os.path.join("A1_Breast_Cancer", "report", "70177628_A1_Report.pdf")

# Dimensions in points
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 36.0  # 0.5 inch margins
COL_GAP = 14.0
COL_WIDTH = (PAGE_WIDTH - 2 * MARGIN - COL_GAP) / 2.0  # ~254.6 pt
CONTENT_HEIGHT = PAGE_HEIGHT - 2 * MARGIN  # 769.89 pt

# Define 2-column frames
frame_left = Frame(MARGIN, MARGIN, COL_WIDTH, CONTENT_HEIGHT, id='col1', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
frame_right = Frame(MARGIN + COL_WIDTH + COL_GAP, MARGIN, COL_WIDTH, CONTENT_HEIGHT, id='col2', leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

doc = BaseDocTemplate(PDF_OUTPUT_PATH, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN)
two_col_template = PageTemplate(id='two_col', frames=[frame_left, frame_right])
doc.addPageTemplates([two_col_template])

# Styles
styles = getSampleStyleSheet()

header_inst_style = ParagraphStyle(
    'HeaderInst',
    fontName='Helvetica-Bold',
    fontSize=7.5,
    leading=9.5,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#222222')
)

title_style = ParagraphStyle(
    'ReportTitle',
    fontName='Helvetica-Bold',
    fontSize=11.5,
    leading=14.0,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#000000')
)

meta_style = ParagraphStyle(
    'ReportMeta',
    fontName='Helvetica',
    fontSize=7.5,
    leading=9.5,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#333333')
)

sec_style = ParagraphStyle(
    'SecHeading',
    fontName='Helvetica-Bold',
    fontSize=9.0,
    leading=11.0,
    spaceBefore=5,
    spaceAfter=2,
    textColor=colors.HexColor('#000000')
)

subsec_style = ParagraphStyle(
    'SubSecHeading',
    fontName='Helvetica-Bold',
    fontSize=8.0,
    leading=10.0,
    spaceBefore=3,
    spaceAfter=1,
    textColor=colors.HexColor('#111111')
)

body_style = ParagraphStyle(
    'Body',
    fontName='Helvetica',
    fontSize=7.5,
    leading=9.3,
    alignment=TA_JUSTIFY,
    spaceAfter=3,
    textColor=colors.HexColor('#111111')
)

caption_style = ParagraphStyle(
    'Caption',
    fontName='Helvetica-Oblique',
    fontSize=6.5,
    leading=8.0,
    alignment=TA_CENTER,
    spaceBefore=2,
    spaceAfter=3,
    textColor=colors.HexColor('#333333')
)

table_header_style = ParagraphStyle(
    'TH',
    fontName='Helvetica-Bold',
    fontSize=6.5,
    leading=8.0,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#000000')
)

table_body_style = ParagraphStyle(
    'TB',
    fontName='Helvetica',
    fontSize=6.5,
    leading=8.0,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#111111')
)

table_body_bold_style = ParagraphStyle(
    'TBB',
    fontName='Helvetica-Bold',
    fontSize=6.5,
    leading=8.0,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#000000')
)

story = []

# --- COLUMN 1 (PAGE 1) ---
story.append(Paragraph("THE UNIVERSITY OF LAHORE • DEPARTMENT OF INTELLIGENT SYSTEMS<br/>AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE", header_inst_style))
story.append(Spacer(1, 2))
story.append(Paragraph("<b>Task [A1]: Breast Cancer Diagnosis from Cell-Nucleus Measurements</b>", title_style))
story.append(Spacer(1, 2))
story.append(Paragraph("<b>Malik Muhammad Atif Iqbal</b> &nbsp;|&nbsp; Sap ID: <b>70177628</b> &nbsp;|&nbsp; Section: <b>B</b><br/>Repository: <u>https://github.com/gondalfounder/AI101-ML-Assignment-70177628</u><br/>Instructor: <b>Dr. Muhammad Awais</b>, AI Architect", meta_style))
story.append(Spacer(1, 4))

rule_data = [['']]
rule_table = Table(rule_data, colWidths=[COL_WIDTH], rowHeights=[1])
rule_table.setStyle(TableStyle([
    ('LINEABOVE', (0,0), (-1,-1), 0.75, colors.HexColor('#444444')),
]))
story.append(rule_table)
story.append(Spacer(1, 4))

# 1. INTRODUCTION
story.append(Paragraph("1. Introduction", sec_style))
story.append(Paragraph(
    "Automated cytological analysis of fine-needle aspirates (FNA) is vital in modern clinical oncology triage. "
    "Predicting whether a mass is malignant or benign from nuclear measurements enables timely intervention while eliminating unnecessary invasive biopsies. "
    "In this task, we developed a leakage-free machine learning workflow benchmarking five algorithms, conducting 5-fold cross-validated hyperparameter tuning, and performing clinical threshold calibration. "
    "Our central finding is that <b>tuned SVM (RBF) reached a test ROC-AUC of 0.9960 with 95.24% malignant recall</b>, and calibrating the decision threshold of Logistic Regression to &theta;=0.24 reduced false negatives to a single case with zero precision penalty.",
    body_style
))

# 2. PROBLEM STATEMENT
story.append(Paragraph("2. Problem Statement", sec_style))
story.append(Paragraph(
    "Given an input feature vector <b>x</b> &isin; &real;<sup>30</sup> representing digitized cell nuclei characteristics, learn a hypothesis <i>f:</i> <b>x</b> &rarr; <i>y</i> where <i>y</i> &isin; {0, 1} indicates a <b>Malignant</b> (1) or <b>Benign</b> (0) diagnosis. "
    "The dataset exhibits moderate class imbalance (37.3% malignant vs. 62.7% benign). In medical screening, missing a malignant case (False Negative) delays cancer intervention with potentially fatal outcomes, whereas a false alarm (False Positive) merely triggers secondary confirmation. "
    "Hence, the primary optimization metric is <b>Recall on the Malignant class (&ge; 0.95 mandate)</b> alongside F1-score and ROC-AUC, rendering raw accuracy an insufficient criterion.",
    body_style
))

# 3. DATASET USED
story.append(Paragraph("3. Dataset Used", sec_style))
story.append(Paragraph(
    "We utilized the Breast Cancer Wisconsin (Diagnostic) benchmark dataset (UCI ML Repository ID 17; Scikit-Learn built-in) [1]. "
    "The dataset comprises 569 instances and 30 continuous real-valued inputs derived from fine-needle aspirates, tracking 10 nuclear properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) across mean, standard error, and extreme ('worst') values. "
    "Malignant cases are mapped to positive (1, 212 samples) and benign to negative (0, 357 samples). The dataset has zero missing values (0.0%). All feature scalers are fitted strictly on the training partition.",
    body_style
))

# 4. DATASET STATISTICS (TABLE)
story.append(Paragraph("4. Dataset Statistics", sec_style))
stats_data = [
    [Paragraph("<b>Property</b>", table_header_style), Paragraph("<b>Value</b>", table_header_style)],
    [Paragraph("Samples ($N$)", table_body_style), Paragraph("569 (0 missing)", table_body_style)],
    [Paragraph("Features (Type)", table_body_style), Paragraph("30 (Continuous numeric)", table_body_style)],
    [Paragraph("Class Proportions", table_body_style), Paragraph("Malignant: 212 (37.3%), Benign: 357 (62.7%)", table_body_style)],
    [Paragraph("Train / Test Split", table_body_style), Paragraph("455 (80.0%) / 114 (20.0%)", table_body_style)],
    [Paragraph("Malignant (Train / Test)", table_body_style), Paragraph("170 (37.4%) / 42 (36.8%)", table_body_style)],
    [Paragraph("Benign (Train / Test)", table_body_style), Paragraph("285 (62.6%) / 72 (63.2%)", table_body_style)]
]
t1 = Table(stats_data, colWidths=[COL_WIDTH*0.48, COL_WIDTH*0.52])
t1.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 2),
    ('BOTTOMPADDING', (0,0), (-1,-1), 2),
]))
story.append(t1)

# BREAK TO COLUMN 2 (PAGE 1)
story.append(FrameBreak())

# EDA FIGURE
eda_img_path = os.path.join("A1_Breast_Cancer", "figures", "eda_class_and_feature_distribution.png")
if os.path.exists(eda_img_path):
    story.append(Image(eda_img_path, width=COL_WIDTH, height=COL_WIDTH*0.44))
    story.append(Paragraph("<b>Figure 1:</b> Target class distribution (left) and density separation of worst concave points across diagnoses (right).", caption_style))
story.append(Spacer(1, 4))

# 5. METHODOLOGY
story.append(Paragraph("5. Methodology", sec_style))
story.append(Paragraph("<b>5.1 Learning Setting & Model Selection:</b> Supervised binary classification. Five diverse models were chosen: (1) <i>Logistic Regression</i> as a calibrated linear baseline with L2 penalty, (2) <i>SVM (RBF)</i> to map nonlinear boundaries into Hilbert space, (3) <i>Random Forest</i> for bagged tree ensemble decision boundaries, (4) <i>k-NN</i> for distance-based instance retrieval, and (5) <i>MLP</i> for multi-layer neural representation.", body_style))

story.append(Paragraph("<b>5.2 Data Split Approach:</b> Stratified 80/20 train/test split with seed 42 (455 train, 114 test). Stratification preserves exact class prevalence. To prevent data leakage, <i>StandardScaler</i> is fitted strictly inside <i>sklearn.pipeline.Pipeline</i> on the training folds only.", body_style))

story.append(Paragraph("<b>5.3 Parameter Settings:</b> Systematic 5-fold Stratified Cross-Validation (<i>GridSearchCV</i>) on the training set optimizing ROC-AUC.", body_style))

params_data = [
    [Paragraph("<b>Model</b>", table_header_style), Paragraph("<b>Search Space</b>", table_header_style), Paragraph("<b>Selected</b>", table_header_style)],
    [Paragraph("Log. Reg.", table_body_style), Paragraph("C &isin; {10<sup>-3</sup>..10<sup>2</sup>}", table_body_style), Paragraph("C = 1.0, L2", table_body_bold_style)],
    [Paragraph("SVM (RBF)", table_body_style), Paragraph("C &isin; {0.1..100}, &gamma; &isin; {scale, 0.01}", table_body_style), Paragraph("C = 10.0, &gamma; = 0.01", table_body_bold_style)],
    [Paragraph("Rand. Forest", table_body_style), Paragraph("Trees &isin; {50, 100, 200}, Depth &isin; {None, 4, 6}", table_body_style), Paragraph("Trees = 50, Depth = None", table_body_bold_style)],
    [Paragraph("k-NN", table_body_style), Paragraph("k &isin; {3, 5, 7, 9, 11}, weights &isin; {u, d}", table_body_style), Paragraph("k = 11, distance", table_body_bold_style)],
    [Paragraph("MLP (NN)", table_body_style), Paragraph("Hidden &isin; {(50,), (100,)}, &alpha; &isin; {10<sup>-4</sup>, 10<sup>-3</sup>}", table_body_style), Paragraph("Hidden = (100,), &alpha; = 10<sup>-4</sup>", table_body_bold_style)]
]
t2 = Table(params_data, colWidths=[COL_WIDTH*0.28, COL_WIDTH*0.42, COL_WIDTH*0.30])
t2.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 2),
    ('BOTTOMPADDING', (0,0), (-1,-1), 2),
]))
story.append(t2)

# BREAK TO PAGE 2 (COLUMN 1)
story.append(PageBreak())

# --- PAGE 2, COLUMN 1: RESULTS ---
story.append(Paragraph("6. Results and Analysis", sec_style))
story.append(Paragraph("<b>6.1 Test Set Performance:</b> All models were evaluated once on the 114 held-out test instances. As detailed in Table 3, SVM (RBF) achieved the highest overall score with 98.25% accuracy, 100% precision, 95.24% recall, and 0.9756 F1 on malignant cases (ROC-AUC = 0.9960). Logistic Regression matched the identical 0.9960 ROC-AUC with 96.49% accuracy (3 FN, 1 FP).", body_style))

results_data = [
    [Paragraph("<b>Model</b>", table_header_style), Paragraph("<b>Acc.</b>", table_header_style), Paragraph("<b>Prec.</b>", table_header_style), Paragraph("<b>Rec.</b>", table_header_style), Paragraph("<b>F1</b>", table_header_style), Paragraph("<b>AUC</b>", table_header_style), Paragraph("<b>CV AUC</b>", table_header_style)],
    [Paragraph("<b>SVM (RBF)</b>", table_body_bold_style), Paragraph("<b>0.9825</b>", table_body_bold_style), Paragraph("<b>1.0000</b>", table_body_bold_style), Paragraph("<b>0.9524</b>", table_body_bold_style), Paragraph("<b>0.9756</b>", table_body_bold_style), Paragraph("<b>0.9960</b>", table_body_bold_style), Paragraph("0.995 &plusmn; 0.005", table_body_style)],
    [Paragraph("Rand. Forest", table_body_style), Paragraph("0.9737", table_body_style), Paragraph("1.0000", table_body_style), Paragraph("0.9286", table_body_style), Paragraph("0.9630", table_body_style), Paragraph("0.9940", table_body_style), Paragraph("0.989 &plusmn; 0.006", table_body_style)],
    [Paragraph("Log. Reg.", table_body_style), Paragraph("0.9649", table_body_style), Paragraph("0.9750", table_body_style), Paragraph("0.9286", table_body_style), Paragraph("0.9512", table_body_style), Paragraph("0.9960", table_body_style), Paragraph("<b>0.996 &plusmn; 0.005</b>", table_body_bold_style)],
    [Paragraph("k-NN", table_body_style), Paragraph("0.9474", table_body_style), Paragraph("0.9737", table_body_style), Paragraph("0.8810", table_body_style), Paragraph("0.9250", table_body_style), Paragraph("0.9823", table_body_style), Paragraph("0.989 &plusmn; 0.011", table_body_style)],
    [Paragraph("MLP (NN)", table_body_style), Paragraph("0.9386", table_body_style), Paragraph("0.9487", table_body_style), Paragraph("0.8810", table_body_style), Paragraph("0.9136", table_body_style), Paragraph("0.9897", table_body_style), Paragraph("0.976 &plusmn; 0.018", table_body_style)]
]
t3 = Table(results_data, colWidths=[COL_WIDTH*0.26, COL_WIDTH*0.12, COL_WIDTH*0.12, COL_WIDTH*0.12, COL_WIDTH*0.12, COL_WIDTH*0.12, COL_WIDTH*0.14])
t3.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 2),
    ('BOTTOMPADDING', (0,0), (-1,-1), 2),
]))
story.append(t3)
story.append(Spacer(1, 4))

roc_img_path = os.path.join("A1_Breast_Cancer", "figures", "model_roc_curves.png")
if os.path.exists(roc_img_path):
    story.append(Image(roc_img_path, width=COL_WIDTH, height=COL_WIDTH*0.58))
    story.append(Paragraph("<b>Figure 2:</b> Test-set ROC Curves comparison across models.", caption_style))
story.append(Spacer(1, 4))

cm_img_path = os.path.join("A1_Breast_Cancer", "figures", "confusion_matrices_default.png")
if os.path.exists(cm_img_path):
    story.append(Image(cm_img_path, width=COL_WIDTH, height=COL_WIDTH*0.35))
    story.append(Paragraph("<b>Figure 3:</b> Confusion matrices for top 3 models (&theta;=0.50).", caption_style))

# BREAK TO PAGE 2 (COLUMN 2)
story.append(FrameBreak())

# --- PAGE 2, COLUMN 2: ANALYSIS, CONCLUSION, DISCLOSURE, REFS ---
story.append(Paragraph("<b>6.2 Clinical Analysis & Task Questions:</b>", subsec_style))
story.append(Paragraph(
    "<i>Q1. Best Model & Accuracy Limitation:</i> SVM (RBF) is the best overall model (98.25% Acc, 0.9756 F1, 0.9960 ROC-AUC). "
    "Accuracy alone is misleading because a trivial baseline predicting all benign achieves 62.74% accuracy while fatally missing 100% of malignancies (Recall=0.0). "
    "In clinical triage, false alarms and missed malignancies have asymmetric costs.",
    body_style
))

story.append(Paragraph(
    "<i>Q2. Effect of Decision Threshold Calibration:</i> On Logistic Regression, moving the threshold from &theta;=0.50 to &theta;*=0.24 reduced False Negatives from 3 to <b>1</b>, raising Malignant Recall from 92.86% to <b>97.62%</b> (exceeding the &ge;0.95 mandate). "
    "False Positives remained at 1, causing zero precision loss (net precision cost: -0.12%).",
    body_style
))

thresh_img_path = os.path.join("A1_Breast_Cancer", "figures", "threshold_tuning_tradeoff.png")
if os.path.exists(thresh_img_path):
    story.append(Image(thresh_img_path, width=COL_WIDTH, height=COL_WIDTH*0.42))
    story.append(Paragraph("<b>Figure 4:</b> Threshold tuning curves (&theta;*=0.24) and calibrated confusion matrix.", caption_style))

story.append(Paragraph(
    "<i>Q3. Feature Importance & Multicollinearity Ablation:</i> Logistic regression coefficients and Random Forest Gini importances both identified <b>worst concave points</b> and <b>worst texture</b> as the top malignancy predictors. "
    "Ablation removing 6 collinear perimeter and area features (|r| > 0.98 with radius) produced identical performance (Acc=0.9649, AUC=0.9960), proving L2 regularization prevents collinear degradation.",
    body_style
))

# 7. CONCLUSION
story.append(Paragraph("7. Conclusion", sec_style))
story.append(Paragraph(
    "SVM (RBF) and Logistic Regression deliver highly reliable diagnostic detection on FNA data. "
    "Decision threshold calibration achieved 97.62% malignant recall without compromising diagnostic precision. "
    "Future work will evaluate multi-center hospital cohorts and conformal prediction intervals.",
    body_style
))

# AI USE DISCLOSURE
story.append(Paragraph("AI Use Disclosure", sec_style))
story.append(Paragraph(
    "I used Google Antigravity / Gemini for structuring the Scikit-Learn pipeline code, plotting scripts, and formatting comparative tables. "
    "All code was run locally end-to-end, all numbers were verified directly against notebook outputs, and all methodology was verified by the student, who takes full responsibility for this work.",
    body_style
))

# REFERENCES
story.append(Paragraph("References", sec_style))
ref_style = ParagraphStyle('Ref', fontName='Helvetica', fontSize=5.8, leading=7.2, textColor=colors.HexColor('#222222'))
story.append(Paragraph("[1] W. N. Street et al., 'Nuclear feature extraction for breast tumor diagnosis,' in <i>Proc. SPIE</i>, vol. 1905, pp. 861-870, 1993.", ref_style))
story.append(Paragraph("[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' <i>JMLR</i>, vol. 12, pp. 2825-2830, 2011.", ref_style))
story.append(Paragraph("[3] Breast Cancer Wisconsin Dataset, UCI ML Repository, ID 17, 1995. https://archive.ics.uci.edu/dataset/17", ref_style))

# Build document
doc.build(story)
print(f"Generated PDF Report successfully at: {PDF_OUTPUT_PATH}")
