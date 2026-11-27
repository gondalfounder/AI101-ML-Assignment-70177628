"""
Script to generate exact 2-page double-column IEEE format PDF report for Task B1.
Matches Report_Template_Two_Column.pdf specifications.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image, Table, TableStyle, FrameBreak, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

PDF_OUTPUT_PATH = os.path.join("B1_Fake_Job_Postings", "report", "70177628_B1_Report.pdf")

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
    fontSize=8.8,
    leading=10.5,
    spaceBefore=4,
    spaceAfter=1.5,
    textColor=colors.HexColor('#000000')
)

subsec_style = ParagraphStyle(
    'SubSecHeading',
    fontName='Helvetica-Bold',
    fontSize=7.8,
    leading=9.5,
    spaceBefore=2.5,
    spaceAfter=1,
    textColor=colors.HexColor('#111111')
)

body_style = ParagraphStyle(
    'Body',
    fontName='Helvetica',
    fontSize=7.3,
    leading=9.0,
    alignment=TA_JUSTIFY,
    spaceAfter=2.5,
    textColor=colors.HexColor('#111111')
)

caption_style = ParagraphStyle(
    'Caption',
    fontName='Helvetica-Oblique',
    fontSize=6.5,
    leading=8.0,
    alignment=TA_CENTER,
    spaceBefore=1.5,
    spaceAfter=2.5,
    textColor=colors.HexColor('#333333')
)

table_header_style = ParagraphStyle(
    'TH',
    fontName='Helvetica-Bold',
    fontSize=6.2,
    leading=7.5,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#000000')
)

table_body_style = ParagraphStyle(
    'TB',
    fontName='Helvetica',
    fontSize=6.2,
    leading=7.5,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#111111')
)

table_body_bold_style = ParagraphStyle(
    'TBB',
    fontName='Helvetica-Bold',
    fontSize=6.2,
    leading=7.5,
    alignment=TA_CENTER,
    textColor=colors.HexColor('#000000')
)

story = []

# ==============================================================================
# PAGE 1, COLUMN 1
# ==============================================================================
story.append(Paragraph("THE UNIVERSITY OF LAHORE • DEPARTMENT OF INTELLIGENT SYSTEMS<br/>AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE", header_inst_style))
story.append(Spacer(1, 2))
story.append(Paragraph("<b>Task [B1]: Detecting Fraudulent Job Postings</b>", title_style))
story.append(Spacer(1, 2))
story.append(Paragraph("Malik Muhammad Atif Iqbal &nbsp;|&nbsp; Sap ID: 70177628 &nbsp;|&nbsp; Section: B<br/>Repository: https://github.com/gondalfounder/AI101-ML-Assignment-70177628<br/>Instructor: Dr. Muhammad Awais, AI Architect", meta_style))
story.append(Spacer(1, 3))

rule_data = [['']]
rule_table = Table(rule_data, colWidths=[COL_WIDTH], rowHeights=[1])
rule_table.setStyle(TableStyle([
    ('LINEABOVE', (0,0), (-1,-1), 0.75, colors.HexColor('#444444')),
]))
story.append(rule_table)
story.append(Spacer(1, 3))

# 1. INTRODUCTION
story.append(Paragraph("1. Introduction", sec_style))
story.append(Paragraph(
    "Employment scams on digital recruitment platforms exploit job seekers through identity theft, financial fraud, and credential harvesting. "
    "Automating fraudulent advertisement detection requires fusing unstructured free-text descriptions with sparse categorical metadata and missingness signals under acute class imbalance. "
    "In this study, we developed an end-to-end multimodal classification pipeline using Scikit-Learn's <i>ColumnTransformer</i> and evaluated four candidate models on the EMSCAD benchmark (17,880 postings, 4.84% fraud). "
    "Our central finding is that <b>multimodal fusion decisively outperforms unimodal baselines, boosting PR-AUC to 0.9115 and elevating fraud precision to 97.87%</b> by leveraging missing company profiles and logo absence as critical discriminative signals.",
    body_style
))

# 2. PROBLEM STATEMENT
story.append(Paragraph("2. Problem Statement", sec_style))
story.append(Paragraph(
    "Given a multimodal recruitment record <b>x</b> = (<b>x</b><sub>struct</sub>, <b>x</b><sub>text</sub>), learn a parameterized classifier <i>f:</i> <b>x</b> &rarr; <i>y</i> where <i>y</i> &isin; {0, 1} denotes a <b>Fraudulent</b> (1) or <b>Legitimate</b> (0) advertisement. "
    "The EMSCAD corpus exhibits severe class imbalance: only 866 of 17,880 postings are fraudulent (1:19.6 ratio). "
    "Under such acute skew, raw accuracy fails entirely; a trivial majority baseline predicting all postings as real achieves 95.16% accuracy while missing 100% of frauds (Recall = 0.0, F1 = 0.0). "
    "Consequently, the primary objective criteria are <b>Precision-Recall Area Under the Curve (PR-AUC)</b> and <b>F1-Score on the Fraud Class</b>, optimized via validation threshold calibration.",
    body_style
))

# 3. DATASET USED
story.append(Paragraph("3. Dataset Used", sec_style))
story.append(Paragraph(
    "We utilized the Employment Scam Aegean Dataset (EMSCAD), an authorized benchmark comprising 17,880 real-world job postings collected between 2012 and 2014 by the University of the Aegean [1]. "
    "The dataset contains 17 predictive inputs: 5 unstructured text fields (<i>title, company_profile, description, requirements, benefits</i>), 3 binary flags (<i>telecommuting, has_company_logo, has_questions</i>), and 9 categorical/metadata attributes (<i>employment_type, required_experience, required_education, industry, function</i>). "
    "Preprocessing concatenated and sanitized text fields, generated explicit missingness indicators, and scaled numeric length metrics strictly on the training partition.",
    body_style
))

# 4. DATASET STATISTICS
story.append(Paragraph("4. Dataset Statistics", sec_style))
stats_data = [
    [Paragraph("<b>Property</b>", table_header_style), Paragraph("<b>Value</b>", table_header_style)],
    [Paragraph("Total Instances ($N$)", table_body_style), Paragraph("17,880 postings", table_body_style)],
    [Paragraph("Class Proportions", table_body_style), Paragraph("Real: 17,014 (95.16%), Fraud: 866 (4.84%)", table_body_style)],
    [Paragraph("Modality Dimensions", table_body_style), Paragraph("Text (12k TF-IDF) + Struct (30 cols)", table_body_style)],
    [Paragraph("Missingness Highlights", table_body_style), Paragraph("Salary (84.0%), Dept (64.6%), Profile (18.5%)", table_body_style)],
    [Paragraph("Split Ratios (Train / Val / Test)", table_body_style), Paragraph("70% (12,516) / 15% (2,682) / 15% (2,682)", table_body_style)],
    [Paragraph("Stratified Fraud (Train/Val/Test)", table_body_style), Paragraph("606 (4.84%) / 130 (4.85%) / 130 (4.85%)", table_body_style)]
]
t1 = Table(stats_data, colWidths=[COL_WIDTH*0.48, COL_WIDTH*0.52])
t1.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t1)

# ==============================================================================
# BREAK TO PAGE 1, COLUMN 2
# ==============================================================================
story.append(FrameBreak())

eda_img_path = os.path.join("B1_Fake_Job_Postings", "figures", "eda_missing_and_imbalance.png")
if os.path.exists(eda_img_path):
    story.append(Image(eda_img_path, width=COL_WIDTH, height=COL_WIDTH*0.41))
    story.append(Paragraph("<b>Figure 1:</b> Feature missingness distribution (left) and severe class imbalance on logarithmic scale (right).", caption_style))
story.append(Spacer(1, 2))

# 5. METHODOLOGY
story.append(Paragraph("5. Methodology", sec_style))
story.append(Paragraph(
    "<b>5.1 Learning Setting & Model Selection:</b> Supervised binary classification under severe class skew. Four models were evaluated on the combined multimodal representation: "
    "(1) <i>Logistic Regression</i> with balanced class weights, (2) <i>Linear SVM (SGD)</i> optimizing log-loss with L2 regularization, (3) <i>LightGBM</i> gradient boosted trees handling sparse multimodal inputs, and (4) <i>Random Forest</i> ensemble as a bagged non-linear baseline.",
    body_style
))

story.append(Paragraph(
    "<b>5.2 Data Split Approach & Leakage Prevention:</b> Stratified 70/15/15 split with fixed seed 42. "
    "All preprocessing is encapsulated strictly within an <i>sklearn.compose.ColumnTransformer</i> fitted solely on the 70% training split (12,516 samples). "
    "Numeric text lengths are standardized via <i>StandardScaler</i>, categorical attributes are encoded with <i>OneHotEncoder(handle_unknown='ignore')</i>, and text is vectorized using <i>TfidfVectorizer(max_features=12000, n-gram=(1,2), sublinear_tf=True)</i>.",
    body_style
))

story.append(Paragraph(
    "<b>5.3 Parameter Settings & Validation Tuning:</b> Models were trained using balanced class weighting. Decision thresholds &theta;* were calibrated on the 15% validation split (2,682 samples) to maximize fraud F1-score.",
    body_style
))

params_data = [
    [Paragraph("<b>Model</b>", table_header_style), Paragraph("<b>Hyperparameters & Weights</b>", table_header_style), Paragraph("<b>&theta;* (Val)</b>", table_header_style)],
    [Paragraph("LightGBM", table_body_bold_style), Paragraph("Trees=150, Depth=6, class_weight='balanced'", table_body_bold_style), Paragraph("<b>0.8336</b>", table_body_bold_style)],
    [Paragraph("Linear SVM", table_body_style), Paragraph("Loss='log_loss', &alpha;=10<sup>-4</sup>, balanced", table_body_style), Paragraph("0.8248", table_body_style)],
    [Paragraph("Log. Reg.", table_body_style), Paragraph("C=1.0, L2, class_weight='balanced'", table_body_style), Paragraph("0.7592", table_body_style)],
    [Paragraph("Rand. Forest", table_body_style), Paragraph("Trees=100, Depth=12, balanced", table_body_style), Paragraph("0.6539", table_body_style)]
]
t2 = Table(params_data, colWidths=[COL_WIDTH*0.28, COL_WIDTH*0.50, COL_WIDTH*0.22])
t2.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t2)
story.append(Spacer(1, 3))

logo_img_path = os.path.join("B1_Fake_Job_Postings", "figures", "eda_fraud_by_category_and_logo.png")
if os.path.exists(logo_img_path):
    story.append(Image(logo_img_path, width=COL_WIDTH, height=COL_WIDTH*0.38))
    story.append(Paragraph("<b>Figure 2:</b> Fraud rates by company logo presence (left) and employment type (right).", caption_style))

# ==============================================================================
# BREAK TO PAGE 2, COLUMN 1
# ==============================================================================
story.append(PageBreak())

# 6. RESULTS AND ANALYSIS
story.append(Paragraph("6. Results and Analysis", sec_style))
story.append(Paragraph(
    "<b>6.1 Benchmark Results on Held-Out Test Set:</b> All models were evaluated on the 15% test partition (2,682 instances, 130 fraud) using validation-calibrated thresholds. "
    "As shown in Table 3, <i>LightGBM</i> achieved the highest precision (97.87%) with an F1-score of 0.8214 and PR-AUC of 0.9115, producing only <b>2 False Positives</b> across 2,552 legitimate postings. "
    "<i>Linear SVM</i> delivered the top F1-score (0.8245) with 77.69% recall and 0.9119 PR-AUC.",
    body_style
))

results_data = [
    [Paragraph("<b>Model</b>", table_header_style), Paragraph("<b>&theta;*</b>", table_header_style), Paragraph("<b>Prec.</b>", table_header_style), Paragraph("<b>Rec.</b>", table_header_style), Paragraph("<b>F1</b>", table_header_style), Paragraph("<b>PR-AUC</b>", table_header_style), Paragraph("<b>ROC-AUC</b>", table_header_style)],
    [Paragraph("<b>LightGBM</b>", table_body_bold_style), Paragraph("0.8336", table_body_style), Paragraph("<b>0.9787</b>", table_body_bold_style), Paragraph("0.7077", table_body_style), Paragraph("0.8214", table_body_style), Paragraph("0.9115", table_body_style), Paragraph("0.9917", table_body_style)],
    [Paragraph("Linear SVM", table_body_style), Paragraph("0.8248", table_body_style), Paragraph("0.8783", table_body_style), Paragraph("0.7769", table_body_style), Paragraph("<b>0.8245</b>", table_body_bold_style), Paragraph("0.9119", table_body_style), Paragraph("0.9918", table_body_style)],
    [Paragraph("Log. Reg.", table_body_style), Paragraph("0.7592", table_body_style), Paragraph("0.8443", table_body_style), Paragraph("<b>0.7923</b>", table_body_bold_style), Paragraph("0.8175", table_body_style), Paragraph("<b>0.9139</b>", table_body_bold_style), Paragraph("<b>0.9925</b>", table_body_bold_style)],
    [Paragraph("Rand. Forest", table_body_style), Paragraph("0.6539", table_body_style), Paragraph("0.7885", table_body_style), Paragraph("0.6308", table_body_style), Paragraph("0.7009", table_body_style), Paragraph("0.8006", table_body_style), Paragraph("0.9803", table_body_style)]
]
t3 = Table(results_data, colWidths=[COL_WIDTH*0.25, COL_WIDTH*0.11, COL_WIDTH*0.13, COL_WIDTH*0.13, COL_WIDTH*0.12, COL_WIDTH*0.13, COL_WIDTH*0.13])
t3.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t3)
story.append(Spacer(1, 3))

pr_img_path = os.path.join("B1_Fake_Job_Postings", "figures", "pr_curves_comparison.png")
if os.path.exists(pr_img_path):
    story.append(Image(pr_img_path, width=COL_WIDTH, height=COL_WIDTH*0.50))
    story.append(Paragraph("<b>Figure 3:</b> Precision-Recall curves on held-out test set (N=2,682).", caption_style))
story.append(Spacer(1, 2))

# 6.2 MANDATORY ABLATION STUDY
story.append(Paragraph("<b>6.2 Mandatory Ablation Study:</b>", subsec_style))
story.append(Paragraph(
    "To rigorously quantify the contribution of each modality, LightGBM was trained and evaluated on (i) Structured-Only, (ii) Text-Only, and (iii) Combined representations on the identical test split (Table 4). "
    "Combining structured features with text raised PR-AUC from 0.8762 to <b>0.9115 (+3.53%)</b> and slashed False Positives from 28 to just <b>2</b>, boosting precision from 78.79% to 97.87%.",
    body_style
))

abl_data = [
    [Paragraph("<b>Modality Set</b>", table_header_style), Paragraph("<b>&theta;*</b>", table_header_style), Paragraph("<b>Prec.</b>", table_header_style), Paragraph("<b>Rec.</b>", table_header_style), Paragraph("<b>F1</b>", table_header_style), Paragraph("<b>PR-AUC</b>", table_header_style), Paragraph("<b>FP</b>", table_header_style)],
    [Paragraph("Structured-Only", table_body_style), Paragraph("0.8565", table_body_style), Paragraph("0.7818", table_body_style), Paragraph("0.6615", table_body_style), Paragraph("0.7167", table_body_style), Paragraph("0.8220", table_body_style), Paragraph("24", table_body_style)],
    [Paragraph("Text-Only", table_body_style), Paragraph("0.6177", table_body_style), Paragraph("0.7879", table_body_style), Paragraph("<b>0.8000</b>", table_body_bold_style), Paragraph("0.7939", table_body_style), Paragraph("0.8762", table_body_style), Paragraph("28", table_body_style)],
    [Paragraph("<b>Combined (Both)</b>", table_body_bold_style), Paragraph("0.8336", table_body_style), Paragraph("<b>0.9787</b>", table_body_bold_style), Paragraph("0.7077", table_body_style), Paragraph("<b>0.8214</b>", table_body_bold_style), Paragraph("<b>0.9115</b>", table_body_bold_style), Paragraph("<b>2</b>", table_body_bold_style)]
]
t4 = Table(abl_data, colWidths=[COL_WIDTH*0.28, COL_WIDTH*0.11, COL_WIDTH*0.13, COL_WIDTH*0.13, COL_WIDTH*0.12, COL_WIDTH*0.13, COL_WIDTH*0.10])
t4.setStyle(TableStyle([
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e8eef5')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t4)

# ==============================================================================
# BREAK TO PAGE 2, COLUMN 2
# ==============================================================================
story.append(FrameBreak())

abl_img_path = os.path.join("B1_Fake_Job_Postings", "figures", "ablation_study_comparison.png")
if os.path.exists(abl_img_path):
    story.append(Image(abl_img_path, width=COL_WIDTH, height=COL_WIDTH*0.38))
    story.append(Paragraph("<b>Figure 4:</b> Ablation study: PR curves and metric comparisons across modalities.", caption_style))
story.append(Spacer(1, 2))

# 6.3 TASK QUESTIONS & ERROR ANALYSIS
story.append(Paragraph("<b>6.3 Task Analysis & Error Interpretation:</b>", subsec_style))
story.append(Paragraph(
    "<i>Q1. Why is accuracy a poor metric?</i> In EMSCAD, 95.16% of postings are real. "
    "A zero-intelligence baseline predicting 'real' for all samples achieves an ostensibly high <b>95.16% accuracy</b>, yet its fraud recall is exactly 0.0% (866 frauds missed completely). "
    "PR-AUC and fraud F1-score are the only rigorous metrics under extreme skew.",
    body_style
))

story.append(Paragraph(
    "<i>Q2. Does combining text and structure beat either alone?</i> Yes. Multimodal fusion achieves a <b>0.9115 PR-AUC</b>, exceeding text-only (0.8762) by +3.53% and structured-only (0.8220) by +8.95%. "
    "The F1-score rises from 0.7167 (structured) and 0.7939 (text) to 0.8214 (combined). "
    "Structured metadata acts as an essential sanity filter that eliminates false positives triggered by text ambiguity.",
    body_style
))

feat_img_path = os.path.join("B1_Fake_Job_Postings", "figures", "top_indicative_features.png")
if os.path.exists(feat_img_path):
    story.append(Image(feat_img_path, width=COL_WIDTH, height=COL_WIDTH*0.36))
    story.append(Paragraph("<b>Figure 5:</b> Top text n-grams (left) and structured features (right) indicative of fraud.", caption_style))
story.append(Spacer(1, 2))

story.append(Paragraph(
    "<i>Q3. Indicative Features & False Positive Analysis:</i> Top fraud text n-grams include <i>entry level, clerical, administrative assistant, earn, money, wire transfer</i>, and generic descriptions emphasizing easy remote pay. "
    "Top structured indicators are <b>missing_company_profile (+0.84 coef)</b> and <b>absence of company logo (+0.52 coef)</b>. "
    "<i>False Positives:</i> Genuine small startups and informal recruiters with sparse profiles and no logos were occasionally misclassified as scam postings due to metadata sparsity.",
    body_style
))

# 7. CONCLUSION
story.append(Paragraph("7. Conclusion", sec_style))
story.append(Paragraph(
    "Multimodal modeling combining TF-IDF text representations with missingness indicators and categorical metadata yields superior scam detection (0.9115 PR-AUC, 97.87% precision). "
    "Validation threshold tuning is critical for addressing class skew. Future work will investigate transformer embeddings (BERT) and graph-based recruiter network verification.",
    body_style
))

# AI USE DISCLOSURE
story.append(Paragraph("AI Use Disclosure", sec_style))
story.append(Paragraph(
    "I used Google Antigravity / Gemini for assistance in structuring the multimodal ColumnTransformer pipeline, generating Precision-Recall plotting scripts, and formatting comparative tables. "
    "All code was run locally end-to-end, all reported numbers match notebook logs, and the student assumes full responsibility for this work.",
    body_style
))

# REFERENCES
story.append(Paragraph("References", sec_style))
ref_style = ParagraphStyle('Ref', fontName='Helvetica', fontSize=5.6, leading=7.0, textColor=colors.HexColor('#222222'))
story.append(Paragraph("[1] S. Vidros et al., 'Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,' <i>Future Internet</i>, vol. 9, no. 1, p. 6, 2017.", ref_style))
story.append(Paragraph("[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' <i>JMLR</i>, vol. 12, pp. 2825-2830, 2011.", ref_style))
story.append(Paragraph("[3] G. Ke et al., 'LightGBM: A highly efficient gradient boosting decision tree,' in <i>NeurIPS</i>, vol. 30, pp. 3146-3154, 2017.", ref_style))

# Build document
doc.build(story)
print(f"Generated Task B1 PDF Report successfully at: {PDF_OUTPUT_PATH}")
