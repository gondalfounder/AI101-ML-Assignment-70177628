"""
Script to generate Word document (.docx) of Task A1 Report.
AI-101 Machine Learning Assignment | Task A1: Breast Cancer Diagnosis
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

DOCX_OUTPUT_PATH = os.path.join("A1_Breast_Cancer", "report", "source", "70177628_A1_Report.docx")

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
run_title = p_title.add_run("Task [A1]: Breast Cancer Diagnosis from Cell-Nucleus Measurements")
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
add_body("Automated cytological analysis of fine-needle aspirates (FNA) is vital in modern clinical oncology triage. Predicting whether a mass is malignant or benign from nuclear measurements enables timely intervention while eliminating unnecessary invasive biopsies. In this task, we developed a leakage-free machine learning workflow benchmarking five algorithms, conducting 5-fold cross-validated hyperparameter tuning, and performing clinical threshold calibration. Our central finding is that tuned SVM (RBF) reached a test ROC-AUC of 0.9960 with 95.24% malignant recall, and calibrating the decision threshold of Logistic Regression to θ=0.24 reduced false negatives to a single case with zero precision penalty.")

# 2. Problem Statement
add_heading("2. Problem Statement")
add_body("Given an input feature vector x ∈ ℝ³⁰ representing digitized cell nuclei characteristics, learn a hypothesis f: x → y where y ∈ {0, 1} indicates a Malignant (1) or Benign (0) diagnosis. The dataset exhibits moderate class imbalance (37.3% malignant vs. 62.7% benign). In medical screening, missing a malignant case (False Negative) delays cancer intervention with potentially fatal outcomes, whereas a false alarm (False Positive) merely triggers secondary confirmation. Hence, the primary optimization metric is Recall on the Malignant class (≥ 0.95 mandate) alongside F1-score and ROC-AUC, rendering raw accuracy an insufficient criterion.")

# 3. Dataset Used
add_heading("3. Dataset Used")
add_body("We utilized the Breast Cancer Wisconsin (Diagnostic) benchmark dataset (UCI ML Repository ID 17; Scikit-Learn built-in) [1]. The dataset comprises 569 instances and 30 continuous real-valued inputs derived from fine-needle aspirates, tracking 10 nuclear properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) across mean, standard error, and extreme ('worst') values. Malignant cases are mapped to positive (1, 212 samples) and benign to negative (0, 357 samples). The dataset has zero missing values (0.0%). All feature scalers are fitted strictly on the training partition.")

# 4. Dataset Statistics
add_heading("4. Dataset Statistics")
t1 = doc.add_table(rows=7, cols=2)
t1.alignment = WD_TABLE_ALIGNMENT.CENTER
stats_data = [
    ("Property", "Value"),
    ("Samples (N)", "569 (0 missing)"),
    ("Features (Type)", "30 (Continuous numeric)"),
    ("Class Proportions", "Malignant: 212 (37.3%), Benign: 357 (62.7%)"),
    ("Train / Test Split", "455 (80.0%) / 114 (20.0%)"),
    ("Malignant (Train / Test)", "170 (37.4%) / 42 (36.8%)"),
    ("Benign (Train / Test)", "285 (62.6%) / 72 (63.2%)")
]
for i, (prop, val) in enumerate(stats_data):
    row = t1.rows[i]
    row.cells[0].text = prop
    row.cells[1].text = val
    for cell in row.cells:
        cell.paragraphs[0].runs[0].font.size = Pt(8)
        if i == 0:
            cell.paragraphs[0].runs[0].font.bold = True

eda_img = os.path.join("A1_Breast_Cancer", "figures", "eda_class_and_feature_distribution.png")
if os.path.exists(eda_img):
    doc.add_picture(eda_img, width=Inches(5.0))
    p_cap = doc.add_paragraph("Figure 1: Target class distribution (left) and density separation of worst concave points across diagnoses (right).")
    p_cap.runs[0].font.size = Pt(7.5)
    p_cap.runs[0].font.italic = True
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

# 5. Methodology
add_heading("5. Methodology")
add_body("5.1 Learning Setting & Model Selection: Supervised binary classification. Five diverse models were chosen: (1) Logistic Regression as a calibrated linear baseline with L2 penalty, (2) SVM (RBF) to map nonlinear boundaries into Hilbert space, (3) Random Forest for bagged tree ensemble decision boundaries, (4) k-NN for distance-based instance retrieval, and (5) MLP for multi-layer neural representation.")
add_body("5.2 Data Split Approach: Stratified 80/20 train/test split with seed 42 (455 train, 114 test). Stratification preserves exact class prevalence. To prevent data leakage, StandardScaler is fitted strictly inside sklearn.pipeline.Pipeline on the training folds only.")
add_body("5.3 Parameter Settings: Systematic 5-fold Stratified Cross-Validation (GridSearchCV) on the training set optimizing ROC-AUC.")

t2 = doc.add_table(rows=6, cols=3)
t2.alignment = WD_TABLE_ALIGNMENT.CENTER
params_data = [
    ("Model", "Search Space", "Selected"),
    ("Log. Reg.", "C ∈ {10⁻³..10²}", "C = 1.0, L2"),
    ("SVM (RBF)", "C ∈ {0.1..100}, γ ∈ {scale, 0.01}", "C = 10.0, γ = 0.01"),
    ("Rand. Forest", "Trees ∈ {50, 100, 200}, Depth ∈ {None, 4, 6}", "Trees = 50, Depth = None"),
    ("k-NN", "k ∈ {3, 5, 7, 9, 11}, weights ∈ {u, d}", "k = 11, distance"),
    ("MLP (NN)", "Hidden ∈ {(50,), (100,)}, α ∈ {10⁻⁴, 10⁻³}", "Hidden = (100,), α = 10⁻⁴")
]
for i, (m, sp, sel) in enumerate(params_data):
    row = t2.rows[i]
    row.cells[0].text = m
    row.cells[1].text = sp
    row.cells[2].text = sel
    for cell in row.cells:
        cell.paragraphs[0].runs[0].font.size = Pt(8)
        if i == 0 or cell == row.cells[2]:
            cell.paragraphs[0].runs[0].font.bold = True

# 6. Results and Analysis
add_heading("6. Results and Analysis")
add_body("6.1 Test Set Performance: All models were evaluated once on the 114 held-out test instances. As detailed in Table 3, SVM (RBF) achieved the highest overall score with 98.25% accuracy, 100% precision, 95.24% recall, and 0.9756 F1 on malignant cases (ROC-AUC = 0.9960). Logistic Regression matched the identical 0.9960 ROC-AUC with 96.49% accuracy (3 FN, 1 FP).")

t3 = doc.add_table(rows=6, cols=7)
t3.alignment = WD_TABLE_ALIGNMENT.CENTER
results_data = [
    ("Model", "Acc.", "Prec.", "Rec.", "F1", "AUC", "CV AUC"),
    ("SVM (RBF)", "0.9825", "1.0000", "0.9524", "0.9756", "0.9960", "0.995 ± 0.005"),
    ("Rand. Forest", "0.9737", "1.0000", "0.9286", "0.9630", "0.9940", "0.989 ± 0.006"),
    ("Log. Reg.", "0.9649", "0.9750", "0.9286", "0.9512", "0.9960", "0.996 ± 0.005"),
    ("k-NN", "0.9474", "0.9737", "0.8810", "0.9250", "0.9823", "0.989 ± 0.011"),
    ("MLP (NN)", "0.9386", "0.9487", "0.8810", "0.9136", "0.9897", "0.976 ± 0.018")
]
for i, vals in enumerate(results_data):
    row = t3.rows[i]
    for j, val in enumerate(vals):
        row.cells[j].text = val
        cell_run = row.cells[j].paragraphs[0].runs[0]
        cell_run.font.size = Pt(8)
        if i == 0 or i == 1:
            cell_run.font.bold = True

roc_img = os.path.join("A1_Breast_Cancer", "figures", "model_roc_curves.png")
if os.path.exists(roc_img):
    doc.add_picture(roc_img, width=Inches(4.5))
    p_cap2 = doc.add_paragraph("Figure 2: Test-set ROC Curves comparison across models.")
    p_cap2.runs[0].font.size = Pt(7.5)
    p_cap2.runs[0].font.italic = True
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading("6.2 Clinical Analysis & Task Questions")
add_body("Q1. Best Model & Accuracy Limitation: SVM (RBF) is the best overall model (98.25% Acc, 0.9756 F1, 0.9960 ROC-AUC). Accuracy alone is misleading because a trivial baseline predicting all benign achieves 62.74% accuracy while fatally missing 100% of malignancies (Recall=0.0). In clinical triage, false alarms and missed malignancies have asymmetric costs.")
add_body("Q2. Effect of Decision Threshold Calibration: On Logistic Regression, moving the threshold from θ=0.50 to θ*=0.24 reduced False Negatives from 3 to 1, raising Malignant Recall from 92.86% to 97.62% (exceeding the ≥0.95 mandate). False Positives remained at 1, causing zero precision loss (net precision cost: -0.12%).")

thresh_img = os.path.join("A1_Breast_Cancer", "figures", "threshold_tuning_tradeoff.png")
if os.path.exists(thresh_img):
    doc.add_picture(thresh_img, width=Inches(5.0))
    p_cap3 = doc.add_paragraph("Figure 3: Threshold tuning curves (θ*=0.24) and calibrated confusion matrix.")
    p_cap3.runs[0].font.size = Pt(7.5)
    p_cap3.runs[0].font.italic = True
    p_cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_body("Q3. Feature Importance & Multicollinearity Ablation: Logistic regression coefficients and Random Forest Gini importances both identified worst concave points and worst texture as the top malignancy predictors. Ablation removing 6 collinear perimeter and area features (|r| > 0.98 with radius) produced identical performance (Acc=0.9649, AUC=0.9960), proving L2 regularization prevents collinear degradation.")

# 7. Conclusion
add_heading("7. Conclusion")
add_body("SVM (RBF) and Logistic Regression deliver highly reliable diagnostic detection on FNA data. Decision threshold calibration achieved 97.62% malignant recall without compromising diagnostic precision. Future work will evaluate multi-center hospital cohorts and conformal prediction intervals.")

# AI Disclosure
add_heading("AI Use Disclosure")
add_body("I used Google Antigravity / Gemini for structuring the Scikit-Learn pipeline code, plotting scripts, and formatting comparative tables. All code was run locally end-to-end, all numbers were verified directly against notebook outputs, and all methodology was verified by the student, who takes full responsibility for this work.")

# References
add_heading("References")
add_body("[1] W. N. Street et al., 'Nuclear feature extraction for breast tumor diagnosis,' in Proc. SPIE, vol. 1905, pp. 861-870, 1993.\n[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' JMLR, vol. 12, pp. 2825-2830, 2011.\n[3] Breast Cancer Wisconsin Dataset, UCI ML Repository, ID 17, 1995. https://archive.ics.uci.edu/dataset/17")

doc.save(DOCX_OUTPUT_PATH)
print(f"Generated Word document successfully at: {DOCX_OUTPUT_PATH}")
