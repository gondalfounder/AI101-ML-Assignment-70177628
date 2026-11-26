# AI-101: Machine Learning Assignment — Three Data Modalities

**Department of Intelligent Systems, The University of Lahore**  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Course Instructor:** Dr. Muhammad Awais (AI Architect)

---

## Student Identification & Attempted Tasks

| Field | Student Details |
| :--- | :--- |
| **Student Name** | [Student Name] |
| **Roll Number** | 70177628 |
| **Section** | B |
| **GitHub Repository** | `https://github.com/gondalfounder/AI101-ML-Assignment-70177628` |

### Tasks Attempted (One per Pool)

| Pool | Task ID | Task Description | Primary Metric | Notebook Link | Report Link |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pool A (Numerical)** | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | Recall (Malignant), F1, ROC-AUC | [A1_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/A1_notebook.ipynb) | [70177628_A1_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/report/70177628_A1_Report.pdf) |
| **Pool B (Mixed)** | **B1** | Detecting Fraudulent Job Postings (EMSCAD) | F1 (Fraud), PR-AUC | [B1_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177628_B1_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/B1_Fake_Job_Postings/report/70177628_B1_Report.pdf) |
| **Pool C (Seq2Seq)** | **C2** | Abstractive News Summarisation (BBC XSum) | ROUGE-1/2/L | *(In Progress)* | *(In Progress)* |

---

## Repository Structure

```text
AI101-ML-Assignment-70177628/
|-- README.md
|-- AI_DISCLOSURE.md
|-- requirements.txt
|-- .gitignore
|-- A1_Breast_Cancer/
|   |-- A1_notebook.ipynb          <- Fully executed notebook with all outputs saved
|   |-- metrics_summary.json       <- Exact metrics matching notebook and report
|   |-- data/
|   |   `-- README.md              <- Instructions on dataset access & licensing
|   |-- figures/                   <- All high-resolution figures
|   |   |-- eda_class_and_feature_distribution.png
|   |   |-- eda_correlation_heatmap.png
|   |   |-- model_roc_curves.png
|   |   |-- confusion_matrices_default.png
|   |   |-- threshold_tuning_tradeoff.png
|   |   `-- feature_importance_analysis.png
|   `-- report/
|       |-- 70177628_A1_Report.pdf  <- Exact 2-page IEEE double-column PDF report
|       `-- source/
|           |-- 70177628_A1_Report.tex <- LaTeX source (Overleaf ready)
|           `-- 70177628_A1_Report.docx <- Word (.docx) source
|-- B1_Fake_Job_Postings/
|   |-- B1_notebook.ipynb          <- Fully executed multimodal notebook with outputs
|   |-- metrics_summary.json       <- Exact metrics for benchmarks & ablation
|   |-- data/
|   |   `-- README.md              <- Instructions to download EMSCAD CSV
|   |-- figures/                   <- All high-resolution figures
|   |   |-- eda_missing_and_imbalance.png
|   |   |-- eda_fraud_by_category_and_logo.png
|   |   |-- eda_text_length_distribution.png
|   |   |-- pr_curves_comparison.png
|   |   |-- ablation_study_comparison.png
|   |   |-- confusion_matrices_b1.png
|   |   `-- top_indicative_features.png
|   `-- report/
|       |-- 70177628_B1_Report.pdf  <- Exact 2-page IEEE double-column PDF report
|       `-- source/
|           |-- 70177628_B1_Report.tex <- LaTeX source (Overleaf ready)
|           `-- 70177628_B1_Report.docx <- Word (.docx) source
`-- C2_News_Summarisation/         <- (Upcoming Pool C task)
```

---

## Reproduction & Environment Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Task A1 Pipeline
To re-run the entire experimental pipeline and verify metrics:
```bash
python run_a1_pipeline.py
```

To re-execute the Jupyter notebook end-to-end:
```bash
python build_and_execute_notebook.py
```

To re-compile the 2-page IEEE report:
```bash
python generate_report_pdf.py
python generate_report_docx.py
```

---

## Task A1 Summary Results (Held-Out Test Set, N=114)

| Model | Accuracy | Precision (Malignant) | Recall (Malignant) | F1 (Malignant) | ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **0.9825** | **1.0000** | **0.9524** | **0.9756** | **0.9960** | $0.995 \pm 0.005$ |
| **Random Forest** | 0.9737 | **1.0000** | 0.9286 | 0.9630 | 0.9940 | $0.989 \pm 0.006$ |
| **Logistic Regression** | 0.9649 | 0.9750 | 0.9286 | 0.9512 | **0.9960** | **$0.996 \pm 0.005$** |
| **k-NN** | 0.9474 | 0.9737 | 0.8810 | 0.9250 | 0.9823 | $0.989 \pm 0.011$ |
| **MLP (Neural Net)** | 0.9386 | 0.9487 | 0.8810 | 0.9136 | 0.9897 | $0.976 \pm 0.018$ |

### Key Clinical Findings (Task A1):
1. **Clinical Decision Threshold Calibration:** Shifting the threshold from $\theta = 0.50$ to $\theta^* = 0.24$ on Logistic Regression reduced False Negatives from 3 down to **1**, raising malignant recall from $92.86\%$ to **$97.62\%$** (comfortably satisfying the $\ge 0.95$ clinical mandate) with zero degradation in precision ($97.62\%$).
2. **Multicollinearity Ablation:** Removing 6 collinear geometric features (perimeters and areas across mean, worst, and SE, where $|r| > 0.98$) maintained identical test accuracy ($0.9649$) and ROC-AUC ($0.9960$), proving L2 weight decay prevents coefficient degradation and enables lower-dimensional clinical instrumentation.

---

## Task B1 Summary Results (Held-Out Test Set, N=2,682)

### 1. Multi-Model Benchmark (Validation-Calibrated Thresholds)
*Class Distribution: Real = 2,552 (95.15%), Fraud = 130 (4.85%)*

| Model | Optimal Threshold $\theta^*$ | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | **0.8336** | **0.9851** | **0.9787** | 0.7077 | 0.8214 | 0.9115 | 0.9917 |
| **Linear SVM (SGD)** | 0.8248 | 0.9840 | 0.8783 | 0.7769 | **0.8245** | 0.9119 | 0.9918 |
| **Logistic Regression** | 0.7592 | 0.9828 | 0.8443 | **0.7923** | 0.8175 | **0.9139** | **0.9925** |
| **Random Forest** | 0.6539 | 0.9739 | 0.7885 | 0.6308 | 0.7009 | 0.8006 | 0.9803 |

*Naive Majority Baseline ('Always Real'): Accuracy = 95.16%, Fraud Recall = 0.0%, F1 = 0.0.*

### 2. Mandatory Ablation Study (LightGBM on Test Split)

| Modality Feature Set | Optimal Threshold $\theta^*$ | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | PR-AUC | False Positives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured-Only** | 0.8565 | 0.9746 | 0.7818 | 0.6615 | 0.7167 | 0.8220 | 24 |
| **Text-Only** | 0.6177 | 0.9799 | 0.7879 | **0.8000** | 0.7939 | 0.8762 | 28 |
| **Combined (Both)** | **0.8336** | **0.9851** | **0.9787** | 0.7077 | **0.8214** | **0.9115** | **2** |

### Key Findings (Task B1):
1. **Multimodal Superiority:** Combining text with structured features boosted PR-AUC to **0.9115** (+3.53% over text-only, +8.95% over structured-only) and reduced False Positives from 28 down to just **2**, driving fraud precision to **97.87%**.
2. **Missingness as a Critical Signal:** Postings lacking a company profile showed a **17.74% fraud rate** (9.3x higher than when present), and postings lacking a logo showed a **15.93% fraud rate** (8x higher than when present), confirming missingness indicators are prime predictive biomarkers.

