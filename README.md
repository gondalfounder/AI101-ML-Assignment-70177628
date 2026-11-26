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
| **Section** | [Section] |
| **GitHub Repository** | `https://github.com/gondalfounder/AI101-ML-Assignment-70177628` |

### Tasks Attempted (One per Pool)

| Pool | Task ID | Task Description | Primary Metric | Notebook Link | Report Link |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pool A (Numerical)** | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | Recall (Malignant), F1, ROC-AUC | [A1_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/A1_notebook.ipynb) | [70177628_A1_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/report/70177628_A1_Report.pdf) |
| **Pool B (Mixed)** | **B1** | Detecting Fraudulent Job Postings | F1 (Fraud), PR-AUC | *(In Progress)* | *(In Progress)* |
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
|-- B1_Fake_Job_Postings/          <- (Upcoming Pool B task)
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
