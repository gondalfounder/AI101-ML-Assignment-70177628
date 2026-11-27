# AI-101: Machine Learning Assignment — Three Data Modalities

**Department of Intelligent Systems, The University of Lahore**  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Course Instructor:** Dr. Muhammad Awais (AI Architect)

---

## Student Identification & Attempted Tasks

| Field | Student Details |
| :--- | :--- |
| **Student Name** | Malik Muhammad Atif Iqbal |
| **Sap ID / Roll Number** | 70177628 |
| **Section** | B |
| **GitHub Repository** | `https://github.com/gondalfounder/AI101-ML-Assignment-70177628` |

### Tasks Attempted (One per Modality Pool)

| Pool | Task ID | Task Description | Primary Metric | Notebook Link | Report Link |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pool A (Numerical)** | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | Recall (Malignant), F1, ROC-AUC | [A1_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/A1_notebook.ipynb) | [70177628_A1_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/A1_Breast_Cancer/report/70177628_A1_Report.pdf) |
| **Pool B (Mixed)** | **B1** | Detecting Fraudulent Job Postings (EMSCAD) | F1 (Fraud), PR-AUC | [B1_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177628_B1_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/B1_Fake_Job_Postings/report/70177628_B1_Report.pdf) |
| **Pool C (Seq2Seq)** | **C2** | Abstractive News Summarisation (BBC XSum) | ROUGE-1, ROUGE-2, ROUGE-L | [C2_notebook.ipynb](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/C2_News_Summarisation/C2_notebook.ipynb) | [70177628_C2_Report.pdf](file:///c:/Users/PMYLS/Desktop/Projects/Ai%20Product%20Development%20Assignment/C2_News_Summarisation/report/70177628_C2_Report.pdf) |

---

## Executive Summary of Results Across All Three Pools

### 1. Task A1: Breast Cancer Diagnosis (Numerical Modality)
* **Dataset**: Breast Cancer Wisconsin (Diagnostic) — 569 samples, 30 continuous real-valued features.
* **Leakage-Free Pipeline**: Stratified 80/20 train/test split, `StandardScaler` fitted strictly within cross-validation folds.
* **Model Benchmark**: Evaluated 5 models (Logistic Regression, SVM RBF, Random Forest, k-NN, MLP).
* **Champion Model**: **SVM (RBF kernel)** achieved **98.25% Accuracy**, **0.9756 F1**, and **0.9960 ROC-AUC**.
* **Clinical Threshold Moving**: Calibrating decision threshold $\theta = 0.24$ yielded **Recall = 97.62%** on malignant diagnoses without penalizing precision.

### 2. Task B1: Fraudulent Job Postings Detection (Mixed Modality)
* **Dataset**: Real or Fake Job Postings (EMSCAD) — 17,880 postings (4.84% fraudulent imbalance).
* **Multimodal Architecture**: `ColumnTransformer` combining TF-IDF text features (12k n-grams) with categorical, metadata, and missingness indicators.
* **Champion Model**: **Tuned LightGBM** achieved **97.87% Precision**, **0.8214 F1**, and **0.9115 PR-AUC** at calibrated threshold $\theta^* = 0.8336$.
* **Mandatory Ablation Study**:
  * Structured-Only: F1 = 0.7167, PR-AUC = 0.8220 (24 False Positives)
  * Text-Only: F1 = 0.7939, PR-AUC = 0.8762 (28 False Positives)
  * **Combined Multimodal Fusion**: F1 = **0.8214**, PR-AUC = **0.9115** (slashed False Positives to only **2**!).

### 3. Task C2: Abstractive News Summarisation (Sequence-to-Sequence Modality)
* **Dataset**: BBC XSum (`EdinburghNLP/xsum`) — Extreme abstractive single-sentence summaries.
* **Subsampling**: Official 20,000 train, 1,000 val, 1,000 test subsets drawn with seed 42.
* **Abstractiveness Analysis**: Demonstrated that **83.2% of bigrams** in reference summaries are completely novel, explaining why extractive baselines fail.
* **Champion Model**: **Pretrained T5-Small Transformer** with beam search ($k=4$) and tri-gram blocking achieved:
  * **ROUGE-1 = 18.74%**, **ROUGE-2 = 2.49%**, **ROUGE-L = 13.09%**, and **0.0% repeated 3-grams**.
  * Decisively outperformed extractive Lead-1 (ROUGE-2 = 1.47%) and custom BiGRU Seq2Seq (ROUGE-2 = 0.69%).
* **Hallucination & Error Audit**: 75% of T5 summaries were factually faithful, with 15% extrinsic hallucinations due to parametric language model priors.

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
|   |-- figures/                   <- High-resolution publication figures
|   `-- report/
|       |-- 70177628_A1_Report.pdf  <- Strict 2-page IEEE double-column PDF report
|       `-- source/
|           |-- 70177628_A1_Report.tex <- LaTeX source
|           `-- 70177628_A1_Report.docx <- Word (.docx) source
|-- B1_Fake_Job_Postings/
|   |-- B1_notebook.ipynb          <- Fully executed multimodal notebook with outputs
|   |-- metrics_summary.json       <- Exact metrics for benchmarks & ablation
|   |-- data/
|   |   `-- README.md              <- Instructions to download EMSCAD CSV
|   |-- figures/                   <- High-resolution publication figures
|   `-- report/
|       |-- 70177628_B1_Report.pdf  <- Strict 2-page IEEE double-column PDF report
|       `-- source/
|           |-- 70177628_B1_Report.tex <- LaTeX source
|           `-- 70177628_B1_Report.docx <- Word (.docx) source
`-- C2_News_Summarisation/
    |-- C2_notebook.ipynb          <- Fully executed Seq2Seq notebook with outputs
    |-- metrics_summary.json       <- Exact metrics matching notebook and report
    |-- data/
    |   `-- README.md              <- Hugging Face XSum access instructions
    |-- figures/                   <- High-resolution publication figures
    `-- report/
        |-- 70177628_C2_Report.pdf  <- Strict 2-page IEEE double-column PDF report
        `-- source/
            |-- 70177628_C2_Report.tex <- LaTeX source
            `-- 70177628_C2_Report.docx <- Word (.docx) source
```

---

## Reproduction & Environment Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Execute Notebooks
Each task is self-contained within its respective Jupyter Notebook, pre-executed with all cell outputs, tables, and visualization figures saved:
* **Task A1 (Numerical)**:
  ```bash
  jupyter notebook A1_Breast_Cancer/A1_notebook.ipynb
  ```
* **Task B1 (Mixed)**:
  ```bash
  jupyter notebook B1_Fake_Job_Postings/B1_notebook.ipynb
  ```
* **Task C2 (Seq2Seq)**:
  ```bash
  jupyter notebook C2_News_Summarisation/C2_notebook.ipynb
  ```

All notebooks can be executed sequentially from top to bottom in Jupyter Lab, Jupyter Notebook, VS Code, or Google Colab.

---

## Final Submission Checklist

- [x] One task completed from each of the three pools (A1, B1, C2).
- [x] Three fully executed Jupyter Notebooks with all outputs persisted (`A1_notebook.ipynb`, `B1_notebook.ipynb`, `C2_notebook.ipynb`).
- [x] Three strict **2-page double-column IEEE reports** in PDF format (`70177628_A1_Report.pdf`, `70177628_B1_Report.pdf`, `70177628_C2_Report.pdf`).
- [x] Full LaTeX source files (`.tex`) and Word files (`.docx`) provided for all three reports.
- [x] Exact numerical consistency: Every single number in reports strictly matches executed notebooks and `metrics_summary.json`.
- [x] More than 5 meaningful, atomic Git commits per task on `main` branch.
- [x] Complete `AI_DISCLOSURE.md` statement complying with course regulations.
- [x] Git release tag: `submission`.
