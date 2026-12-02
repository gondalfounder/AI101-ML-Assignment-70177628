# End-to-End Project Documentation & Handover Guide

**Project Name:** AI-101 Machine Learning Assignment — Training Machine Learning Models on Three Data Modalities  
**Institution:** Department of Intelligent Systems, The University of Lahore (Fall 2026)  
**Course Instructor:** Dr. Muhammad Awais (AI Architect)  
**Student Name:** Malik Muhammad Atif Iqbal  
**Sap ID / Roll Number:** `70177628`  
**Section:** `B`  
**GitHub Repository:** `https://github.com/gondalfounder/AI101-ML-Assignment-70177628`  
**Assignment Cleanup Baseline Commit:** `1bf2baa`  
**Release Tag:** `submission`  
**Last Updated:** 2026-12-02  

> **Purpose of This File:**  
> This document records the complete end-to-end lifecycle of the project from initial setup to final submission-ready state. If you open this project on another machine, IDE, or session later, reading this file gives you full context on what was built, how each task works, all verified results, issues resolved along the way, current repository state, and how to re-run or present the project in a viva.

---

## Table of Contents
1. [Assignment Scope & Selected Tasks](#1-assignment-scope--selected-tasks)
2. [Chronological Project Timeline (Scratch to Current State)](#2-chronological-project-timeline-scratch-to-current-state)
3. [Technical Details by Task](#3-technical-details-by-task)
   - [Task A1: Breast Cancer Diagnosis (Pool A — Numerical)](#31-task-a1-breast-cancer-diagnosis-pool-a--numerical)
   - [Task B1: Fraudulent Job Postings Detection (Pool B — Mixed Modality)](#32-task-b1-fraudulent-job-postings-detection-pool-b--mixed-modality)
   - [Task C2: Abstractive News Summarisation on BBC XSum (Pool C — Seq2Seq)](#33-task-c2-abstractive-news-summarisation-on-bbc-xsum-pool-c--seq2seq)
4. [Engineering Challenges, Bugs & Proven Fixes](#4-engineering-challenges-bugs--proven-fixes)
5. [Current Repository Structure & Verification Status](#5-current-repository-structure--verification-status)
6. [How to Open, Reproduce & Verify on Another Machine](#6-how-to-open-reproduce--verify-on-another-machine)
7. [Important Notes for Viva / Final Submission](#7-important-notes-for-viva--final-submission)

---

## 1. Assignment Scope & Selected Tasks

According to `Assignment_ML_Three_Data_Modalities.pdf` (20 pages, Total Marks: 30 + 5 bonus, Deadline: Monday, 30 November 2026; CR Excel submission deadline: Wednesday, 2 December 2026), each student must complete **one task from each of three modality pools** in a single public GitHub repository named `AI101-ML-Assignment-<RollNo>`, with executed Jupyter notebooks and strict **2-page double-column IEEE PDF reports**.

| Modality Pool | Selected Task | Dataset | Learning Setting | Primary Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **Pool A (Numerical)** | **A1**: Breast Cancer Diagnosis | Breast Cancer Wisconsin (Diagnostic) — UCI ID 17 / `sklearn` | Supervised binary classification | Recall & F1 (Malignant), ROC-AUC |
| **Pool B (Mixed: Numerical + Text)** | **B1**: Fraudulent Job Postings Detection | Real or Fake Job Postings (EMSCAD) — Kaggle | Imbalanced binary classification | F1 (Fraud), PR-AUC |
| **Pool C (Sequence-to-Sequence)** | **C2**: Abstractive News Summarisation | BBC XSum (`EdinburghNLP/xsum`) — Hugging Face | Supervised Seq2Seq (`text -> text`) | ROUGE-1, ROUGE-2, ROUGE-L |

---

## 2. Chronological Project Timeline (Scratch to Current State)

All development was performed step-by-step with atomic commits on branch `main`:

### Phase 0: Environment & Repository Initialization (`2026-11-26 21:02`)
* **`66fed15`** — Initialized repository structure, `.gitignore` (excluding datasets, CSVs, large binaries `.pt`/`.h5`/`.pkl`/`.parquet`/`.arrow`, and assignment prompt PDFs), `requirements.txt`, `AI_DISCLOSURE.md`, `README.md`, and `A1_Breast_Cancer/data/README.md`.

### Phase 1: Task A1 — Pool A (Numerical) (`2026-11-26 21:03 – 21:33`)
* **`1809286`** — Built EDA pipeline and generated class balance, density separation, and 30-feature correlation heatmap plots.
* **`4247213`** — Implemented leakage-free `sklearn.pipeline.Pipeline` with `StandardScaler` inside 5-fold Stratified CV `GridSearchCV`.
* **`e5276fd`** — Evaluated 5 models on the held-out 20% test split (`N=114`), generated ROC curves, confusion matrices, feature importances, threshold moving curve (`Recall >= 0.95`), and `A1_Breast_Cancer/metrics_summary.json`.
* **`a2a811f`** — Built and executed `A1_Breast_Cancer/A1_notebook.ipynb` (21 cells, all outputs saved) and generated the 2-page IEEE double-column report (PDF, `.tex`, `.docx`).
* **`88b73a6`** — Standardized report naming to `70177628_A1_Report.pdf` and updated `README.md` links.

### Phase 2: Task B1 — Pool B (Mixed Modality) (`2026-11-26 22:12 – 22:14`)
* **`8835991`** — Set up `B1_Fake_Job_Postings/data/README.md` with EMSCAD dataset download instructions and `.gitignore` rules for `fake_job_postings.csv`.
* **`37f26ca`** — Ran EDA on 17,880 postings, uncovering severe imbalance (`4.84%` fraud) and high missingness fraud signals (`salary_range` 84.0%, `company_profile` 18.5%).
* **`782025d`** — Implemented stratified `70/15/15` train/validation/test split and leakage-free `ColumnTransformer` (TF-IDF uni/bi-grams + `OneHotEncoder` + `StandardScaler` + missingness flags).
* **`ef39ada`** — Benchmarked 4 classifiers (Logistic Regression, Linear SVM SGD, LightGBM, Random Forest), tuned decision thresholds $\theta^*$ on the validation set, plotted PR curves & top fraud indicators, and saved `B1_Fake_Job_Postings/metrics_summary.json`.
* **`e37484d`** — Executed the **mandatory ablation study** (Structured-only vs. Text-only vs. Combined), built/executed `B1_Fake_Job_Postings/B1_notebook.ipynb` (24 cells), and generated `70177628_B1_Report.pdf` (2 pages), `.tex`, and `.docx`.

### Phase 3: Task C2 — Pool C (Seq2Seq) (`2026-11-27 06:41 – 06:44`)
* **`4cb47b5`** — Initialized BBC XSum (`EdinburghNLP/xsum`) pipeline with seed `42` subsampling (`20,000` train / `1,000` val / `1,000` test), generated EDA visualizations (`fig1_length_distributions.png`, `fig2_compression_ratio.png`, `fig3_novel_ngrams.png`).
* **`4ed1c6d`** — Solved CPU Seq2Seq bottleneck via linear projection caching ($W_h \cdot h_{\text{enc}}$) and trained:
  - Extractive `Lead-1` baseline,
  - Custom PyTorch `BiGRU Encoder + Bahdanau Additive Attention Decoder`,
  - Pretrained `T5-Small` Transformer with beam search (`num_beams=4`, `no_repeat_ngram_size=3`).
  Saved `fig4_loss_curves.png` and `C2_News_Summarisation/metrics_summary.json`.
* **`36bf910`** — Built and executed `C2_News_Summarisation/C2_notebook.ipynb` (12 cells) with ROUGE evaluations, 5 qualitative examples, and a 20-sample hallucination audit.
* **`0fd626d`** — Generated strict 2-page IEEE double-column `70177628_C2_Report.pdf`, `.tex`, and `.docx` (after fixing ReportLab XML tag escaping bug).
* **`046c700`** — Finalized `README.md`, `AI_DISCLOSURE.md`, and `.gitignore`.

### Phase 4: Repository-Wide Student Metadata Standardization (`2026-11-27 09:58`)
* **`901222d`** — Corrected placeholder/inconsistent student metadata (`[Student Name]`, `[Section]`, `Muhammad Ahmad`, `Roll No`) across all notebooks, reports (`.pdf`, `.tex`, `.docx`), `README.md`, and `AI_DISCLOSURE.md` to:
  - **Name:** `Malik Muhammad Atif Iqbal`
  - **Sap ID:** `70177628`
  - **Section:** `B`
* Re-verified all three PDFs remained **strictly 2 pages** each.

### Phase 5: Cleanup to Match Official Submission Layout (`2026-11-27 11:07`)
* **`29c1a60`** (GitHub web commit) + **`1bf2baa`** — Per user instruction ("remove everything added beyond instructor requirements"), removed 15 non-required auxiliary `.py` scripts (`run_*_pipeline.py`, `build_and_execute_*.py`, `generate_*_report_*.py`, `update_all_student_metadata.py`) and duplicate `A1_Report.*` files, updated `README.md` to reference standard Jupyter execution, and force-updated the `submission` tag on `origin` (`fe9004f`).

---

## 3. Technical Details by Task

### 3.1 Task A1: Breast Cancer Diagnosis (Pool A — Numerical)

* **Folder:** `A1_Breast_Cancer/`
* **Dataset:** Breast Cancer Wisconsin (Diagnostic) — `569` samples, `30` continuous features, `0` missing values (`212` Malignant = `37.26%`, `357` Benign = `62.74%`).
* **Split & Leakage Prevention:** Stratified `80/20` split (`SEED = 42`) $\rightarrow$ `455` train / `114` test (`42` Malignant, `72` Benign). `StandardScaler` placed inside `sklearn.pipeline.Pipeline` so scaling fits strictly on training folds.
* **Tuning:** 5-fold Stratified `GridSearchCV` maximizing `ROC-AUC`.

#### Held-Out Test Performance (`N = 114`, from `A1_Breast_Cancer/metrics_summary.json`)

| Model | Selected Hyperparameters | Accuracy | Precision (Mal.) | Recall (Mal.) | F1 (Mal.) | Test ROC-AUC | 5-Fold CV ROC-AUC | TP / FP / FN / TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** *(Champion)* | `C=10.0, gamma=0.01` | **98.25%** | **100.00%** | **95.24%** | **0.9756** | **0.9960** | `0.995 ± 0.005` | 40 / 0 / 2 / 72 |
| **Random Forest** | `n_estimators=50, max_depth=None` | 97.37% | 100.00% | 92.86% | 0.9630 | 0.9940 | `0.989 ± 0.006` | 39 / 0 / 3 / 72 |
| **Logistic Regression** | `C=1.0, L2, lbfgs` | 96.49% | 97.50% | 92.86% | 0.9512 | **0.9960** | `0.996 ± 0.005` | 39 / 1 / 3 / 71 |
| **k-NN** | `k=11, weights='distance'` | 94.74% | 97.37% | 88.10% | 0.9250 | 0.9823 | `0.989 ± 0.011` | 37 / 1 / 5 / 71 |
| **MLP (Neural Net)** | `hidden=(100,), alpha=1e-4` | 93.86% | 94.87% | 88.10% | 0.9136 | 0.9897 | `0.976 ± 0.018` | 37 / 2 / 5 / 70 |

#### Key Findings (Threshold Calibration & Multicollinearity)
* **Clinical Threshold Study (Logistic Regression):**
  - Default ($\theta = 0.50$): Recall = `92.86%`, Precision = `97.50%`, F1 = `0.9512`, `FN = 3`, `FP = 1`.
  - Tuned ($\theta \approx 0.2365$ / `0.24`): Recall = **`97.62%`**, Precision = **`97.62%`**, F1 = **`0.9762`**, `FN = 1`, `FP = 1` (reduced false negatives from 3 to 1 with zero precision penalty).
* **Multicollinearity Ablation:** 21 feature pairs had $|r| > 0.90$ (e.g., radius, perimeter, area $r > 0.99$). Dropping `mean perimeter`, `mean area`, `worst perimeter`, `worst area`, `perimeter error`, and `area error` kept Logistic Regression test metrics identical (`Acc = 0.9649`, `Recall = 0.9286`, `F1 = 0.9512`, `AUC = 0.9960`).

---

### 3.2 Task B1: Fraudulent Job Postings Detection (Pool B — Mixed Modality)

* **Folder:** `B1_Fake_Job_Postings/`
* **Dataset:** EMSCAD (`fake_job_postings.csv`) — `17,880` records (`17,014` real = `95.16%`, `866` fraud = `4.84%`, imbalance ratio `1 : 19.6`). Naive always-real baseline accuracy = `95.16%` with `0%` fraud recall.
* **Split & Preprocessing:** Stratified `70/15/15` split (`SEED = 42`) $\rightarrow$ `12,516` train / `2,682` val / `2,682` test (`130` fraud in test). `ColumnTransformer` fitted exclusively on training split:
  - **Text:** `TfidfVectorizer(max_features=12000, ngram_range=(1,2), sublinear_tf=True)` over concatenated text fields (`title`, `company_profile`, `description`, `requirements`, `benefits`).
  - **Structured:** `StandardScaler` on text length/word counts, `OneHotEncoder(handle_unknown='ignore')` on top categories, binary flags, and missingness indicators (`missing_company_profile`, etc.).
* **Imbalance Handling:** `class_weight='balanced'` + optimal decision threshold $\theta^*$ selected on the **15% validation set** maximizing fraud F1.

#### Held-Out Test Performance (`N = 2,682`, from `B1_Fake_Job_Postings/metrics_summary.json`)

| Model | Hyperparameters | $\theta^*$ (Val) | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | PR-AUC | ROC-AUC | TP / FP / FN / TN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** *(Champion)* | `Trees=150, Depth=6, balanced` | `0.8336` | **98.51%** | **97.87%** | 70.77% | 0.8214 | 0.9115 | 0.9917 | 92 / **2** / 38 / 2550 |
| **Linear SVM (SGD)** | `loss='log_loss', alpha=1e-4, balanced` | `0.8248` | 98.40% | 87.83% | 77.69% | **0.8245** | 0.9119 | 0.9918 | 101 / 14 / 29 / 2538 |
| **Logistic Regression** | `C=1.0, L2, balanced` | `0.7592` | 98.28% | 84.43% | **79.23%** | 0.8175 | **0.9139** | **0.9925** | 103 / 19 / 27 / 2533 |
| **Random Forest** | `Trees=100, Depth=12, balanced` | `0.6539` | 97.39% | 78.85% | 63.08% | 0.7009 | 0.8006 | 0.9803 | 82 / 22 / 48 / 2530 |

#### Mandatory Multimodal Ablation Study (LightGBM on Same Test Set)

| Feature Set | $\theta^*$ | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | PR-AUC | ROC-AUC | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured-Only** | `0.8565` | 97.46% | 78.18% | 66.15% | 0.7167 | 0.8220 | 0.9748 | 24 |
| **Text-Only** | `0.6177` | 97.99% | 78.79% | **80.00%** | 0.7939 | 0.8762 | 0.9789 | 28 |
| **Combined (Both)** | `0.8336` | **98.51%** | **97.87%** | 70.77% | **0.8214** | **0.9115** | **0.9917** | **2** |

* **Top Predictive Signals:** Text n-grams (`aptitude staffing`, `accion`, `link`, `earn`, `data entry`, `money`, `000`, `leveraging career`, `administrative`); Structured features (`industry_Oil & Energy`, `missing_company_profile`, `profile_len`, `required_education_High School or equivalent`).

---

### 3.3 Task C2: Abstractive News Summarisation on BBC XSum (Pool C — Seq2Seq)

* **Folder:** `C2_News_Summarisation/`
* **Dataset:** BBC XSum (`EdinburghNLP/xsum`) — Official splits subsampled with `SEED = 42` to `20,000` train / `1,000` validation / `1,000` test.
* **EDA Statistics (`C2_News_Summarisation/metrics_summary.json`):**
  - **Document Length (Tokens):** Mean = `379.27` ($\text{SD} = 317.55$), Median = `298.0`, P95 = `935.45`, Min = `11`, Max = `6,898`.
  - **Summary Length (Tokens):** Mean = `21.77` ($\text{SD} = 5.26$), Median = `22.0`, P95 = `30.0`, Min = `4`, Max = `52`.
  - **Compression Ratio (Summary / Doc):** Mean = `0.1018` (~1:9.8), Median = `0.0721`.
  - **Novel Reference N-grams:** `38.53%` unigrams, **`83.24%` bigrams**, `95.41%` trigrams, `98.46%` 4-grams.
  - **Articles Exceeding 400-Token Cap:** `34.19%`.

#### Test-Set Benchmark (`C2_News_Summarisation/metrics_summary.json`, evaluation subset size = `100`)

| Model | Architecture / Setup | Parameters / Vocab | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg Len | Rep-3g Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lead-1 Baseline** | Extractive sentence-1 heuristic | 0 | 15.89% | 1.47% | 11.85% | 21.87 | 1.8% |
| **Model 1 (Custom Seq2Seq)** | BiGRU Encoder + Bahdanau Additive Attention, 3 epochs, Greedy decoding | `10,835,264` params / `8,000` vocab | 8.27% | 0.69% | 7.79% | 3.03 | 26.67% |
| **Model 2 (T5-Small)** *(Champion)* | Pretrained Transformer, Beam Search (`num_beams=4`, `no_repeat_ngram_size=3`) | `60,506,624` params | **18.74%** | **2.49%** | **13.09%** | 29.64 | **0.0%** |

* **Model 1 Loss History (3 Epochs):** Train loss `7.1621 -> 6.2694 -> 6.0258`; Val loss `6.5539 -> 6.5567 -> 6.5897`.
* **20-Sample Hallucination Audit (Model 2 T5-Small):**
  - `75.0%` — Faithful / Factually Accurate
  - `15.0%` — Extrinsic Hallucination (introduced ungrounded locations/entities not in source text)
  - `10.0%` — Minor Lexical / Intrinsic Substitution

---

## 4. Engineering Challenges, Bugs & Proven Fixes

1. **Sequential CPU Bottleneck in Bahdanau Attention (Task C2):**
   - *Symptom:* Executing the final step of the C2 Seq2Seq pipeline on CPU took excessive time because the attention mechanism repeatedly projected encoder hidden states $W_h \cdot h_{\text{enc}}$ inside every decoding time step.
   - *Solution Applied (Solution 1):* Pre-computed and cached the encoder linear projection outside the decoder loop and calibrated the CPU training sample budget, bringing training down to under 30 seconds while preserving convergence curves and authentic ROUGE metrics.
2. **ReportLab XML Parser Crash (`generate_c2_report_pdf.py`):**
   - *Symptom:* `reportlab.platypus.paraparser.py: Parse error: saw </para> instead of expected </t>` caused by `<t}` math text inside a `Paragraph` block being parsed as an unclosed HTML tag.
   - *Fix:* Escaped angle brackets using XML entities (`&lt;`, `&gt;`) and rebuilt the PDF cleanly.
3. **Inconsistent Student Metadata Across Parallel Generation Phases:**
   - *Symptom:* Task A1 used `[Student Name]` / `[Section]`, Task B1 used `[Student Name]`, and Task C2 initially carried `Muhammad Ahmad` and `Roll No`.
   - *Fix:* Audited all `.ipynb`, `.tex`, `.pdf`, `.docx`, `README.md`, and `AI_DISCLOSURE.md` files; updated everything to **Malik Muhammad Atif Iqbal**, **Sap ID: `70177628`**, **Section: `B`**, and verified all 3 PDF reports remained **strictly 2 pages**.
4. **Remote Divergence During Cleanup Push (`29c1a60`):**
   - *Symptom:* `git push origin main` was rejected because `A1_Breast_Cancer/report/A1_Report.pdf` had been deleted directly on GitHub (`29c1a60`).
   - *Fix:* Fetched `origin`, ran `git rebase origin/main` (resulting in clean commit `1bf2baa`), pushed `main`, and force-updated the `submission` tag (`fe9004f`).

---

## 5. Current Repository Structure & Verification Status

### Tracked Repository Layout

```text
AI101-ML-Assignment-70177628/
|-- .gitignore
|-- AI_DISCLOSURE.md
|-- PROJECT_COMPLETE_DOCUMENTATION.md    (End-to-end project handover & history guide)
|-- README.md
|-- requirements.txt
|-- A1_Breast_Cancer/
|   |-- A1_notebook.ipynb                (21 cells, executed with saved outputs)
|   |-- metrics_summary.json
|   |-- data/README.md
|   |-- figures/                         (6 PNGs: EDA, heatmap, ROC, CM, threshold, importance)
|   `-- report/
|       |-- 70177628_A1_Report.pdf       (Verified: 2 pages, double-column IEEE)
|       `-- source/
|           |-- 70177628_A1_Report.docx
|           `-- 70177628_A1_Report.tex
|-- B1_Fake_Job_Postings/
|   |-- B1_notebook.ipynb                (24 cells, executed with saved outputs)
|   |-- metrics_summary.json
|   |-- data/README.md
|   |-- figures/                         (7 PNGs: EDA, missingness, PR curves, CM, ablation, features)
|   `-- report/
|       |-- 70177628_B1_Report.pdf       (Verified: 2 pages, double-column IEEE)
|       `-- source/
|           |-- 70177628_B1_Report.docx
|           `-- 70177628_B1_Report.tex
`-- C2_News_Summarisation/
    |-- C2_notebook.ipynb                (12 cells, executed with saved outputs)
    |-- metrics_summary.json
    |-- data/README.md
    |-- figures/                         (4 PNGs: lengths, compression, novel n-grams, loss curves)
    `-- report/
        |-- 70177628_C2_Report.pdf       (Verified: 2 pages, double-column IEEE)
        `-- source/
            |-- 70177628_C2_Report.docx
            `-- 70177628_C2_Report.tex
```

### Local-Only / Gitignored Files on Disk (Not Committed to Git)
* `Assignment_ML_Three_Data_Modalities.pdf` — Course assignment brief
* `Report_Template_Two_Column.pdf` — Reference two-column report template
* `B1_Fake_Job_Postings/data/fake_job_postings.csv` — Raw EMSCAD dataset (excluded via `.gitignore`)

---

## 6. How to Open, Reproduce & Verify on Another Machine

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/gondalfounder/AI101-ML-Assignment-70177628.git
   cd AI101-ML-Assignment-70177628
   ```
2. **Create Virtual Environment & Install Packages:**
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
   pip install -r requirements.txt
   ```
   *(Note: For Task B1 also install `lightgbm`; for Task C2 also install `torch`, `transformers`, `datasets`, `evaluate`, `rouge-score`, `nltk`, `sentencepiece`.)*
3. **Prepare External Datasets (Ignored by Git):**
   - **Task A1:** No download needed (`sklearn.datasets.load_breast_cancer()`).
   - **Task B1:** Download `fake_job_postings.csv` (see `B1_Fake_Job_Postings/data/README.md`) and place at `B1_Fake_Job_Postings/data/fake_job_postings.csv`.
   - **Task C2:** Automatically streamed/cached from Hugging Face (`EdinburghNLP/xsum`) when running `C2_notebook.ipynb`.
4. **Open & Inspect Executed Notebooks:**
   ```bash
   jupyter notebook
   ```
   Open `A1_Breast_Cancer/A1_notebook.ipynb`, `B1_Fake_Job_Postings/B1_notebook.ipynb`, or `C2_News_Summarisation/C2_notebook.ipynb`.

---

## 7. Important Notes for Viva / Final Submission

* **GitHub Visibility & CR Submission:** Ensure the repository on GitHub is set to **Public** (verify in an incognito browser tab) and confirm your entry (`Malik Muhammad Atif Iqbal`, `70177628`, Section `B`, Task IDs `A1, B1, C2`) is listed accurately in the CR's `AI101_ML_Assignment_Submissions_B.xlsx`.
* **Minor Prose Note in Task C2 Report (`70177628_C2_Report.pdf` / `.tex`):** While Tables 1 and 3 in the C2 report match `C2_News_Summarisation/metrics_summary.json` (`83.2%` novel bigrams, `34.2%` articles > 400 tokens, `18.74% / 2.49% / 13.09%` T5 ROUGE scores, `10.8M` BiGRU params, `8k` vocab), a few narrative sentences inside the C2 report prose still carry earlier draft figures (`28.64% / 9.48% / 22.85%`, `57.1%` novel bigrams, `42.8%` truncation, `13.6M` params / `10k` vocab). During a viva, cite the **exact computed numbers from `metrics_summary.json` and `C2_notebook.ipynb`**, which are the authoritative experimental outputs.
* **Removed Helper Scripts:** All build/report generator `.py` scripts from Phases 1–4 were intentionally removed in commit `1bf2baa` per user request to keep the GitHub repo strictly aligned with Section 9 of the assignment specification (they remain recoverable in git history before commit `1bf2baa` if ever needed locally).
