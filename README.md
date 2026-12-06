# AI-101: Machine Learning Assignment — All 9 Tasks Across Three Data Modalities

**Department of Intelligent Systems, The University of Lahore**  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Course Instructor:** Dr. Muhammad Awais (AI Architect)

---

## Student Identification & Task Designation

| Field | Student Details |
| :--- | :--- |
| **Student Name** | Malik Muhammad Atif Iqbal |
| **Sap ID / Roll Number** | `70177628` |
| **Section** | `B` |
| **GitHub Repository** | `https://github.com/gondalfounder/AI101-ML-Assignment-70177628` |
| **Submission Scope** | **3 Graded Tasks (`A1`, `B1`, `C2`) + All 6 Bonus Tasks (`A2`, `A3`, `B2`, `B3`, `C1`, `C3`) = 9/9 Complete** |

---

### Graded Tasks (One per Modality Pool — 30 Marks)

| Pool | Task ID | Task Description | Primary Metric | Notebook | 2-Page Report |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pool A (Numerical)** | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | Recall (Malignant), F1, ROC-AUC | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [70177628_A1_Report.pdf](A1_Breast_Cancer/report/70177628_A1_Report.pdf) |
| **Pool B (Mixed)** | **B1** | Detecting Fraudulent Job Postings (EMSCAD) | F1 (Fraud), PR-AUC | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177628_B1_Report.pdf](B1_Fake_Job_Postings/report/70177628_B1_Report.pdf) |
| **Pool C (Seq2Seq)** | **C2** | Abstractive News Summarisation (BBC XSum) | ROUGE-1, ROUGE-2, ROUGE-L | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [70177628_C2_Report.pdf](C2_News_Summarisation/report/70177628_C2_Report.pdf) |

### Bonus Tasks (Remaining 6 Tasks — +5 Bonus Marks)

| Pool | Task ID | Task Description | Primary Metric | Notebook | 2-Page Report |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pool A (Numerical)** | **A2** | Predicting Concrete Compressive Strength (UCI ID 165) | RMSE, MAE, R² | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70177628_A2_Report.pdf](A2_Concrete_Strength/report/70177628_A2_Report.pdf) |
| **Pool A (Numerical)** | **A3** | Dry Bean Variety Recognition (UCI ID 602, 7 Classes) | Macro-F1 | [A3_notebook.ipynb](A3_Dry_Bean_Varieties/A3_notebook.ipynb) | [70177628_A3_Report.pdf](A3_Dry_Bean_Varieties/report/70177628_A3_Report.pdf) |
| **Pool B (Mixed)** | **B2** | Predicting Wine Critic Scores (WineEnthusiast 130k) | MAE, RMSE, R² | [B2_notebook.ipynb](B2_Wine_Review_Scores/B2_notebook.ipynb) | [70177628_B2_Report.pdf](B2_Wine_Review_Scores/report/70177628_B2_Report.pdf) |
| **Pool B (Mixed)** | **B3** | Predicting Star Ratings of Clothing Reviews (5-Class & 3-Class) | Macro-F1, Ordinal MAE | [B3_notebook.ipynb](B3_Clothing_Review_Ratings/B3_notebook.ipynb) | [70177628_B3_Report.pdf](B3_Clothing_Review_Ratings/report/70177628_B3_Report.pdf) |
| **Pool C (Seq2Seq)** | **C1** | English→Urdu Neural Machine Translation (OPUS-100 `en-ur`) | sacreBLEU, chrF | [C1_notebook.ipynb](C1_English_Urdu_NMT/C1_notebook.ipynb) | [70177628_C1_Report.pdf](C1_English_Urdu_NMT/report/70177628_C1_Report.pdf) |
| **Pool C (Seq2Seq)** | **C3** | Image Captioning with CNN Encoder & LSTM Decoder (Flickr8k) | Corpus BLEU-1..4 | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70177628_C3_Report.pdf](C3_Image_Captioning/report/70177628_C3_Report.pdf) |

---

## Executive Summary of Results Across All Nine Tasks

### Pool A — Numerical Modality
* **Task A1 (Breast Cancer Diagnosis):** 569 samples × 30 numeric features. **SVM (RBF)** achieved **98.25% Accuracy**, **0.9756 F1**, and **0.9960 ROC-AUC**; threshold calibration ($\theta = 0.24$) raised malignant Recall to **97.62%**.
* **Task A2 (Concrete Compressive Strength):** 1,030 samples × 8 numeric inputs (`+2` engineered: `Water/Cement`, `log(Age)`). **Gradient Boosting** achieved **4.251 MPa RMSE**, **2.818 MPa MAE**, and **$R^2 = 0.9299$**, cutting RMSE by 56.6% over the raw linear baseline (`9.796 MPa`); domain feature engineering improved Linear Regression by `-3.23 MPa`.
* **Task A3 (Dry Bean Variety Recognition):** 13,611 samples × 16 features across 7 imbalanced cultivars. **Unweighted SVM (RBF)** reached **0.9368 Macro-F1** (**92.65% Accuracy**); `DERMASON` vs. `SIRA` accounted for 71 errors while `BOMBAY` scored `1.0000` F1; **8 PCA components** retained **100.0%** of full-feature Macro-F1.

### Pool B — Mixed Modality (Numerical + Text)
* **Task B1 (Fraudulent Job Postings):** 17,880 postings (`4.84%` fraud). **Tuned LightGBM** on multimodal `ColumnTransformer` achieved **97.87% Precision**, **0.8214 F1**, and **0.9115 PR-AUC** (only **2** False Positives vs. 28 Text-Only / 24 Structured-Only).
* **Task B2 (Wine Critic Scores):** Removed `10,016` duplicate reviews before splitting (`119,955` unique reviews). **Ridge Regression ($\alpha=2.0$)** achieved **1.1611 MAE**, **1.4825 RMSE**, and **$R^2 = 0.7707$**, lifting $R^2$ by `+0.2289` over Metadata-Only (`0.5418`) and exposing tail regression-to-the-mean (`95–100` MAE `1.961` vs. `85–89` MAE `1.020`).
* **Task B3 (Clothing Review Ratings):** `22,641` cleaned reviews (`Recommended IND` strictly excluded). **Balanced Logistic Regression** achieved **0.4966 Macro-F1** (`+0.0628` over unweighted) and **0.4445 Ordinal MAE** on 5 stars, while **3-class re-framing** (`Negative/Neutral/Positive`) reached **0.6438 Macro-F1** and **81.51% Accuracy**.

### Pool C — Sequence-to-Sequence Modality
* **Task C1 (English→Urdu NMT):** Filtered 753,913 OPUS-100 pairs down to 431,215 clean pairs (`50k` train / `2k` val / `2k` test) with 8k SentencePiece BPE (`0.39%`/`1.26%` OOV). Pretrained **MarianMT** (`opus-mt-en-ur`) achieved **26.58 sacreBLEU / 44.09 chrF**, vs. **1.39 BLEU / 12.92 chrF** for a 4-epoch from-scratch BiGRU + Luong Attention model (where beam search $k=4$ improved BLEU across `1–15` token sentences).
* **Task C2 (Abstractive News Summarisation):** BBC XSum (`20k / 1k / 1k`, `83.2%` novel bigrams). **Pretrained T5-Small** (`num_beams=4`, `no_repeat_ngram_size=3`) reached **18.74% ROUGE-1**, **2.49% ROUGE-2**, **13.09% ROUGE-L**, and **0.0% repeated 3-grams**, outperforming Lead-1 (`1.47%` ROUGE-2) and custom BiGRU (`0.69%` ROUGE-2).
* **Task C3 (Image Captioning):** Flickr8k strictly split by image (`6,000 / 1,000 / 1,000`, `2,535` vocab). **Frozen ResNet-50 + Merge LSTM (`Beam k=3`)** reached **20.15% BLEU-4 (61.67% BLEU-1)** vs. **20.07% BLEU-4** for **EfficientNet-B0 (`Beam k=5`)**, showing beam search lifts BLEU while narrowing distinct vocabulary (`372 -> 339` words).

---

## Reproduction & Environment Setup

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data Preparation & Notebook Execution
* **Pool A (`A1`, `A2`, `A3`):** Loaded directly in Python via `scikit-learn` (`A1`) and `ucimlrepo` (`A2` ID 165, `A3` ID 602) — no manual downloads needed.
* **Pool B (`B1`, `B2`, `B3`):** Follow each folder's `data/README.md` to place the CSVs (excluded from Git via `.gitignore`).
* **Pool C (`C1`, `C2`, `C3`):** Loaded and cached dynamically via Hugging Face `datasets` (`Helsinki-NLP/opus-100`, `EdinburghNLP/xsum`, `jxie/flickr8k`).

Every notebook (`A1`–`C3`) is pre-executed end-to-end with all cell outputs and high-resolution figures saved.

---

## Final Submission Checklist (All 9 Tasks)

- [x] All 3 graded tasks (`A1`, `B1`, `C2`) + all 6 bonus tasks (`A2`, `A3`, `B2`, `B3`, `C1`, `C3`) completed.
- [x] All 9 Jupyter Notebooks fully executed top-to-bottom with persisted outputs and `metrics_summary.json`.
- [x] All 9 strict **2-page double-column IEEE PDF reports** (`70177628_<TaskID>_Report.pdf`) + `.tex` and `.docx` sources.
- [x] Complete `AI_DISCLOSURE.md` covering all 9 tasks.
