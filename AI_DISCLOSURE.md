# AI Use Disclosure Statement

**Student Name:** Malik Muhammad Atif Iqbal  
**Sap ID:** 70177628  
**Section:** B  
**Course:** AI-101 Introduction to Artificial Intelligence, Department of Intelligent Systems, The University of Lahore  

In accordance with Section 7 of the course guidelines for AI-101 (Introduction to Artificial Intelligence), this statement discloses the use of generative AI tools in the preparation of this assignment.

## Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements
- **AI Tool Used**: Google Antigravity / Gemini
- **Specific Purposes**: Structuring the scikit-learn Pipeline architecture, generating EDA visualization boilerplate code, formatting the LaTeX/Markdown report tables, and refining the clarity and academic tone of the report analysis.
- **Assisted Components**:
  - `A1_notebook.ipynb`: Pipeline construction, cross-validation grid setup, and threshold tuning plot functions.
  - Report Sections: LaTeX formatting, grammar and phrasing refinement in Introduction, Problem Statement, and Analysis.
- **Verification Method**: All code was executed locally end-to-end, all metric values and numbers reported were verified directly against notebook outputs, and all methodology was verified against standard statistical learning practices.
- **Responsibility**: All experiments, numerical outputs, figures, and technical analyses were produced, validated, and verified by the student, who assumes full academic responsibility for the submitted work.

## Task B1: Detecting Fraudulent Job Postings (Mixed Modality)
- **AI Tool Used**: Google Antigravity / Gemini
- **Specific Purposes**: Architecting the multi-modal `ColumnTransformer` feature pipeline combining TF-IDF text representations with one-hot encoded metadata and missingness indicators, implementing class weighting strategies, and structuring the mandatory ablation study comparing structured-only, text-only, and combined feature representations.
- **Assisted Components**:
  - `B1_notebook.ipynb`: Feature pipeline definition, stratified 70/15/15 validation splitting, PR curve generation, and ablation study tables.
  - Report Sections: Drafting the mathematical problem definition, formatting LaTeX tables and figures, and articulating the error analysis and answers to task analysis questions.
- **Verification Method**: All data cleaning, model training, cross-validation, and ablation evaluations were run locally; test metrics and confusion matrix values were verified directly against local runtime logs.
- **Responsibility**: All experiments, results, and analyses were produced, verified, and audited by the student.

## Task C2: Abstractive News Summarisation on BBC XSum (Sequence-to-Sequence)
- **AI Tool Used**: Google Antigravity / Gemini
- **Specific Purposes**: Implementing PyTorch Seq2Seq architecture with Bahdanau additive attention, optimizing linear projection caching for CPU training, configuring HuggingFace Transformers beam search decoding with tri-gram blocking, and structuring the hallucination and truncation analysis.
- **Assisted Components**:
  - `C2_notebook.ipynb`: Encoder-Decoder class definition, custom attention forward pass, teacher forcing scheduling, and ROUGE evaluation scripts.
  - Report Sections: Mathematical Seq2Seq problem framing, ReportLab 2-column IEEE template formatting, LaTeX IEEEtran source generation, and structuring answers to the three mandatory analysis questions (Lead-1 failure, hallucination audit, truncation impact).
- **Verification Method**: Dataset sampling (seed 42), all training loops, ROUGE metric evaluations, loss curves, and 20-sample hallucination audits were executed locally and cross-verified against `metrics_summary.json`.
- **Responsibility**: All experimental runs, evaluations, qualitative audits, and written submissions were performed, verified, and finalized by the student, who assumes complete academic responsibility.
