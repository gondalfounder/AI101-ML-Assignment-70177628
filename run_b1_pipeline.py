"""
Experimental Pipeline for Task B1: Detecting Fraudulent Job Postings (EMSCAD)
AI-101 Machine Learning Assignment | Pool B: Mixed Modality
The University of Lahore | Department of Intelligent Systems
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, confusion_matrix, classification_report,
    accuracy_score, roc_curve
)

SEED = 42
np.random.seed(SEED)

FIGURES_DIR = os.path.join("B1_Fake_Job_Postings", "figures")
DATA_PATH = os.path.join("B1_Fake_Job_Postings", "data", "fake_job_postings.csv")
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 300

print("="*70)
print("RUNNING TASK B1: FRAUDULENT JOB POSTING DETECTION EXPERIMENTAL PIPELINE")
print("="*70)

# ==============================================================================
# 1. LOAD DATASET
# ==============================================================================
raw_df = pd.read_csv(DATA_PATH)
print(f"Total instances loaded: {len(raw_df)}")
print(f"Shape: {raw_df.shape}")

# Inspect Class distribution
target_col = 'fraudulent'
y = raw_df[target_col].values
real_count = int(np.sum(y == 0))
fraud_count = int(np.sum(y == 1))
fraud_pct = float(fraud_count / len(y) * 100)
real_pct = float(real_count / len(y) * 100)

print(f"Class Breakdown: Real (0) = {real_count} ({real_pct:.2f}%), Fraudulent (1) = {fraud_count} ({fraud_pct:.2f}%)")
print(f"Imbalance Ratio: 1 fraud for every {real_count / fraud_count:.1f} legitimate postings.")

# ==============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA) & FIGURES
# ==============================================================================
# 2.1 Missing Values Analysis
missing_series = (raw_df.isnull().sum() / len(raw_df) * 100).sort_values(ascending=False)
missing_df = pd.DataFrame({'Feature': missing_series.index, 'Missing_Pct': missing_series.values})

# Figure 1: Missing values and Class Imbalance Breakdown
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Subplot 1: Missing values bar chart
top_missing = missing_df[missing_df['Missing_Pct'] > 0]
sns.barplot(data=top_missing, x='Missing_Pct', y='Feature', palette='Blues_r', ax=axes[0], edgecolor='black')
axes[0].set_title("Percentage of Missing Values per Feature", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Missingness (%)", fontsize=10)
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_width():.1f}%", (p.get_width() + 1, p.get_y() + p.get_height()/2.),
                     ha='left', va='center', fontsize=8)
axes[0].set_xlim(0, 100)

# Subplot 2: Severe Class Imbalance Count and Log Scale
palette = ["#2b5c8f", "#d95f02"]
sns.barplot(x=["Legitimate (0)", "Fraudulent (1)"], y=[real_count, fraud_count], palette=palette, ax=axes[1], edgecolor='black')
axes[1].set_yscale('log')
axes[1].set_title("Class Imbalance (Log Scale: 17,014 Real vs 866 Fraud)", fontsize=11, fontweight='bold')
axes[1].set_ylabel("Number of Postings (Log)", fontsize=10)
axes[1].text(0, real_count * 1.15, f"{real_count} ({real_pct:.1f}%)", ha='center', fontweight='bold', fontsize=9)
axes[1].text(1, fraud_count * 1.15, f"{fraud_count} ({fraud_pct:.1f}%)", ha='center', fontweight='bold', fontsize=9)
axes[1].set_ylim(100, 35000)

plt.tight_layout()
fig1_path = os.path.join(FIGURES_DIR, "eda_missing_and_imbalance.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"Saved: {fig1_path}")

# Figure 2: Fraud Rates by Logo and Employment Type
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Subplot 1: Logo vs Fraud Rate
logo_fraud = raw_df.groupby('has_company_logo')['fraudulent'].mean() * 100
sns.barplot(x=['No Logo (0)', 'Has Logo (1)'], y=logo_fraud.values, palette=['#d95f02', '#2b5c8f'], ax=axes[0], edgecolor='black')
axes[0].set_title("Fraud Rate by Presence of Company Logo", fontsize=11, fontweight='bold')
axes[0].set_ylabel("Fraud Rate (%)", fontsize=10)
for i, val in enumerate(logo_fraud.values):
    axes[0].text(i, val + 0.6, f"{val:.2f}%", ha='center', fontweight='bold')
axes[0].set_ylim(0, 20)

# Subplot 2: Employment Type vs Fraud Rate
emp_fraud = raw_df.copy()
emp_fraud['emp_type_clean'] = emp_fraud['employment_type'].fillna('Missing')
emp_stats = emp_fraud.groupby('emp_type_clean')['fraudulent'].agg(['count', 'mean'])
emp_stats['fraud_pct'] = emp_stats['mean'] * 100
emp_stats = emp_stats.sort_values(by='fraud_pct', ascending=False)

sns.barplot(x=emp_stats['fraud_pct'].values, y=emp_stats.index, palette='Reds_r', ax=axes[1], edgecolor='black')
axes[1].set_title("Fraud Rate across Employment Types", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Fraud Rate (%)", fontsize=10)
for p in axes[1].patches:
    axes[1].annotate(f"{p.get_width():.2f}%", (p.get_width() + 0.2, p.get_y() + p.get_height()/2.),
                     ha='left', va='center', fontsize=8.5)
axes[1].set_xlim(0, 12)

plt.tight_layout()
fig2_path = os.path.join(FIGURES_DIR, "eda_fraud_by_category_and_logo.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"Saved: {fig2_path}")

# Text length distribution
text_df = raw_df[['description', 'company_profile', 'requirements', 'fraudulent']].copy()
text_df['desc_char_len'] = text_df['description'].fillna('').apply(len)
text_df['profile_char_len'] = text_df['company_profile'].fillna('').apply(len)
text_df['Diagnosis'] = np.where(text_df['fraudulent'] == 1, 'Fraudulent', 'Real')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(data=text_df, x='desc_char_len', hue='Diagnosis', palette={'Real': '#2b5c8f', 'Fraudulent': '#d95f02'},
            fill=True, common_norm=False, alpha=0.4, ax=axes[0])
axes[0].set_title("Job Description Character Length Distribution", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Character Count", fontsize=10)
axes[0].set_xlim(0, 6000)

sns.kdeplot(data=text_df, x='profile_char_len', hue='Diagnosis', palette={'Real': '#2b5c8f', 'Fraudulent': '#d95f02'},
            fill=True, common_norm=False, alpha=0.4, ax=axes[1])
axes[1].set_title("Company Profile Character Length Distribution", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Character Count", fontsize=10)
axes[1].set_xlim(0, 2000)

plt.tight_layout()
fig_len_path = os.path.join(FIGURES_DIR, "eda_text_length_distribution.png")
plt.savefig(fig_len_path, dpi=300)
plt.close()
print(f"Saved: {fig_len_path}")

# ==============================================================================
# 3. FEATURE ENGINEERING & PREPROCESSING PIPELINES
# ==============================================================================
def clean_text_field(s):
    if pd.isna(s):
        return ""
    # remove HTML tags and multiple spaces
    s = re.sub(r'<[^>]+>', ' ', str(s))
    s = re.sub(r'[\r\n\t]+', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip().lower()

# Prepare Text Modality: Concatenate all free-text fields
print("Engineering text fields...")
text_fields = ['title', 'company_profile', 'description', 'requirements', 'benefits']
raw_df['full_text'] = (
    raw_df['title'].apply(clean_text_field) + " " +
    raw_df['company_profile'].apply(clean_text_field) + " " +
    raw_df['description'].apply(clean_text_field) + " " +
    raw_df['requirements'].apply(clean_text_field) + " " +
    raw_df['benefits'].apply(clean_text_field)
)

# Prepare Structured Features:
print("Engineering structured features (missingness, lengths, binary flags, categorical)...")
structured_df = pd.DataFrame()

# Binary flags
structured_df['telecommuting'] = raw_df['telecommuting'].fillna(0).astype(int)
structured_df['has_company_logo'] = raw_df['has_company_logo'].fillna(0).astype(int)
structured_df['has_questions'] = raw_df['has_questions'].fillna(0).astype(int)

# Missingness indicators (crucial predictive signals)
structured_df['missing_company_profile'] = raw_df['company_profile'].isnull().astype(int)
structured_df['missing_department'] = raw_df['department'].isnull().astype(int)
structured_df['missing_salary_range'] = raw_df['salary_range'].isnull().astype(int)
structured_df['missing_requirements'] = raw_df['requirements'].isnull().astype(int)
structured_df['missing_benefits'] = raw_df['benefits'].isnull().astype(int)

# Text length & word count metrics
structured_df['title_len'] = raw_df['title'].fillna('').apply(len)
structured_df['title_words'] = raw_df['title'].fillna('').apply(lambda x: len(x.split()))
structured_df['desc_len'] = raw_df['description'].fillna('').apply(len)
structured_df['desc_words'] = raw_df['description'].fillna('').apply(lambda x: len(x.split()))
structured_df['profile_len'] = raw_df['company_profile'].fillna('').apply(len)
structured_df['profile_words'] = raw_df['company_profile'].fillna('').apply(lambda x: len(x.split()))

# Categorical variables: group rare categories
top_emp = raw_df['employment_type'].value_counts().head(5).index
structured_df['employment_type'] = raw_df['employment_type'].apply(lambda x: x if x in top_emp else 'Other/Missing')

top_exp = raw_df['required_experience'].value_counts().head(6).index
structured_df['required_experience'] = raw_df['required_experience'].apply(lambda x: x if x in top_exp else 'Other/Missing')

top_edu = raw_df['required_education'].value_counts().head(6).index
structured_df['required_education'] = raw_df['required_education'].apply(lambda x: x if x in top_edu else 'Other/Missing')

top_ind = raw_df['industry'].value_counts().head(10).index
structured_df['industry'] = raw_df['industry'].apply(lambda x: x if x in top_ind else 'Other/Missing')

# Combine into master modeling dataframe
features_df = structured_df.copy()
features_df['full_text'] = raw_df['full_text'].values
features_df['fraudulent'] = raw_df['fraudulent'].values

# ==============================================================================
# 4. STRATIFIED 70 / 15 / 15 DATA SPLIT (NO DATA LEAKAGE)
# ==============================================================================
print("\nPerforming Stratified 70/15/15 Train/Validation/Test split...")
# Step 1: 70% Train, 30% Temp
train_df, temp_df = train_test_split(
    features_df, test_size=0.30, stratify=features_df['fraudulent'], random_state=SEED
)
# Step 2: Split 30% Temp into 15% Validation, 15% Test
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df['fraudulent'], random_state=SEED
)

print(f"Training instances:   {len(train_df):5d} | Fraud: {train_df['fraudulent'].sum():3d} ({train_df['fraudulent'].mean()*100:.2f}%)")
print(f"Validation instances: {len(val_df):5d} | Fraud: {val_df['fraudulent'].sum():3d} ({val_df['fraudulent'].mean()*100:.2f}%)")
print(f"Testing instances:    {len(test_df):5d} | Fraud: {test_df['fraudulent'].sum():3d} ({test_df['fraudulent'].mean()*100:.2f}%)")

y_train = train_df['fraudulent'].values
y_val = val_df['fraudulent'].values
y_test = test_df['fraudulent'].values

# Column specifications
num_cols = ['title_len', 'title_words', 'desc_len', 'desc_words', 'profile_len', 'profile_words']
bin_cols = ['telecommuting', 'has_company_logo', 'has_questions', 'missing_company_profile',
            'missing_department', 'missing_salary_range', 'missing_requirements', 'missing_benefits']
cat_cols = ['employment_type', 'required_experience', 'required_education', 'industry']
text_col = 'full_text'

# Build Sub-Transformers
struct_preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('bin', 'passthrough', bin_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

text_preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True), text_col)
    ]
)

combined_preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('bin', 'passthrough', bin_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ('text', TfidfVectorizer(max_features=12000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True), text_col)
    ]
)

# ==============================================================================
# 5. MULTI-MODEL BENCHMARKING (ON COMBINED FEATURES)
# ==============================================================================
# Models:
# 1. Logistic Regression (class_weight='balanced')
# 2. Linear SVM / SGDClassifier (loss='log_loss', class_weight='balanced')
# 3. Complement Naive Bayes (ComplementNB - tailored for imbalanced text)
# 4. LightGBM (class_weight='balanced')
# 5. Random Forest (class_weight='balanced')

models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, C=1.0, random_state=SEED),
    "Linear SVM (SGD)": SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4, class_weight='balanced', random_state=SEED),
    "LightGBM": LGBMClassifier(class_weight='balanced', n_estimators=150, max_depth=6, random_state=SEED, verbose=-1),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, max_depth=12, random_state=SEED, n_jobs=-1)
}

print("\n" + "="*50)
print("FITTING MODELS ON TRAINING SPLIT (COMBINED FEATURES)...")
print("="*50)

fitted_pipelines = {}
val_scores = {}

# Fit Combined Preprocessor on Train only
for name, clf in models.items():
    print(f"--> Training {name}...")
    pipe = Pipeline([
        ('preprocessor', combined_preprocessor),
        ('clf', clf)
    ])
    pipe.fit(train_df, y_train)
    fitted_pipelines[name] = pipe
    
    # Predict on Validation set
    val_probs = pipe.predict_proba(val_df)[:, 1]
    
    # Calculate PR curve and find best F1 threshold on Validation set
    prec_v, rec_v, thresh_v = precision_recall_curve(y_val, val_probs)
    f1_v = 2 * (prec_v * rec_v) / (prec_v + rec_v + 1e-10)
    best_idx = np.argmax(f1_v)
    best_thresh = thresh_v[best_idx] if best_idx < len(thresh_v) else 0.50
    best_val_f1 = f1_v[best_idx]
    
    val_pr_auc = auc(rec_v, prec_v)
    val_roc_auc = roc_auc_score(y_val, val_probs)
    
    val_scores[name] = {
        'best_thresh': float(best_thresh),
        'val_f1': float(best_val_f1),
        'val_pr_auc': float(val_pr_auc),
        'val_roc_auc': float(val_roc_auc)
    }
    print(f"    Val Best F1: {best_val_f1:.4f} at Threshold: {best_thresh:.4f} | PR-AUC: {val_pr_auc:.4f}")

# Select the Champion model based on Validation F1 & PR-AUC
best_model_name = max(val_scores.keys(), key=lambda k: val_scores[k]['val_f1'])
champion_thresh = val_scores[best_model_name]['best_thresh']
print(f"\nCHAMPION MODEL SELECTED: {best_model_name} (Threshold = {champion_thresh:.4f})")

# ==============================================================================
# 6. EVALUATION ON HELD-OUT TEST SPLIT (N = 2,682)
# ==============================================================================
print("\n" + "="*50)
print("EVALUATING ON HELD-OUT TEST SPLIT (N = 2,682)...")
print("="*50)

test_eval_results = []
test_probs_dict = {}

for name, pipe in fitted_pipelines.items():
    t_prob = pipe.predict_proba(test_df)[:, 1]
    test_probs_dict[name] = t_prob
    
    # Default threshold 0.50
    pred_def = (t_prob >= 0.50).astype(int)
    # Tuned threshold chosen on validation split
    t_opt = val_scores[name]['best_thresh']
    pred_opt = (t_prob >= t_opt).astype(int)
    
    prec_opt = precision_score(y_test, pred_opt, pos_label=1)
    rec_opt = recall_score(y_test, pred_opt, pos_label=1)
    f1_opt = f1_score(y_test, pred_opt, pos_label=1)
    
    # PR-AUC & ROC-AUC
    p_curve, r_curve, _ = precision_recall_curve(y_test, t_prob)
    pr_auc_val = auc(r_curve, p_curve)
    roc_auc_val = roc_auc_score(y_test, t_prob)
    acc_val = accuracy_score(y_test, pred_opt)
    
    cm = confusion_matrix(y_test, pred_opt)
    tn, fp, fn, tp = cm.ravel()
    
    test_eval_results.append({
        "Model": name,
        "Optimal Threshold": round(t_opt, 4),
        "Accuracy": round(acc_val, 4),
        "Precision (Fraud)": round(prec_opt, 4),
        "Recall (Fraud)": round(rec_opt, 4),
        "F1 (Fraud)": round(f1_opt, 4),
        "PR-AUC": round(pr_auc_val, 4),
        "ROC-AUC": round(roc_auc_val, 4),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    })

results_df = pd.DataFrame(test_eval_results)
print(results_df.to_string(index=False))

# Naive Majority Baseline (Predict All Real)
naive_acc = float(real_count / len(raw_df))
print(f"\nNaive 'Always Real' Baseline Accuracy: {naive_acc*100:.2f}% (Fraud Recall = 0.0%, F1 = 0.0%)")

# ==============================================================================
# 7. MANDATORY ABLATION STUDY
# ==============================================================================
# Compare champion model on:
# (i) Structured Features Only
# (ii) Text Features Only
# (iii) Combined (Structured + Text)
print("\n" + "="*50)
print(f"RUNNING MANDATORY ABLATION STUDY ({best_model_name})")
print("="*50)

ablation_configs = {
    "Structured-Only": (struct_preprocessor, ["num", "bin", "cat"]),
    "Text-Only": (text_preprocessor, ["text"]),
    "Combined (Both)": (combined_preprocessor, ["num", "bin", "cat", "text"])
}

ablation_results = []
ablation_probs = {}

for modality_name, (preproc, _) in ablation_configs.items():
    # Instantiate clean clone of the champion classifier
    if best_model_name == "LightGBM":
        clf_abl = LGBMClassifier(class_weight='balanced', n_estimators=150, max_depth=6, random_state=SEED, verbose=-1)
    elif best_model_name == "Logistic Regression":
        clf_abl = LogisticRegression(class_weight='balanced', max_iter=1000, C=1.0, random_state=SEED)
    else:
        clf_abl = SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4, class_weight='balanced', random_state=SEED)
        
    pipe_abl = Pipeline([
        ('preprocessor', preproc),
        ('clf', clf_abl)
    ])
    pipe_abl.fit(train_df, y_train)
    
    # Predict on validation to get modality-specific best threshold
    val_p = pipe_abl.predict_proba(val_df)[:, 1]
    pv, rv, tv = precision_recall_curve(y_val, val_p)
    f1_v = 2 * (pv * rv) / (pv + rv + 1e-10)
    best_idx = np.argmax(f1_v)
    opt_t = tv[best_idx] if best_idx < len(tv) else 0.50
    
    # Evaluate on held-out test set
    test_p = pipe_abl.predict_proba(test_df)[:, 1]
    ablation_probs[modality_name] = test_p
    test_pred = (test_p >= opt_t).astype(int)
    
    acc_abl = accuracy_score(y_test, test_pred)
    prec_abl = precision_score(y_test, test_pred, pos_label=1)
    rec_abl = recall_score(y_test, test_pred, pos_label=1)
    f1_abl = f1_score(y_test, test_pred, pos_label=1)
    
    p_crv, r_crv, _ = precision_recall_curve(y_test, test_p)
    pr_auc_abl = auc(r_crv, p_crv)
    roc_auc_abl = roc_auc_score(y_test, test_p)
    cm_abl = confusion_matrix(y_test, test_pred)
    tn_a, fp_a, fn_a, tp_a = cm_abl.ravel()
    
    ablation_results.append({
        "Modality Feature Set": modality_name,
        "Optimal Threshold": round(float(opt_t), 4),
        "Accuracy": round(float(acc_abl), 4),
        "Precision (Fraud)": round(float(prec_abl), 4),
        "Recall (Fraud)": round(float(rec_abl), 4),
        "F1-Score (Fraud)": round(float(f1_abl), 4),
        "PR-AUC": round(float(pr_auc_abl), 4),
        "ROC-AUC": round(float(roc_auc_abl), 4),
        "TP": int(tp_a), "FP": int(fp_a), "FN": int(fn_a), "TN": int(tn_a)
    })

ablation_df = pd.DataFrame(ablation_results)
print(ablation_df.to_string(index=False))

# ==============================================================================
# 8. VISUALIZATIONS & REPORT FIGURES
# ==============================================================================
# Figure 3: Precision-Recall Curves on Held-Out Test Set (Models Comparison)
plt.figure(figsize=(8, 6))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for (name, prob), col in zip(test_probs_dict.items(), colors):
    p_c, r_c, _ = precision_recall_curve(y_test, prob)
    val_pr = auc(r_c, p_c)
    plt.plot(r_c, p_c, label=f"{name} (PR-AUC = {val_pr:.4f})", lw=2, color=col)

baseline_pr = fraud_count / len(raw_df)
plt.axhline(baseline_pr, color='k', linestyle='--', alpha=0.7, label=f"Random Chance (PR-AUC = {baseline_pr:.4f})")
plt.xlim([0.0, 1.02])
plt.ylim([0.0, 1.02])
plt.xlabel("Recall (Fraud Class)", fontsize=11, fontweight='bold')
plt.ylabel("Precision (Fraud Class)", fontsize=11, fontweight='bold')
plt.title("Precision-Recall (PR) Curves on Held-Out Test Set (N=2,682)", fontsize=12, fontweight='bold')
plt.legend(loc="lower left", frameon=True)
plt.tight_layout()
fig3_path = os.path.join(FIGURES_DIR, "pr_curves_comparison.png")
plt.savefig(fig3_path, dpi=300)
plt.close()
print(f"Saved: {fig3_path}")

# Figure 4: Ablation Comparison Plot (Structured vs Text vs Combined)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Subplot 1: PR Curves for Ablation
mod_colors = {"Structured-Only": "#2b5c8f", "Text-Only": "#d95f02", "Combined (Both)": "#2ca02c"}
for mod_name, prob in ablation_probs.items():
    p_c, r_c, _ = precision_recall_curve(y_test, prob)
    val_pr = auc(r_c, p_c)
    axes[0].plot(r_c, p_c, label=f"{mod_name} (PR-AUC = {val_pr:.4f})", lw=2.2, color=mod_colors[mod_name])
axes[0].axhline(baseline_pr, color='k', linestyle='--', alpha=0.6, label="Random Chance")
axes[0].set_xlabel("Recall (Fraud)", fontsize=10, fontweight='bold')
axes[0].set_ylabel("Precision (Fraud)", fontsize=10, fontweight='bold')
axes[0].set_title("PR Curve Trade-off across Feature Modalities", fontsize=11, fontweight='bold')
axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)
axes[0].set_xlim([0, 1.02])
axes[0].set_ylim([0, 1.02])

# Subplot 2: Grouped bar chart comparing F1 and PR-AUC
abl_plot_df = pd.melt(ablation_df, id_vars=['Modality Feature Set'],
                      value_vars=['F1-Score (Fraud)', 'PR-AUC', 'Precision (Fraud)', 'Recall (Fraud)'],
                      var_name='Metric', value_name='Score')
sns.barplot(data=abl_plot_df, x='Metric', y='Score', hue='Modality Feature Set', palette=mod_colors, ax=axes[1], edgecolor='black')
axes[1].set_title(f"Ablation Metric Comparison ({best_model_name})", fontsize=11, fontweight='bold')
axes[1].set_ylabel("Metric Value", fontsize=10)
axes[1].set_ylim(0, 1.05)
for p in axes[1].patches:
    if p.get_height() > 0.05:
        axes[1].annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width()/2., p.get_height() + 0.02),
                         ha='center', fontsize=7.5, fontweight='bold')

plt.tight_layout()
fig4_path = os.path.join(FIGURES_DIR, "ablation_study_comparison.png")
plt.savefig(fig4_path, dpi=300)
plt.close()
print(f"Saved: {fig4_path}")

# Figure 5: Confusion Matrices for Ablation
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for idx, (mod_name, res) in enumerate(zip(ablation_configs.keys(), ablation_results)):
    cm_mat = np.array([[res['TN'], res['FP']], [res['FN'], res['TP']]])
    sns.heatmap(cm_mat, annot=True, fmt='d', cmap='Oranges' if mod_name == "Combined (Both)" else 'Blues',
                cbar=False, ax=axes[idx],
                xticklabels=['Real (0)', 'Fraud (1)'],
                yticklabels=['Real (0)', 'Fraud (1)'],
                annot_kws={'size': 12, 'weight': 'bold'})
    axes[idx].set_title(f"{mod_name}\n(F1 = {res['F1-Score (Fraud)']:.2f}, Rec = {res['Recall (Fraud)']:.2f})", fontsize=10, fontweight='bold')
    axes[idx].set_xlabel("Predicted Label", fontsize=9)
    axes[idx].set_ylabel("True Label", fontsize=9)

plt.tight_layout()
fig5_path = os.path.join(FIGURES_DIR, "confusion_matrices_b1.png")
plt.savefig(fig5_path, dpi=300)
plt.close()
print(f"Saved: {fig5_path}")

# Figure 6: Top Indicative N-grams & Structured Features
# Extract feature coefficients from Logistic Regression
lr_model = fitted_pipelines["Logistic Regression"].named_steps['clf']
preproc = fitted_pipelines["Logistic Regression"].named_steps['preprocessor']

# Extract feature names
feature_names_all = []
# Numeric
feature_names_all.extend(num_cols)
# Binary
feature_names_all.extend(bin_cols)
# Categorical one-hot
cat_encoder = preproc.named_transformers_['cat']
cat_feat_names = cat_encoder.get_feature_names_out(cat_cols)
feature_names_all.extend(cat_feat_names)
# Text TF-IDF
tfidf_feat_names = preproc.named_transformers_['text'].get_feature_names_out()
feature_names_all.extend(tfidf_feat_names)

coefs = lr_model.coef_[0]
coef_series = pd.Series(coefs, index=feature_names_all)

# Top 10 Fraud Indicative Words (Positive coefficients)
top_fraud_words = coef_series[coef_series.index.isin(tfidf_feat_names)].sort_values(ascending=False).head(10)
# Top 5 Fraud Indicative Structured Features
top_fraud_struct = coef_series[~coef_series.index.isin(tfidf_feat_names)].sort_values(ascending=False).head(6)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=top_fraud_words.values, y=top_fraud_words.index, palette='Reds_r', ax=axes[0], edgecolor='black')
axes[0].set_title("Top 10 Words / N-Grams Most Indicative of Fraud\n(Logistic Regression Coefficients)", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Standardized Coefficient (Positive = Fraud Indicator)", fontsize=10)

sns.barplot(x=top_fraud_struct.values, y=top_fraud_struct.index, palette='Oranges_r', ax=axes[1], edgecolor='black')
axes[1].set_title("Top Structured Features Indicative of Fraud\n(Missing Profile, Missing Dept, etc.)", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Standardized Coefficient", fontsize=10)

plt.tight_layout()
fig6_path = os.path.join(FIGURES_DIR, "top_indicative_features.png")
plt.savefig(fig6_path, dpi=300)
plt.close()
print(f"Saved: {fig6_path}")

# ==============================================================================
# 9. EXPORT SUMMARY JSON
# ==============================================================================
def convert_numpy(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

metrics_export = {
    "dataset_stats": {
        "total_instances": len(raw_df),
        "real_count": real_count,
        "fraud_count": fraud_count,
        "fraud_pct": fraud_pct,
        "real_pct": real_pct,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "naive_baseline_acc": naive_acc
    },
    "test_eval_results": test_eval_results,
    "ablation_results": ablation_results,
    "top_indicative_words": top_fraud_words.to_dict(),
    "top_indicative_structured": top_fraud_struct.to_dict()
}

json_path = os.path.join("B1_Fake_Job_Postings", "metrics_summary.json")
with open(json_path, "w") as f:
    json.dump(metrics_export, f, indent=4, default=convert_numpy)
print(f"Metrics successfully written to: {json_path}")

print("="*70)
print("TASK B1 PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
print("="*70)
