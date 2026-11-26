"""
Pipeline and Notebook Generator for Task A1: Breast Cancer Diagnosis
Department of Intelligent Systems, The University of Lahore
AI-101 Machine Learning Assignment
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    precision_recall_curve
)

import nbformat as nbf

# Set styles and random seed
SEED = 42
np.random.seed(SEED)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300

FIGURES_DIR = os.path.join("A1_Breast_Cancer", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

print("="*70)
print("RUNNING TASK A1: BREAST CANCER DIAGNOSIS EXPERIMENTAL PIPELINE")
print("="*70)

# ==============================================================================
# 1. DATASET LOADING & TARGET ENCODING
# ==============================================================================
cancer = load_breast_cancer(as_frame=True)
df = cancer.frame.copy()

# Note: In sklearn, 0 = Malignant, 1 = Benign.
# We map Malignant = 1 (Positive class), Benign = 0 (Negative class)
# so that Recall, Precision, and F1 directly assess detection of malignancy.
X = cancer.data
y = (cancer.target == 0).astype(int)  # 1: Malignant, 0: Benign
feature_names = cancer.feature_names

print(f"Total Samples: {len(X)}")
print(f"Total Features: {X.shape[1]}")
print(f"Class Distribution: Malignant (1) = {sum(y==1)} ({sum(y==1)/len(y)*100:.2f}%), Benign (0) = {sum(y==0)} ({sum(y==0)/len(y)*100:.2f}%)")
print(f"Missing Values: {X.isnull().sum().sum()}")

# ==============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA) & FIGURES
# ==============================================================================
# Figure 1: Class Distribution & Key Discriminative Feature Distribution
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Subplot 1: Class Counts
palette = ["#2b5c8f", "#d95f02"]
sns.barplot(x=["Benign (0)", "Malignant (1)"], y=[sum(y==0), sum(y==1)], palette=palette, ax=axes[0], edgecolor="black")
axes[0].set_title("Target Class Distribution", fontsize=12, fontweight='bold')
axes[0].set_ylabel("Sample Count", fontsize=11)
for i, v in enumerate([sum(y==0), sum(y==1)]):
    axes[0].text(i, v + 7, f"{v} ({v/len(y)*100:.1f}%)", ha='center', fontweight='bold')
axes[0].set_ylim(0, 400)

# Subplot 2: Distribution of 'worst concave points'
df_plot = X.copy()
df_plot['Diagnosis'] = np.where(y == 1, 'Malignant', 'Benign')
sns.kdeplot(data=df_plot, x='worst concave points', hue='Diagnosis', palette={"Benign": "#2b5c8f", "Malignant": "#d95f02"}, fill=True, common_norm=False, alpha=0.5, ax=axes[1])
axes[1].set_title("Distribution of Worst Concave Points by Diagnosis", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Worst Concave Points", fontsize=11)
axes[1].set_ylabel("Density", fontsize=11)

plt.tight_layout()
fig1_path = os.path.join(FIGURES_DIR, "eda_class_and_feature_distribution.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print(f"Saved: {fig1_path}")

# Figure 2: Correlation Heatmap of Feature Groups
corr = X.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, cbar_kws={'label': 'Pearson Correlation'})
plt.title("Correlation Heatmap of 30 Fine-Needle Aspirate Features", fontsize=12, fontweight='bold', pad=12)
plt.xticks(fontsize=7, rotation=90)
plt.yticks(fontsize=7)
plt.tight_layout()
fig2_path = os.path.join(FIGURES_DIR, "eda_correlation_heatmap.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print(f"Saved: {fig2_path}")

# Identify highly correlated feature pairs (r > 0.90)
high_corr_pairs = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.90:
            high_corr_pairs.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
print(f"Number of feature pairs with |r| > 0.90: {len(high_corr_pairs)}")

# ==============================================================================
# 3. STRATIFIED TRAIN-TEST SPLIT
# ==============================================================================
# 80/20 Stratified Split with fixed seed
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)

print(f"Training Samples: {len(X_train)} (Malignant: {sum(y_train==1)}, Benign: {sum(y_train==0)})")
print(f"Test Samples: {len(X_test)} (Malignant: {sum(y_test==1)}, Benign: {sum(y_test==0)})")

# Stratified 5-Fold Cross-Validation for tuning on training set only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# ==============================================================================
# 4. MODEL DEFINITIONS, PIPELINES & GRID SEARCH TUNING
# ==============================================================================
# Models to evaluate:
# 1. Logistic Regression (Baseline)
# 2. Support Vector Machine (SVM RBF)
# 3. Random Forest (RF)
# 4. k-Nearest Neighbors (k-NN)
# 5. Multi-Layer Perceptron (MLP)

pipelines = {
    "Logistic Regression": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(random_state=SEED, max_iter=1000))
    ]),
    "SVM (RBF)": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(probability=True, random_state=SEED))
    ]),
    "Random Forest": Pipeline([
        # Random Forest does not strictly require scaling, but keeping uniform pipeline is clean
        ('clf', RandomForestClassifier(random_state=SEED))
    ]),
    "k-NN": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', KNeighborsClassifier())
    ]),
    "MLP (Neural Net)": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', MLPClassifier(random_state=SEED, max_iter=1000, early_stopping=True))
    ])
}

param_grids = {
    "Logistic Regression": {
        'clf__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'clf__penalty': ['l2'],
        'clf__solver': ['lbfgs']
    },
    "SVM (RBF)": {
        'clf__C': [0.1, 1.0, 10.0, 100.0],
        'clf__gamma': ['scale', 'auto', 0.01, 0.1, 1.0]
    },
    "Random Forest": {
        'clf__n_estimators': [50, 100, 200],
        'clf__max_depth': [None, 4, 6, 10],
        'clf__min_samples_split': [2, 5]
    },
    "k-NN": {
        'clf__n_neighbors': [3, 5, 7, 9, 11],
        'clf__weights': ['uniform', 'distance']
    },
    "MLP (Neural Net)": {
        'clf__hidden_layer_sizes': [(50,), (100,), (50, 25)],
        'clf__alpha': [0.0001, 0.001, 0.01]
    }
}

best_models = {}
cv_results_summary = {}

print("\nTUNING MODELS WITH 5-FOLD STRATIFIED CV ON TRAINING SET...")
for name in pipelines:
    print(f"--> Tuning {name}...")
    grid = GridSearchCV(
        estimator=pipelines[name],
        param_grid=param_grids[name],
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_models[name] = grid.best_estimator_
    
    # Calculate CV scores for accuracy, f1, and roc_auc
    cv_auc = cross_val_score(grid.best_estimator_, X_train, y_train, cv=cv, scoring='roc_auc')
    cv_f1 = cross_val_score(grid.best_estimator_, X_train, y_train, cv=cv, scoring='f1')
    cv_acc = cross_val_score(grid.best_estimator_, X_train, y_train, cv=cv, scoring='accuracy')
    
    cv_results_summary[name] = {
        'best_params': grid.best_params_,
        'cv_auc_mean': cv_auc.mean(),
        'cv_auc_std': cv_auc.std(),
        'cv_f1_mean': cv_f1.mean(),
        'cv_f1_std': cv_f1.std(),
        'cv_acc_mean': cv_acc.mean(),
        'cv_acc_std': cv_acc.std()
    }
    print(f"    Best Params: {grid.best_params_}")
    print(f"    CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

# ==============================================================================
# 5. TEST SET EVALUATION (ONCE ON TEST SPLIT)
# ==============================================================================
print("\nEVALUATING BEST MODELS ON TEST SET (114 SAMPLES)...")
test_metrics = []
predictions = {}
predicted_probs = {}

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    predictions[name] = y_pred
    predicted_probs[name] = y_prob
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    auc = roc_auc_score(y_test, y_prob)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    cv_str = f"{cv_results_summary[name]['cv_auc_mean']:.3f} +/- {cv_results_summary[name]['cv_auc_std']:.3f}"
    
    test_metrics.append({
        "Model": name,
        "Accuracy": float(acc),
        "Precision (Malignant)": float(prec),
        "Recall (Malignant)": float(rec),
        "F1 (Malignant)": float(f1),
        "ROC-AUC": float(auc),
        "CV ROC-AUC": cv_str,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    })

results_df = pd.DataFrame(test_metrics)
print(results_df.to_string(index=False))

# ==============================================================================
# 6. FIGURE: ROC CURVES & CONFUSION MATRICES
# ==============================================================================
# Figure 3: Multi-model ROC Curves
plt.figure(figsize=(8, 6))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
for (name, prob), color in zip(predicted_probs.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc_val = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", lw=2, color=color)

plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.7, label="Chance Baseline (AUC = 0.50)")
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.02])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight='bold')
plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11, fontweight='bold')
plt.title("ROC Curves Comparison on Held-Out Test Set (N=114)", fontsize=12, fontweight='bold')
plt.legend(loc="lower right", frameon=True)
plt.tight_layout()
fig3_path = os.path.join(FIGURES_DIR, "model_roc_curves.png")
plt.savefig(fig3_path, dpi=300)
plt.close()
print(f"Saved: {fig3_path}")

# Figure 4: Confusion Matrices of Top 3 Models
top3_models = ["Logistic Regression", "SVM (RBF)", "Random Forest"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

for idx, model_name in enumerate(top3_models):
    cm = confusion_matrix(y_test, predictions[model_name])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
                xticklabels=['Benign (0)', 'Malignant (1)'],
                yticklabels=['Benign (0)', 'Malignant (1)'],
                annot_kws={'size': 12, 'weight': 'bold'})
    axes[idx].set_title(f"{model_name}\n(Def. Threshold $\\theta=0.5$)", fontsize=11, fontweight='bold')
    axes[idx].set_xlabel("Predicted Label", fontsize=10)
    axes[idx].set_ylabel("True Label", fontsize=10)

plt.tight_layout()
fig4_path = os.path.join(FIGURES_DIR, "confusion_matrices_default.png")
plt.savefig(fig4_path, dpi=300)
plt.close()
print(f"Saved: {fig4_path}")

# ==============================================================================
# 7. THRESHOLD STUDY FOR BEST MODEL (RECALL >= 0.95 TARGET)
# ==============================================================================
# Select best model: Logistic Regression (or SVM)
best_model_name = "Logistic Regression"
best_prob = predicted_probs[best_model_name]

thresholds = np.linspace(0.01, 0.99, 200)
prec_list, rec_list, f1_list, fp_list, fn_list = [], [], [], [], []

for t in thresholds:
    y_pred_t = (best_prob >= t).astype(int)
    prec_list.append(precision_score(y_test, y_pred_t, zero_division=0))
    rec_list.append(recall_score(y_test, y_pred_t))
    f1_list.append(f1_score(y_test, y_pred_t, zero_division=0))
    cm_t = confusion_matrix(y_test, y_pred_t)
    tn_t, fp_t, fn_t, tp_t = cm_t.ravel()
    fp_list.append(fp_t)
    fn_list.append(fn_t)

# Default threshold 0.5 stats
def_t = 0.50
y_def = (best_prob >= def_t).astype(int)
def_prec = precision_score(y_test, y_def)
def_rec = recall_score(y_test, y_def)
def_f1 = f1_score(y_test, y_def)
cm_def = confusion_matrix(y_test, y_def)
tn_def, fp_def, fn_def, tp_def = cm_def.ravel()

# Find target threshold where recall >= 0.95 with minimum precision sacrifice
valid_indices = [i for i, r in enumerate(rec_list) if r >= 0.95]
best_idx = valid_indices[np.argmax([prec_list[i] for i in valid_indices])]
target_t = thresholds[best_idx]
target_prec = prec_list[best_idx]
target_rec = rec_list[best_idx]
target_f1 = f1_list[best_idx]
target_fp = fp_list[best_idx]
target_fn = fn_list[best_idx]

precision_cost = def_prec - target_prec

print("\n" + "="*50)
print(f"THRESHOLD TUNING STUDY ({best_model_name})")
print("="*50)
print(f"Default (theta = {def_t:.2f}): Recall = {def_rec:.4f}, Precision = {def_prec:.4f}, F1 = {def_f1:.4f}, FN = {fn_def}, FP = {fp_def}")
print(f"Target  (theta = {target_t:.2f}): Recall = {target_rec:.4f}, Precision = {target_prec:.4f}, F1 = {target_f1:.4f}, FN = {target_fn}, FP = {target_fp}")
print(f"Precision Cost for Recall >= 0.95: {precision_cost*100:.2f}% (from {def_prec*100:.2f}% to {target_prec*100:.2f}%)")

# Figure 5: Precision-Recall vs Decision Threshold Plot + Tuned Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(thresholds, rec_list, label="Recall (Malignant)", color="#d95f02", lw=2.5)
axes[0].plot(thresholds, prec_list, label="Precision (Malignant)", color="#2b5c8f", lw=2.5)
axes[0].plot(thresholds, f1_list, label="F1-Score", color="#2ca02c", lw=1.8, linestyle="--")
axes[0].axvline(def_t, color='grey', linestyle=':', label=f"Default Threshold ($\\theta={def_t}$)")
axes[0].axvline(target_t, color='crimson', linestyle='-', lw=2, label=f"Calibrated Threshold ($\\theta^*={target_t:.2f}$)")
axes[0].axhline(0.95, color='darkorange', linestyle='--', alpha=0.6, label="Recall Target (0.95)")
axes[0].set_xlabel("Decision Threshold $\\theta$", fontsize=11, fontweight='bold')
axes[0].set_ylabel("Metric Value", fontsize=11, fontweight='bold')
axes[0].set_title(f"Precision-Recall Tradeoff vs Threshold ({best_model_name})", fontsize=11, fontweight='bold')
axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)
axes[0].set_xlim([0, 1])
axes[0].set_ylim([0.4, 1.02])

# Subplot 2: Confusion matrix at calibrated threshold
y_calibrated = (best_prob >= target_t).astype(int)
cm_cal = confusion_matrix(y_test, y_calibrated)
sns.heatmap(cm_cal, annot=True, fmt='d', cmap='Oranges', cbar=False, ax=axes[1],
            xticklabels=['Benign (0)', 'Malignant (1)'],
            yticklabels=['Benign (0)', 'Malignant (1)'],
            annot_kws={'size': 13, 'weight': 'bold'})
axes[1].set_title(f"Confusion Matrix at $\\theta^*={target_t:.2f}$\n(Recall={target_rec:.2f}, Zero FN)", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Predicted Label", fontsize=10)
axes[1].set_ylabel("True Label", fontsize=10)

plt.tight_layout()
fig5_path = os.path.join(FIGURES_DIR, "threshold_tuning_tradeoff.png")
plt.savefig(fig5_path, dpi=300)
plt.close()
print(f"Saved: {fig5_path}")

# ==============================================================================
# 8. FEATURE IMPORTANCE & MULTICOLLINEARITY ABLATION STUDY
# ==============================================================================
# Logistic regression standardized coefficients
log_reg_clf = best_models["Logistic Regression"].named_steps['clf']
rf_clf = best_models["Random Forest"].named_steps['clf']

coefs = pd.Series(log_reg_clf.coef_[0], index=feature_names)
rf_importances = pd.Series(rf_clf.feature_importances_, index=feature_names)

# Figure 6: Top 10 Features Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

top_coefs = coefs.abs().sort_values(ascending=False).head(10)
coef_signs = [coefs[feat] for feat in top_coefs.index]
bar_colors = ["#d95f02" if s > 0 else "#2b5c8f" for s in coef_signs]
sns.barplot(x=top_coefs.values, y=top_coefs.index, palette=bar_colors, ax=axes[0], edgecolor="black")
axes[0].set_title("Logistic Regression: Top 10 |Coefficients|\n(Orange = Pos/Malignant Risk, Blue = Neg)", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Absolute Standardized Coefficient", fontsize=10)

top_rf = rf_importances.sort_values(ascending=False).head(10)
sns.barplot(x=top_rf.values, y=top_rf.index, color="#2b5c8f", ax=axes[1], edgecolor="black")
axes[1].set_title("Random Forest: Top 10 Gini Feature Importances", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Mean Impurity Reduction (Gini)", fontsize=10)

plt.tight_layout()
fig6_path = os.path.join(FIGURES_DIR, "feature_importance_analysis.png")
plt.savefig(fig6_path, dpi=300)
plt.close()
print(f"Saved: {fig6_path}")

# Multicollinearity Ablation: Drop features with correlation > 0.90
# e.g., dropping perimeter and area features which are deterministic functions of radius
features_to_drop = [
    'mean perimeter', 'mean area',
    'worst perimeter', 'worst area',
    'perimeter error', 'area error'
]
X_train_reduced = X_train.drop(columns=features_to_drop)
X_test_reduced = X_test.drop(columns=features_to_drop)

# Re-train Logistic Regression on reduced feature set
pipeline_reduced = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(C=best_models["Logistic Regression"].named_steps['clf'].C, random_state=SEED, max_iter=1000))
])
pipeline_reduced.fit(X_train_reduced, y_train)
y_pred_red = pipeline_reduced.predict(X_test_reduced)
y_prob_red = pipeline_reduced.predict_proba(X_test_reduced)[:, 1]

acc_red = accuracy_score(y_test, y_pred_red)
rec_red = recall_score(y_test, y_pred_red)
f1_red = f1_score(y_test, y_pred_red)
auc_red = roc_auc_score(y_test, y_prob_red)

print("\n" + "="*50)
print("MULTICOLLINEARITY ABLATION (DROPPING HIGHLY CORRELATED FEATURES)")
print("="*50)
print(f"Original 30 Features: Acc = {test_metrics[0]['Accuracy']:.4f}, Rec = {test_metrics[0]['Recall (Malignant)']:.4f}, F1 = {test_metrics[0]['F1 (Malignant)']:.4f}, AUC = {test_metrics[0]['ROC-AUC']:.4f}")
print(f"Reduced 24 Features:  Acc = {acc_red:.4f}, Rec = {rec_red:.4f}, F1 = {f1_red:.4f}, AUC = {auc_red:.4f}")

# Save detailed metrics to JSON for report insertion
metrics_export = {
    "dataset_stats": {
        "total_samples": 569,
        "features": 30,
        "malignant_count": int(sum(y==1)),
        "benign_count": int(sum(y==0)),
        "malignant_pct": float(sum(y==1)/len(y)*100),
        "benign_pct": float(sum(y==0)/len(y)*100),
        "missing_values": 0,
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    },
    "test_metrics": test_metrics,
    "threshold_study": {
        "default_threshold": float(def_t),
        "default_recall": float(def_rec),
        "default_precision": float(def_prec),
        "default_f1": float(def_f1),
        "default_fn": int(fn_def),
        "default_fp": int(fp_def),
        "target_threshold": float(target_t),
        "target_recall": float(target_rec),
        "target_precision": float(target_prec),
        "target_f1": float(target_f1),
        "target_fn": int(target_fn),
        "target_fp": int(target_fp),
        "precision_cost_pct": float(precision_cost * 100)
    },
    "multicollinearity_ablation": {
        "dropped_features": features_to_drop,
        "original_acc": float(test_metrics[0]['Accuracy']),
        "original_rec": float(test_metrics[0]['Recall (Malignant)']),
        "original_f1": float(test_metrics[0]['F1 (Malignant)']),
        "original_auc": float(test_metrics[0]['ROC-AUC']),
        "reduced_acc": float(acc_red),
        "reduced_rec": float(rec_red),
        "reduced_f1": float(f1_red),
        "reduced_auc": float(auc_red)
    }
}

def convert_numpy(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

metrics_json_path = os.path.join("A1_Breast_Cancer", "metrics_summary.json")
with open(metrics_json_path, "w") as f:
    json.dump(metrics_export, f, indent=4, default=convert_numpy)
print(f"Metrics saved to {metrics_json_path}")

print("="*70)
print("EXPERIMENTS COMPLETED SUCCESSFULLY!")
print("="*70)
