import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.metrics import (roc_curve, roc_auc_score, recall_score,
                             confusion_matrix, accuracy_score, precision_score,
                             f1_score, log_loss)

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD VALIDATION & TEST DATA AND PRODUCTION ASSETS
# ==============================================================================
print("Loading Validation (for threshold locking) and unseen Test Set...")

val_df  = pd.read_csv('Val_Final_K_Features.csv')
test_df = pd.read_csv('Test_Final_K_Features.csv')

drop_cols = [c for c in ['Target_AG', 'TCM_Syndromes_1', 'TCM_Syndromes_2'] if c in val_df.columns]

y_val  = val_df['Target_AG']
X_val  = val_df.drop(columns=drop_cols)

y_test = test_df['Target_AG']
X_test = test_df.drop(columns=drop_cols)

scaler = joblib.load('CDSS_Feature_Scaler.pkl')
champion_model = joblib.load('Final_CDSS_Screening_Model.pkl')

print(f"Loaded Champion Model: {champion_model.__class__.__name__}")
print(f"Features count: {X_val.shape[1]} | Val n={len(y_val)} | Test n={len(y_test)}")

X_val_scaled  = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ==============================================================================
# 2. DERIVE & LOCK SENSITIVITY-DRIVEN THRESHOLD STRICTLY ON VALIDATION SET
# ==============================================================================
print("\nDeriving Sensitivity-Driven Threshold strictly on Validation Set...")

y_val_proba = champion_model.predict_proba(X_val_scaled)[:, 1]
val_auc = roc_auc_score(y_val, y_val_proba)

fpr_val, tpr_val, thresholds_val = roc_curve(y_val, y_val_proba)

TARGET_RECALL = 0.80
valid_indices = np.where(tpr_val >= TARGET_RECALL)[0]

optimal_idx = valid_indices[0]
optimal_threshold = float(thresholds_val[optimal_idx])

with open('locked_threshold.txt', 'w') as f:
    f.write(repr(optimal_threshold))
print(f"-> Saved full-precision threshold ({repr(optimal_threshold)}) to 'locked_threshold.txt'")

y_val_pred_opt = (y_val_proba >= optimal_threshold).astype(int)
tn_v, fp_v, fn_v, tp_v = confusion_matrix(y_val, y_val_pred_opt).ravel()
val_sens = tp_v / (tp_v + fn_v)
val_spec = tn_v / (tn_v + fp_v)

print(f"-> Default Machine Threshold       : 0.5000")
print(f"-> Target Validation Recall        : >= {TARGET_RECALL:.4f}")
print(f"-> Optimal Clinical Threshold      : {optimal_threshold:.4f} (Derived from Validation Set)")
print(f"   [Validation Check] AUC={val_auc:.4f} | Sens={val_sens:.4f} ({tp_v}/{tp_v+fn_v}) | Spec={val_spec:.4f} ({tn_v}/{tn_v+fp_v})")

# ==============================================================================
# 3. UNLOCK & EVALUATE ON UNSEEN TEST SET USING LOCKED THRESHOLD
# ==============================================================================
print("\nUnlocking unseen Test Set with the locked Validation threshold...")

y_test_proba = champion_model.predict_proba(X_test_scaled)[:, 1]
test_auc = roc_auc_score(y_test, y_test_proba)

y_test_pred_optimal = (y_test_proba >= optimal_threshold).astype(int)

# ==============================================================================
# 4. CALCULATE FINAL CLINICAL METRICS (INCLUDING PPV & NPV)
# ==============================================================================
tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred_optimal).ravel()

test_recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
test_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
test_ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0.0
test_npv         = tn / (tn + fn) if (tn + fn) > 0 else 0.0
test_acc         = accuracy_score(y_test, y_test_pred_optimal)
test_f1          = f1_score(y_test, y_test_pred_optimal)
test_logloss     = log_loss(y_test, y_test_proba)

print("\n=================================================================")
print("🩺 FINAL CLINICAL PERFORMANCE REPORT (UNSEEN TEST SET)")
print("=================================================================")
print(f"Locked Threshold (Val) : {optimal_threshold:.4f}")
print(f"AUC                    : {test_auc:.4f}")
print(f"Sensitivity / Recall   : {test_recall:.4f}  ({tp}/{tp+fn})")
print(f"Specificity            : {test_specificity:.4f}  ({tn}/{tn+fp})")
print(f"PPV (Precision)        : {test_ppv:.4f}  ({tp}/{tp+fp})")
print(f"NPV                    : {test_npv:.4f}  ({tn}/{tn+fn})")
print(f"Accuracy               : {test_acc:.4f}  ({tp+tn}/{len(y_test)})")
print(f"F1-Score               : {test_f1:.4f}")
print(f"Log-Loss               : {test_logloss:.4f}")
print("=================================================================")

# ==============================================================================
# 5. VISUALIZATION: CONFUSION MATRIX (FIGURE 6)
# ==============================================================================
print("\nGenerating Figure 6: Confusion Matrix (300 DPI)...")

plt.figure(figsize=(8, 6))
sns.set_theme(style="white")

cm = confusion_matrix(y_test, y_test_pred_optimal)
ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                 annot_kws={"size": 16, "weight": "bold"},
                 linewidths=1, linecolor='black')

plt.title(f'Confusion Matrix on Test Set\n(Validation-Locked Threshold = {optimal_threshold:.3f})',
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Diagnosis (CDSS)', fontsize=14)
plt.ylabel('True Diagnosis (Ground Truth)', fontsize=14)

ax.set_xticklabels(['Negative (0)', 'Positive (1)'], fontsize=12)
ax.set_yticklabels(['Negative (0)', 'Positive (1)'], fontsize=12, rotation=0)

plt.tight_layout()
plt.savefig('Figure_6_Final_Confusion_Matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("-> Saved 'Figure_6_Final_Confusion_Matrix.png'")

print("\n--------------------------------------------------")
print("✅ STEP 9 COMPLETED SUCCESSFULLY.")
print("--------------------------------------------------")