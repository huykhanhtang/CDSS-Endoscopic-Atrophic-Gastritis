import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             f1_score, confusion_matrix, accuracy_score, hamming_loss)

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD TEST DATA, SCALER, AND CHAMPION MODEL
# ==============================================================================
print("PHASE 2 - STEP 5: INDIVIDUAL SYNDROME CLINICAL EVALUATION")
print("Unlocking the unseen Test Set...")

test_df = pd.read_csv('Phase2_Test_Final_K_Features.csv')

scaler = joblib.load('Phase2_CDSS_Feature_Scaler.pkl')
champion_model = joblib.load('Phase2_Final_CDSS_MultiLabel_Model.pkl')

target_tcm_cols = [col for col in test_df.columns if col.startswith(('Target_TCM_', 'Target_TM_'))]
feature_cols = list(scaler.feature_names_in_)

y_test = test_df[target_tcm_cols]
X_test = test_df[feature_cols]
X_test_scaled = scaler.transform(X_test)

champ_core_name = type(champion_model.estimator).__name__
print(f"-> Loaded Champion Model: OneVsRestClassifier({champ_core_name})")
print(f"-> Test Set: n={len(test_df)} | Features: K={len(feature_cols)} | Syndromes: {len(target_tcm_cols)}")

# ==============================================================================
# 2. PREDICT ON UNSEEN TEST SET & CROSS-CHECK WITH STEP 4
# ==============================================================================
print("\nGenerating Multi-label predictions on Test Set...")

y_test_pred = champion_model.predict(X_test_scaled)
y_test_proba = champion_model.predict_proba(X_test_scaled)

overall_macro_f1 = f1_score(y_test.values, y_test_pred, average='macro')
overall_micro_f1 = f1_score(y_test.values, y_test_pred, average='micro')
overall_h_loss   = hamming_loss(y_test.values, y_test_pred)
overall_exact    = accuracy_score(y_test.values, y_test_pred)

print(f"-> Overall Test Sanity Check (vs Step 4): "
      f"Macro F1={overall_macro_f1:.3f} | Micro F1={overall_micro_f1:.3f} | "
      f"Hamming Loss={overall_h_loss:.3f} | Exact Match={overall_exact:.3f}")

# ==============================================================================
# 3. EVALUATE EACH SYNDROME INDEPENDENTLY (EXACT POINT ESTIMATES + 95% CI)
# ==============================================================================
print("\nBreaking down performance for each of the 6 TCM Syndromes (with 1000-iteration Bootstrap 95% CI)...")

def calc_single_metrics(y_t, y_p, y_pr):
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    auc  = roc_auc_score(y_t, y_pr)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1   = f1_score(y_t, y_p, zero_division=0)
    acc  = (tp + tn) / (tp + tn + fp + fn)
    return auc, sens, spec, ppv, npv, f1, acc

syndrome_results = []
syndrome_results_ci = []

for i, col in enumerate(target_tcm_cols):
    syndrome_name = col.replace('Target_TCM_', '').replace('Target_TM_', '').replace('_', ' ')

    y_true_single = y_test.iloc[:, i].values
    y_pred_single = y_test_pred[:, i]
    y_proba_single = y_test_proba[:, i]

    auc, sens, spec, ppv, npv, f1, acc = calc_single_metrics(y_true_single, y_pred_single, y_proba_single)
    positive_cases = int(y_true_single.sum())

    rng = np.random.RandomState(42)
    boot = {k: [] for k in ['AUC', 'Sens', 'Spec', 'PPV', 'NPV', 'F1', 'Acc']}
    n_samples = len(y_true_single)

    for _ in range(1000):
        idx = rng.randint(0, n_samples, n_samples)
        if len(np.unique(y_true_single[idx])) < 2:
            continue
        b_auc, b_s, b_sp, b_p, b_n, b_f1, b_acc = calc_single_metrics(
            y_true_single[idx], y_pred_single[idx], y_proba_single[idx]
        )
        boot['AUC'].append(b_auc)
        boot['Sens'].append(b_s)
        boot['Spec'].append(b_sp)
        boot['PPV'].append(b_p)
        boot['NPV'].append(b_n)
        boot['F1'].append(b_f1)
        boot['Acc'].append(b_acc)

    def fmt_ci(pt, arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return f"{pt:.3f} ({lo:.3f}-{hi:.3f})"

    syndrome_results.append({
        'TCM Syndrome': syndrome_name,
        'Positive Cases (n)': positive_cases,
        'AUC': auc,
        'Sensitivity (Recall)': sens,
        'Specificity': spec,
        'Precision (PPV)': ppv,
        'NPV': npv,
        'F1-Score': f1,
        'Accuracy': acc
    })

    syndrome_results_ci.append({
        'TCM Syndrome': syndrome_name,
        'Positive Cases (n)': f"{positive_cases}/{n_samples} ({positive_cases/n_samples*100:.1f}%)",
        'AUC (95% CI)': fmt_ci(auc, boot['AUC']),
        'Sensitivity (95% CI)': fmt_ci(sens, boot['Sens']),
        'Specificity (95% CI)': fmt_ci(spec, boot['Spec']),
        'PPV (95% CI)': fmt_ci(ppv, boot['PPV']),
        'NPV (95% CI)': fmt_ci(npv, boot['NPV']),
        'F1-Score (95% CI)': fmt_ci(f1, boot['F1']),
        'Accuracy (95% CI)': fmt_ci(acc, boot['Acc'])
    })

# ==============================================================================
# 4. EXPORT MASTER TABLES & VISUALIZATION
# ==============================================================================
results_df = pd.DataFrame(syndrome_results)
results_ci_df = pd.DataFrame(syndrome_results_ci)

macro_row = {
    'TCM Syndrome': 'Macro-Average',
    'Positive Cases (n)': int(results_df['Positive Cases (n)'].sum()),
    'AUC': results_df['AUC'].mean(),
    'Sensitivity (Recall)': results_df['Sensitivity (Recall)'].mean(),
    'Specificity': results_df['Specificity'].mean(),
    'Precision (PPV)': results_df['Precision (PPV)'].mean(),
    'NPV': results_df['NPV'].mean(),
    'F1-Score': results_df['F1-Score'].mean(),
    'Accuracy': results_df['Accuracy'].mean()
}
results_export_df = pd.concat([results_df, pd.DataFrame([macro_row])], ignore_index=True)

results_export_df.to_csv('Phase2_Table_3_Individual_Syndromes_Performance.csv', index=False)
results_ci_df.to_csv('Phase2_Table_3_Individual_Syndromes_with_95CI.csv', index=False)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1200)

print("\n===============================================================================================================")
print(f"🩺 TABLE 3: CLINICAL PERFORMANCE BY INDIVIDUAL TCM SYNDROME (TEST SET, n={len(test_df)})")
print("===============================================================================================================")
print(results_export_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n--- Publication-Ready Table 3 (with 95% CI) ---")
print(results_ci_df.to_string(index=False))
print("===============================================================================================================")
print("-> Saved 'Phase2_Table_3_Individual_Syndromes_Performance.csv'")
print("-> Saved 'Phase2_Table_3_Individual_Syndromes_with_95CI.csv'")

plot_df = results_df.sort_values(by='F1-Score', ascending=False).reset_index(drop=True)

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")
sns.barplot(x='F1-Score', y='TCM Syndrome', data=plot_df, palette='magma')
plt.title(f'Diagnostic F1-Score by TCM Syndrome (Test Set, n={len(test_df)})',
          fontsize=16, fontweight='bold', pad=15)
plt.xlabel('F1-Score', fontsize=12)
plt.ylabel('')
plt.xlim(0, 1.12)

for index, value in enumerate(plot_df['F1-Score']):
    plt.text(value + 0.012, index, f'{value:.3f}', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Phase2_Figure_5_Syndrome_F1_Scores.png', dpi=300, bbox_inches='tight')
plt.close('all')
print("-> Saved 'Phase2_Figure_5_Syndrome_F1_Scores.png'")
print("\n✅ PHASE 2 STEP 5 COMPLETED SUCCESSFULLY.")