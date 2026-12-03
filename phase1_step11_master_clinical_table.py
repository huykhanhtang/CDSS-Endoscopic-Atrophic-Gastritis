import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import roc_curve, roc_auc_score, recall_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD DATA, SCALER, AND CHAMPION MODEL
# ==============================================================================
print("Loading all datasets, scaler, and the Champion Ensemble Model...")

datasets = {
    'Train': pd.read_csv('Train_Final_K_Features.csv'),
    'Validation': pd.read_csv('Val_Final_K_Features.csv'),
    'Test': pd.read_csv('Test_Final_K_Features.csv')
}

scaler = joblib.load('CDSS_Feature_Scaler.pkl')
model = joblib.load('Final_CDSS_Screening_Model.pkl')

# ==============================================================================
# 2. FUNCTION FOR CALCULATING AN ACCURATE POINT ESTIMATE & BOOTSTRAP 95% CI
# ==============================================================================
def compute_exact_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc  = roc_auc_score(y_true, y_proba)
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {'AUC': auc, 'Recall': sens, 'Specificity': spec, 'PPV': ppv, 'NPV': npv}

def calculate_metrics_with_ci(y_true, y_pred, y_proba, n_bootstraps=1000, ci=95):
    y_arr = y_true.values if hasattr(y_true, 'values') else np.asarray(y_true)
    point_est = compute_exact_metrics(y_arr, y_pred, y_proba)

    boot_lists = {k: [] for k in ['AUC', 'Recall', 'Specificity', 'PPV', 'NPV']}
    rng = np.random.RandomState(42)

    for i in range(n_bootstraps):
        indices = rng.randint(0, len(y_arr), len(y_arr))
        if len(np.unique(y_arr[indices])) < 2:
            continue

        y_true_b = y_arr[indices]
        y_pred_b = y_pred[indices]
        y_proba_b = y_proba[indices]

        m = compute_exact_metrics(y_true_b, y_pred_b, y_proba_b)
        for k in boot_lists:
            boot_lists[k].append(m[k])

    alpha = (100 - ci) / 2.0
    metrics = {}
    for k in boot_lists:
        metrics[k] = (
            point_est[k],
            np.percentile(boot_lists[k], alpha),
            np.percentile(boot_lists[k], 100 - alpha)
        )
    return metrics

# ==============================================================================
# 3. EVALUATE ACROSS ALL THREE SETS
# ==============================================================================
print("\nCalculating metrics and 95% CIs (Bootstrapping 1000 iterations)...")
print("This may take a minute...\n")

with open('locked_threshold.txt', 'r') as f:
    OPTIMAL_THRESHOLD = float(f.read().strip())
print(f"-> Loaded Validation-locked threshold: {OPTIMAL_THRESHOLD:.4f} (exact: {OPTIMAL_THRESHOLD})\n")

table_data = []
roc_plot_data = {}

for split_name, df in datasets.items():
    y = df['Target_AG']
    cols_to_drop = [c for c in ['Target_AG', 'TCM_Syndromes_1', 'TCM_Syndromes_2', 'TM_Syndromes_1', 'TM_Syndromes_2'] if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    X_scaled = scaler.transform(X)

    y_proba = model.predict_proba(X_scaled)[:, 1]
    y_pred = (y_proba >= OPTIMAL_THRESHOLD).astype(int)

    fpr, tpr, _ = roc_curve(y, y_proba)
    roc_plot_data[split_name] = {'fpr': fpr, 'tpr': tpr}

    results = calculate_metrics_with_ci(y, y_pred, y_proba)

    auc_str    = f"{results['AUC'][0]:.3f} ({results['AUC'][1]:.3f}-{results['AUC'][2]:.3f})"
    recall_str = f"{results['Recall'][0]:.3f} ({results['Recall'][1]:.3f}-{results['Recall'][2]:.3f})"
    spec_str   = f"{results['Specificity'][0]:.3f} ({results['Specificity'][1]:.3f}-{results['Specificity'][2]:.3f})"
    ppv_str    = f"{results['PPV'][0]:.3f} ({results['PPV'][1]:.3f}-{results['PPV'][2]:.3f})"
    npv_str    = f"{results['NPV'][0]:.3f} ({results['NPV'][1]:.3f}-{results['NPV'][2]:.3f})"

    table_data.append({
        'Dataset': split_name,
        'N (Patients)': len(y),
        'AUC (95% CI)': auc_str,
        'Sensitivity / Recall (95% CI)': recall_str,
        'Specificity (95% CI)': spec_str,
        'PPV (95% CI)': ppv_str,
        'NPV (95% CI)': npv_str
    })

# ==============================================================================
# 4. EXPORT MASTER CLINICAL TABLE (TABLE 2)
# ==============================================================================
master_table_df = pd.DataFrame(table_data)

print("=================================================================")
print("🏆 TABLE 2: MASTER CLINICAL PERFORMANCE (WITH PPV, NPV & 95% CI)")
print("=================================================================")
print(master_table_df.to_string(index=False))
print("=================================================================")

master_table_df.to_csv('Table_2_Master_Clinical_Performance.csv', index=False)
print("-> Saved 'Table_2_Master_Clinical_Performance.csv' (Ready for manuscript insertion)")

# ==============================================================================
# 5. VISUALIZATION: MULTI-SET ROC CURVE (FIGURE 7)
# ==============================================================================
print("\nGenerating Figure 7: ROC Curves for Train, Validation, and Test Sets...")

plt.figure(figsize=(10, 8))
sns.set_theme(style="whitegrid")

colors = {'Train': '#2ca02c', 'Validation': '#1f77b4', 'Test': '#d62728'}
line_styles = {'Train': ':', 'Validation': '--', 'Test': '-'}
line_widths = {'Train': 2, 'Validation': 2.5, 'Test': 3}

for split_name, data in roc_plot_data.items():
    auc_val = float(master_table_df[master_table_df['Dataset'] == split_name]['AUC (95% CI)'].values[0].split(' ')[0])

    plt.plot(data['fpr'], data['tpr'],
             color=colors[split_name],
             linestyle=line_styles[split_name],
             linewidth=line_widths[split_name],
             label=f'{split_name} Set (AUC = {auc_val:.3f})')

plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=14)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=14)
plt.title('Performance Consistency:\nROC Curves across Train, Val, and Test Sets',
          fontsize=16, fontweight='bold', pad=20)
plt.legend(loc="lower right", fontsize=12, frameon=True, shadow=True)
plt.tight_layout()

plt.savefig('Figure_7_MultiSet_ROC_Curve.png', dpi=300, bbox_inches='tight')
plt.close()
print("-> Saved 'Figure_7_MultiSet_ROC_Curve.png'")

print("\n--------------------------------------------------")
print("✅ STEP 11 COMPLETED SUCCESSFULLY.")
print("----------------------------------------------------")