# ==============================================================================
# PHASE 1: ADVANCED CLINICAL VALIDATION
# ==============================================================================
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, brier_score_loss, confusion_matrix
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

BASE_NAMES = ['LogisticRegression', 'AdaBoost', 'BernoulliNB', 'KNeighbors', 'XGBoost', 'SVC', 'RandomForest']
ENSEMBLE_NAMES = ['LogisticRegression', 'AdaBoost', 'BernoulliNB', 'RandomForest', 'SVC']

# ==============================================================================
# 0. DELONG, OR, CLONE 9 MODELS
# ==============================================================================
def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T + 1
    return T2

def fastDeLong(predictions_sorted_transposed, label_1D):
    m = predictions_sorted_transposed.shape[1]
    n = predictions_sorted_transposed.shape[0]
    pos = label_1D == 1
    neg = label_1D == 0
    tx = np.empty([m, pos.sum()], dtype=np.float64)
    ty = np.empty([m, neg.sum()], dtype=np.float64)
    tz = np.empty([m, n], dtype=np.float64)
    for r in range(m):
        tz[r, :] = compute_midrank(predictions_sorted_transposed[:, r])
        tx[r, :] = compute_midrank(predictions_sorted_transposed[pos, r])
        ty[r, :] = compute_midrank(predictions_sorted_transposed[neg, r])
    aucs = tz[:, pos].sum(axis=1) / (pos.sum() * neg.sum()) - (pos.sum() + 1.0) / 2.0 / neg.sum()
    v01 = (tz[:, pos] - tx[:, :]) / neg.sum()
    v10 = 1.0 - (tz[:, neg] - ty[:, :]) / pos.sum()
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / pos.sum() + sy / neg.sum()
    return aucs, delongcov

def delong_test_and_bootstrap_diff(y_true, proba_full, proba_base, n_boot=1000, seed=42):
    y_true = np.asarray(y_true)
    preds = np.array([proba_full, proba_base]).T
    aucs, delongcov = fastDeLong(preds, y_true)
    delta_auc = aucs[0] - aucs[1]
    var_diff = delongcov[0, 0] + delongcov[1, 1] - 2 * delongcov[0, 1]
    if var_diff <= 1e-15:
        z_stat, p_val = 0.0, 1.0
    else:
        z_stat = delta_auc / np.sqrt(var_diff)
        p_val = stats.norm.sf(abs(z_stat)) * 2

    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], proba_full[idx]) - roc_auc_score(y_true[idx], proba_base[idx]))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return aucs[0], aucs[1], delta_auc, ci_low, ci_high, z_stat, p_val

def fit_logistic_or(X_df, y_series):
    X_mat = np.column_stack([np.ones(len(X_df)), X_df.values.astype(float)])
    y_vec = y_series.values.astype(float)
    lr = LogisticRegression(penalty=None, solver='lbfgs', fit_intercept=False, max_iter=2000)
    lr.fit(X_mat, y_vec)
    beta = lr.coef_[0]
    p_hat = np.clip(lr.predict_proba(X_mat)[:, 1], 1e-6, 1 - 1e-6)
    W = p_hat * (1.0 - p_hat)
    cov_mat = np.linalg.pinv((X_mat.T * W) @ X_mat)
    se = np.sqrt(np.maximum(np.diag(cov_mat), 1e-12))
    z_scores = beta / se
    p_vals = stats.norm.sf(np.abs(z_scores)) * 2
    ci_low = np.exp(beta - 1.96 * se)
    ci_high = np.exp(beta + 1.96 * se)

    out = pd.DataFrame({
        'Variable': ['const'] + list(X_df.columns),
        'OR': np.exp(beta),
        'CI_Lower': ci_low,
        'CI_Upper': ci_high,
        'p_value': p_vals
    })
    return out[out['Variable'] != 'const']

def get_9_fresh_models():
    tuned_loaded = {name: joblib.load(f'TunedModel_{name}.pkl') for name in BASE_NAMES}
    fresh_models = {name: clone(m) for name, m in tuned_loaded.items()}
    ens_estimators = [(name, clone(tuned_loaded[name])) for name in ENSEMBLE_NAMES]

    fresh_models['Soft voting'] = VotingClassifier(estimators=ens_estimators, voting='soft', n_jobs=-1)
    fresh_models['Stacking'] = StackingClassifier(
        estimators=ens_estimators,
        final_estimator=LogisticRegression(class_weight='balanced', random_state=42),
        cv=5, n_jobs=-1
    )
    return fresh_models

# ==============================================================================
# 1. RESTORE 9 MODELS IN PHASE 1
# ==============================================================================
print("1. Loading datasets, locked threshold, scalers, and the 9 ML models...")

train_full = pd.read_csv('Processed_Train_Dual_Targets.csv')
val_full   = pd.read_csv('Processed_Val_Dual_Targets.csv')
test_full  = pd.read_csv('Processed_Test_Dual_Targets.csv')
all_full_df = pd.concat([train_full, val_full, test_full], ignore_index=True)

for col in all_full_df.columns:
    if (col not in ['Dem_Age', 'Target_AG']
            and pd.api.types.is_numeric_dtype(all_full_df[col])
            and all_full_df[col].nunique() == 2):
        all_full_df[col] = (all_full_df[col] > all_full_df[col].min()).astype(int)

train_k = pd.read_csv('Train_Final_K_Features.csv')
val_k   = pd.read_csv('Val_Final_K_Features.csv')
test_k  = pd.read_csv('Test_Final_K_Features.csv')

scaler_k = joblib.load('CDSS_Feature_Scaler.pkl')
k_cols = list(scaler_k.feature_names_in_)
n_k = len(k_cols)

X_train_k = scaler_k.transform(train_k[k_cols])
y_train   = train_k['Target_AG'].values
X_val_k   = scaler_k.transform(val_k[k_cols])
y_val     = val_k['Target_AG'].values
X_test_k  = scaler_k.transform(test_k[k_cols])
y_test    = test_k['Target_AG'].values

X_all_k    = np.vstack([X_train_k, X_val_k, X_test_k])
y_all_true = np.concatenate([y_train, y_val, y_test])

n_tr, n_val, n_te, n_all = len(y_train), len(y_val), len(y_test), len(y_all_true)
print(f"-> Cohort loaded: N={n_all} (Train={n_tr}, Val={n_val}, Test={n_te}) | K={n_k} features")

with open('locked_threshold.txt', 'r') as f:
    OPTIMAL_THRESHOLD = float(f.read().strip())
print(f"-> Loaded Validation-locked threshold: {OPTIMAL_THRESHOLD:.4f} (exact: {OPTIMAL_THRESHOLD})")

models_9 = {name: joblib.load(f'TunedModel_{name}.pkl') for name in BASE_NAMES}
ensemble_estimators = [(name, models_9[name]) for name in ENSEMBLE_NAMES]

models_9['Soft voting'] = VotingClassifier(estimators=ensemble_estimators, voting='soft', n_jobs=-1)
models_9['Soft voting'].fit(X_train_k, y_train)
models_9['Stacking'] = joblib.load('Final_CDSS_Screening_Model.pkl')

champion_model = models_9['Stacking']

p_champ_train = champion_model.predict_proba(X_train_k)[:, 1]
p_champ_val   = champion_model.predict_proba(X_val_k)[:, 1]
p_champ_test  = champion_model.predict_proba(X_test_k)[:, 1]
p_champ_all   = champion_model.predict_proba(X_all_k)[:, 1]

locked_thresholds_9 = {}
for m_name, m_obj in models_9.items():
    if m_name == 'Stacking':
        locked_thresholds_9[m_name] = OPTIMAL_THRESHOLD
    else:
        p_v = m_obj.predict_proba(X_val_k)[:, 1]
        fpr_v, tpr_v, thr_v = roc_curve(y_val, p_v)
        locked_thresholds_9[m_name] = float(thr_v[np.argmax(tpr_v - fpr_v)])

# ==============================================================================
# ISSUE 1: CALIBRATION SLOPE, INTERCEPT, BRIER SCORE & CALIBRATION PLOT
# ==============================================================================
print("\n" + "="*80)
print("ISSUE 1: CALIBRATION METRICS (SLOPE, INTERCEPT, BRIER SCORE)")
print("="*80)

def calc_calibration_metrics(y_true, y_proba):
    eps = 1e-6
    p_clip = np.clip(y_proba, eps, 1 - eps)
    logit_p = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)
    cal_lr = LogisticRegression(penalty=None, solver='lbfgs')
    cal_lr.fit(logit_p, y_true)
    slope = float(cal_lr.coef_[0][0])
    intercept = float(cal_lr.intercept_[0])
    brier = brier_score_loss(y_true, y_proba)
    return slope, intercept, brier

cal_rows = []
for split_name, y_s, p_s in [
    (f'Train Set (n={n_tr})', y_train, p_champ_train),
    (f'Validation Set (n={n_val})', y_val, p_champ_val),
    (f'Test Set (n={n_te})', y_test, p_champ_test),
    (f'Full Cohort (N={n_all})', y_all_true, p_champ_all)
]:
    slp, intc, br = calc_calibration_metrics(y_s, p_s)
    cal_rows.append({
        'Dataset': split_name,
        'Calibration_Slope': round(slp, 3),
        'Calibration_Intercept': round(intc, 3),
        'Brier_Score': round(br, 3)
    })

cal_df = pd.DataFrame(cal_rows)
print(cal_df.to_string(index=False))
cal_df.to_csv('Result1_Calibration_Metrics.csv', index=False)

plt.figure(figsize=(8, 6))
plt.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated (Ideal)")
for split_name, y_s, p_s, color in [
    ('Validation Set', y_val, p_champ_val, '#1f77b4'),
    ('Test Set', y_test, p_champ_test, '#d62728')
]:
    slp, intc, br = calc_calibration_metrics(y_s, p_s)
    prob_true, prob_pred = calibration_curve(y_s, p_s, n_bins=8, strategy='quantile')
    plt.plot(prob_pred, prob_true, "s-", color=color, lw=2,
             label=f"{split_name} (Slope={slp:.3f}, Intercept={intc:.3f}, Brier={br:.3f})")

plt.xlabel("Mean Predicted Probability of AG", fontsize=12)
plt.ylabel("Observed Fraction of Positives (AG)", fontsize=12)
plt.title("Calibration Curve of Phase 1 Stacking Ensemble", fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.savefig('Figure_New_Calibration_Plot.png', dpi=300)
plt.close()

# ==============================================================================
# ISSUE 2: DECISION CURVE ANALYSIS (DCA) & NET BENEFIT AT THRESHOLD
# ==============================================================================
print("\n" + "="*80)
print(f"ISSUE 2: DECISION CURVE ANALYSIS (DCA) & NET BENEFIT (Threshold = {OPTIMAL_THRESHOLD:.4f})")
print("="*80)

def compute_dca(y_true, y_proba, thresholds=np.linspace(0.05, 0.90, 86)):
    N = len(y_true)
    event_rate = np.mean(y_true)
    dca_records = []
    for pt in thresholds:
        preds = (y_proba >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        weight = pt / (1.0 - pt)
        nb_model = (tp / N) - (fp / N) * weight
        nb_all   = event_rate - (1.0 - event_rate) * weight
        dca_records.append({
            'Threshold': round(pt, 4),
            'NB_Model': nb_model,
            'NB_Treat_All': nb_all,
            'NB_Treat_None': 0.0
        })
    return pd.DataFrame(dca_records)

eval_pts = sorted(set([0.40, 0.50, OPTIMAL_THRESHOLD]))
for label_set, y_t, y_p in [
    (f'Test Set (n={n_te})', y_test, p_champ_test),
    (f'Validation Set (n={n_val})', y_val, p_champ_val),
    (f'Full Cohort (N={n_all})', y_all_true, p_champ_all)
]:
    dca_res = compute_dca(y_t, y_p, thresholds=eval_pts)
    print(f"\n--- {label_set} ---")
    print(dca_res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

dca_curve_df = compute_dca(y_test, p_champ_test)
dca_curve_df.to_csv('Result2_DCA_Curve_TestSet.csv', index=False)

plt.figure(figsize=(8, 6))
plt.plot(dca_curve_df['Threshold'], dca_curve_df['NB_Model'], color='#d62728', lw=2.5, label='Phase 1 Stacking Ensemble')
plt.plot(dca_curve_df['Threshold'], dca_curve_df['NB_Treat_All'], color='#1f77b4', ls='--', lw=1.8, label='Endoscopy for All (Treat-All)')
plt.axhline(0, color='black', ls=':', lw=1.5, label='Endoscopy for None (Treat-None)')
plt.axvline(OPTIMAL_THRESHOLD, color='green', ls='-.', alpha=0.8,
            label=f'Clinical Threshold ({OPTIMAL_THRESHOLD:.3f})')
plt.ylim(-0.05, 0.55)
plt.xlim(0.05, 0.85)
plt.xlabel("Threshold Probability", fontsize=12)
plt.ylabel("Net Benefit", fontsize=12)
plt.title("Decision Curve Analysis (DCA) for AG Screening", fontsize=14, fontweight='bold')
plt.legend(loc="upper right", fontsize=10)
plt.tight_layout()
plt.savefig('Figure_New_Decision_Curve_Analysis.png', dpi=300)
plt.close()

# =================================================================================
# ISSUE 3: EVALUATION 9 MODELS BASED ON CLINICAL VARIABLES (AGE + SEX + H. PYLORI)
# =================================================================================
print("\n" + "="*80)
print("ISSUE 3: EVALUATION 9 MODELS BASED ON CLINICAL VARIABLES (AGE + SEX + H. PYLORI)")
print("="*80)

baseline_cols = [c for c in train_full.columns if c == 'Dem_Age' or c.startswith('Dem_Sex') or c.startswith('Med_H_pylori')]
print(f"Clinical variable ({len(baseline_cols)} columns): {baseline_cols}")

scaler_base = StandardScaler()
X_tr_base  = scaler_base.fit_transform(train_full[baseline_cols])
X_val_base = scaler_base.transform(val_full[baseline_cols])
X_te_base  = scaler_base.transform(test_full[baseline_cols])
X_all_base = np.vstack([X_tr_base, X_val_base, X_te_base])

models_base_9 = get_9_fresh_models()
prob3_rows = []

for m_name, m_obj in models_base_9.items():
    m_obj.fit(X_tr_base, y_train)
    for split_name, X_b, y_s, p_champ in [
        (f'Test Set (n={n_te})', X_te_base, y_test, p_champ_test),
        (f'Validation Set (n={n_val})', X_val_base, y_val, p_champ_val),
        (f'Full Cohort (N={n_all})', X_all_base, y_all_true, p_champ_all)
    ]:
        p_b = m_obj.predict_proba(X_b)[:, 1]
        auc_c, auc_b, d_auc, ci_l, ci_u, z_val, p_val = delong_test_and_bootstrap_diff(y_s, p_champ, p_b)
        prob3_rows.append({
            'Dataset': split_name,
            'Baseline_Algorithm': m_name,
            'Baseline_3Vars_AUC': round(auc_b, 3),
            f'Champion_{n_k}Vars_AUC': round(auc_c, 3),
            'Delta_AUC (95% CI)': f"{d_auc:+.3f} ([{ci_l:+.3f}, {ci_u:+.3f}])",
            'DeLong_Z': round(z_val, 2),
            'DeLong_p': "<0.0001" if p_val < 0.0001 else f"{p_val:.4f}"
        })

prob3_df = pd.DataFrame(prob3_rows)
print(prob3_df.to_string(index=False))
prob3_df.to_csv('Result3_All9Models_ClinicalBaseline_Comparison.csv', index=False)

# =========================================================================================
# ISSUE 4: SENSITIVITY STRATIFIED BY THE KIMURA-TAKEMOTO CLASSIFICATION ACROSS ALL 9 MODELS
# =========================================================================================
print("\n" + "="*80)
print("ISSUE 4: SENSITIVITY BY KIMURA-TAKEMOTO SEVERITY ACROSS ALL 9 MODELS")
print("="*80)

df_raw = pd.read_csv('Data.csv')
if 'Patient_ID' in df_raw.columns:
    df_raw = df_raw.dropna(subset=['Patient_ID'])

y1_raw = df_raw['Atrophic_Gastritis']
df_temp, df_test_raw, y1_temp, _ = train_test_split(df_raw, y1_raw, test_size=0.20, random_state=42, stratify=y1_raw)
df_train_raw, df_val_raw, _, _   = train_test_split(df_temp, y1_temp, test_size=0.25, random_state=42, stratify=y1_temp)

def map_kt_exact(row):
    if row['Atrophic_Gastritis'] == 0:
        return '0_Non-AG'
    val = row['Endo_Atrophy']
    try:
        v_num = int(float(val))
        if v_num == 0:
            return '1_C1 (Mild)'
        elif v_num == 1:
            return '2_C2-C3 (Moderate)'
        elif v_num >= 2:
            return '3_O-type (Severe)'
    except Exception:
        pass
    return '1_C1 (Mild)'

df_all_raw_ordered = pd.concat([df_train_raw, df_val_raw, df_test_raw], ignore_index=True)

assert len(df_all_raw_ordered) == len(y_all_true), "Discrepancy in the number of rows between Data.csv and the Processed file!"
assert np.array_equal(df_all_raw_ordered['Atrophic_Gastritis'].values, y_all_true), "Discrepancy in patient ordering between Data.csv and the Processed file!"

df_all_raw_ordered['KT_Group'] = df_all_raw_ordered.apply(map_kt_exact, axis=1)
df_test_raw = df_test_raw.copy().reset_index(drop=True)
df_test_raw['KT_Group'] = df_test_raw.apply(map_kt_exact, axis=1)

n_ag_all  = int((df_all_raw_ordered['Atrophic_Gastritis'] == 1).sum())
n_ag_test = int((df_test_raw['Atrophic_Gastritis'] == 1).sum())

for scope_name, df_scope, X_scope in [
    (f'Full Cohort ({n_ag_all} AG cases)', df_all_raw_ordered, X_all_k),
    (f'Hold-out Test Set ({n_ag_test} AG cases)', df_test_raw, X_test_k)
]:
    kt_rows = []
    for m_name, m_obj in models_9.items():
        proba = m_obj.predict_proba(X_scope)[:, 1]
        thr_m = locked_thresholds_9[m_name]
        preds = (proba >= thr_m).astype(int)

        row_dict = {'Scope': scope_name, 'Model': m_name, 'Threshold_Locked': round(thr_m, 4)}
        for grp in ['1_C1 (Mild)', '2_C2-C3 (Moderate)', '3_O-type (Severe)']:
            mask = (df_scope['KT_Group'] == grp).values
            n_total = int(mask.sum())
            n_caught = int(preds[mask].sum())
            sens = n_caught / n_total if n_total > 0 else np.nan
            row_dict[f"{grp} (n={n_total})"] = f"{sens:.3f} ({n_caught}/{n_total})"
        kt_rows.append(row_dict)

    kt_df = pd.DataFrame(kt_rows)
    print(f"\n--- Sensitivity stratified by the Kimura-Takemoto classification: {scope_name} ---")
    print(kt_df.drop(columns=['Scope']).to_string(index=False))
    safe_name = "FullCohort" if "Full" in scope_name else "TestSet"
    kt_df.to_csv(f'Result4_KT_Sensitivity_9Models_{safe_name}.csv', index=False)

# ==============================================================================
# ISSUE 5: EVALUATION OF 9 MODELS ON 15 TONGUE FEATURES ALONE + AGE-ADJUSTED OR
# ==============================================================================
print("\n" + "="*80)
print("ISSUE 5A: EVALUATION OF 9 MODELS USING ONLY 15 TONGUE FEATURES")
print("="*80)

tongue_cols = [c for c in train_full.columns if c.startswith('Tongue_') or c.startswith('Coating_')]
print(f"Total Number of Encoded Features from the 15 Tongue & Tongue Coating Attributes: {len(tongue_cols)} cột")

scaler_tongue = StandardScaler()
X_tr_tg  = scaler_tongue.fit_transform(train_full[tongue_cols])
X_val_tg = scaler_tongue.transform(val_full[tongue_cols])
X_te_tg  = scaler_tongue.transform(test_full[tongue_cols])
X_all_tg = np.vstack([X_tr_tg, X_val_tg, X_te_tg])

models_tongue_9 = get_9_fresh_models()
prob5a_rows = []

for m_name, m_obj in models_tongue_9.items():
    m_obj.fit(X_tr_tg, y_train)
    auc_tr  = roc_auc_score(y_train,    m_obj.predict_proba(X_tr_tg)[:, 1])
    auc_val = roc_auc_score(y_val,      m_obj.predict_proba(X_val_tg)[:, 1])
    auc_te  = roc_auc_score(y_test,     m_obj.predict_proba(X_te_tg)[:, 1])
    auc_all = roc_auc_score(y_all_true, m_obj.predict_proba(X_all_tg)[:, 1])

    prob5a_rows.append({
        'Algorithm (Tongue-Only 15 Features)': m_name,
        f'Train_AUC (n={n_tr})': round(auc_tr, 3),
        f'Val_AUC (n={n_val})': round(auc_val, 3),
        f'Test_AUC (n={n_te})': round(auc_te, 3),
        f'Full_Cohort_AUC (N={n_all})': round(auc_all, 3)
    })

prob5a_df = pd.DataFrame(prob5a_rows)
print(prob5a_df.to_string(index=False))
prob5a_df.to_csv('Result5A_All9Models_TongueOnly_AUC.csv', index=False)

print("\n" + "="*80)
print("ISSUE 5B: ODDS RATIOS (OR) BEFORE AND AFTER AGE ADJUSTMENT (BINARY 0/1)")
print("="*80)

or_comparison_rows = []
for t_col in tongue_cols:
    try:
        crude_res = fit_logistic_or(all_full_df[[t_col]], all_full_df['Target_AG']).iloc[0]
        adj_res   = fit_logistic_or(all_full_df[[t_col, 'Dem_Age']], all_full_df['Target_AG'])
        adj_row   = adj_res[adj_res['Variable'] == t_col].iloc[0]

        pct_change = abs(adj_row['OR'] - crude_res['OR']) / crude_res['OR'] * 100
        or_comparison_rows.append({
            'Tongue_Feature': t_col,
            'Crude_OR (95% CI)': f"{crude_res['OR']:.2f} ({crude_res['CI_Lower']:.2f}-{crude_res['CI_Upper']:.2f})",
            'Crude_p': "<0.001" if crude_res['p_value'] < 0.001 else f"{crude_res['p_value']:.3f}",
            'Age_Adjusted_OR (95% CI)': f"{adj_row['OR']:.2f} ({adj_row['CI_Lower']:.2f}-{adj_row['CI_Upper']:.2f})",
            'Adjusted_p': "<0.001" if adj_row['p_value'] < 0.001 else f"{adj_row['p_value']:.3f}",
            'Change_in_OR (%)': round(pct_change, 2)
        })
    except Exception:
        continue

or_df = pd.DataFrame(or_comparison_rows)
print(or_df.to_string(index=False))
or_df.to_csv('Result5B_Tongue_Features_Crude_vs_AgeAdjusted_OR.csv', index=False)

# ==============================================================================
# ISSUE 6: DOSE-RESPONSE RELATIONSHIP ACROSS 4 SEVERITY LEVELS
# ==============================================================================
print("\n" + "="*80)
print("ISSUE 6: DOSE-RESPONSE ACROSS 4 SEVERITY GRADES (NON-AG -> C1 -> C2-C3 -> O)")
print("="*80)

all_full_df['KT_Group'] = df_all_raw_ordered['KT_Group'].values
severity_map = {'0_Non-AG': 0, '1_C1 (Mild)': 1, '2_C2-C3 (Moderate)': 2, '3_O-type (Severe)': 3}
all_full_df['Severity_Rank'] = all_full_df['KT_Group'].map(severity_map)

n_g0 = int((all_full_df['KT_Group'] == '0_Non-AG').sum())
n_g1 = int((all_full_df['KT_Group'] == '1_C1 (Mild)').sum())
n_g2 = int((all_full_df['KT_Group'] == '2_C2-C3 (Moderate)').sum())
n_g3 = int((all_full_df['KT_Group'] == '3_O-type (Severe)').sum())

try:
    with open('Phase2_List_of_Final_K_Features.txt', 'r') as f:
        p2_cols = [line.strip() for line in f.readlines() if line.strip()]
    candidate_dose_cols = list(dict.fromkeys(k_cols + p2_cols))
except FileNotFoundError:
    print("⚠️ Phase2_List_of_Final_K_Features.txt' not found in root directory -> Automatically scanning all clinical binary variables")
    ignore_cols = {'Target_AG', 'KT_Group', 'Severity_Rank', 'Dem_Age', 'Dem_Weight', 'Dem_Height', 'Dem_BMI',
                   'TCM_Syndromes_1', 'TCM_Syndromes_2', 'TM_Syndromes_1', 'TM_Syndromes_2'}
    candidate_dose_cols = [c for c in all_full_df.columns
                           if c not in ignore_cols and pd.api.types.is_numeric_dtype(all_full_df[c])]

candidate_dose_cols = [c for c in candidate_dose_cols if c in all_full_df.columns and c != 'Dem_Age']

dose_rows = []
for col in candidate_dose_cols:
    g0 = all_full_df[all_full_df['KT_Group'] == '0_Non-AG'][col].mean()
    g1 = all_full_df[all_full_df['KT_Group'] == '1_C1 (Mild)'][col].mean()
    g2 = all_full_df[all_full_df['KT_Group'] == '2_C2-C3 (Moderate)'][col].mean()
    g3 = all_full_df[all_full_df['KT_Group'] == '3_O-type (Severe)'][col].mean()

    is_monotonic_inc = (g0 < g1 < g2 < g3)
    rho, p_trend = stats.spearmanr(all_full_df['Severity_Rank'], all_full_df[col], nan_policy='omit')

    dose_rows.append({
        'Feature': col,
        f'Non_AG (n={n_g0})': round(g0, 3),
        f'C1_Mild (n={n_g1})': round(g1, 3),
        f'C2_C3_Mod (n={n_g2})': round(g2, 3),
        f'O_Type_Sev (n={n_g3})': round(g3, 3),
        'Progression_Pattern': f"{g0:.3f} -> {g1:.3f} -> {g2:.3f} -> {g3:.3f}",
        'Strictly_Monotonic_Increase': is_monotonic_inc,
        'Spearman_r': round(rho, 3),
        'p_trend': "<0.0001" if p_trend < 0.0001 else f"{p_trend:.4f}"
    })

dose_df = pd.DataFrame(dose_rows).sort_values(
    by=['Strictly_Monotonic_Increase', 'Spearman_r'], ascending=[False, False]
)
print(f"\nTop 15 triệu chứng/đặc trưng có quan hệ Đáp ứng - Liều (Non-AG:{n_g0} -> C1:{n_g1} -> C2-C3:{n_g2} -> O:{n_g3}):")
print(dose_df.head(15)[['Feature', 'Progression_Pattern', 'Strictly_Monotonic_Increase', 'p_trend']].to_string(index=False))
dose_df.to_csv('Result6_Dose_Response_Features.csv', index=False)

# ==============================================================================
# ISSUE 7: TRUE NESTED CROSS-VALIDATION SENSITIVITY ANALYSIS (ZERO LEAKAGE)
# ==============================================================================
print("\n" + "="*80)
print("ISSUE 7: TRUE NESTED CROSS-VALIDATION (IN-LOOP 1-SE LASSO VS OUT-OF-LOOP)")
print("="*80)

try:
    train_nc = pd.read_csv('Train_No_Collinear.csv')
except FileNotFoundError:
    train_nc = train_full.copy()

target_drop_cols = [c for c in ['Target_AG', 'TCM_Syndromes_1', 'TCM_Syndromes_2', 'TM_Syndromes_1', 'TM_Syndromes_2'] if c in train_nc.columns]
X_train_nc = train_nc.drop(columns=target_drop_cols).values
y_train_nc = train_nc['Target_AG'].values

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
outer_splits = list(outer_cv.split(X_train_nc, y_train_nc))

C_grid = np.logspace(-3, 2, 100)
fold_in_loop_data = []
for f_idx, (tr_idx, va_idx) in enumerate(outer_splits, 1):
    sc_fold = StandardScaler()
    X_tr_f = sc_fold.fit_transform(X_train_nc[tr_idx])
    X_va_f = sc_fold.transform(X_train_nc[va_idx])
    y_tr_f, y_va_f = y_train_nc[tr_idx], y_train_nc[va_idx]

    lcv = LogisticRegressionCV(
        Cs=C_grid, cv=5, penalty='l1', solver='liblinear',
        scoring='neg_log_loss', random_state=42, max_iter=2000, n_jobs=-1
    )
    lcv.fit(X_tr_f, y_tr_f)
    cv_dev = -lcv.scores_[1]
    mean_dev = np.mean(cv_dev, axis=0)
    se_dev = np.std(cv_dev, axis=0) / np.sqrt(5)
    min_i = np.argmin(mean_dev)
    idx_1se = np.where(mean_dev <= mean_dev[min_i] + se_dev[min_i])[0][0]
    best_C_1se = C_grid[idx_1se]

    lr_sel = LogisticRegression(penalty='l1', solver='liblinear', C=best_C_1se, random_state=42, max_iter=2000)
    lr_sel.fit(X_tr_f, y_tr_f)
    mask = (lr_sel.coef_[0] != 0)
    if mask.sum() == 0:
        mask = np.ones(X_tr_f.shape[1], dtype=bool)
    print(f" -> Outer Fold {f_idx}: In-Loop LASSO 1-SE C={best_C_1se:.4f} | Selected {int(mask.sum())} features")
    fold_in_loop_data.append((X_tr_f[:, mask], y_tr_f, X_va_f[:, mask], y_va_f))

fresh_9_for_cv = get_9_fresh_models()
nested_cv_rows = []
for m_name, m_estimator in fresh_9_for_cv.items():

    out_loop_scores = cross_val_score(clone(m_estimator), X_train_k, y_train, cv=outer_cv, scoring='roc_auc', n_jobs=-1)

    in_loop_scores = []
    for X_tr_sel, y_tr_f, X_va_sel, y_va_f in fold_in_loop_data:
        m_fold = clone(m_estimator)
        m_fold.fit(X_tr_sel, y_tr_f)
        p_va = m_fold.predict_proba(X_va_sel)[:, 1]
        in_loop_scores.append(roc_auc_score(y_va_f, p_va))

    mean_out = float(np.mean(out_loop_scores))
    mean_in  = float(np.mean(in_loop_scores))
    optimism_bias = mean_out - mean_in

    nested_cv_rows.append({
        'Model': m_name,
        'Out_of_Loop_CV_AUC (Mean ± SD)': f"{mean_out:.4f} ± {np.std(out_loop_scores):.4f}",
        'In_Loop_Nested_CV_AUC (Mean ± SD)': f"{mean_in:.4f} ± {np.std(in_loop_scores):.4f}",
        'Selection_Optimism_Bias (Delta_AUC)': f"{optimism_bias:+.4f}"
    })

nested_cv_df = pd.DataFrame(nested_cv_rows)
print("\n" + nested_cv_df.to_string(index=False))
nested_cv_df.to_csv('Result7_Nested_CV_Sensitivity_Analysis.csv', index=False)
print("-> Saved Nested CV comparison table to 'Result7_Nested_CV_Sensitivity_Analysis.csv'")