import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.ensemble import VotingClassifier

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD DATA AND SCALER
# ==============================================================================
print("Loading datasets and scaler...")

datasets = {
    'Training set': pd.read_csv('Train_Final_K_Features.csv'),
    'Internal validation set': pd.read_csv('Val_Final_K_Features.csv'),
    'Internal hold-out test set': pd.read_csv('Test_Final_K_Features.csv')
}

scaler = joblib.load('CDSS_Feature_Scaler.pkl')
feature_cols = list(scaler.feature_names_in_)

X_train = scaler.transform(datasets['Training set'][feature_cols])
y_train = datasets['Training set']['Target_AG'].values

# ==============================================================================
# 2. LOAD BASE MODELS AND RECONSTRUCT ENSEMBLES
# ==============================================================================
print("Loading 7 base models and reconstructing Ensembles...")

base_model_names = ['LogisticRegression', 'AdaBoost', 'BernoulliNB', 'KNeighbors', 'XGBoost', 'SVC', 'RandomForest']
models = {}

for name in base_model_names:
    models[name] = joblib.load(f'TunedModel_{name}.pkl')

ensemble_names = ['LogisticRegression', 'AdaBoost', 'BernoulliNB', 'RandomForest', 'SVC']
estimators_for_ensemble = [(name, models[name]) for name in ensemble_names]

print("Fitting Soft_Voting_Ensemble and loading saved Stacking Champion...")
models['Soft_Voting_Ensemble'] = VotingClassifier(estimators=estimators_for_ensemble, voting='soft', n_jobs=-1)
models['Soft_Voting_Ensemble'].fit(X_train, y_train)

models['Stacking_Ensemble'] = joblib.load('Final_CDSS_Screening_Model.pkl')

ordered_model_names = base_model_names + ['Soft_Voting_Ensemble', 'Stacking_Ensemble']

# ==============================================================================
# 3. GENERATE FIGURE WITH 3 SUBPLOTS
# ==============================================================================
print("Generating ROC Curves Subplots (300 DPI)...")

fig, axes = plt.subplots(1, 3, figsize=(22, 7))
panel_labels = ['(A)', '(B)', '(C)']

colors = sns.color_palette("husl", 9)
color_map = {name: colors[i] for i, name in enumerate(ordered_model_names)}

for idx, (set_name, df) in enumerate(datasets.items()):
    ax = axes[idx]
    y_true = df['Target_AG'].values
    X_scaled = scaler.transform(df[feature_cols])

    for model_name in ordered_model_names:
        y_proba = models[model_name].predict_proba(X_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)

        lw = 3.0 if 'Stacking' in model_name else 1.5
        ls = '-' if 'Ensemble' in model_name else '--'

        display_name = model_name.replace('_Ensemble', '').replace('_', ' ')

        ax.plot(fpr, tpr, color=color_map[model_name], lw=lw, linestyle=ls,
                label=f'{display_name} (AUC = {auc:.3f})')

    ax.plot([0, 1], [0, 1], color='gray', linestyle=':', lw=1.5)
    ax.set_title(f'{panel_labels[idx]} {set_name}', fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel('1 - Specificity', fontsize=13)
    ax.set_ylabel('Sensitivity', fontsize=13)
    ax.legend(loc='lower right', fontsize=9, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Figure_3_Step12_ROC_Curves_Subplots.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Saved 'Figure_3_Step12_ROC_Curves_Subplots.png'")