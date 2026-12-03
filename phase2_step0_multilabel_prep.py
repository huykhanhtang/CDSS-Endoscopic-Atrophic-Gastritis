import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. LOAD PROCESSED DATASETS (FROM PHASE 1 - STEP 1)
# ==============================================================================
print("PHASE 2 - STEP 0: MULTI-LABEL DATA TRANSFORMATION")
print("Loading preprocessed datasets from Phase 1...")

try:
    train_df = pd.read_csv('Processed_Train_Dual_Targets.csv')
    val_df = pd.read_csv('Processed_Val_Dual_Targets.csv')
    test_df = pd.read_csv('Processed_Test_Dual_Targets.csv')
    print(f"✅ Loaded datasets -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)} (Total: {len(train_df)+len(val_df)+len(test_df)})")
except FileNotFoundError:
    print("❌ ERROR: 'Processed_..._Dual_Targets.csv' files not found. Please check Step 1 of Phase 1.")
    exit()

# ==============================================================================
# 2. COMBINE DUAL SYNDROME COLUMNS INTO A LIST
# ==============================================================================
print("\nConsolidating TCM Syndromes into a unified format...")

def extract_syndrome_list(row):
    syndromes = []
    if pd.notna(row['TCM_Syndromes_1']) and str(row['TCM_Syndromes_1']).strip() != '':
        syndromes.append(str(row['TCM_Syndromes_1']).strip())
    if pd.notna(row['TCM_Syndromes_2']) and str(row['TCM_Syndromes_2']).strip() != '':
        syndromes.append(str(row['TCM_Syndromes_2']).strip())
    return list(set(syndromes))

train_df['Syndrome_List'] = train_df.apply(extract_syndrome_list, axis=1)
val_df['Syndrome_List'] = val_df.apply(extract_syndrome_list, axis=1)
test_df['Syndrome_List'] = test_df.apply(extract_syndrome_list, axis=1)

# ==============================================================================
# 3. APPLY MULTI-LABEL BINARIZER (THE OVR FOUNDATION)
# ==============================================================================
print("\nApplying MultiLabelBinarizer to create independent targets...")

mlb = MultiLabelBinarizer()
mlb.fit(train_df['Syndrome_List'])
syndrome_classes = mlb.classes_

print(f"Detected {len(syndrome_classes)} unique TCM Syndromes:")
for cls in syndrome_classes:
    print(f" - {cls}")

train_class_set = set(syndrome_classes)
for split_name, df_chk in [('Validation', val_df), ('Test', test_df)]:
    split_classes = set(c for lst in df_chk['Syndrome_List'] for c in lst)
    unseen = split_classes - train_class_set
    assert len(unseen) == 0, f"❌ Detected unseen labels in {split_name} set not present in Train: {unseen}"

def transform_and_format(df, dataset_name):
    encoded_matrix = mlb.transform(df['Syndrome_List'])
    target_columns = [f"Target_TCM_{cls}" for cls in syndrome_classes]
    encoded_df = pd.DataFrame(encoded_matrix, columns=target_columns, index=df.index)

    cols_to_drop = ['TCM_Syndromes_1', 'TCM_Syndromes_2', 'Syndrome_List']
    final_df = pd.concat([df.drop(columns=cols_to_drop), encoded_df], axis=1)

    print(f"{dataset_name} transformed successfully. New shape: {final_df.shape}")
    return final_df, target_columns

train_ml, generated_targets = transform_and_format(train_df, "Training Set")
val_ml, _ = transform_and_format(val_df, "Validation Set")
test_ml, _ = transform_and_format(test_df, "Test Set")

print("\n--- Multi-label Integrity Check (Sanity Check) ---")
all_targets = pd.concat([train_ml[generated_targets], val_ml[generated_targets], test_ml[generated_targets]])
label_card = all_targets.sum(axis=1).value_counts().sort_index()
for k_lbl, cnt in label_card.items():
    print(f" -> Number of patients with exactly {k_lbl} labels: {cnt} / {len(all_targets)} ({cnt/len(all_targets)*100:.2f}%)")

prev_df = pd.DataFrame({
    'Syndrome': [c.replace('Target_TCM_', '') for c in generated_targets],
    'Train (n)': train_ml[generated_targets].sum().values,
    'Val (n)':   val_ml[generated_targets].sum().values,
    'Test (n)':  test_ml[generated_targets].sum().values,
    'Total (n)': all_targets.sum().values
})
print("\nFrequency distribution of the 6 TCM patterns across the 3 sets:")
print(prev_df.to_string(index=False))

# ==============================================================================
# 4. EXPORT MULTI-LABEL DATASETS
# ==============================================================================
print("\nExporting datasets for Phase 2 - Step 1 (TCM LASSO)...")

train_ml.to_csv('Phase2_Train_MultiLabel.csv', index=False)
val_ml.to_csv('Phase2_Val_MultiLabel.csv', index=False)
test_ml.to_csv('Phase2_Test_MultiLabel.csv', index=False)

with open('Phase2_Target_Columns.txt', 'w', encoding='utf-8') as f:
    for target in generated_targets:
        f.write(f"{target}\n")

print("--------------------------------------------------")
print("✅ PHASE 2 - STEP 0 COMPLETED SUCCESSFULLY.")
print("Files Generated:")
print("1. Phase2_Train_MultiLabel.csv")
print("2. Phase2_Val_MultiLabel.csv")
print("3. Phase2_Test_MultiLabel.csv")
print("4. Phase2_Target_Columns.txt")
print("--------------------------------------------------")