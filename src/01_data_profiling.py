import pandas as pd
import numpy as np
import os

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, 'data', 'train_sample.csv')

def profile_data():
    print("================================================================")
    print("   DISSERTATION DATA PROFILING REPORT: AVAZU DATASET")
    print("================================================================")
    print(f"Loading {data_path}...\n")
    df = pd.read_csv(data_path)
    rows, cols = df.shape

    # --- SECTION 1: STRUCTURAL INTEGRITY ---
    print(f"[1] STRUCTURAL INTEGRITY")
    print(f"    Dimensions: {rows:,} Rows x {cols} Columns")
    ratio = rows / cols
    print(f"    Row-to-Feature Ratio: {ratio:.1f}")
    if ratio < 50:
        print("    -> CRITICAL WARNING: 'Wide' dataset detected. High risk of overfitting.")
    else:
        print("    -> STATUS: Robust 'Tall' structure suitable for generalization.")

    # --- SECTION 2: FEATURE TYPE & CARDINALITY ---
    print(f"\n[2] FEATURE TYPE & CARDINALITY ANALYSIS")
    print("    Investigating 'Curse of Dimensionality' risks...")
    
    unique_counts = df.nunique()
    high_card_cols = []
    
    print(f"    {'Column':<20} | {'Unique Values':<15} | {'Type Inference'}")
    print("    " + "-"*60)
    
    for col in df.columns:
        n_unique = unique_counts[col]
        dtype = df[col].dtype
        
        # Inference Logic
        if n_unique == 2:
            inference = "Binary"
        elif n_unique < 50 and pd.api.types.is_numeric_dtype(df[col]):
            inference = "Categorical (Ordinal/Nominal)"
        elif n_unique > 10000:
            inference = "High-Dimensional Categorical"
            high_card_cols.append(col)
        else:
            inference = "Continuous / Dense Categorical"
            
        print(f"    {col:<20} | {n_unique:<15} | {inference}")

    if high_card_cols:
        print(f"\n    -> THESIS NOTE: {len(high_card_cols)} columns exhibit extreme cardinality.")
        print(f"       Action Required: One-Hot Encoding is prohibited. Use Frequency/Target Encoding.")

    # --- SECTION 3: VARIANCE ANALYSIS (Feature Utility) ---
    print(f"\n[3] VARIANCE & DOMINANCE ANALYSIS (Identifying Useless Features)")
    print("    Checking for 'Near-Zero Variance' (features that rarely change)...")
    
    low_variance_cols = []
    print(f"    {'Column':<20} | {'Dominant Value':<15} | {'% Dominance'}")
    print("    " + "-"*60)
    
    for col in df.columns:
        # Get the most frequent value and its percentage
        top_val_count = df[col].value_counts(normalize=True).iloc[0]
        top_val = df[col].value_counts().index[0]
        
        if top_val_count > 0.90: # If one value is >90% of data
            print(f"    {col:<20} | {str(top_val):<15} | {top_val_count:.2%}")
            low_variance_cols.append(col)
            
    if low_variance_cols:
        print(f"\n    -> INSIGHT: The columns {low_variance_cols} offer low information gain.")
        print("       Action: Consider dropping if dominance > 99%, or treat as 'Rare Event' features.")

    # --- SECTION 4: REDUNDANCY ANALYSIS (Multicollinearity Check) ---
    print(f"\n[4] REDUNDANCY ANALYSIS (Hierarchical Integrity)")
    print("    Checking if ID columns perfectly predict Domain/Category columns...")
    
    # Function to check if Col A -> Col B is a 1-to-1 mapping
    def check_redundancy(col_a, col_b):
        # Group by A, count unique B. If max unique B is 1, then A determines B.
        mapping = df.groupby(col_a)[col_b].nunique().max()
        if mapping == 1:
            print(f"    -> REDUNDANCY FOUND: '{col_a}' perfectly predicts '{col_b}'.")
            print(f"       Thesis Decision: Keeping both introduces multicollinearity. We should likely drop '{col_b}'.")
        else:
            print(f"    -> Independent: '{col_a}' does NOT perfectly predict '{col_b}' (Max mapping: {mapping}).")

    check_redundancy('app_id', 'app_domain')
    check_redundancy('site_id', 'site_domain')

    # --- SECTION 5: SYSTEMATIC MISSINGNESS (The Privacy/Anonymity Check) ---
    print(f"\n[5] SYSTEMATIC MISSINGNESS & PRIVACY")
    
    anon_device = len(df[df['device_id'] == 'a99f214a'])
    anon_pct = (anon_device / rows) * 100
    
    null_app = len(df[df['app_id'] == 'ecad2386']) # 'ecad2386' is null/unknown for app
    null_site = len(df[df['site_id'] == '85f751fd']) # '85f751fd' is null/unknown for site
    
    print(f"    Anonymous Devices (id='a99f214a'): {anon_pct:.2f}%")
    print(f"    Null App Context:  {(null_app/rows)*100:.2f}%")
    print(f"    Null Site Context: {(null_site/rows)*100:.2f}%")
    
    print("\n    -> THESIS JUSTIFICATION: The high % of anonymous devices proves we cannot rely on user history.")
    print("       We must rely on the 'Context' (App/Site) which has better coverage.")

    # --- SECTION 6: THE 'C' COLUMN MYSTERY ---
    print(f"\n[6] ANONYMIZED FEATURE INSPECTION ('C' Columns)")
    print("    Determining if C1, C14-C21 are Categorical or Numerical...")
    
    c_cols = [col for col in df.columns if col.startswith('C') and col != 'click']
    print(f"    {'Column':<10} | {'Type'}")
    for col in c_cols:
        n_uniq = df[col].nunique()
        if n_uniq < 50:
            c_type = "Categorical (Low Card)"
        else:
            c_type = "Categorical (High Card) - Likely Hashed IDs/Dimensions"
        print(f"    {col:<10} | {c_type}")

    print("\n================================================================")
    print("   END OF PROFILING REPORT")
    print("================================================================")

if __name__ == "__main__":
    profile_data()