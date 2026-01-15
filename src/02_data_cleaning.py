import pandas as pd
import os

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_path = os.path.join(base_dir, 'data', 'train_sample.csv')
output_path = os.path.join(base_dir, 'data', 'train_cleaned.csv')

def clean_data():
    print("--- PHASE 3: DATA CLEANING & PREPARATION ---")
    print("Loading raw sample...")
    df = pd.read_csv(input_path)
    initial_rows = len(df)

    # --- 1. HANDLING REDUNDANCY (Dissertation Insight) ---
    print("\n[1] FEATURE SELECTION (Based on Profiling)")
    # We found app_id perfectly predicts app_domain
    print("Dropping 'app_domain' (Redundant with app_id).")
    df.drop('app_domain', axis=1, inplace=True)
    
    # Drop ID
    print("Dropping 'id' (Non-predictive).")
    df.drop('id', axis=1, inplace=True)

    # --- 2. OUTLIER DETECTION (Bot Filtering) ---
    print("\n[2] OUTLIER DETECTION (Bot Filtering)")
    # Logic: An IP address appearing > 1000 times in a small sample 
    # is statistically likely to be a non-human script/crawler.
    
    ip_counts = df['device_ip'].value_counts()
    bot_threshold = 1000 # Strict threshold for 1M rows
    suspicious_ips = ip_counts[ip_counts > bot_threshold].index
    
    print(f"IPs appearing > {bot_threshold} times: {len(suspicious_ips)}")
    
    # Filter them out
    df_clean = df[~df['device_ip'].isin(suspicious_ips)]
    removed = initial_rows - len(df_clean)
    
    print(f"Removed {removed} rows ({removed/initial_rows:.2%}) of likely bot traffic.")

    # --- 3. HANDLING MISSING VALUES ---
    # Avazu doesn't have standard NaNs usually, but let's be safe
    print("\n[3] HANDLING MISSING VALUES")
    null_counts = df_clean.isnull().sum().sum()
    if null_counts > 0:
        print(f"Found {null_counts} empty cells. Filling with Mode/0.")
        df_clean.fillna(0, inplace=True)
    else:
        print("No standard missing values found.")

    # --- 4. SAVE ---
    print(f"\n[4] SAVING CLEANED DATA")
    print(f"Final Shape: {df_clean.shape}")
    df_clean.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    clean_data()