import pandas as pd
import os
import random

# Define paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, 'data')
train_path = os.path.join(data_dir, 'train.csv')
sample_path = os.path.join(data_dir, 'train_sample.csv')

def create_representative_sample():
    if not os.path.exists(train_path):
        print(f"ERROR: File not found at {train_path}")
        print("Please move 'train.csv' into the 'data' folder.")
        return

    print("--- STEP 1: DATA INGESTION ---")
    print(f"Scanning {train_path}...")
    print("Creating a 500,000 row random sample (approx 1-3 mins)...")
    
    # 5% probability to pick a row ensures we get enough data 
    # from the start, middle, and end of the file.
    p = 0.05 

    try:
        # skiprows logic: Keep header (0), then keep random rows based on p
        df = pd.read_csv(train_path, skiprows=lambda i: i > 0 and random.random() > p)
        
        # If we got more than 1_000k, trim it down to be exact
        target_size = 1_000_000
        if len(df) > target_size:
            print(f"  -> Sampled {len(df)} rows. Downsampling to exactly {target_size}...")
            df = df.sample(n=target_size, random_state=42)
            
        print(f"SUCCESS: Created {sample_path}")
        print(f"Final Shape: {df.shape}")
        
        # Save without index to keep it clean
        df.to_csv(sample_path, index=False)
        
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")

if __name__ == "__main__":
    create_representative_sample()