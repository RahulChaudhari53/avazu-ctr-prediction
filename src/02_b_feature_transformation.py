import pandas as pd
import os

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_path = os.path.join(base_dir, 'data', 'train_cleaned.csv')
output_path = os.path.join(base_dir, 'data', 'train_prepared.csv')

def transform_features():
    print("--- PHASE 3 (Part 2): FEATURE TRANSFORMATION ---")
    print("Loading cleaned data...")
    df = pd.read_csv(input_path)

    # TEMPORAL PARSING (The "Urban Routine" Signal) ---
    print("\n[1] TEMPORAL FEATURE ENGINEERING")
    # Format is YYMMDDHH
    df['hour_str'] = df['hour'].astype(str)
    
    # Extract Hour (Last 2 chars)
    df['hour_of_day'] = df['hour_str'].str[-2:].astype(int)
    
    # Extract Day (Middle 2 chars) - Useful to see daily variance
    df['day_of_week'] = df['hour_str'].str[4:6].astype(int)
    
    # Drop original raw column to save memory
    df.drop(['hour', 'hour_str'], axis=1, inplace=True)
    print(f"Created 'hour_of_day' and 'day_of_week'. Dropped raw 'hour'.")

    # INTERACTION FEATURES (The "Complex Behavior" Signal)
    print("\n[2] CREATING INTERACTION FEATURES")
    print("Combining columns to capture non-linear context...")
    
    # Thesis Argument: "A user's behavior on a specific device type depends on what app they are using."
    df['device_x_app'] = df['device_type'].astype(str) + '_' + df['app_category']
    print("Created 'device_x_app' (Device Type x App Category)")
    
    # Thesis Argument: "App usage behavior varies by the site context."
    df['app_x_site'] = df['app_category'] + '_' + df['site_category']
    print("Created 'app_x_site' (App Category x Site Category)")

    # SIZE & PIXEL CALCULATIONS
    print("\n[3] VISUAL CONTEXT")
    # C15 is width, C16 is height. 
    # Create 'pixel_area' to see if "Big Ads" get more clicks.
    df['pixel_area'] = df['C15'] * df['C16']
    

    df['pixel_area_bin'] = pd.cut(df['pixel_area'], bins=5, labels=False)
    
    df.drop(['C15', 'C16', 'pixel_area'], axis=1, inplace=True)
    print("Created 'pixel_area_bin' (Binned). Dropped raw C15/C16/pixel_area.")

    print(f"\n[4] SAVING PREPARED DATA")
    print(f"Final Shape: {df.shape}")
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    transform_features()