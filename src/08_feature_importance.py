import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(base_dir, 'data', 'processed')
models_dir = os.path.join(base_dir, 'models')
results_dir = os.path.join(base_dir, 'results')

def analyze_importance():
    print("================================================================")
    print("   PHASE 8: FEATURE IMPORTANCE ANALYSIS (EXPLAINABILITY)")
    print("================================================================")
    
    # LOAD MODEL & FEATURES
    print("Loading resources...")
    # Your model was saved as a Dictionary containing the model AND the threshold
    model_package = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
    model = model_package['model'] # Extract the actual XGBoost object
    
    feature_names = joblib.load(os.path.join(processed_dir, 'feature_names.pkl'))

    # XTRACT IMPORTANCE
    # XGBoost provides "Gain" (How much accuracy improved when this feature was used)
    importance = model.feature_importances_
    
    # --- DISPLAY MAPPING ---
    FEATURE_DISPLAY_NAMES = {
        'hour_of_day': 'Hour of Day (0-23)',
        'day_of_week': 'Day of Week',
        'device_type': 'Device Type',
        'device_conn_type': 'Connection Type',
        'banner_pos': 'Banner Position',
        'pixel_area_bin_freq': 'Ad Size (Binned)',
        'app_category_freq': 'App Category (Popularity)',
        'site_category_freq': 'Site Category (Popularity)',
        'device_model_freq': 'Device Model (Popularity)',
        'app_id_freq': 'App ID (Popularity)',
        'site_id_freq': 'Site ID IDs (Popularity)',
        'device_x_app_freq': 'Device x App Interaction',
        'app_x_site_freq': 'App x Site Interaction',
        'C14_freq': 'Anon. Context 14 (Likely OS)',
        'C17_freq': 'Anon. Context 17 (Likely Screen)',
        'C19_freq': 'Anon. Context 19',
        'C20_freq': 'Anon. Context 20',
        'C21_freq': 'Anon. Context 21'
    }
    
    def format_feature_name(col_name):
        return FEATURE_DISPLAY_NAMES.get(col_name, col_name)

    # Apply mapping
    feature_names_display = [format_feature_name(f) for f in feature_names]

    # Create DataFrame
    df_imp = pd.DataFrame({
        'Feature': feature_names_display,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)

    print("\n[1] TOP 10 PREDICTIVE FEATURES")
    print(df_imp.head(10))

    # VALIDATION OF THESIS HYPOTHESIS---
    print("\n[2] HYPOTHESIS CHECK")
    
    # Check if Interaction Features made it to the top
    interactions = ['device_x_app_freq', 'app_x_site_freq']
    top_20 = df_imp['Feature'].head(20).tolist()
    
    found_interactions = [f for f in interactions if f in top_20]
    
    if found_interactions:
        print(f"    -> SUCCESS: Interaction Features found in Top 20: {found_interactions}")
        print("       This proves that 'Contextual Combinations' are valuable signals.")
    else:
        print("    -> NOTE: Interaction features not in Top 20. Simple features dominated.")

    # Check Behavioral Proxies
    proxies = ['app_category_freq', 'hour_of_day', 'device_conn_type_freq', 'device_type_freq']
    found_proxies = [f for f in proxies if f in top_20]
    print(f"    -> Behavioral Proxies found: {found_proxies}")

    # PLOT 
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=df_imp.head(15), palette='viridis')
    plt.title('Drivers of Engagement: XGBoost Feature Importance')
    plt.xlabel('Relative Information Gain')
    plt.ylabel('Feature')
    
    save_path = os.path.join(results_dir, 'feature_importance_final.png')
    plt.savefig(save_path)
    print(f"\n    -> Saved Plot to {save_path}")

if __name__ == "__main__":
    analyze_importance()
    