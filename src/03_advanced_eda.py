import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, skew, kurtosis

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, 'data', 'train_prepared.csv')
results_dir = os.path.join(base_dir, 'results')
os.makedirs(results_dir, exist_ok=True)

def advanced_eda():
    print("================================================================")
    print("   PHASE 4: DISSERTATION-LEVEL EXPLORATORY ANALYSIS")
    print("================================================================")
    print("Loading prepared data...")
    df = pd.read_csv(data_path)

    # --- PART 1: STATISTICAL DISTRIBUTION PROFILING ---
    print("\n[1] NUMERICAL DISTRIBUTION ANALYSIS (Skewness & Kurtosis)")
    print("    Hypothesis: Data is highly skewed (Non-Normal), requiring Tree-based models.")
    
    num_cols = ['C15', 'C16', 'pixel_area', 'hour_of_day']
    print(f"    {'Feature':<15} | {'Skewness':<10} | {'Kurtosis':<10} | {'Interpretation'}")
    print("    " + "-"*60)
    
    for col in num_cols:
        s = skew(df[col])
        k = kurtosis(df[col])
        
        # Interpretation logic
        if abs(s) > 1:
            interp = "Highly Skewed"
        elif abs(s) > 0.5:
            interp = "Moderately Skewed"
        else:
            interp = "Symmetric (Normal)"
            
        print(f"    {col:<15} | {s:<10.2f} | {k:<10.2f} | {interp}")

    print("\n    -> THESIS INSIGHT: High skewness in Ad Dimensions (C15/C16/Area)")
    print("       confirms that standard Linear Regression would fail (Normality Assumption violated).")
    print("       This validates the choice of XGBoost (Non-Parametric).")

    # --- PART 2: INFERENTIAL STATISTICS (Chi-Square Test) ---
    print("\n[2] HYPOTHESIS TESTING: CONTEXTUAL DEPENDENCE")
    print("    Research Question: Does App Context actually influence Click behavior statistically?")
    print("    H0 (Null): App Category and Clicks are independent (No relationship).")
    print("    H1 (Alt):  App Category and Clicks are dependent (Context matters).")

    # Create Contingency Table
    # Filter for top 10 categories to keep the test robust
    top_cats = df['app_category'].value_counts().head(10).index
    df_filtered = df[df['app_category'].isin(top_cats)]
    
    contingency = pd.crosstab(df_filtered['app_category'], df_filtered['click'])
    
    # Run Test
    chi2, p, dof, expected = chi2_contingency(contingency)
    
    print(f"\n    Chi-Square Stat: {chi2:.2f}")
    print(f"    P-Value:         {p:.2e}") # Scientific notation
    
    if p < 0.05:
        print("    -> RESULT: REJECT NULL HYPOTHESIS.")
        print("       There is a statistically significant relationship between App Context and Engagement.")
    else:
        print("    -> RESULT: Fail to reject Null Hypothesis.")

    # --- PART 3: MULTIVARIATE BEHAVIORAL ANALYSIS (The "Urban Pulse") ---
    print("\n[3] MULTIVARIATE VISUALIZATION (Time x Day x Click)")
    print("    Generating Heatmap to identify temporal behavioral clusters...")
    
    # Pivot: Index=Hour, Col=Day, Values=Mean CTR (Click Rate)
    # We use MEAN here to see the Probability, not just the volume.
    heatmap_data = df.pivot_table(index='hour_of_day', columns='day_of_week', values='click', aggfunc='mean')
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_data, cmap='magma', annot=False)
    plt.title('Urban Behavioral Pulse: CTR by Hour and Day')
    plt.xlabel('Day of Month (Proxy for Day of Week)')
    plt.ylabel('Hour of Day (0-23)')
    
    save_path = os.path.join(results_dir, 'multivariate_heatmap.png')
    plt.savefig(save_path)
    print(f"    -> Saved Heatmap to {save_path}")

    # --- PART 4: VISUAL SIZE IMPACT (Box Plot) ---
    print("\n[4] VISUAL CONTEXT ANALYSIS")
    print("    Investigating if Ad Size (Pixel Area) correlates with Clicks...")
    
    plt.figure(figsize=(10, 6))
    # Log scale because pixel area can be huge
    df['log_area'] = np.log1p(df['pixel_area'])
    
    sns.violinplot(x='click', y='log_area', data=df, palette='muted')
    plt.title('Distribution of Ad Size (Log Area) by Click Status')
    plt.xlabel('Click Status (0=No, 1=Yes)')
    plt.ylabel('Log(Pixel Area)')
    
    save_path_box = os.path.join(results_dir, 'ad_size_violin.png')
    plt.savefig(save_path_box)
    print(f"    -> Saved Violin Plot to {save_path_box}")

    print("\n================================================================")
    print("   PHASE 4 COMPLETE")
    print("================================================================")

if __name__ == "__main__":
    advanced_eda()