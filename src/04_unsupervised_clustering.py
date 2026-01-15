import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, 'data', 'train_prepared.csv')
results_dir = os.path.join(base_dir, 'results')

def run_clustering():
    print("================================================================")
    print("   PHASE 5: UNSUPERVISED LEARNING & SEGMENTATION")
    print("================================================================")
    print("Loading data...")
    # Load a sample for clustering (Clustering 1M rows is heavy, let's take 50k for pattern discovery)
    df_full = pd.read_csv(data_path)
    df = df_full.sample(50000, random_state=42).copy()
    
    print(f"Analyzing sub-sample of {len(df)} users for segmentation logic.")

    # --- 1. DATA PREP FOR CLUSTERING ---
    # Clustering implies distance. We need numbers only.
    # We select 'Behavioral' features to find Behavioral Segments.
    features = ['hour_of_day', 'day_of_week', 'device_type', 'C15', 'C16', 'banner_pos']
    
    # We also need to encode App Category because it's a string
    # Using Label Encoding just for clustering visualization
    le = LabelEncoder()
    df['app_cat_code'] = le.fit_transform(df['app_category'])
    features.append('app_cat_code')
    
    X = df[features]

    # Standardize (Scale) the data
    # K-Means fails if one column is 0-23 (Hour) and another is 0-1000 (Pixels)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- 2. K-MEANS CLUSTERING ---
    # We arbitrarily choose k=3 to find "Low", "Med", "High" value groups
    print("\n[1] Running K-Means Clustering (k=3)...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df['cluster'] = clusters
    
    # Analyze the Clusters (The "Persona" Discovery)
    print("\n    CLUSTER PROFILING (Who are these groups?)")
    print("    -----------------------------------------")
    # Group by cluster and calculate mean values to understand them
    profile = df.groupby('cluster')[['click', 'hour_of_day', 'C16', 'device_type']].mean()
    print(profile)
    
    print("\n    -> THESIS INSIGHT: Look at the 'click' column in the table above.")
    print("       One cluster should have a higher Click Rate than others.")
    print("       This represents our 'High Value Target' found purely by math.")

    # --- 3. PCA VISUALIZATION (Dimensionality Reduction) ---
    # Lesson 6 Requirement: "Techniques like PCA..."
    print("\n[2] Performing PCA (Principal Component Analysis)...")
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    df['pca_1'] = components[:, 0]
    df['pca_2'] = components[:, 1]
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x='pca_1', y='pca_2', hue='cluster', data=df, palette='viridis', alpha=0.6)
    plt.title('User Segmentation Map (PCA + K-Means)')
    plt.xlabel('Principal Component 1 (Variance A)')
    plt.ylabel('Principal Component 2 (Variance B)')
    
    save_path = os.path.join(results_dir, 'cluster_pca.png')
    plt.savefig(save_path)
    print(f"    -> Saved PCA Cluster Map to {save_path}")

    print("\n================================================================")
    print("   PHASE 5 COMPLETE")
    print("================================================================")

if __name__ == "__main__":
    run_clustering()