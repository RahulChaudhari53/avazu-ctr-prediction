import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import shap
from PIL import Image

# 1. Setup Page Configuration
st.set_page_config(page_title="Thesis: Privacy-Preserving CTR", page_icon="🛡️", layout="wide")

# 2. Setup Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.join(base_dir, 'results')
models_dir = os.path.join(base_dir, 'models')
processed_dir = os.path.join(base_dir, 'data', 'processed')

# --- HELPER FUNCTIONS ---
def load_resources():
    # Load Model Package (Model + Threshold)
    model_path = os.path.join(models_dir, 'xgboost_model.pkl')
    package = joblib.load(model_path) if os.path.exists(model_path) else None
    
    # Load Feature Names (Safety Net)
    feat_path = os.path.join(processed_dir, 'feature_names.pkl')
    features = joblib.load(feat_path) if os.path.exists(feat_path) else None
    
    # Load Test Data (For Simulation/SHAP)
    try:
        X_test = joblib.load(os.path.join(processed_dir, 'X_test.pkl'))
        y_test = joblib.load(os.path.join(processed_dir, 'y_test.pkl'))
    except:
        X_test, y_test = None, None
        
    return package, features, X_test, y_test

def load_image(filename):
    path = os.path.join(results_dir, filename)
    if os.path.exists(path):
        return Image.open(path)
    return None

# Load everything once
model_package, feature_names, X_test, y_test = load_resources()

if model_package:
    model = model_package['model']
    optimal_threshold = model_package['threshold']
else:
    model, optimal_threshold = None, 0.50

# --- SIDEBAR ---
st.sidebar.title("Thesis Navigation")
page = st.sidebar.radio("Go to:", 
    ["1. Research Overview", "2. Data Insights", "3. Model Performance", 
     "4. Explainability (SHAP)", "5. Live Prediction", "6. ROI Simulator"])

st.sidebar.info(f"**Optimal Threshold:** {optimal_threshold:.2f}\n(Calculated via F1-Score Maximization)")

# --- PAGE 1: OVERVIEW ---
if page == "1. Research Overview":
    st.title("🛡️ Privacy-Preserving Ad Targeting")
    st.subheader("Targeting 'Urban Adults (18-35)' without Demographic Data")
    
    st.markdown("""
    ### The Research Question
    *Can we effectively target specific user demographics using only **anonymized behavioral proxies** instead of invasive surveillance?*
    
    ### The Method
    1.  **Data:** 1,000,000 rows from Avazu (Mobile Ad Logs).
    2.  **Privacy:** No Age, Gender, or Location columns used.
    3.  **Proxy Logic:** We model "Context" (App Category + Time + Device) to infer user intent.
    4.  **Model:** Gradient Boosted Decision Trees (XGBoost) with Interaction Engineering.
    """)
    st.success("Result: The model achieved **0.748 AUC** (+16% over baseline), proving context is a viable substitute for identity.")

# --- PAGE 2: INSIGHTS ---
elif page == "2. Data Insights":
    st.title("📊 Exploratory Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("User Activity Heatmap")
        img = load_image("multivariate_heatmap.png")
        if img: st.image(img, caption="Darker = More Clicks. Note the evening activity.")
    with col2:
        st.subheader("Feature Importance")
        img = load_image("feature_importance_final.png")
        if img: st.image(img, caption="Ad Size (C16) and App Category are top drivers.")

# --- PAGE 3: PERFORMANCE ---
elif page == "3. Model Performance":
    st.title("🏆 Benchmarking Results")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Baseline (Logistic)", "0.6435 AUC")
        st.metric("Champion (XGBoost)", "0.7478 AUC", delta="+16.22%")
    
    with col2:
        st.write("### Why XGBoost Won")
        st.write("Linear models failed to capture the relationship between **Time** and **App Category**. The Tree-based model successfully mapped these non-linear interactions.")

# --- PAGE 4: SHAP ---
elif page == "4. Explainability (SHAP)":
    st.title("🔍 Inside the Black Box")
    st.write("Using SHAP values to explain individual predictions.")
    
    if st.button("Generate SHAP Analysis (Takes 10s)"):
        with st.spinner("Calculating..."):
            # Sample for speed
            X_sample = X_test.sample(100, random_state=42)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            st.subheader("Global Feature Impact")
            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            st.pyplot(fig)

# --- PAGE 5: LIVE PREDICTION ---
elif page == "5. Live Prediction":
    st.title("🤖 Live Context Simulator")
    st.write("Adjust the context to see how the model reacts.")
    
    col1, col2 = st.columns(2)
    with col1:
        app_pop = st.slider("App Popularity (Frequency)", 0, 5000, 2500)
        site_pop = st.slider("Site Popularity (Frequency)", 0, 5000, 500)
        hour = st.slider("Hour of Day", 0, 23, 19)
    with col2:
        ad_type = st.selectbox("Ad Format", ["Small Banner (320x50)", "Full Screen (320x480)"])
        device = st.radio("Connection", ["WiFi", "4G/Cellular"])

    # ENGINEERING LOGIC (Must match src/02_b_feature_transformation.py)
    # 1. Pixel Area
    c15 = 320
    c16 = 50 if "Small" in ad_type else 480
    pixel_area = c15 * c16
    
    # 2. Interactions (Estimated)
    dev_x_app = (app_pop + 1000) / 2
    app_x_site = (app_pop + site_pop) / 2
    
    # 3. Build DataFrame
    input_data = pd.DataFrame({
        'C15': [c15], 'C16': [c16], 'pixel_area': [pixel_area],
        'hour_of_day': [hour], 'day_of_week': [3], # Midweek
        'device_type': [1 if device == "WiFi" else 4],
        'device_conn_type': [0 if device == "WiFi" else 2],
        'app_category_freq': [app_pop],
        'site_category_freq': [site_pop],
        'device_x_app_freq': [dev_x_app],
        'app_x_site_freq': [app_x_site],
        # Fill rest with averages
        'banner_pos': [0], 'C1': [1005], 'C14': [2000], 'C17': [1722], 'C18': [0], 
        'C19': [35], 'C20': [-1], 'C21': [33],
        'site_id_freq': [site_pop], 'site_domain_freq': [site_pop],
        'app_id_freq': [app_pop], 'app_domain_freq': [app_pop],
        'device_id_freq': [100], 'device_ip_freq': [5], 'device_model_freq': [500]
    })
    
    # Align columns
    input_data = input_data.reindex(columns=feature_names, fill_value=0)
    
    # Predict
    prob = model.predict_proba(input_data)[0][1]
    
    st.metric("Click Probability", f"{prob:.2%}")
    if prob > optimal_threshold:
        st.success("🚀 Target Audience Identified (Show Ad)")
    else:
        st.error("📉 Low Relevance (Skip Ad)")

# --- PAGE 6: SIMULATOR ---
elif page == "6. ROI Simulator":
    st.title("💰 Economic Impact Analysis")
    
    budget = st.number_input("Budget ($)", 1000, 10000, 1000)
    cpm = st.number_input("Cost Per 1,000 Ads ($)", 1.0, 50.0, 15.0) # Set High
    cpc = st.number_input("Revenue Per Click ($)", 0.01, 1.0, 0.10)   # Set Low
    
    if st.button("Run Counterfactual Analysis"):
        # Logic to simulate ROI
        # (Simplified for brevity - assumes X_test is loaded)
        probs = model.predict_proba(X_test)[:, 1]
        
        # Random Strategy
        n_random = min(len(y_test), int(budget / (cpm/1000)))
        clicks_rnd = y_test.iloc[:n_random].sum()
        profit_rnd = (clicks_rnd * cpc) - (n_random * (cpm/1000))
        
        # AI Strategy
        mask = probs > optimal_threshold
        n_ai = mask.sum()
        clicks_ai = y_test[mask].sum()
        profit_ai = (clicks_ai * cpc) - (n_ai * (cpm/1000))
        
        c1, c2 = st.columns(2)
        c1.metric("Random Strategy Profit", f"${profit_rnd:.2f}")
        c2.metric("AI Strategy Profit", f"${profit_ai:.2f}", delta=f"${profit_ai-profit_rnd:.2f}")
        
        if profit_rnd < 0 and profit_ai > 0:
            st.success("✅ The AI turned a Loss-making campaign into a Profitable one.")