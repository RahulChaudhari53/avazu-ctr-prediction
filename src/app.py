import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from PIL import Image

# 1. Setup Page Configuration
st.set_page_config(page_title="Urban Pulse AI", page_icon="None", layout="wide")

# Inject FontAwesome (Professional Icons)
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
""", unsafe_allow_html=True)

# Setup Paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.join(base_dir, 'results')
models_dir = os.path.join(base_dir, 'models')
processed_dir = os.path.join(base_dir, 'data', 'processed')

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

#  SIDEBAR 
st.sidebar.title("Urban Pulse AI Settings")
page = st.sidebar.radio("Go to:", 
    ["1. Research Overview", "2. Data Insights", "3. Model Performance", 
     "4. Algorithmic Transparency & Bias Audit", "5. Live Simulator", "6. Economic Viability Validation"])

st.sidebar.info(f"**Optimal Threshold:** {optimal_threshold:.2f}\n(Calculated via F1-Score Maximization)")

# Make features human-readable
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
    'site_id_freq': 'Site ID (Popularity)',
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

#  PAGE 1: OVERVIEW 
if page == "1. Research Overview":
    st.markdown("# <i class='fas fa-shield-alt'></i> Urban Pulse AI: Privacy-Preserving CTR Framework", unsafe_allow_html=True)
    st.subheader("Targeting 'Urban Adults (18-35)' without Demographic Data")
    
    st.info("**Privacy-First Architecture:** Unlike traditional stateful applications, Urban Pulse AI utilizes a **Stateless Inference Architecture**. This ensures that no persistent user identifiers are stored, fulfilling the GDPR principle of **Data Minimization** and protecting users from longitudinal profiling.")
    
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

#  PAGE 2: INSIGHTS 
elif page == "2. Data Insights":
    st.markdown("# <i class='fas fa-chart-bar'></i> Exploratory Analysis", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("User Activity Heatmap")
        img = load_image("multivariate_heatmap.png")
        if img: st.image(img, caption="Darker = More Clicks. Note the evening activity.")
    with col2:
        st.subheader("Feature Importance")
        img = load_image("feature_importance_final.png")
        if img: st.image(img, caption="Ad Size (C16) and App Category are top drivers.")

#  PAGE 3: PERFORMANCE 
elif page == "3. Model Performance":
    st.markdown("# <i class='fas fa-trophy'></i> Benchmarking Results", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Baseline (Logistic)", "0.6435 AUC")
        st.metric("Champion (XGBoost)", "0.7478 AUC", delta="+16.22%")
    
    with col2:
        st.write("### Why XGBoost Won")
        st.write("Linear models failed to capture the relationship between **Time** and **App Category**. The Tree-based model successfully mapped these non-linear interactions.")

# PAGE 4: SHAP 
elif page == "4. Algorithmic Transparency & Bias Audit":
    st.markdown("# <i class='fas fa-search'></i> Algorithmic Transparency & Bias Audit", unsafe_allow_html=True)
    st.write("Using SHAP values to explain individual predictions.")
    
    if st.button("Generate SHAP Analysis (Takes 10s)"):
        with st.spinner("Calculating..."):
            # Sample for speed
            X_sample = X_test.sample(100, random_state=42)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            # Map Display Names
            X_sample_display = X_sample.copy()
            X_sample_display.columns = [format_feature_name(c) for c in X_sample_display.columns]
            
            st.subheader("1. Global Feature Impact")
            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, X_sample_display, plot_type="bar", show=False)
            st.pyplot(fig)
            
    st.markdown("---")
    st.subheader("2. Feature Deep Dive (Dependence Plot)")
    st.write("Analyze how a single feature interacts with the model's predictions. This reveals non-linear patterns (e.g., 'Does Click Probability peak at 8 PM?').")
    
    col_feat, col_btn = st.columns([3, 1])
    with col_feat:
        # Show human-readable names in dropdown
        friendly_cols = [format_feature_name(c) for c in X_test.columns]
        selected_friendly = st.selectbox("Select Feature to Audit:", friendly_cols, index=0)
        # Map back to original column name for calculation
        reverse_map = {v: k for k, v in FEATURE_DISPLAY_NAMES.items()}
        # Handle cases not in map (fallback)
        for c in X_test.columns:
            if c not in reverse_map.values():
                reverse_map[c] = c
                
        selected_feature = reverse_map.get(selected_friendly, selected_friendly)
    
    with col_btn:
        run_dep = st.button("Generate Dependence Plot")
        
    if run_dep:
        with st.spinner(f"Analyzing behavioral patterns for '{selected_feature}'..."):
            # Sample for speed (300 rows)
            X_sample_deep = X_test.sample(300, random_state=42)
            explainer_deep = shap.TreeExplainer(model)
            shap_values_deep = explainer_deep.shap_values(X_sample_deep)
            
            fig2, ax2 = plt.subplots()
            # Dependence plot shows Feature Value vs SHAP Value (Impact)
            # Use Original Name for Index lookup, but pass Friendly Name DataFrame for Display
            feat_idx = list(X_test.columns).index(selected_feature)
            
            X_sample_deep_display = X_sample_deep.copy()
            X_sample_deep_display.columns = [format_feature_name(c) for c in X_sample_deep_display.columns]
            
            shap.dependence_plot(feat_idx, shap_values_deep, X_sample_deep_display, ax=ax2, show=False)
            st.pyplot(fig2)
            
            st.info(f"**Interpretation:** \n- **X-Axis**: The value of '{selected_friendly}'. \n- **Y-Axis**: How much this feature changed the prediction (Log Odds). \n- **Color**: The value of another feature that interacts with it.")
            
    st.markdown("---")
    st.subheader("3. Single Prediction Audit (Why did the model click?)")
    
    col_idx, col_rand = st.columns([1, 2])
    with col_idx:
        row_index = st.number_input("Select User Row Index:", 0, len(X_test)-1, 0)
    
    with col_rand:
        if st.button("Find Random High-Probability User"):
            # Probabilities
            probs = model.predict_proba(X_test)[:, 1]
            high_risk_indices = np.where(probs > 0.75)[0]
            if len(high_risk_indices) > 0:
                random_idx = np.random.choice(high_risk_indices)
                st.success(f"Found User #{random_idx} with High Probability. Enter {random_idx} in the box!")
            else:
                st.warning("No very high probability users found in test set.")

    if st.button(f"explain User #{row_index}"):
        with st.spinner("Calculating individual contributions..."):
            row_data = X_test.iloc[[row_index]]
            pred_prob = model.predict_proba(row_data)[0][1]
            
            st.metric(f"Model Prediction for User #{row_index}", f"{pred_prob:.2%}")
            
            explainer_audit = shap.TreeExplainer(model)
            shap_values_audit = explainer_audit.shap_values(row_data)
            
            # Create a DataFrame for plotting
            explanation = pd.DataFrame({
                'Feature': X_test.columns,
                'Impact': shap_values_audit[0],
                'Value': row_data.iloc[0].values
            })
            explanation['AbsImpact'] = explanation['Impact'].abs()
            explanation = explanation.sort_values('AbsImpact', ascending=False).head(10)
            
            # Map Display Names
            explanation['Feature'] = explanation['Feature'].map(format_feature_name)
            
            # Plot
            fig3, ax3 = plt.subplots(figsize=(8, 6))
            # Color bars by positive/negative
            colors = ['red' if x > 0 else 'blue' for x in explanation['Impact']]
            sns.barplot(x='Impact', y='Feature', data=explanation, palette=colors, ax=ax3)
            ax3.set_title(f"Top 10 Drivers for User #{row_index}")
            ax3.set_xlabel("Impact on Click Probability (Log Odds)")
            st.pyplot(fig3)
            
            st.write("### Raw Data for this User")
            st.dataframe(row_data)

#  PAGE 5: LIVE PREDICTION 
elif page == "5. Live Simulator":
    st.markdown("# <i class='fas fa-robot'></i> Live Context Simulator", unsafe_allow_html=True)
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
    # Pixel Area
    c15 = 320
    c16 = 50 if "Small" in ad_type else 480
    pixel_area = c15 * c16
    
    # Interactions (Estimated)
    dev_x_app = (app_pop + 1000) / 2
    app_x_site = (app_pop + site_pop) / 2
    
    # Build DataFrame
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
        st.success("Target Audience Identified (Show Ad)")
    else:
        st.error("Low Relevance (Skip Ad)")

#  PAGE 6: SIMULATOR 
elif page == "6. Economic Viability Validation":
    st.markdown("# <i class='fas fa-coins'></i> Economic Viability Validation", unsafe_allow_html=True)
    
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
            st.success("The AI turned a Loss-making campaign into a Profitable one.")