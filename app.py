import streamlit as st
import pickle
import pandas as pd
import numpy as np

# 1. Page Configuration & Styling
st.set_page_config(page_title="Cancer Cell Classifier", layout="wide", page_icon="🔬")
st.markdown("""
<style>
    .main { background-color: #0E1117; }
    h1 { color: #00E4FF; text-align: center; font-family: 'Inter', sans-serif; font-weight: 700; margin-bottom: 0px;}
    .subtitle { color: #A0AAB2; text-align: center; font-size: 1.2rem; margin-bottom: 1rem;}
    .metric-card { background-color: #1E2530; padding: 20px; border-radius: 10px; border-left: 5px solid #00E4FF; margin-bottom: 1rem;}
    .overview-card { background-color: #262730; padding: 25px; border-radius: 15px; border: 1px solid #464646; margin-bottom: 2rem;}
</style>
""", unsafe_allow_html=True)

# 2. Asset Loading Logic
@st.cache_resource
def load_common_assets():
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('models/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    return scaler, features, metadata

@st.cache_resource
def load_model(file_prefix):
    with open(f'models/{file_prefix}_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

# 3. Initialize Sidebar
scaler, feature_names, metadata = load_common_assets()

st.sidebar.header("⚙️ Model Architecture")
selected_model_name = st.sidebar.selectbox("Active ML Architecture", options=list(metadata.keys()), index=0)

active_meta = metadata[selected_model_name]
file_prefix = active_meta["file_prefix"]
active_model = load_model(file_prefix)

st.sidebar.markdown("---")
st.sidebar.header("🔬 Diagnostic Inputs")
st.sidebar.write("Adjust cellular features for analysis:")

user_input = {}
for f in feature_names:
    user_input[f] = st.sidebar.slider(f, min_value=0.0, max_value=250.0, value=10.0, step=0.1)

# 4. Main Interface
st.markdown("<h1>🔬 AI Oncology Diagnostics Provider</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Wisconsin Breast Cancer Diagnostic Intelligence Engine</div>", unsafe_allow_html=True)

# Detailed Project Overview
with st.expander("📖 Project Overview & Mission", expanded=True):
    st.markdown("""
    <div class='overview-card'>
    This medical intelligence engine addresses the critical need for automated diagnostic assistance in oncology. 
    By analyzing digitized images of fine needle aspirates (FNA) of breast masses, the system identifies patterns 
    associated with <strong>Malignant</strong> (cancerous) or <strong>Benign</strong> (non-cancerous) cell traits.
    
    ### 🔬 Scientific Methodology
    - **Data Source**: Breast Cancer Wisconsin (Diagnostic) Dataset.
    - **Feature Engineering**: Automated selection of the **13 most statistically relevant features** (e.g., Mean Radius, Texture, Area) using ANOVA-based SelectKBest.
    - **Multi-Model Philosophy**: This system provides access to three distinct AI architectures (SGD, Logistic Regression, XGBoost) to offer a "second opinion" with varying levels of diagnostic sensitivity.
    
    ### 🏥 How to Use
    1. **Configure Parameters**: Use the sidebar to input cellular measurements extracted from biopsied images.
    2. **Architecture Selection**: Choose a model philosophy (e.g., *High Recall* for maximum safety).
    3. **Execute Diagnosis**: Click "Predict Classification" to generate an AI-driven report.
    </div>
    """, unsafe_allow_html=True)

# Performance Indicators
st.markdown("### 📊 Active Model Performance")
col1, col2 = st.columns(2)
with col1:
    st.markdown(f"<div class='metric-card'><h3>Model Accuracy</h3><p style='font-size:2rem; color:#00E4FF;'>{active_meta['acc']:.2%}</p></div>", unsafe_allow_html=True)
with col2:
    st.markdown(f"<div class='metric-card'><h3>Malignant Recall</h3><p style='font-size:2rem; color:#FF4B4B;'>{active_meta['recall']:.2%}</p></div>", unsafe_allow_html=True)

# 5. Prediction Engine
if st.button("Predict Classification", type='primary'):
    input_df = pd.DataFrame([user_input])
    X_scaled = scaler.transform(input_df)
    pred = active_model.predict(X_scaled)[0]
    
    if hasattr(active_model, "predict_proba"):
        prob = active_model.predict_proba(X_scaled)[0]
        malignant_prob = prob[1]
    else:
        d = active_model.decision_function(X_scaled)[0]
        malignant_prob = np.exp(d) / (1 + np.exp(d))
    
    st.markdown("---")
    st.subheader("💡 AI Diagnosis Report")
    if pred == 1:
        st.error(f"🚨 **MALIGNANT** detected. High degree of concern.")
    else:
        st.success(f"✅ **BENIGN** detected. Standard cell structures observed.")
        
    st.write(f"Confidence Level ({selected_model_name}):")
    st.progress(float(malignant_prob))
    st.write(f"Malignant probability: {malignant_prob:.1%} | Benign probability: {1-malignant_prob:.1%}")

st.markdown("---")

# 6. Technical Visualization Tabs
t1, t2, t3 = st.tabs(["📉 Training Curves", "📊 Validation Metrics", "⚙️ Architecture Summary"])

with t1:
    st.image(f'reports/figures/{file_prefix}_learning_curve.png', caption=f'Accuracy trajectory vs training size ({selected_model_name})')

with t2:
    v1, v2 = st.columns(2)
    with v1:
        st.image(f'reports/figures/{file_prefix}_confusion_matrix.png', caption='Classification Pattern')
    with v2:
        st.image(f'reports/figures/{file_prefix}_roc_curve.png', caption='Receiver Operating Characteristic (ROC)')

with t3:
    try:
        with open(f'reports/{file_prefix}_summary.txt', 'r') as f:
            summary_text = f.read()
        st.text(summary_text)
    except FileNotFoundError:
        st.error("Technical summary report missing for this architecture.")
