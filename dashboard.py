import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Page Config
st.set_page_config(page_title="Model Comparison Dashboard", layout="wide")

# Title
st.title("🤖 ML/DL Model Comparison Dashboard")
st.markdown("Comparing SVM, Random Forest, Custom CNN, and Transfer Learning (MobileNetV2) on CIFAR-10 and Chest X-ray datasets.")

# Load Data
@st.cache_data
def load_data():
    results_path = os.path.join('results', 'results.csv')
    if os.path.exists(results_path):
        return pd.read_csv(results_path)
    return None

df = load_data()

if df is None:
    st.error("Results file not found! Please run the training and comparison scripts first.")
else:
    # Sidebar
    st.sidebar.header("Filter Results")
    dataset_options = df['Dataset'].unique()
    selected_dataset = st.sidebar.selectbox("Select Dataset", dataset_options)
    
    # Filter dataframe
    filtered_df = df[df['Dataset'] == selected_dataset]
    
    # Overview Metrics
    st.header(f"📊 Overview: {selected_dataset}")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Accuracy Comparison")
        st.bar_chart(filtered_df.set_index('Model')['Accuracy'])
        
    with col2:
        st.subheader("Training Time (s)")
        st.bar_chart(filtered_df.set_index('Model')['Train Time (s)'])
        
    with col3:
        st.subheader("Model Size (MB)")
        # Filter out NaN for models that don't have size logged (e.g. SVM/RF might not if not saved same way)
        size_df = filtered_df.dropna(subset=['Model Size (MB)'])
        if not size_df.empty:
            st.bar_chart(size_df.set_index('Model')['Model Size (MB)'])
        else:
            st.info("Model size data not available for this dataset.")

    # Detailed Analysis
    st.divider()
    st.header("🔍 Detailed Analysis")
    
    model_options = filtered_df['Model'].unique()
    selected_model = st.selectbox("Select Model for Analysis", model_options)
    
    model_row = filtered_df[filtered_df['Model'] == selected_model].iloc[0]
    
    # Metrics Display
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{model_row['Accuracy']:.4f}")
    m2.metric("Precision", f"{model_row['Precision']:.4f}")
    m3.metric("Recall", f"{model_row['Recall']:.4f}")
    m4.metric("F1-Score", f"{model_row['F1-Score']:.4f}")
    
    # Plots
    st.subheader("Visualization Plots")
    p1, p2 = st.columns(2)
    
    # Helper to find plot files
    def get_plot_path(plot_type, dataset, model_name):
        # Map model name to filename convention
        if 'SVM' in model_name:
            # Special case for SVM as per train_svm.py (no prefix)
            filename = f"{plot_type}_{dataset}.png"
        elif 'Random Forest' in model_name:
            prefix = 'rf'
            filename = f"{prefix}_{plot_type}_{dataset}.png"
        elif 'CNN' in model_name:
            prefix = 'cnn'
            filename = f"{prefix}_{plot_type}_{dataset}.png"
        elif 'Transfer' in model_name:
            prefix = 'transfer'
            filename = f"{prefix}_{plot_type}_{dataset}.png"
        else:
            return None
            
        return os.path.join('results', 'plots', filename)
    
    with p1:
        st.markdown("**Confusion Matrix**")
        cm_path = get_plot_path('confusion_matrix', selected_dataset, selected_model)
        if os.path.exists(cm_path):
            image = Image.open(cm_path)
            st.image(image, use_container_width=True)
        else:
            st.warning(f"Confusion Matrix not found at {cm_path}")
            
    with p2:
        st.markdown("**ROC Curve**")
        roc_path = get_plot_path('roc_curve', selected_dataset, selected_model)
        if os.path.exists(roc_path):
            image = Image.open(roc_path)
            st.image(image, use_container_width=True)
        else:
            st.warning(f"ROC Curve not found at {roc_path}")

    # Training History (DL only)
    if 'CNN' in selected_model or 'Transfer' in selected_model:
        st.divider()
        st.subheader("📉 Training History")
        hist_path = get_plot_path('history', selected_dataset, selected_model)
        if os.path.exists(hist_path):
            image = Image.open(hist_path)
            st.image(image, use_container_width=True)
        else:
            st.info("Training history not available.")
