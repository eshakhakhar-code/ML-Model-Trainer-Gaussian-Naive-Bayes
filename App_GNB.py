import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

st.title("💊 ML Model Trainer: Gaussian Naive Bayes")
st.write("Upload your dataset, configure your split, and train your model!")

uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, low_memory=False)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    
    st.divider()
    
    st.subheader("⚙️ Configuration: Train-Test Split")
    
    all_columns = df.columns.tolist()
    
    target_col = st.selectbox("Select Target Variable (y)", options=all_columns)
    
    feature_options = [col for col in all_columns if col != target_col]
    feature_cols = st.multiselect("Select Feature Variables (X)", options=feature_options)
    
    test_size = st.slider("Select Test Data Percentage (%)", min_value=10, max_value=50, value=20, step=5) / 100.0
    
    use_sample = st.checkbox("Fast Mode: Use only a random 10,000 rows", value=True)
    
    if st.button("Train Model"):
        if not feature_cols:
            st.warning("⚠️ Please select at least one feature variable (X).")
        else:
            with st.spinner("Processing data and training..."):
                
                df_model = df[feature_cols + [target_col]].dropna()
                
                if use_sample and len(df_model) > 10000:
                    df_model = df_model.sample(10000, random_state=42)
                    
                X = df_model[feature_cols].copy()
                y = df_model[target_col].copy()
                
                is_y_numeric = pd.api.types.is_numeric_dtype(y)
                is_y_continuous = is_y_numeric and (y.dtype == float or y.nunique() > 20)
                
                if is_y_continuous:
                    st.error(f"❌ MISTAKE: Your target variable '{target_col}' appears to be CONTINUOUS.")
                else:
                    for col in X.columns:
                        if X[col].dtype == 'object':
                            le = LabelEncoder()
                            X[col] = le.fit_transform(X[col].astype(str))
                    
                    y_encoded = LabelEncoder().fit_transform(y.astype(str))
                    
                    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size, random_state=42)
                    
                    model = GaussianNB()
                    model.fit(X_train, y_train)
                    
                    y_train_pred = model.predict(X_train)
                    y_test_pred = model.predict(X_test)
                    
                    train_acc = accuracy_score(y_train, y_train_pred)
                    test_acc = accuracy_score(y_test, y_test_pred)
                    
                    st.success("✅ Model trained successfully!")
                    
                    st.subheader("📊 Model Performance")
                    col1, col2 = st.columns(2)
                    col1.metric(label="Training Accuracy", value=f"{train_acc * 100:.2f}%")
                    col2.metric(label="Testing Accuracy", value=f"{test_acc * 100:.2f}%")