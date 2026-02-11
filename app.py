import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

# --- Page Config ---
st.set_page_config(page_title="Agri-Smart Advisor", layout="wide", page_icon="🚜")

# --- Load Data ---
@st.cache_data
def get_data():
    try:
        return pd.read_csv('agricultural_data.csv')
    except:
        return None

df = get_data()

# --- Sidebar ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Pages", ["Home", "Data Explorer", "AI Predictions", "Advanced Analytics"])

if df is not None:
    # --- Global Model Training ---
    # Linear Regression: Yield
    model_lin = LinearRegression().fit(df[['Nitrogen', 'Rainfall', 'Fertilizer']], df['Yield'])
    # Logistic Regression: Health
    model_log = LogisticRegression().fit(df[['pH', 'Temperature', 'Humidity']], df['Health'])
    # KNN: Suitability
    model_knn = KNeighborsClassifier(n_neighbors=5).fit(df[['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall']], df['Suitability'])
    # K-Means: Clusters
    km_data = df[['Yield', 'Fertilizer']]
    model_km = KMeans(n_clusters=3, random_state=42).fit(km_data)
    df['Zone'] = model_km.labels_.astype(str)

    # --- HOME PAGE ---
    if page == "Home":
        st.title("🌱 Smart Crop Yield Prediction & Advisory System")
        st.markdown("""
        ### AI-Driven Precision Agriculture
        This application uses four core Machine Learning algorithms to assist farmers:
        * **Linear Regression:** Predicts crop yield in Tons per Hectare.
        * **Logistic Regression:** Evaluates crop health status.
        * **KNN (K-Nearest Neighbors):** Categorizes land suitability.
        * **K-Means Clustering:** Zones farmland based on productivity.
        """)
        st.info("Team Details: [Your Name/Team ID]")

    # --- DATA EXPLORER ---
    elif page == "Data Explorer":
        st.header("📊 Agricultural Dataset Preview")
        st.dataframe(df.head(100), use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "farm_data.csv")

    # --- PREDICTIONS ---
    elif page == "AI Predictions":
        st.header("🔮 Advisory Interface")
        col1, col2 = st.columns(2)
        with col1:
            n = st.slider("Nitrogen (N)", 20, 140, 70)
            p = st.slider("Phosphorus (P)", 5, 145, 60)
            k = st.slider("Potassium (K)", 5, 205, 110)
            ph = st.slider("Soil pH", 4.0, 9.0, 6.5)
        with col2:
            rain = st.number_input("Rainfall (mm)", 200, 1500, 750)
            temp = st.number_input("Temperature (°C)", 15, 45, 28)
            hum = st.slider("Humidity (%)", 30, 90, 65)
            fert = st.slider("Fertilizer (kg)", 50, 300, 150)

        if st.button("Generate Prediction"):
            # Yield (Linear)
            y_pred = model_lin.predict([[n, rain, fert]])[0]
            # Health (Logistic)
            h_pred = model_log.predict([[ph, temp, hum]])[0]
            # Suitability (KNN)
            s_pred = model_knn.predict([[n, p, k, ph, rain]])[0]
            
            s_map = {0: "Low", 1: "Medium", 2: "High"}
            
            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Yield", f"{y_pred:.2f} Tons/Ha")
            r2.metric("Health Condition", "Healthy" if h_pred == 1 else "At Risk")
            r3.metric("Land Suitability", s_map[s_pred])

    # --- ANALYTICS ---
    elif page == "Advanced Analytics":
        st.header("📈 Visual Insights")
        t1, t2 = st.tabs(["Farm Clusters", "Correlation Heatmap"])
        
        with t1:
            fig_km = px.scatter(df, x='Fertilizer', y='Yield', color='Zone', 
                                title="Productivity Zones (K-Means)", 
                                color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_km, use_container_width=True)
        
        with t2:
            corr = df[['Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Yield']].corr()
            fig_hm = px.imshow(corr, text_auto=True, title="Feature Correlation Heatmap")
            st.plotly_chart(fig_hm, use_container_width=True)
else:
    st.error("Please run 'data_gen.py' first to create the dataset!")