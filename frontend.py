import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# --- Configuration & Styling ---
st.set_page_config(page_title="Premium House Pricing Dashboard", page_icon="🏠", layout="wide")

# Inject Custom CSS for Premium Look
st.markdown("""
<style>
    :root {
        --primary: #4F46E5;
        --secondary: #818CF8;
        --background: #0F172A;
        --text: #F8FAFC;
    }
    .main {
        background-color: var(--background);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        color: white !important;
        font-weight: 700;
    }
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5, #ec4899);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(236, 72, 153, 0.4);
        color: white;
    }
    div[data-testid="stMetricValue"] {
        color: #10B981;
        font-size: 2.5rem;
        font-weight: 800;
    }
    div.stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    div.stTabs [data-baseweb="tab"] {
        background-color: transparent;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

# API Endpoint
API_URL = "http://127.0.0.1:8080"

st.title("🏡 Premium Real Estate Valuation Engine")
st.markdown("<p style='color: #94A3B8; font-size: 1.1rem; margin-bottom: 2rem;'>Advanced predictive modeling for accurate property pricing.</p>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["✨ AI Prediction Engine", "📊 Market Analytics & History"])

with tab1:
    with st.container():
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.subheader("Architectural Details")
            area = st.slider("Total Area (sq ft)", min_value=1500, max_value=16500, value=5000, step=100)
            bedrooms = st.slider("Bedrooms", min_value=1, max_value=6, value=3)
            bathrooms = st.slider("Bathrooms", min_value=1, max_value=4, value=2)
            stories = st.slider("Stories", min_value=1, max_value=4, value=2)
            parking = st.slider("Parking Spaces", min_value=0, max_value=3, value=1)
            furnishing = st.selectbox("Furnishing Status", ["Fully Furnished", "Semi-Furnished", "Unfurnished"])

        with col2:
            st.subheader("Premium Amenities")
            mainroad = st.radio("Mainroad Connection", ["Yes", "No"], index=0, horizontal=True)
            guestroom = st.radio("Guest Room", ["Yes", "No"], index=1, horizontal=True)
            basement = st.radio("Basement", ["Yes", "No"], index=1, horizontal=True)
            hotwaterheating = st.radio("Hot Water Heating", ["Yes", "No"], index=1, horizontal=True)
            airconditioning = st.radio("Air Conditioning", ["Yes", "No"], index=0, horizontal=True)
            prefarea = st.radio("Preferred Area", ["Yes", "No"], index=0, horizontal=True)

    st.markdown("<br>", unsafe_allow_html=True)
    center_btn = st.columns([1, 1, 1])
    with center_btn[1]:
        predict_button = st.button("Generate Valuation Analysis", use_container_width=True)

    if predict_button:
        payload = {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "parking": parking,
            "prefarea": prefarea,
            "furnishingstatus": furnishing
        }
        
        with st.spinner("Running predictive models..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=payload)
                if response.status_code == 200:
                    result = response.json()
                    predicted_price = result["predicted_price"]
                    
                    st.markdown("---")
                    res_col1, res_col2 = st.columns([1, 2])
                    with res_col1:
                        st.metric(label="Estimated Market Value", value=f"${predicted_price:,.2f}")
                    with res_col2:
                        st.success("Analysis Complete! Property valuation generated successfully based on local market trends and property features.")
                else:
                    st.error(f"Error from API: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("Failed to connect to the prediction backend. Is the FastAPI server running?")

with tab2:
    st.subheader("Prediction History Analytics")
    try:
        res = requests.get(f"{API_URL}/history")
        if res.status_code == 200:
            history_data = res.json().get("history", [])
            
            if history_data:
                df = pd.DataFrame(history_data)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # Top metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Appraisals", len(df))
                m2.metric("Average Valuation", f"${df['predicted_price'].mean():,.0f}")
                m3.metric("Highest Valuation", f"${df['predicted_price'].max():,.0f}")
                
                st.markdown("### Valuation Trends over Time")
                fig1 = px.line(df, x='timestamp', y='predicted_price', markers=True,
                               title="Historical Model Appraisals", template="plotly_dark")
                fig1.update_traces(line_color="#ec4899", marker_color="#4F46E5")
                st.plotly_chart(fig1, use_container_width=True)
                
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    fig2 = px.scatter(df, x='area', y='predicted_price', color='bedrooms', 
                                      title="Price vs. Area", template="plotly_dark",
                                      color_continuous_scale="Viridis")
                    st.plotly_chart(fig2, use_container_width=True)
                
                with chart_col2:
                    fig3 = px.box(df, x='furnishingstatus', y='predicted_price', 
                                  title="Price by Furnishing Status", template="plotly_dark",
                                  color="furnishingstatus")
                    st.plotly_chart(fig3, use_container_width=True)

                st.markdown("### Raw Appraisal Data")
                st.dataframe(df.sort_values(by="timestamp", ascending=False), use_container_width=True)
            else:
                st.info("No prediction history found. Generate some predictions in the first tab!")
    except requests.exceptions.ConnectionError:
        st.error("Failed to connect to the prediction backend.")
