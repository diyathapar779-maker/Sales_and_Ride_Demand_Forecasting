
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# Load trained model and preprocessing pipeline
@st.cache_resource
def load_models():
    model = joblib.load("xgboost_regression_model.pkl")
    preprocessor = joblib.load("preprocessing_pipeline.pkl")
    return model, preprocessor

model, preprocessor = load_models()

# Application heading
st.title("📊 Retail Sales Forecasting")
st.write("Predict retail sales using an XGBoost Regression Model.")

st.success("XGBoost Model and Preprocessor loaded successfully!")

st.header("Enter Sales Details")

# Input form
with st.form("sales_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        store_id = st.number_input("Store ID", min_value=0, value=1)
        product_id = st.number_input("Product ID", min_value=0, value=101)
        category = st.text_input("Product Category", value="Electronics")
        region = st.text_input("Region", value="North")
        inventory = st.number_input("Inventory Level", min_value=0, value=100)
        price = st.number_input("Product Price", min_value=0.0, value=500.0)
        discount = st.number_input("Discount", min_value=0.0, value=10.0)
        weather = st.text_input("Weather Condition", value="Sunny")

    with col2:
        holiday = st.number_input("Holiday/Promotion", value=0)
        competitor_price = st.number_input(
            "Competitor Pricing", min_value=0.0, value=480.0
        )
        seasonality = st.text_input("Seasonality", value="Winter")
        year = st.number_input("Year", min_value=2000, value=2026)
        month = st.number_input("Month", min_value=1, max_value=12, value=12)
        day = st.number_input("Day", min_value=1, max_value=31, value=1)
        day_of_week = st.number_input(
            "Day of week", min_value=0, max_value=6, value=1
        )
        quarter = st.number_input(
            "Quarter", min_value=1, max_value=4, value=4
        )

    submit = st.form_submit_button("Predict Sales")

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "Store ID": store_id,
        "Product ID": product_id,
        "Category": category,
        "Region": region,
        "Inventory Level": inventory,
        "Price": price,
        "Discount": discount,
        "Weather Condition": weather,
        "Holiday/Promotion": holiday,
        "Competitor Pricing": competitor_price,
        "Seasonality": seasonality,
        "Year": year,
        "Month": month,
        "Day": day,
        "Day of week": day_of_week,
        "Quarter": quarter
    }])

    try:
        processed_data = preprocessor.transform(input_data)
        prediction = model.predict(processed_data)

        st.subheader("Prediction Result")
        st.success(f"Predicted Sales: {prediction[0]:.2f}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
