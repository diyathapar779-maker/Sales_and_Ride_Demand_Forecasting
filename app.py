import os
import datetime
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Retail Sales Forecasting", page_icon="📊", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_models():
    model = joblib.load(os.path.join(BASE_DIR, "xgboost_regression_model.pkl"))
    preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessing_pipeline.pkl"))
    return model, preprocessor


try:
    model, preprocessor = load_models()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

st.title("📊 Retail Sales Forecasting")
st.write("Predict units sold using an XGBoost Regression Model.")

st.header("Enter Sales Details")

with st.form("sales_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        store_id = st.selectbox("Store ID", [f"S{i:03d}" for i in range(1, 6)])
        product_id = st.selectbox("Product ID", [f"P{i:04d}" for i in range(1, 21)])
        category = st.selectbox(
            "Product Category",
            ["Groceries", "Toys", "Electronics", "Furniture", "Clothing"],
        )
        region = st.selectbox("Region", ["North", "South", "East", "West"])
        inventory = st.number_input("Inventory Level", min_value=0, value=200)
        price = st.number_input("Product Price", min_value=0.0, value=50.0)
        discount = st.selectbox("Discount (%)", [0, 5, 10, 15, 20], index=2)

    with col2:
        weather = st.selectbox("Weather Condition", ["Sunny", "Rainy", "Cloudy", "Snowy"])
        holiday = st.selectbox(
            "Holiday/Promotion", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        competitor_price = st.number_input("Competitor Pricing", min_value=0.0, value=50.0)
        seasonality = st.selectbox("Seasonality", ["Winter", "Spring", "Summer", "Autumn"])
        date = st.date_input("Date", value=datetime.date.today())

    submit = st.form_submit_button("Predict Sales")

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
        "Year": date.year,
        "Month": date.month,
        "Day": date.day,
        "Day of week": date.weekday(),
        "Quarter": (date.month - 1) // 3 + 1,
    }])

    try:
        processed = preprocessor.transform(input_data)
        prediction = model.predict(processed)
        st.subheader("Prediction Result")
        st.success(f"Predicted Units Sold: {float(prediction[0]):.2f}")
    except Exception as e:
        st.error(f"Prediction Error: {e}")
