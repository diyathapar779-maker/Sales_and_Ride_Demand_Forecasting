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


# ------------------------------------------------------------------
# Forecast graph for an upcoming period
# ------------------------------------------------------------------
st.markdown("---")
st.header("📈 Forecast Graph")
st.write("Select product(s) and an upcoming period to see predicted units sold per day.")

with st.form("forecast_form"):
    c1, c2 = st.columns(2)

    with c1:
        f_store = st.selectbox("Store ID ", [f"S{i:03d}" for i in range(1, 6)])
        f_products = st.multiselect(
            "Product(s)",
            [f"P{i:04d}" for i in range(1, 21)],
            default=["P0001"],
            max_selections=5,
        )
        f_category = st.selectbox(
            "Product Category ",
            ["Groceries", "Toys", "Electronics", "Furniture", "Clothing"],
        )
        f_region = st.selectbox("Region ", ["North", "South", "East", "West"])
        f_start = st.date_input("Forecast start date", value=datetime.date.today())
        f_days = st.selectbox("Forecast period", [7, 14, 30, 60, 90],
                              index=2, format_func=lambda d: f"Next {d} days")

    with c2:
        f_inventory = st.number_input("Inventory Level ", min_value=0, value=200)
        f_price = st.number_input("Product Price ", min_value=0.0, value=50.0)
        f_discount = st.selectbox("Discount (%) ", [0, 5, 10, 15, 20], index=2)
        f_comp = st.number_input("Competitor Pricing ", min_value=0.0, value=50.0)
        f_weather = st.selectbox("Weather Condition ", ["Sunny", "Rainy", "Cloudy", "Snowy"])
        f_season = st.selectbox("Seasonality ", ["Winter", "Spring", "Summer", "Autumn"])
        f_holiday = st.selectbox(
            "Holiday/Promotion ", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    forecast_btn = st.form_submit_button("Generate Forecast")

if forecast_btn:
    if not f_products:
        st.warning("Please select at least one product.")
    else:
        dates = pd.date_range(f_start, periods=f_days, freq="D")
        rows = []
        for pid in f_products:
            for d in dates:
                rows.append({
                    "Store ID": f_store,
                    "Product ID": pid,
                    "Category": f_category,
                    "Region": f_region,
                    "Inventory Level": f_inventory,
                    "Price": f_price,
                    "Discount": f_discount,
                    "Weather Condition": f_weather,
                    "Holiday/Promotion": f_holiday,
                    "Competitor Pricing": f_comp,
                    "Seasonality": f_season,
                    "Year": d.year,
                    "Month": d.month,
                    "Day": d.day,
                    "Day of week": d.weekday(),
                    "Quarter": (d.month - 1) // 3 + 1,
                })
        batch = pd.DataFrame(rows)

        try:
            preds = model.predict(preprocessor.transform(batch))
            batch["Date"] = pd.to_datetime(
                dict(year=batch["Year"], month=batch["Month"], day=batch["Day"])
            )
            batch["Predicted Units Sold"] = preds.astype(float)

            chart_df = batch.pivot(
                index="Date", columns="Product ID", values="Predicted Units Sold"
            )

            st.subheader(f"Forecast: {dates[0].date()} to {dates[-1].date()}")
            st.line_chart(chart_df)

            summary = chart_df.agg(["sum", "mean", "max"]).T
            summary.columns = ["Total Units", "Avg per Day", "Peak Day"]
            st.dataframe(summary.round(2), use_container_width=True)

            st.download_button(
                "Download forecast (CSV)",
                chart_df.round(2).to_csv().encode("utf-8"),
                file_name="forecast.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Forecast Error: {e}")
