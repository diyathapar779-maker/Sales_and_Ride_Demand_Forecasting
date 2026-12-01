# 📊 Sales and Ride Demand Forecasting

A machine learning project that predicts retail **units sold** using an **XGBoost regression model**, deployed as an interactive **Streamlit** web app.

🔗 **Live app:** https://sales-forecasting-webapp-by-diya.streamlit.app/

---

## Features

- **Single prediction:** enter store, product, price, discount, inventory, weather, seasonality and date to get predicted units sold.
- **Forecast graph:** choose one or more products and an upcoming period (7 to 90 days) to see a line graph of predicted daily sales, a summary table, and a CSV download.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (preprocessing pipeline)
- XGBoost (regression model)
- Streamlit (web app)
- Joblib (model saving and loading)

## Project Structure

```
├── app.py                          # Streamlit web app
├── requirements.txt                # Python dependencies
├── xgboost_regression_model.pkl    # Trained XGBoost model
├── preprocessing_pipeline.pkl      # Fitted preprocessing pipeline
├── retail_store_inventory.csv      # Dataset
└── README.md
```

## How It Works

1. The dataset is cleaned and date features (year, month, day, day of week, quarter) are created.
2. A scikit-learn pipeline imputes missing values, one-hot encodes categorical columns and scales numeric columns.
3. An XGBoost regressor is trained to predict **Units Sold**.
4. The trained model and pipeline are saved as `.pkl` files and loaded by the Streamlit app.

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/diyathapar779-maker/Sales_and_Ride_Demand_Forecasting.git
cd Sales_and_Ride_Demand_Forecasting

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push all files to GitHub (keep the `.pkl` files in the same folder as `app.py`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select this repository, branch `main`, and main file `app.py`.
4. Click **Deploy**.

> `scikit-learn==1.6.1` is pinned in `requirements.txt` because the pipeline was saved with that version.

## Inputs Used by the Model

Store ID, Product ID, Category, Region, Inventory Level, Price, Discount, Weather Condition, Holiday/Promotion, Competitor Pricing, Seasonality, Year, Month, Day, Day of week, Quarter.

## Important Note About the Data

The dataset (`retail_store_inventory.csv`) appears to be **synthetic**. Stores and products are anonymous codes (`S001` to `S005`, `P0001` to `P0020`), and sales show almost no trend or seasonality over time. In this data, **Inventory Level** is the main factor affecting units sold.

Because of this:

- Forecast lines may look flat when only the date changes.
- Predictions are for **demonstration and learning purposes**, not real business decisions.

To get realistic trends, retrain the model on real sales or ride-demand data.

## Future Improvements

- Retrain on a real dataset with true seasonality and trends
- Add inventory what-if scenarios to the forecast graph
- Add batch prediction from an uploaded CSV file
- Map product and store codes to readable names

## Author
DIYA THAPAR


**Diya Thapar**
GitHub: [@diyathapar779-maker](https://github.com/diyathapar779-maker)
