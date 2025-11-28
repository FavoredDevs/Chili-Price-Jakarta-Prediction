import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# --- Configuration ---
FILE_PATH = "C:/Users/bona/Desktop/Introduction to Python/SPECIAL PROJECTS/chili_price.py/chili_price_dataset.xlsx" 
TARGET_COLUMN = 'Cabe_Rawit_Price_(Jakarta)'

# The parameters (0, 1, 1)(1, 1, 1)12 remain the same
ARIMA_ORDER = (0, 1, 1)
SEASONAL_ORDER = (1, 1, 1, 12) 

# REFINEMENT: Removing highly insignificant exogenous variables (Fuel, Holiday, Shock) 
# and keeping only 'Curah_Hujan_ P.Jawa_(mm)' which was marginally significant.
EXOG_COLUMNS = [
    'Curah_Hujan_ P.Jawa_(mm)'
]

TEST_SIZE = 12 

# --- Utility Function for Error Metrics ---
def calculate_metrics(y_true, y_pred):
    """Calculates RMSE, MAE, and MAPE."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    # Calculate MAPE safely
    y_true_safe = np.where(y_true == 0, 1, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
    
    return {
        "RMSE (IDR)": f"{rmse:,.2f}",
        "MAE (IDR)": f"{mae:,.2f}",
        "MAPE (%)": f"{mape:,.2f}%"
    }

# --- Main Modeling Script ---
def run_sarimax_model():
    print("--- Starting REFINED SARIMAX Modeling (Only Rainfall as EXOG) ---")
    
    # 1. Load and Prepare Data
    try:
        df = pd.read_excel(
            FILE_PATH, 
            index_col='Date',
            parse_dates=True
        )
        df = df.sort_index().dropna()
        
        if TARGET_COLUMN not in df.columns or not all(col in df.columns for col in EXOG_COLUMNS):
            missing = [col for col in [TARGET_COLUMN] + EXOG_COLUMNS if col not in df.columns]
            print(f"Error: Missing columns in the dataset: {missing}")
            return
            
    except Exception as e:
        print(f"FATAL ERROR during data loading: {e}")
        return

    # Define Y (Target) and X (Exogenous) variables
    y = df[TARGET_COLUMN]
    X = df[EXOG_COLUMNS]

    # 2. Split Data (Train/Test)
    y_train = y[:-TEST_SIZE]
    y_test = y[-TEST_SIZE:]
    X_train = X[:-TEST_SIZE]
    X_test = X[-TEST_SIZE:]
    
    print(f"Total Observations: {len(y)}")
    print(f"Training Period: {y_train.index.min().strftime('%Y-%m')} to {y_train.index.max().strftime('%Y-%m')}")
    print(f"Testing Period (Forecast Horizon): {y_test.index.min().strftime('%Y-%m')} to {y_test.index.max().strftime('%Y-%m')}")

    # 3. Model Training
    print("\n--- Training REFINED SARIMAX Model ---")
    try:
        model = SARIMAX(
            y_train, 
            exog=X_train,
            order=ARIMA_ORDER, 
            seasonal_order=SEASONAL_ORDER, 
            enforce_stationarity=False,
            enforce_invertibility=False 
        )
        results = model.fit(disp=False, method='lbfgs') 
        print("Model training complete.")
        print(results.summary()) # Keep summary to check new coefficients
        
    except Exception as e:
        print(f"FATAL ERROR during model fitting: {e}")
        return
        
    # 4. Forecasting on the Test Set
    forecast = results.get_prediction(
        start=y_test.index.min(), 
        end=y_test.index.max(), 
        exog=X_test
    )
    
    y_pred = forecast.predicted_mean
    
    # 5. Evaluate Performance
    metrics = calculate_metrics(y_test, y_pred)
    print("\n--- Evaluation Metrics (Test Set) ---")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    # 6. Plotting the Results
    plt.figure(figsize=(14, 7))
    plt.plot(y, label='Actual Price (IDR)', color='#3b82f6')
    plt.plot(y_pred, label='SARIMAX Forecast (Refined)', color='#ef4444', linewidth=2)
    plt.axvspan(y_test.index.min(), y_test.index.max(), color='gray', alpha=0.1, label='Forecast Horizon')
    plt.title('Chili Price Forecasting using SARIMAX(0, 1, 1)(1, 1, 1)12 - Refined Model')
    plt.xlabel('Date')
    plt.ylabel(f'{TARGET_COLUMN} (IDR)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('sarimax_forecast_refined_evaluation.png')
    print("\nForecast plot saved as 'sarimax_forecast_refined_evaluation.png'.")

# --- Run the script ---
if __name__ == "__main__":
    run_sarimax_model()
