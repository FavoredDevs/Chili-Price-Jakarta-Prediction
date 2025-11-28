import pandas as pd
import numpy as np
import matplotlib as plt
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
# --- Configuration ---
FILE_PATH = "C:/Users/bona/Desktop/Introduction to Python/SPECIAL PROJECTS/chili_price.py/chili_price_dataset.xlsx" 
TARGET_COLUMN = 'Cabe_Rawit_Price_(Jakarta)'

# All variables to be used by the LSTM. LSTMs can find hidden patterns.
# We include ALL exogenous variables.
ALL_COLUMNS = [
    'Cabe_Rawit_Price_(Jakarta)', # This will be our target (Y)
    'Curah_Hujan_ P.Jawa_(mm)',
    'Fuel_Price_IDR', 
    'Is_Holiday_Season', 
    'Is_Shock_Period'
]

TEST_SIZE = 12 # Reserve the last 12 months for testing (2024 data)
TIME_STEPS = 12 # How many past months to use to predict the next month (1 year)

# --- Utility Function for Error Metrics ---
def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    y_true_safe = np.where(y_true == 0, 1, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100

    return {
        "RMSE (IDR)" : f"{rmse:,.2f}",
        "MAE (IDR)" : f"{mae:,.2f}",
        "MAPE (%)": f"{mape:,.2f}%"
    }

# --- Function to create time-windowed dataset ---
def create_dataset(data, time_steps=1):
    """
    Converts a time series into a supervised learning dataset.
    X = [t-time_steps, ..., t-1], y = [t]
    """ 
    X, y =  [], []
    for i in range(len(data) - time_steps):
        a = data[i:(i + time_steps), :] # All features in the window
        X.append(a)
        y.append(data[i + time_steps, 0]) # Only the target variable (price) at t
    return np.array(X), np.array(y)

# --- Main Modeling Script ---
def run_lstm_model():
    print("--- Starting LSTM Modeling ---")

    # 1. Load and Prepare Data
    try:
        df = pd.read_excel(
            FILE_PATH,
            index_col='Date',
            parse_dates=True
        )
        df = df.sort_index().dropna()

        # Ensure all columns are present
        data = df[ALL_COLUMNS]

    except Exception as e:
        print(f"FATAL ERROR during data loading: {e}")
        return

    # 2. Scale the Data (CRITICAL for LSTMs)
    # LSTMs require all data to be normalized (usually between 0 and 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # We also need a separate scaler for the target variable to inverse_transform later
    scaler_target = MinMaxScaler(feature_range=(0, 1))
    scaler_target.fit_transform(data[[TARGET_COLUMN]])

    # 3. Create Time-Windowed Dataset
    X_scaled, y_scaled = create_dataset(scaled_data, TIME_STEPS)

    # 4. Split Data (Train/Test)
    # We split AFTER windowing to keep sequences intact
    split_point = len(X_scaled) - TEST_SIZE

    X_train, X_test = X_scaled[:split_point], X_scaled[split_point:]
    y_train, y_test = y_scaled[:split_point], y_scaled[split_point:]
    
    # Also get the original, unscaled test prices for final comparison
    y_test_unscaled = df[TARGET_COLUMN].values[-TEST_SIZE:]
    
    print(f"Total Observations: {len(data)}")
    print(f"Training sequences: {len(X_train)}")
    print(f"Testing sequences: {len(X_test)}")

    # 5. Build the LSTM Model Architecture
    model = Sequential()
    # Input layer: 50 units, input_shape=(TIME_STEPS, num_features)
    ## model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
    
    # Since the 1st model result relatively high MAPE, i will increase the 2nd units
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dropout(0.5))
    # Hidden layer
    ## model.add(LSTM(units=50, return_sequences=False))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0,5))
    # Output layer: 1 neuron (to predict the 1 price)
    model.add(Dense(units=1))

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')
    print("\n--- LSTM Model Summary ---")
    model.summary()

    # 6. Train the mode
    print("\n--- Training LSTM Model (This will take several minutes) ---")
    history = model.fit(
        X_train,
        y_train,
        epochs=100, # Number of passes through the data
        batch_size=32, # Process 32 samples at a time
        validation_data=(X_test, y_test), 
        verbose=2, # Show output
        shuffle=False
    )

    # 7. Forecasting on the TestSet
    y_pred_scaled = model.predict(X_test)

    # 8. Inverse Transform Predictions (Convert 0-1 back to IDR)
    y_pred_scaled = scaler_target.inverse_transform(y_pred_scaled)

    # 9. Evaluate Performance
    print("\n--- Evaluation Metrics (Test Set) ---")
    metrics = calculate_metrics(y_test_unscaled, y_pred_scaled)
    for key, value in metrics.items():
        print(f'{key}: {value}')
    
    # 10. Plotting the Results
    plt.figure(figsize=(14, 7))
    
    # We need a date index for the predictions
    pred_index = df.index[-TEST_SIZE:]
    
    plt.plot(df.index, df[TARGET_COLUMN], label='Actual Price (IDR)', color='#3b82f6')
    plt.plot(pred_index, y_pred_scaled, label='LSTM Forecast', color='#10B981', linewidth=2, marker='o')
    
    plt.axvspan(pred_index.min(), pred_index.max(), color='gray', alpha=0.1, label='Forecast Horizon')
    
    plt.title('Chili Price Forecasting using LSTM with Exogenous Variables')
    plt.xlabel('Date')
    plt.ylabel(f'{TARGET_COLUMN} (IDR)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('lstm_forecast_evaluation.png')
    print("\nForecast plot saved as 'lstm_forecast_evaluation.png'.")

# --- Run the script ---
if __name__ == "__main__":
    run_lstm_model()    