import pandas as pd
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# --- Configuration ---
FILE_PATH = "C:/Users/bona/Desktop/Introduction to Python/SPECIAL PROJECTS/chili_price.py/chili_price_dataset.xlsx" 
PRICE_COLUMN = 'Cabe_Rawit_Price_(Jakarta)'

# --- Function to Perform and Interpret ADF Test ---
def run_adf_test(series, name='Time Series'):
    """
    Performs the Augmented Dickey-Fuller test and prints results.
    """
    print(f"--- Running ADF Test on: {name} ---")
    
    # Drop any potential NaN values before the test
    series_clean = series.dropna()

    result = adfuller(series_clean, autolag='AIC')
    
    # Extracting results
    adf_statistic = result[0]
    p_value = result[1]
    critical_values = result[4]

    print(f'ADF Statistic: {adf_statistic:.4f}')
    print(f'p-value: {p_value:.4f}')
    print('Critical Values:')
    for key, value in critical_values.items():
        print(f'\t{key}: {value:.4f}')
    
    # Interpretation
    # Null Hypothesis (H0): The time series is NOT stationary (it has a unit root).
    # Alternative Hypothesis (Ha): The time series IS stationary.
    if p_value <= 0.05:
        print("\nConclusion: REJECT Null Hypothesis (H0).")
        print("The time series IS LIKELY stationary.")
    else:
        print("\nConclusion: FAIL TO REJECT Null Hypothesis (H0).")
        print("The time series IS NON-STATIONARY. Differencing will be required for ARIMAX.")
    print("-" * 40)

# --- Main Analysis Script ---
def analyze_stationarity():
    # 1. Load Data
    try:
        # CRITICAL FIX: Use pd.read_excel for .xlsx files, not pd.read_csv.
        # This function correctly parses the Excel binary format.
        df = pd.read_excel(
            FILE_PATH,              # Use the corrected FILE_PATH
            index_col='Date',       # Specify 'Date' column as the time series index
            parse_dates=True        # Automatically convert the index to datetime objects
        )
        # Ensure the index is sorted chronologically
        df = df.sort_index()
    except FileNotFoundError:
        # The custom error message is fine here, but now the path is robust
        print(f"Error: File not found at {FILE_PATH}. Please ensure the file name is correct.")
        return
    except Exception as e:
        # Catch other potential errors, like missing packages (e.g., openpyxl)
        print(f"An error occurred while loading the data: {e}. If using read_excel, ensure 'openpyxl' is installed (pip install openpyxl).")
        return

    # Check for the price column
    if PRICE_COLUMN not in df.columns:
        print(f"Error: Column '{PRICE_COLUMN}' not found in the file columns: {list(df.columns)}")
        return
    
    # Perform First-Order Differencing (The NEW STEP!)
    # df.diff(periods=1) calculates P(t) - P(t-1).
    # The first row of this new column will be NaN (since there is no P(t-1)).
    ## df['Price_Difference'] = df[PRICE_COLUMN].diff(periods=1)

    df['Price_Difference'] = df[PRICE_COLUMN].diff(periods=1)

    # Run the ADF test on the First-Differenced series for documentation
    # We must use .dropna() to remove the initial NaN value
    first_diff_series = df['Price_Difference'].dropna()
    run_adf_test(first_diff_series, name='First Differenced Price Series (d=1)')

    
    print("\n--- DIFFERENCING COMPLETED ---")
    print("The new series is the 'price change' (Price_Difference).")
    print(df[['Price_Difference', PRICE_COLUMN]].head()) # Show the first few rows

    # 2. Visualize the Price Series
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df[PRICE_COLUMN], label='Raw Price Series (IDR/Kg)', color='#FF5733')
    plt.title('Chili Price Over Time (2015-2024) - Expected Non-Stationarity')
    plt.xlabel('Date')
    plt.ylabel('Price (IDR/Kg)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()
    
    # 2. Perform the ADF Test
    # run_adf_test(df[PRICE_COLUMN], PRICE_COLUMN)
    #. Re-run the ADF Test on the Differenced Series
    # We must use .dropna() because the first value is always NaN after differencing.
    first_diff_series = df['Price_Difference'].dropna()
    run_adf_test(first_diff_series, name='First Differenced Price Series (d=1)')

    # Calculate the difference of the already differenced series.
    # This removes the remaining non-stationarity.
    df['Price_Double_Difference'] = df['Price_Difference'].diff(periods=1)

    # We expect this series to finally be stationary.
    doubly_differenced_series = df['Price_Double_Difference'].dropna()
    
    # Run the ADF test on the new, transformed series
    ## run_adf_test(doubly_differenced_series, name='Doubly Differenced Price Series (d=2)')

# The X-axis must be the index of the new, shorter series, not the original df.index!
    x_axis_dates = doubly_differenced_series.index
    y_axis_data = doubly_differenced_series.values # The actual price change values

    plt.figure(figsize=(12, 6))
    
    # Use the aligned x_axis_dates and y_axis_data
    plt.plot(x_axis_dates, y_axis_data, 
             label='Doubly Differenced Price Series ($\Delta^2 P_t$)', color='#3498DB')
             
    plt.title('Chili Price Change Acceleration Over Time ($\Delta^2 P_t$)')
    plt.xlabel('Date')
    plt.ylabel('Change in Price Change (IDR/Kg)')
    plt.legend()
    plt.grid(True)
    plt.show() # Use plt.show() if not in a Jupyter environment

    # --- Function to Plot ACF and PACF ---
    def plot_acf_pacf(series, title_suffix=''):
        """
        Generates and displays Autocorrelation (ACF) and Partial Autocorrelation (PACF) plots 
        to identify the p and q parameters of the ARIMA model.
        """
        # Use the cleaned series confirmed to be stationary
        series_clean = series.dropna()

        print("\n--- Generating ACF and PACF Plots ---")
    
        # 1. ACF Plot (Determines q)
        # The plot shows the correlation between the series and its lagged values.
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_acf(series_clean, lags=24, ax=ax, title=f'Autocorrelation Function (ACF){title_suffix}')
        ax.set_xlabel('Lag (Months)')
        plt.show() # Display the plot

        # 2. PACF Plot (Determines p)
        # The plot shows the direct correlation between the series and its lagged values.
        fig, ax = plt.subplots(figsize=(10, 5))
        # 'ywm' method is robust for stationary series
        plot_pacf(series_clean, lags=24, ax=ax, title=f'Partial Autocorrelation Function (PACF){title_suffix}', method='ywm') 
        ax.set_xlabel('Lag (Months)')
        plt.show() # Display the plot


    # --- Execution Step (Ensure this runs AFTER d=2 differencing) ---
    # NOTE: This assumes 'df' and 'Price_Double_Difference' exist in your script's environment.


    # 2. Run the plotting function
    plot_acf_pacf(doubly_differenced_series, 
              title_suffix=' on Doubly Differenced Price ($\Delta^2 P_t$)')