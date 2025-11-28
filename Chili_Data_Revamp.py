import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import mean_absolute_percentage_error

# --- COMPLETE YEARLY GROUND TRUTH DATA ---
# This dictionary contains the real data AND the imputed values for 2019 and 2021.
REAL_YEARLY_DATA_COMPLETE = {
    '2015': 35986,
    '2016': 47669,
    '2017': 37015,
    '2018': 33325,
    '2019': 33926, # Imputed (33325 + 34527) / 2
    '2020': 34527,
    '2021': 38272, # Imputed (34527 + 42017) / 2
    '2022': 42017,
    '2023': 51563
}

# --- HELPER FUNCTION: VALIDATION & PLOTTING ---
def calculate_fit_accuracy(synthetic_series, ground_truth_dict, file_prefix):
    """
    Calculates the yearly average of the synthetic data, compares it to the 
    ground truth, reports fidelity metrics (MAPE/Accuracy), and generates a plot.
    """
    # 1. Resample synthetic data to get yearly averages
    synthetic_yearly_avg = synthetic_series.resample('Y').mean()
    
    # 2. Create ground truth DataFrame
    comparison_index = pd.to_datetime([f'{year}-12-31' for year in ground_truth_dict.keys()])
    comparison_df = pd.DataFrame(ground_truth_dict.values(), 
                                 index=comparison_index, 
                                 columns=['Ground_Truth'])
    
    # 3. Align synthetic data to ground truth index
    complete_years = sorted([int(y) for y in ground_truth_dict.keys()])
    full_year_range = pd.date_range(start=f'{min(complete_years)}-12-31', 
                                    end=f'{max(complete_years)}-12-31', 
                                    freq='Y')
    temp_synthetic_avg = synthetic_yearly_avg.reindex(full_year_range)
    comparison_df['Synthetic_Avg'] = temp_synthetic_avg.loc[comparison_df.index]
    
    # 4. Calculate MAPE and Accuracy
    comparison_df.dropna(inplace=True) 
    mape = mean_absolute_percentage_error(comparison_df['Ground_Truth'], comparison_df['Synthetic_Avg'])
    accuracy = 1 - mape
    
    # 5. Print Fidelity Report
    print("\n--- Data Generation Fidelity Report ---")
    print(comparison_df.to_string(float_format="%.0f"))
    print(f"\nData Fit MAPE: {mape*100:.2f}%")
    print(f"Data Fit Accuracy (1 - MAPE): {accuracy*100:.2f}%")
    print("---")
    
    # 6. Generate Plot
    plt.figure(figsize=(12, 6))
    plt.plot(synthetic_series.index, synthetic_series.values, label='Synthetic Monthly Price', alpha=0.6)
    plt.plot(comparison_df.index, comparison_df['Ground_Truth'], 'ro', markersize=8, label='Real/Imputed Yearly Avg')
    plt.plot(comparison_df.index, comparison_df['Synthetic_Avg'], 'gX', markersize=8, label='Synthetic Yearly Avg')
    plt.title('Monthly Breakdown Grounded in Yearly Averages', fontsize=14)
    plt.ylabel('Price (IDR)')
    plt.legend()
    plt.grid(True, linestyle='--')
    plot_file = f'{file_prefix}_plot.png'
    plt.savefig(plot_file)
    print(f"Plot saved to '{plot_file}'.")
    
    return comparison_df

# --- MAIN GENERATION FUNCTION ---
def generate_monthly_breakdown(ground_truth_dict):
    """
    Generates a high-fidelity monthly dataset grounded in a complete set of 
    yearly averages (2015-2023) using a conservative stochastic layering.
    """
    print("--- Starting Monthly Breakdown Generation ---")
    
    # 1. Prepare the Complete Yearly Data
    yearly_avg = pd.Series(ground_truth_dict)
    yearly_avg.index = pd.to_datetime([f'{year}-12-31' for year in ground_truth_dict.keys()])
    yearly_avg_imputed = yearly_avg.copy()
    
    # 2. Interpolate to get a smooth baseline (PCHIP)
    start_date = yearly_avg_imputed.index.min() - pd.DateOffset(years=1)
    
    extended_yearly_index = yearly_avg_imputed.index.insert(0, start_date)
    start_value = yearly_avg_imputed.iloc[0] - (yearly_avg_imputed.iloc[1] - yearly_avg_imputed.iloc[0])
    extended_yearly_prices = np.insert(yearly_avg_imputed.values, 0, start_value)
    
    x_numeric = (extended_yearly_index - extended_yearly_index.min()).days
    y_prices = extended_yearly_prices
    
    interpolator = PchipInterpolator(x_numeric, y_prices)
    
    monthly_index = pd.date_range(start='2015-01-01', end='2023-12-01', freq='MS')
    monthly_x_numeric = (monthly_index - extended_yearly_index.min()).days
    
    baseline_price = interpolator(monthly_x_numeric)
    
    # 3. Stochastic Layering: Reduced Noise and Seasonality
    n = len(monthly_index)
    month = monthly_index.month
    
    # Layer 1: Reduced Noise (Volatility)
    noise = np.random.normal(0, 3000, n) 
    
    # Layer 2: Reduced Seasonal Spikes
    eid_spike = np.where((month == 4) | (month == 5), 30000, 0)
    
    other_seasonality = np.zeros(n)
    other_seasonality[month == 1] = 7500  # New Year 
    other_seasonality[month == 7] = 10000 # Eid al-Adha (Simulated)
    other_seasonality[month == 12] = 12500 # Christmas / Year End
    
    seasonality = eid_spike + other_seasonality
    
    # 4. Combine and Apply Floor Price
    final_price = baseline_price + seasonality + noise
    final_price = np.maximum(final_price, 20000)
    
    # 5. Generate Exogenous Variables
    # Rainfall (X1)
    rainfall = 150 + 100 * np.sin(np.linspace(0, 8 * 2 * np.pi, n)) + np.random.normal(0, 20, n)
    rainfall = np.maximum(rainfall, 50) 
    
    # Fuel Price (X2)
    fuel_price = 4500 + 4000 * np.log(np.linspace(1, 15, n)) + np.random.normal(0, 300, n)
    
    # Holiday Dummy (X3)
    is_holiday = ((month == 1) | (month == 4) | (month == 5) | (month == 7) | (month == 12)).astype(int)
    
    # Shock Dummy (X4)
    is_shock = (monthly_index >= '2020-03-01').astype(int)
    
    # 6. Create and Save Final DataFrame
    df = pd.DataFrame({
        'Date': monthly_index,
        'Cabe_Rawit_Price_Jakarta': final_price.astype(int),
        'Rainfall_mm': rainfall.astype(int),
        'Fuel_Price_IDR': fuel_price.astype(int),
        'Is_Holiday_Season': is_holiday,
        'Is_Shock_Period': is_shock
    })
    df = df.set_index('Date')
    
    output_file = "chili_price_monthly_breakdown.csv"
    print("\nValidating generated data against ground truth yearly averages...")
    calculate_fit_accuracy(df['Cabe_Rawit_Price_Jakarta'], ground_truth_dict, output_file.replace('.csv', ''))
    
    df.to_csv(output_file)
    print(f"\nSuccess! Monthly breakdown dataset saved to {output_file}")
    
    return df

if __name__ == "__main__":
    generate_monthly_breakdown(REAL_YEARLY_DATA_COMPLETE)