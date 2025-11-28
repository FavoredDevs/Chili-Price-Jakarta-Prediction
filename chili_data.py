import pandas as pd
import numpy as np

# The Synthetised Data configuration
START_YEAR  = 2015
END_YEAR = 2024
BASE_PRICE = 40000 # Starting Price (IDR / Kg)
PRICE_TREND_INCREASE = 45000 # Total price increase over 10 years
PRICE_NOISE_STD = 5000 # Standard deviation of random price fluctuation
CSV_FILE = 'chili_price_dataset.csv'
TARGET_VARIABLE = 'Cabai_Rawit_Jakarta_Price'

def create_synthetic_chili_data():
    """
    Generates a 10-year monthly synthetic dataset for Cayenne Chili Price in Jakarta,
    including key exogenous variables (Rainfall, Fuel Price, Holiday, and Shock Dummies).
    """
    # 1. Set up time frame (2015-2024)
    dates = pd.date_range(start=f'{START_YEAR}-01-01', end=f'{END_YEAR}-12-31', freq='MS')
    n = len(dates)
    month = dates.month # Month calculation for seasonality

    # 2. Generate target variable (Y): Chili Price
    noise = np.random.normal(0, PRICE_NOISE_STD, n)
    trend = np.linspace(0, PRICE_TREND_INCREASE, n)

    # 2.1 Setup seasonality (Spikes usually happened during holidays, mid-year, and climate season shifting)
    month = dates.month
    seasonality = np.zeros(n)
    seasonality[month == 1] = 20000     # January spikes 
    seasonality[month == 3] = 25000     # Eid-Fitri Fasting
    seasonality[month == 4] = 10000     # Summer season
    seasonality[month == 6] = 10000     # holiday season
    seasonality[month == 8] = 15000     # Rainy season starts
    seasonality[month == 12] = 20000    # End-year/Christmas

    price = BASE_PRICE + seasonality + noise
    price[price < 25000] = 40000 # Set a realistic floor price
    
    # 3. Set up Exogenous variables (X)
    
    ## X1. Rainfalls
    BASE_RAINFALL = 150
    # 10 cycles of sine wave for 10 years
    rainfall_seasonality = 100 * np.sin(np.linspace(0, 10 * 2 * np.pi, n)) 
    rainfall = BASE_RAINFALL + rainfall_seasonality + np.random.normal(0, 20, n)
    rainfall[rainfall < 50] = 50
    
    ## X2: Holiday dummies
    is_holiday_season = ((month == 1) | ((month >= 3) & (month <= 4)) | (month >= 6) & (month <= 8) | (month == 12)).astype(int)

    ## X4: Policy/External Shock (e.g: major external economic shock due to COVID-19)
    shock = np.zeros(n)
    shock[dates >= '2020-03-19'] = 1
    is_shock_period = shock.astype(int)

    # 4. Create & Save DataFrame
    df = pd.DataFrame({
        'Date' : dates,
        'Cabe_Rawit_Price_(Jakarta)' : price.astype(int),
        'Curah_Hujan_ P.Jawa_(mm)' : rainfall.astype(int),
        'Is_Holiday_Season' : is_holiday_season,
        'Is_Shock_Period' : is_shock_period
    })

    df = df.set_index('Date')
    df.to_csv(CSV_FILE)
    
    print(f"Synthetic dataset created and saved as '{CSV_FILE}. It contains{len(df)} months of data from {START_YEAR} to {END_YEAR}.'")
    return df