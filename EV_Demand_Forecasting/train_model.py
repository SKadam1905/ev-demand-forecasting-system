import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
import os

warnings.filterwarnings('ignore')

def generate_synthetic_data(n_samples=10000):
    print(f"Generating {n_samples} samples of synthetic data using real EV stations...")
    np.random.seed(42)
    
    # Load real EV station data
    csv_path = r"d:\ADS Project\archive (7)\ev_data.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find {csv_path}")
        
    ev_df = pd.read_csv(csv_path)
    # Filter for valid stations
    ev_df = ev_df.dropna(subset=['name', 'total_kw'])
    ev_df = ev_df[ev_df['total_kw'] > 0]
    
    # Pick 20 unique high-capacity stations for variety and stability
    ev_df_unique = ev_df.drop_duplicates(subset=['name']).sort_values(by='total_kw', ascending=False)
    selected_stations = ev_df_unique.head(20)[['name', 'total_kw']].reset_index(drop=True)
    
    # Save this config for the streamlit app
    station_dict = dict(zip(selected_stations['name'], selected_stations['total_kw']))
    with open('station_info.pkl', 'wb') as f:
        pickle.dump(station_dict, f)
        
    # Generate base features
    start_date = datetime(2023, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # Randomly assign rows to these 20 stations
    stations = np.random.choice(selected_stations['name'], n_samples)
    
    # Map their real capacities
    capacity_map = station_dict
    available_capacity = np.array([capacity_map[s] for s in stations])
    
    weather_conditions = ['Sunny', 'Rainy', 'Cloudy', 'Snowy']
    weather = np.random.choice(weather_conditions, n_samples, p=[0.4, 0.2, 0.3, 0.1])
    
    traffic_density = ['Low', 'Medium', 'High']
    traffic = np.random.choice(traffic_density, n_samples, p=[0.3, 0.5, 0.2])
    
    # Generate numerical features
    charging_duration = np.abs(np.random.normal(loc=45, scale=20, size=n_samples))
    energy_consumed = (charging_duration / 60) * 50 + np.random.normal(0, 5, n_samples)
    energy_consumed = np.abs(energy_consumed)
    
    queue_length = np.random.poisson(lam=1.5, size=n_samples)
    
    electricity_price = np.random.uniform(0.12, 0.35, size=n_samples)
    
    # Base load logic
    base_load = energy_consumed * 1.5 + queue_length * 20
    
    # Weather multiplier
    weather_mult = {'Sunny': 1.0, 'Rainy': 1.1, 'Cloudy': 1.0, 'Snowy': 1.3}
    w_mult = np.array([weather_mult[w] for w in weather])
    
    # Traffic multiplier
    traffic_mult = {'Low': 0.8, 'Medium': 1.0, 'High': 1.4}
    t_mult = np.array([traffic_mult[t] for t in traffic])
    
    hours = np.array([t.hour for t in timestamps])
    time_mult = np.ones(n_samples)
    time_mult[(hours >= 8) & (hours <= 10)] = 1.3
    time_mult[(hours >= 17) & (hours <= 20)] = 1.5
    time_mult[(hours >= 0) & (hours <= 5)] = 0.5
    
    station_load_kw = base_load * w_mult * t_mult * time_mult + np.random.normal(0, 10, n_samples)
    
    # Make sure station load does not drastically exceed its physical available capacity occasionally, capping or adjusting it to be more realistic based on capacity
    # To keep it somewhat tied to capacity, we will just ensure it's proportional for very small stations
    station_load_kw = np.minimum(station_load_kw, available_capacity * 1.25) # Max 25% overload allowed
    station_load_kw = np.abs(station_load_kw)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'station_id': stations,
        'station_load_kw': station_load_kw,
        'charging_duration': charging_duration,
        'energy_consumed_kwh': energy_consumed,
        'queue_length': queue_length,
        'weather_condition': weather,
        'traffic_density': traffic,
        'electricity_price': electricity_price,
        'available_capacity': available_capacity # Real capacity included
    })
    
    # Feature Engineering (Preprocessing step 1)
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    
    # Save the base dataset for dashboard visualizations before dropping timestamp
    # (Dashboard needs timestamp or hour for load vs time)
    df.to_csv("historical_ev_data.csv", index=False)
    
    df.drop('timestamp', axis=1, inplace=True)
    
    return df

def main():
    # 1. Provide Data
    df = generate_synthetic_data(10000)
    print("Data generated successfully.")
    
    # 2. Preprocessing
    X = df.drop('station_load_kw', axis=1)
    y = df['station_load_kw']
    
    categorical_cols = ['station_id', 'weather_condition', 'traffic_density']
    numerical_cols = ['charging_duration', 'energy_consumed_kwh', 'queue_length', 
                      'electricity_price', 'available_capacity', 'hour', 'day_of_week', 'month']
    
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Model Training
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    best_model_name = ""
    best_model_run = None
    best_r2 = -float("inf")
    
    print("\nTraining and Evaluating Models...")
    for name, model_instance in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('model', model_instance)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n{name} Results:")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R² Score: {r2:.4f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_model_run = pipeline

    print(f"\nBest Model Selected: {best_model_name} with R² = {best_r2:.4f}")
    
    # 4. Save best model
    model_filename = 'model.pkl'
    with open(model_filename, 'wb') as f:
        pickle.dump(best_model_run, f)
        
    print(f"Model successfully saved to {model_filename}")

if __name__ == "__main__":
    main()
