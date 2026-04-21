import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="EV Charging Load Forecast", page_icon="⚡", layout="wide")

# ----------------- Helper Functions -----------------

@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl"):
        st.error("Model file 'model.pkl' not found. Please train the model first.")
        st.stop()
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

@st.cache_resource
def load_stations():
    if not os.path.exists("station_info.pkl"):
        st.error("Station info 'station_info.pkl' not found. Please train the model first.")
        st.stop()
    with open("station_info.pkl", "rb") as f:
        stations = pickle.load(f)
    return stations

def create_synthetic_history(hour, station_load):
    hours = np.arange(24)
    base = 50 + 20 * np.sin(np.pi * (hours - 6) / 12) + 30 * np.sin(np.pi * (hours - 16) / 8)
    base = np.abs(base)
    intensity_ratio = station_load / (base[hour] if base[hour] > 0 else 1)
    synthetic_loads = base * intensity_ratio
    return hours, synthetic_loads

# ----------------- App Layout & UI -----------------

st.title("⚡ Electricity Demand Forecasting for EV Charging Stations")
st.markdown("Predict the total electricity demand (kW) at a station based on live usage metrics, weather, and traffic data, and visualize historical patterns.")

tab1, tab2 = st.tabs(["⚡ Forecasting Tool", "📊 Data Visualization Dashboard"])

with tab1:
    # Load Assets
    model = load_model()
    stations_dict = load_stations()
    station_names = list(stations_dict.keys())

    # Layout: Two Columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Features")
        st.markdown("Please input the current parameters of the station environment.")
        
        station_id = st.selectbox("Select EV Station", station_names)
        current_station_capacity = stations_dict.get(station_id, 800.0)
        
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            hour = st.slider("Hour of Day (0-23)", 0, 23, 12, key="hour_slider")
        with rc2:
            day_of_week = st.selectbox("Day of Week", list(range(7)), format_func=lambda x: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][x])
        with rc3:
            month = st.selectbox("Month", list(range(1, 13)))
            
        st.markdown("---")
        vc1, vc2 = st.columns(2)
        with vc1:
            charging_duration = st.number_input("Avg Charging Duration (mins)", min_value=0.0, value=45.0)
            queue_length = st.number_input("Current Queue Length (vehicles)", min_value=0, value=2)
        with vc2:
            energy_consumed_kwh = st.number_input("Energy Consumed (kWh)", min_value=0.0, value=35.0)
            available_capacity = st.number_input("Station Cap (kW, from dataset)", value=float(current_station_capacity), disabled=True)
            
        st.markdown("---")
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            weather_condition = st.selectbox("Weather", ['Sunny', 'Cloudy', 'Rainy', 'Snowy'])
        with ec2:
            traffic_density = st.selectbox("Road Traffic", ['Low', 'Medium', 'High'])
        with ec3:
            electricity_price = st.number_input("Grid Price ($/kWh)", min_value=0.0, value=0.15)
            
        predict_btn = st.button("Predict Station Load ✨", type="primary", use_container_width=True)

    with col2:
        st.subheader("Forecast Results")
        if predict_btn:
            input_data = pd.DataFrame([{
                'station_id': station_id,
                'charging_duration': charging_duration,
                'energy_consumed_kwh': energy_consumed_kwh,
                'queue_length': queue_length,
                'electricity_price': electricity_price,
                'available_capacity': available_capacity,
                'weather_condition': weather_condition,
                'traffic_density': traffic_density,
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month
            }])
            
            predicted_load = model.predict(input_data)[0]
            st.metric(label="Predicted Target Load (kW)", value=f"{predicted_load:.2f} kW")
            
            load_percent = (predicted_load / available_capacity) * 100 if available_capacity > 0 else 100
            
            st.markdown("### ⚡ Load Status")
            progress_val = min(load_percent / 100.0, 1.0)
            st.progress(progress_val)
            
            if load_percent > 90:
                st.error(f"🚨 **High Load / Overload Risk**\n\nPredicted Load: {predicted_load:.2f} kW ({load_percent:.1f}% of capacity)")
            elif load_percent >= 70:
                st.warning(f"⚠️ **Moderate Load**\n\nPredicted Load: {predicted_load:.2f} kW ({load_percent:.1f}% of capacity)")
            else:
                st.success(f"✅ **Normal Load**\n\nPredicted Load: {predicted_load:.2f} kW ({load_percent:.1f}% of capacity)")
                
            st.markdown("### Trends & Visualizations")
            h_array, load_array = create_synthetic_history(hour, predicted_load)
            
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(h_array, load_array, marker='o', linestyle='-', color='dodgerblue', label="Simulated Load")
            ax.axvline(x=hour, color='red', linestyle='--', label="Current Hour")
            ax.axhline(y=available_capacity, color='darkred', linestyle=':', label=f"Max Capacity ({available_capacity}kW)")
            
            ax.set_title(f"Estimated Load vs Time for {station_id}")
            ax.set_xlabel("Hour of Day")
            ax.set_ylabel("Load (kW)")
            ax.set_xticks(np.arange(0, 24, 2))
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            st.markdown("**Peak Demand Hours**: Historically 8AM-10AM and 5PM-8PM display peak strain on the local grid infrastructure.")
        else:
            st.info("Fill out the features and click Predict to see the station load forecast.")

with tab2:
    st.header("📊 Data Visualization Dashboard")
    st.markdown("Explore historical electricity demand trends, peak hours, and environmental impact across all EV stations.")
    
    # 1. Load Dataset
    uploaded_file = st.file_uploader("Optional: Upload custom historical dataset (CSV)", type="csv")
    
    @st.cache_data
    def load_dashboard_data(file):
        if file is not None:
            return pd.read_csv(file)
        elif os.path.exists("historical_ev_data.csv"):
            return pd.read_csv("historical_ev_data.csv")
        return None
        
    df_viz = load_dashboard_data(uploaded_file)
    
    if df_viz is not None:
        if uploaded_file is None:
            st.info("Using default generated historical dataset (`historical_ev_data.csv`).")
            
        # Add side filters at the top of the tab
        filter_col1, filter_col2 = st.columns(2)
        
        with filter_col1:
            station_options = ["All Stations"] + list(df_viz['station_id'].unique())
            selected_station_filter = st.selectbox("Filter by Station ID", station_options, key="filter_station")
            
        with filter_col2:
            if 'month' in df_viz.columns:
                month_options = ["All Months"] + sorted(list(df_viz['month'].unique()))
                selected_month_filter = st.selectbox("Filter by Month", month_options, key="filter_month")
            else:
                selected_month_filter = "All Months"
                
        # Apply filters
        filtered_df = df_viz.copy()
        if selected_station_filter != "All Stations":
            filtered_df = filtered_df[filtered_df['station_id'] == selected_station_filter]
        if selected_month_filter != "All Months":
            filtered_df = filtered_df[filtered_df['month'] == selected_month_filter]
            
        if filtered_df.empty:
            st.warning("No data points match the selected filters.")
        else:
            st.markdown("---")
            
            # Row 1 of Charts
            c1, c2 = st.columns(2)
            
            with c1:
                st.subheader("Load vs Time")
                st.markdown("Average demand mapped over a 24-hour cycle.")
                if 'hour' in filtered_df.columns:
                    load_vs_time = filtered_df.groupby('hour')['station_load_kw'].mean()
                    st.line_chart(load_vs_time)
                else:
                    st.error("Column 'hour' missing from dataset.")
                    
            with c2:
                st.subheader("Peak Hour Analysis")
                st.markdown("Identifying specific high-strain periods during the day.")
                if 'hour' in filtered_df.columns:
                    peak_hours = filtered_df.groupby('hour')['station_load_kw'].mean()
                    st.bar_chart(peak_hours)
                    
            st.markdown("---")
            # Row 2 of Charts
            c3, c4 = st.columns(2)
            
            with c3:
                st.subheader("Queue Length vs Load")
                st.markdown("Relationship between waiting vehicles and active station load.")
                if 'queue_length' in filtered_df.columns:
                    fig_queue, ax_queue = plt.subplots(figsize=(5, 3))
                    ax_queue.scatter(filtered_df["queue_length"], filtered_df["station_load_kw"], alpha=0.5, color='dodgerblue')
                    ax_queue.set_xlabel("Queue Length")
                    ax_queue.set_ylabel("Station Load (kW)")
                    st.pyplot(fig_queue)
                
            with c4:
                st.subheader("Energy Consumption vs Load")
                st.markdown("Total energy dispensed scaling against grid pull.")
                if 'energy_consumed_kwh' in filtered_df.columns:
                    fig_energy, ax_energy = plt.subplots(figsize=(5, 3))
                    ax_energy.scatter(filtered_df["energy_consumed_kwh"], filtered_df["station_load_kw"], alpha=0.5, color='orange')
                    ax_energy.set_xlabel("Energy Consumed (kWh)")
                    ax_energy.set_ylabel("Station Load (kW)")
                    st.pyplot(fig_energy)
                    
            st.markdown("---")
            # Row 3 of Charts
            c5, c6 = st.columns(2)
            
            with c5:
                st.subheader("Traffic Impact")
                st.markdown("Average load under different surrounding traffic density conditions.")
                if 'traffic_density' in filtered_df.columns:
                    traffic_load = filtered_df.groupby('traffic_density')['station_load_kw'].mean().sort_values()
                    st.bar_chart(traffic_load)
                    
            with c6:
                st.subheader("Weather Impact")
                st.markdown("Average load under distinct weather events.")
                if 'weather_condition' in filtered_df.columns:
                    weather_load = filtered_df.groupby('weather_condition')['station_load_kw'].mean().sort_values()
                    st.bar_chart(weather_load)
                    
    else:
        st.error("No historical data available. Please generate it by running `train_model.py` or upload a valid CSV file.")
