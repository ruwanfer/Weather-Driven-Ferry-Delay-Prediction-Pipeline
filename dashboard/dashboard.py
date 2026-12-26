import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os
import sys
import math
from datetime import datetime
from sqlalchemy import text

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import engine

MODEL_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "feature_importance.json")

st.set_page_config(page_title="Ferry Delay Prediction", page_icon="🚢", layout="wide")

st.markdown("""
<style>
    .main-title { font-size:2.2rem; font-weight:700; color:#1F3864; margin-bottom:0.2rem; }
    .sub-title  { font-size:1rem; color:#666; margin-bottom:1.5rem; }
    .risk-low      { background:#d4edda; border-left:5px solid #28a745; padding:12px; border-radius:6px; }
    .risk-moderate { background:#fff3cd; border-left:5px solid #ffc107; padding:12px; border-radius:6px; }
    .risk-high     { background:#ffe0b2; border-left:5px solid #ff9800; padding:12px; border-radius:6px; }
    .risk-veryhigh { background:#f8d7da; border-left:5px solid #dc3545; padding:12px; border-radius:6px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_meta():
    with open(FEATURES_PATH) as f:
        return json.load(f)

@st.cache_data(ttl=1800)
def load_weather(days=30):
    with engine.connect() as conn:
        df = pd.read_sql(text(f"""
            SELECT observation_time, fmisid, station_name,
                   wind_speed_ms, wind_gust_ms, wind_direction_deg,
                   wave_height_m, wave_period_s,
                   air_temperature_c, sea_temperature_c
            FROM weather_observations
            WHERE observation_time >= NOW() - INTERVAL '{days} days'
            ORDER BY observation_time DESC
        """), conn)
    return df

@st.cache_data(ttl=1800)
def load_all_delays(route):
    with engine.connect() as conn:
        df = pd.read_sql(text(f"""
            SELECT scheduled_departure, departure_delay_min,
                   wind_speed_ms, wave_height_m,
                   departure_month, departure_hour, departure_dow
            FROM delay_records
            WHERE route_code = '{route}'
            ORDER BY scheduled_departure ASC
        """), conn)
    return df

def get_safe(series, default=None):
    clean = series.dropna()
    return float(clean.iloc[0]) if not clean.empty else default

def get_risk_level(delay_min):
    if delay_min <= 5:
        return "Low", "risk-low", "🟢", "Departure expected on time"
    elif delay_min <= 15:
        return "Low-Moderate", "risk-low", "🟡", "Minor delay possible"
    elif delay_min <= 30:
        return "Moderate", "risk-moderate", "🟡", "Moderate delay likely — plan extra time"
    elif delay_min <= 60:
        return "High", "risk-high", "🟠", "Significant delay — check with operator"
    else:
        return "Very High", "risk-veryhigh", "🔴", "Severe delay likely — conditions are poor"

def predict_delay(model, wx, route, hour, month):
    wind_dir   = wx.get("wind_direction_deg") or 180.0
    wind_speed = wx.get("wind_speed_ms") or 5.0
    wind_gust  = wx.get("wind_gust_ms") or wind_speed * 1.4
    wave_h     = wx.get("wave_height_m") or 0.5
    wave_p     = wx.get("wave_period_s") or 4.0
    air_temp   = wx.get("air_temperature_c") or 5.0
    sea_temp   = wx.get("sea_temperature_c") or 5.0

    features = {
        "wind_speed_ms":      float(wind_speed),
        "wind_gust_ms":       float(wind_gust),
        "wind_direction_sin": math.sin(math.radians(float(wind_dir))),
        "wind_direction_cos": math.cos(math.radians(float(wind_dir))),
        "wave_height_m":      float(wave_h),
        "wave_period_s":      float(wave_p),
        "air_temperature_c":  float(air_temp),
        "sea_temperature_c":  float(sea_temp),
        "departure_month":    int(month),
        "departure_dow":      int(datetime.now().weekday()),
        "departure_hour":     int(hour),
        "route_encoded":      1 if route == "TKU-STO" else 0,
    }
    df = pd.DataFrame([features]).fillna(0)
    return max(0, round(float(model.predict(df)[0]), 1))


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚢 Ferry Delay")
    st.markdown("**Baltic Sea Routes — Turku**")
    st.divider()
    route = st.selectbox(
        "Select Route",
        ["TKU-MHQ", "TKU-STO"],
        format_func=lambda x: "Turku → Mariehamn (Åland)" if x == "TKU-MHQ" else "Turku → Stockholm"
    )
    hour         = st.slider("Departure Hour", 0, 23, datetime.now().hour)
    days_history = st.slider("History (days)", 7, 90, 30)
    st.divider()
    st.markdown("**Data Sources**")
    st.markdown("🌤 [FMI Open Data](https://opendata.fmi.fi)")
    st.markdown("🚢 [Digitraffic Marine](https://www.digitraffic.fi/en/marine-traffic/)")
    st.divider()
    if st.button("Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🚢 Baltic Sea Ferry Delay Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Real-time weather-driven delay estimation for Turku ferry routes</div>', unsafe_allow_html=True)

route_label = "Turku → Mariehamn (Åland)" if route == "TKU-MHQ" else "Turku → Stockholm"
st.markdown(f"### Route: {route_label}")

try:
    if not os.path.exists(MODEL_PATH):
        st.warning("⚠️ **Model file not found (`ml/model.pkl`).** Please train the model first by running:\n```bash\npython ml/train_model.py\n```")
        data_ok = False
    else:
        model   = load_model()
        meta    = load_meta()
        df_wx   = load_weather(days=days_history)
        df_del  = load_all_delays(route)
        data_ok = True
except Exception as e:
    st.error(f"Error loading data: {e}")
    data_ok = False

if data_ok:

    # ── Current Weather ───────────────────────────────────────────────────────
    st.subheader("Current Weather Conditions")

    isokari = df_wx[df_wx["fmisid"] == 101785].sort_values("observation_time", ascending=False)
    buoy    = df_wx[df_wx["fmisid"] == 134220].sort_values("observation_time", ascending=False)

    wx = {}
    if not isokari.empty:
        wx["wind_speed_ms"]      = get_safe(isokari["wind_speed_ms"])
        wx["wind_gust_ms"]       = get_safe(isokari["wind_gust_ms"])
        wx["wind_direction_deg"] = get_safe(isokari["wind_direction_deg"])
        wx["air_temperature_c"]  = get_safe(isokari["air_temperature_c"])
        wx["sea_temperature_c"]  = get_safe(isokari["sea_temperature_c"])
    if not buoy.empty:
        wx["wave_height_m"] = get_safe(buoy["wave_height_m"])
        wx["wave_period_s"] = get_safe(buoy["wave_period_s"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        wind = wx.get("wind_speed_ms")
        prev_wind = get_safe(isokari["wind_speed_ms"].iloc[1:]) if len(isokari) > 1 else None
        delta = round(wind - prev_wind, 1) if wind and prev_wind else None
        st.metric("Wind Speed", f"{wind} m/s" if wind else "N/A",
                  delta=f"{delta} m/s" if delta else None)
    with col2:
        gust = wx.get("wind_gust_ms")
        st.metric("Wind Gust", f"{gust} m/s" if gust else "N/A")
    with col3:
        temp = wx.get("air_temperature_c")
        st.metric("Air Temperature", f"{round(temp, 1)} °C" if temp else "N/A")
    with col4:
        wave = wx.get("wave_height_m")
        st.metric("Wave Height", f"{round(wave, 2)} m" if wave else "N/A")

    if not isokari.empty:
        last_time = isokari["observation_time"].iloc[0]
        st.caption(f"Isokari station — last updated: {str(last_time)[:19]}")

    st.divider()

    # ── Delay Prediction ──────────────────────────────────────────────────────
    st.subheader("Delay Risk Prediction")

    delay_pred = predict_delay(model, wx, route, hour, datetime.now().month)
    risk, css, emoji, desc = get_risk_level(delay_pred)

    col_pred, col_info = st.columns([1, 2])
    with col_pred:
        st.markdown(f"""
        <div class="{css}">
            <h2>{emoji} {risk} Risk</h2>
            <h3>Estimated delay: {delay_pred} min</h3>
            <p>{desc}</p>
            <small>Route: {route_label} | Departure: {hour:02d}:00</small>
        </div>
        """, unsafe_allow_html=True)

    with col_info:
        if meta.get("feature_importance"):
            fi = meta["feature_importance"]
            fi_df = pd.DataFrame({
                "Feature": list(fi.keys()),
                "Importance": list(fi.values())
            }).sort_values("Importance", ascending=True)

            fi_tab1, fi_tab2 = st.tabs(["🔥 Heatmap", "📊 Bar Chart"])

            with fi_tab1:
                # Vertical Feature Importance Heatmap
                fig_hm = go.Figure(data=go.Heatmap(
                    z=[[v] for v in fi_df["Importance"]],
                    y=list(fi_df["Feature"]),
                    x=["Importance Score"],
                    colorscale="YlOrRd",
                    text=[[f"{v:.4f}"] for v in fi_df["Importance"]],
                    texttemplate="%{text}",
                    textfont={"size": 11},
                    showscale=True,
                    colorbar=dict(title="Weight", len=0.9)
                ))
                fig_hm.update_layout(
                    title="Feature Importance Heatmap",
                    height=290,
                    margin=dict(l=0, r=0, t=35, b=0),
                    yaxis={"autorange": "reversed"}
                )
                st.plotly_chart(fig_hm, use_container_width=True)

            with fi_tab2:
                fig_bar = px.bar(
                    fi_df.tail(8),
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top Feature Drivers",
                    color="Importance",
                    color_continuous_scale="Blues"
                )
                fig_bar.update_layout(
                    height=290,
                    margin=dict(l=0, r=0, t=35, b=0),
                    showlegend=False,
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    st.subheader("Weather Trend")

    if not isokari.empty:
        tab1, tab2, tab3 = st.tabs(["Wind Speed", "Temperature", "Wave Height"])

        with tab1:
            fig = px.line(isokari.sort_values("observation_time"),
                          x="observation_time", y="wind_speed_ms",
                          title="Wind Speed at Isokari (m/s)",
                          labels={"observation_time":"Time","wind_speed_ms":"Wind Speed (m/s)"})
            fig.add_hline(y=15, line_dash="dash", line_color="orange", annotation_text="Caution (15 m/s)")
            fig.add_hline(y=20, line_dash="dash", line_color="red",    annotation_text="Delay risk (20 m/s)")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            temp_df = isokari.dropna(subset=["air_temperature_c"]).sort_values("observation_time")
            fig = px.line(temp_df,
                          x="observation_time", y="air_temperature_c",
                          title="Air Temperature at Isokari (°C)",
                          labels={"observation_time":"Time","air_temperature_c":"Temperature (°C)"})
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            if not buoy.empty:
                fig = px.line(buoy.sort_values("observation_time"),
                              x="observation_time", y="wave_height_m",
                              title="Significant Wave Height — N.Baltic Buoy (m)",
                              labels={"observation_time":"Time","wave_height_m":"Wave Height (m)"})
                fig.add_hline(y=2.5, line_dash="dash", line_color="orange", annotation_text="Caution (2.5m)")
                fig.add_hline(y=3.5, line_dash="dash", line_color="red",    annotation_text="High risk (3.5m)")
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Wave buoy data not yet available.")

    st.divider()

    # ── Historical Delay Analysis ─────────────────────────────────────────────
    st.subheader("Historical Delay Analysis")

    if not df_del.empty:
        col_a, col_b = st.columns(2)

        with col_a:
            fig = px.histogram(df_del, x="departure_delay_min", nbins=40,
                               title="Delay Distribution (minutes)",
                               labels={"departure_delay_min":"Delay (minutes)"},
                               color_discrete_sequence=["#2E75B6"])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            monthly = df_del.groupby("departure_month")["departure_delay_min"].mean().reset_index()
            monthly.columns = ["Month", "Avg Delay (min)"]
            month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                           7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
            monthly["Month"] = monthly["Month"].map(month_names)
            fig = px.bar(monthly, x="Month", y="Avg Delay (min)",
                         title="Average Delay by Month",
                         color="Avg Delay (min)", color_continuous_scale="RdYlGn_r")
            fig.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(df_del.dropna(subset=["wind_speed_ms","departure_delay_min"]),
                         x="wind_speed_ms", y="departure_delay_min",
                         color="wave_height_m",
                         title="Delay vs Wind Speed (coloured by Wave Height)",
                         labels={"wind_speed_ms":"Wind Speed (m/s)",
                                 "departure_delay_min":"Delay (minutes)",
                                 "wave_height_m":"Wave Height (m)"},
                         color_continuous_scale="Blues", opacity=0.6)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Summary Statistics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{len(df_del):,}")
        c2.metric("Avg Delay",     f"{df_del['departure_delay_min'].mean():.1f} min")
        c3.metric("Max Delay",     f"{df_del['departure_delay_min'].max():.0f} min")
        c4.metric("On-time Rate",  f"{(df_del['departure_delay_min'] <= 5).mean()*100:.1f}%")

    else:
        st.info("No historical delay data available for this route yet.")

    st.divider()

    with st.expander("🤖 Model Performance & Baseline Comparison", expanded=True):
        best_model_name = (
            meta.get("model_selection", {}).get("selected_model")
            or meta.get("best_model", "N/A")
        )
        val_results = (
            meta.get("model_selection", {}).get("validation_results")
            or meta.get("results", {})
        )
        test_results = meta.get("final_test_results", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Model", best_model_name)
        if test_results:
            c2.metric("Test RMSE", f"{test_results.get('rmse', 'N/A')} min")
            c3.metric("Test MAE",  f"{test_results.get('mae', 'N/A')} min")
            c4.metric("Test R² Score", f"{test_results.get('r2', 'N/A')}")
        elif best_model_name in val_results:
            c2.metric("Validation RMSE", f"{val_results[best_model_name].get('rmse')} min")
            c3.metric("Validation MAE",  f"{val_results[best_model_name].get('mae', 'N/A')} min")
            c4.metric("Validation R² Score", f"{val_results[best_model_name].get('r2')}")

        st.caption(f"Last Trained: {str(meta.get('trained_at','N/A'))[:19]} | Total Records: {meta.get('dataset_size', 'N/A')}")

        if val_results:
            st.markdown("#### Model Validation Comparison")
            rows = []
            for model_name, metrics in val_results.items():
                row = {
                    "Model": model_name,
                    "RMSE (min)": metrics.get("rmse"),
                    "R² Score": metrics.get("r2")
                }
                if "mae" in metrics:
                    row["MAE (min)"] = metrics.get("mae")
                rows.append(row)

            res_df = pd.DataFrame(rows)
            has_mae = "MAE (min)" in res_df.columns

            if has_mae:
                col_m1, col_m2, col_m3 = st.columns(3)
            else:
                col_m1, col_m2 = st.columns(2)

            with col_m1:
                fig_rmse = px.bar(
                    res_df,
                    x="Model",
                    y="RMSE (min)",
                    text="RMSE (min)",
                    title="RMSE Error",
                    color="Model",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig_rmse.update_traces(textposition="outside")
                fig_rmse.update_layout(height=330, showlegend=False, yaxis_title="RMSE (minutes)")
                st.plotly_chart(fig_rmse, use_container_width=True)

            if has_mae:
                with col_m2:
                    fig_mae = px.bar(
                        res_df,
                        x="Model",
                        y="MAE (min)",
                        text="MAE (min)",
                        title="MAE Error",
                        color="Model",
                        color_discrete_sequence=px.colors.qualitative.Pastel
                    )
                    fig_mae.update_traces(textposition="outside")
                    fig_mae.update_layout(height=330, showlegend=False, yaxis_title="MAE (minutes)")
                    st.plotly_chart(fig_mae, use_container_width=True)

            col_r2_target = col_m3 if has_mae else col_m2
            with col_r2_target:
                fig_r2 = px.bar(
                    res_df,
                    x="Model",
                    y="R² Score",
                    text="R² Score",
                    title="R²",
                    color="Model",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig_r2.update_traces(textposition="outside")
                fig_r2.update_layout(height=330, showlegend=False, yaxis_title="R² Score")
                st.plotly_chart(fig_r2, use_container_width=True)

st.markdown("---")
st.caption("Bachelor's Thesis | Ruwan Gammanage | Turku University of Applied Sciences 2026")
st.caption("Data: Finnish Meteorological Institute (FMI) & Fintraffic Digitraffic Marine API")
