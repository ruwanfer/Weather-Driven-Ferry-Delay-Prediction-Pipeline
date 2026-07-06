import requests
import pandas as pd
from lxml import etree
from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import engine, WeatherObservation

WFS_URL       = "https://opendata.fmi.fi/wfs"
WEATHER_QUERY = "fmi::observations::weather::timevaluepair"
WAVE_QUERY    = "fmi::observations::wave::timevaluepair"

NS = {
    "wfs":  "http://www.opengis.net/wfs/2.0",
    "om":   "http://www.opengis.net/om/2.0",
    "gml":  "http://www.opengis.net/gml/3.2",
    "swe":  "http://www.opengis.net/swe/2.0",
    "wml2": "http://www.opengis.net/waterml/2.0",
    "xlink":"http://www.w3.org/1999/xlink",
}


def fetch_fmi(fmisid, stored_query, hours=2):
    """Fetch observations from FMI WFS API."""
    end   = datetime.now(timezone.utc)
    start = end - timedelta(hours=hours)

    params = {
        "service":        "WFS",
        "version":        "2.0.0",
        "request":        "getFeature",
        "storedquery_id": stored_query,
        "fmisid":         fmisid,
        "starttime":      start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endtime":        end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    resp = requests.get(WFS_URL, params=params, timeout=30)
    resp.raise_for_status()
    return etree.fromstring(resp.content)


def parse_observations(xml_root):
    """Parse FMI WML2 timevaluepair XML into {param: {time: value}}."""
    results = {}

    # Each wfs:member contains one parameter's time series
    members = xml_root.findall(".//wfs:member", NS)

    for member in members:
        # Get parameter name from om:observedProperty xlink:href
        obs_prop = member.find(".//om:observedProperty", NS)
        if obs_prop is None:
            continue
        href = obs_prop.get("{http://www.w3.org/1999/xlink}href", "")
        # Extract param= value from the URL
        if "param=" in href:
            param = href.split("param=")[1].split("&")[0]
        else:
            param = href.split("/")[-1] if href else None

        # Get time-value pairs from wml2:point/wml2:MeasurementTVP
        tvps = member.findall(".//wml2:MeasurementTVP", NS)
        for tvp in tvps:
            time_el  = tvp.find("wml2:time", NS)
            value_el = tvp.find("wml2:value", NS)
            if time_el is None or value_el is None:
                continue
            try:
                ts  = pd.to_datetime(time_el.text, utc=True)
                val = float(value_el.text)
                if param not in results:
                    results[param] = {}
                results[param][ts] = val
            except (ValueError, TypeError):
                continue

    return results


def build_dataframe(data, fmisid, station_name, col_map):
    """Convert parsed data dict into a clean DataFrame."""
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.rename(columns=col_map, inplace=True)
    df["fmisid"]       = fmisid
    df["station_name"] = station_name
    df.index.name      = "observation_time"
    df.reset_index(inplace=True)
    return df


def fetch_weather_station(fmisid, station_name):
    """Fetch surface weather for a station."""
    try:
        xml  = fetch_fmi(fmisid, WEATHER_QUERY)
        data = parse_observations(xml)
        print(f"    Parameters found: {list(data.keys())}")
    except Exception as e:
        print(f"  WARNING: Weather fetch failed for {station_name}: {e}")
        return pd.DataFrame()

    col_map = {
        "ws_10min": "wind_speed_ms",
        "wg_10min": "wind_gust_ms",
        "wd_10min": "wind_direction_deg",
        "t2m":      "air_temperature_c",
        "TW":       "sea_temperature_c",
    }
    return build_dataframe(data, fmisid, station_name, col_map)


def fetch_wave_station(fmisid, station_name):
    """Fetch wave data for a station."""
    try:
        xml  = fetch_fmi(fmisid, WAVE_QUERY)
        data = parse_observations(xml)
        print(f"    Parameters found: {list(data.keys())}")
    except Exception as e:
        print(f"  WARNING: Wave fetch failed for {station_name}: {e}")
        return pd.DataFrame()

    col_map = {
        "WaveHs": "wave_height_m",
        "WaveTp": "wave_period_s",
    }
    return build_dataframe(data, fmisid, station_name, col_map)


def save_observations(df):
    """Save observations to PostgreSQL, skip duplicates."""
    if df.empty:
        return 0

    saved = 0
    with Session(engine) as session:
        for _, row in df.iterrows():
            try:
                obs = WeatherObservation(
                    fmisid             = int(row["fmisid"]),
                    station_name       = row.get("station_name"),
                    observation_time   = row["observation_time"],
                    wind_speed_ms      = row.get("wind_speed_ms"),
                    wind_gust_ms       = row.get("wind_gust_ms"),
                    wind_direction_deg = row.get("wind_direction_deg"),
                    wave_height_m      = row.get("wave_height_m"),
                    wave_period_s      = row.get("wave_period_s"),
                    air_temperature_c  = row.get("air_temperature_c"),
                    sea_temperature_c  = row.get("sea_temperature_c"),
                )
                session.add(obs)
                session.flush()
                saved += 1
            except Exception:
                session.rollback()
                continue
        session.commit()
    return saved


def run_fmi_ingestion():
    """Main ingestion function."""
    print(f"\nFMI ingestion started at {datetime.now().strftime('%H:%M:%S')}")

    # Isokari - surface weather
    print("  Fetching Isokari surface weather...")
    df_weather = fetch_weather_station(101785, "Isokari")
    if not df_weather.empty:
        n = save_observations(df_weather)
        print(f"  Isokari: {n} records saved")
    else:
        print("  Isokari: no data received")

    # N.Baltic Buoy - wave data
    print("  Fetching N.Baltic wave buoy...")
    df_wave = fetch_wave_station(134220, "N.Baltic Buoy")
    if not df_wave.empty:
        n = save_observations(df_wave)
        print(f"  N.Baltic Buoy: {n} records saved")
    else:
        print("  N.Baltic Buoy: no data received")

    print("FMI ingestion complete.\n")


if __name__ == "__main__":
    run_fmi_ingestion()