"""
Historical ferry data loader.
Fetches all available port call history from Digitraffic
for known Turku ferry vessels and loads into the database.
"""
import requests
import pandas as pd
import math
from datetime import datetime, timezone
from sqlalchemy.orm import Session
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from db.models import engine, PortCall, DelayRecord, WeatherObservation

# Known Turku ferry MMSIs - expanded list
TURKU_FERRIES = {
    230664000: "Viking Glory",
    230629000: "Viking Grace",
    248140000: "Baltic Princess",
    230186000: "Amorella",
    230621000: "Finlandia",
    230636000: "Isabella",
    230127000: "Gabriella",
    230985000: "Mariella",
    266252000: "Birka Gotland",
    230969000: "Viking Cinderella",
    247292600: "Silja Serenade",
    265338000: "Galaxy",
    230990000: "Viking XPRS",
}

STOCKHOLM_CODES = ["SESTO", "SEKAP"]
ALAND_CODES     = ["FIMHQ", "FILAN", "FIAND", "FIVRD"]


def fetch_vessel_history(mmsi):
    """Fetch all port calls for a vessel by MMSI."""
    resp = requests.get(
        "https://meri.digitraffic.fi/api/port-call/v1/port-calls",
        params={"mmsi": mmsi},
        headers={
            "Accept": "application/json",
            "Digitraffic-User": "FerryDelayThesis/1.0"
        },
        timeout=30
    )
    resp.raise_for_status()
    return resp.json().get("portCalls", [])


def identify_route(next_port, prev_port):
    """Identify route from port codes."""
    for code in [next_port, prev_port]:
        if not code:
            continue
        c = code.upper().strip()
        if c in STOCKHOLM_CODES:
            return "TKU-STO"
        if c in ALAND_CODES:
            return "TKU-MHQ"
    return None


def compute_delay(scheduled, actual):
    """Compute delay in minutes."""
    if not scheduled or not actual:
        return None
    try:
        s = pd.to_datetime(scheduled, utc=True)
        a = pd.to_datetime(actual,    utc=True)
        return (a - s).total_seconds() / 60.0
    except Exception:
        return None


def get_nearest_weather(session, obs_time, max_diff_minutes=180):
    """Find nearest weather observation. Allow 3hr tolerance for historical data."""
    if not obs_time:
        return None
    try:
        obs_dt = pd.to_datetime(obs_time, utc=True).to_pydatetime()
        rows = (
            session.query(WeatherObservation)
            .filter(WeatherObservation.fmisid == 101785)
            .all()
        )
        if not rows:
            return None
        closest = min(
            rows,
            key=lambda r: abs(
                (pd.to_datetime(r.observation_time, utc=True)
                 - pd.to_datetime(obs_dt, utc=True)).total_seconds()
            )
        )
        diff = abs(
            (pd.to_datetime(closest.observation_time, utc=True)
             - pd.to_datetime(obs_dt, utc=True)).total_seconds() / 60.0
        )
        return closest if diff <= max_diff_minutes else None
    except Exception:
        return None


def load_historical_calls(calls, vessel_name, session):
    """Process and save historical port calls for one vessel."""
    saved_calls  = 0
    saved_delays = 0
    skipped      = 0

    # Filter to Turku only
    turku_calls = [c for c in calls if c.get("portToVisit") == "FITKU"]

    for record in turku_calls:
        try:
            vessel_mmsi = str(record.get("mmsi", ""))
            next_port   = record.get("nextPort", "")
            prev_port   = record.get("prevPort", "")
            route_code  = identify_route(next_port, prev_port)

            if route_code is None:
                skipped += 1
                continue

            port_areas = record.get("portAreaDetails", [])
            if not port_areas:
                skipped += 1
                continue

            area       = port_areas[0]
            sched_arr  = area.get("eta")
            actual_arr = area.get("ata")
            sched_dep  = area.get("etd")
            actual_dep = area.get("atd")

            sched_dep_dt = pd.to_datetime(sched_dep, utc=True) if sched_dep else None

            # Skip if already in database
            if sched_dep_dt:
                existing = session.query(PortCall).filter(
                    PortCall.vessel_mmsi         == vessel_mmsi,
                    PortCall.scheduled_departure == sched_dep_dt
                ).first()
                if existing:
                    skipped += 1
                    continue

            # Save port call
            port_call = PortCall(
                vessel_mmsi         = vessel_mmsi,
                vessel_name         = vessel_name,
                port_locode         = "FITKU",
                route_code          = route_code,
                scheduled_departure = sched_dep_dt,
                actual_departure    = pd.to_datetime(actual_dep, utc=True) if actual_dep else None,
                scheduled_arrival   = pd.to_datetime(sched_arr,  utc=True) if sched_arr  else None,
                actual_arrival      = pd.to_datetime(actual_arr, utc=True) if actual_arr else None,
            )
            session.add(port_call)
            session.flush()
            saved_calls += 1

            # Compute delay
            delay_min = compute_delay(sched_dep, actual_dep)
            if delay_min is None or sched_dep_dt is None:
                continue

            # Skip duplicate delay record
            existing_delay = session.query(DelayRecord).filter(
                DelayRecord.route_code          == route_code,
                DelayRecord.scheduled_departure == sched_dep_dt
            ).first()
            if existing_delay:
                continue

            # Get weather (may be None for old records)
            weather  = get_nearest_weather(session, sched_dep)
            wind_dir = weather.wind_direction_deg if weather else None
            wind_sin = math.sin(math.radians(wind_dir)) if wind_dir is not None else None
            wind_cos = math.cos(math.radians(wind_dir)) if wind_dir is not None else None

            delay_record = DelayRecord(
                route_code          = route_code,
                scheduled_departure = sched_dep_dt,
                departure_delay_min = delay_min,
                is_holiday          = False,
                wind_speed_ms       = weather.wind_speed_ms     if weather else None,
                wind_gust_ms        = weather.wind_gust_ms      if weather else None,
                wind_direction_sin  = wind_sin,
                wind_direction_cos  = wind_cos,
                wave_height_m       = weather.wave_height_m     if weather else None,
                wave_period_s       = weather.wave_period_s     if weather else None,
                air_temperature_c   = weather.air_temperature_c if weather else None,
                sea_temperature_c   = weather.sea_temperature_c if weather else None,
                departure_month     = sched_dep_dt.month,
                departure_dow       = sched_dep_dt.weekday(),
                departure_hour      = sched_dep_dt.hour,
            )
            session.add(delay_record)
            session.flush()
            saved_delays += 1

        except Exception as e:
            session.rollback()
            continue

    return saved_calls, saved_delays, skipped


def run_historical_load():
    """Main function - loads all historical data."""
    print("\nHistorical data loader started")
    print("=" * 50)

    total_calls  = 0
    total_delays = 0

    with Session(engine) as session:
        for mmsi, name in TURKU_FERRIES.items():
            try:
                print(f"\nFetching {name} (MMSI: {mmsi})...")
                calls = fetch_vessel_history(mmsi)

                turku_calls = [c for c in calls if c.get("portToVisit") == "FITKU"]
                print(f"  Total API calls: {len(calls)} | Turku calls: {len(turku_calls)}")

                if not turku_calls:
                    print(f"  No Turku port calls found, skipping.")
                    continue

                saved_c, saved_d, skipped = load_historical_calls(calls, name, session)
                print(f"  Port calls saved: {saved_c} | Delay records: {saved_d} | Skipped: {skipped}")
                total_calls  += saved_c
                total_delays += saved_d

            except Exception as e:
                print(f"  ERROR for {name}: {e}")
                continue

        session.commit()

    print("\n" + "=" * 50)
    print(f"TOTAL port calls saved:    {total_calls}")
    print(f"TOTAL delay records saved: {total_delays}")

    # Show summary from database
    from sqlalchemy import text
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT
                route_code,
                COUNT(*) as total,
                COUNT(departure_delay_min) as with_delay,
                ROUND(AVG(departure_delay_min)::numeric, 1) as avg_delay_min,
                MIN(scheduled_departure) as earliest,
                MAX(scheduled_departure) as latest
            FROM port_calls
            GROUP BY route_code
            ORDER BY route_code
        """))
        rows = result.fetchall()

    print("\nDatabase summary:")
    print("-" * 70)
    for row in rows:
        print(f"Route: {row[0]}")
        print(f"  Total port calls:    {row[1]}")
        print(f"  With delay data:     {row[2]}")
        print(f"  Avg delay:           {row[3]} min")
        print(f"  Date range:          {str(row[4])[:10]} to {str(row[5])[:10]}")

    print("\nHistorical load complete!")


if __name__ == "__main__":
    run_historical_load()
