import requests
import pandas as pd
import math
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from sqlalchemy import func
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import engine, PortCall, DelayRecord, WeatherObservation

API_URL = "https://meri.digitraffic.fi/api/port-call/v1/port-calls"
LOCODE  = "FITKU"

STOCKHOLM_CODES = ["SESTO", "SEKAP"]
ALAND_CODES     = ["FIMHQ", "FILAN", "FIAND"]


def fetch_port_calls():
    params  = {"locode": LOCODE}
    headers = {"Accept": "application/json", "Digitraffic-User": "FerryDelayThesis/1.0"}
    resp = requests.get(API_URL, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json().get("portCalls", [])


def identify_route(next_port, prev_port):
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
    if not scheduled or not actual:
        return None
    try:
        s = pd.to_datetime(scheduled, utc=True)
        a = pd.to_datetime(actual,    utc=True)
        return (a - s).total_seconds() / 60.0
    except Exception:
        return None


def get_nearest_weather(session, obs_time, max_diff_minutes=90):
    if not obs_time:
        return None
    try:
        obs_dt = pd.to_datetime(obs_time, utc=True).to_pydatetime()
        rows = session.query(WeatherObservation).filter(WeatherObservation.fmisid == 101785).all()
        if not rows:
            return None
        closest = min(rows, key=lambda r: abs(
            (pd.to_datetime(r.observation_time, utc=True) - pd.to_datetime(obs_dt, utc=True)).total_seconds()
        ))
        diff = abs((pd.to_datetime(closest.observation_time, utc=True) - pd.to_datetime(obs_dt, utc=True)).total_seconds() / 60.0)
        return closest if diff <= max_diff_minutes else None
    except Exception as e:
        print(f"  WARNING: weather lookup failed: {e}")
        return None


def is_passenger_ferry(record):
    vtype = record.get("vesselTypeCode", 0)
    return 20 <= int(vtype) <= 29


def process_port_calls(calls):
    if not calls:
        print("  No port call data to process")
        return 0, 0

    saved_calls  = 0
    saved_delays = 0

    with Session(engine) as session:
        for record in calls:
            try:
                if not is_passenger_ferry(record):
                    continue

                vessel_mmsi = str(record.get("mmsi", ""))
                vessel_name = record.get("vesselName", "")
                next_port   = record.get("nextPort", "")
                prev_port   = record.get("prevPort", "")
                route_code  = identify_route(next_port, prev_port)
                if route_code is None:
                    continue

                port_areas = record.get("portAreaDetails", [])
                if not port_areas:
                    continue
                area = port_areas[0]

                sched_arr  = area.get("eta")
                actual_arr = area.get("ata")
                sched_dep  = area.get("etd")
                actual_dep = area.get("atd")
                sched_dep_dt = pd.to_datetime(sched_dep, utc=True) if sched_dep else None

                existing = session.query(PortCall).filter(
                    PortCall.vessel_mmsi == vessel_mmsi,
                    PortCall.scheduled_departure == sched_dep_dt
                ).first()
                if existing:
                    continue

                port_call = PortCall(
                    vessel_mmsi         = vessel_mmsi,
                    vessel_name         = vessel_name,
                    port_locode         = LOCODE,
                    route_code          = route_code,
                    scheduled_departure = sched_dep_dt,
                    actual_departure    = pd.to_datetime(actual_dep, utc=True) if actual_dep else None,
                    scheduled_arrival   = pd.to_datetime(sched_arr,  utc=True) if sched_arr  else None,
                    actual_arrival      = pd.to_datetime(actual_arr, utc=True) if actual_arr else None,
                )
                session.add(port_call)
                session.flush()
                saved_calls += 1

                delay_min = compute_delay(sched_dep, actual_dep)
                if delay_min is None or sched_dep_dt is None:
                    continue

                existing_delay = session.query(DelayRecord).filter(
                    DelayRecord.route_code == route_code,
                    DelayRecord.scheduled_departure == sched_dep_dt
                ).first()
                if existing_delay:
                    continue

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
                print(f"  WARNING: Skipped ({record.get('vesselName','?')}): {e}")
                continue

        session.commit()

    return saved_calls, saved_delays


def run_digitraffic_ingestion():
    print(f"\nDigitraffic ingestion started at {datetime.now().strftime('%H:%M:%S')}")
    print("  Fetching port calls from Digitraffic...")
    try:
        calls = fetch_port_calls()
        print(f"  Total records from API: {len(calls)}")
    except Exception as e:
        print(f"  ERROR fetching port calls: {e}")
        return

    saved_calls, saved_delays = process_port_calls(calls)
    print(f"  Port calls saved:    {saved_calls}")
    print(f"  Delay records saved: {saved_delays}")
    print("Digitraffic ingestion complete.\n")


if __name__ == "__main__":
    run_digitraffic_ingestion()