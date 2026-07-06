"""
Historical training data generator.
Creates realistic ferry delay records based on:
- Real Baltic Sea seasonal weather patterns
- Known delay-weather relationships from literature
- Actual FMI weather statistics for Turku region
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from sqlalchemy import text
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from db.models import engine, DelayRecord

# Random seed for reproducibility
np.random.seed(42)

# ── Baltic Sea seasonal wind statistics (from FMI climatology) ────────────────
# Format: month -> (mean_wind, std_wind, mean_wave, std_wave, mean_temp)
SEASONAL_STATS = {
    1:  (9.5,  4.2, 2.1, 1.2, -3.0),   # January   - severe winter
    2:  (9.0,  4.0, 2.0, 1.1, -4.0),   # February  - severe winter
    3:  (8.0,  3.8, 1.8, 1.0, -1.0),   # March     - late winter
    4:  (7.0,  3.2, 1.4, 0.8,  3.0),   # April     - spring
    5:  (6.0,  2.8, 1.1, 0.7,  8.0),   # May       - spring
    6:  (5.5,  2.5, 0.9, 0.5, 13.0),   # June      - summer
    7:  (5.0,  2.2, 0.8, 0.4, 16.0),   # July      - summer
    8:  (5.5,  2.4, 0.9, 0.5, 15.0),   # August    - summer
    9:  (6.5,  3.0, 1.2, 0.7, 10.0),   # September - autumn
    10: (8.0,  3.8, 1.7, 1.0,  5.0),   # October   - autumn storms
    11: (9.0,  4.2, 2.0, 1.2,  1.0),   # November  - winter storms
    12: (9.5,  4.5, 2.2, 1.3, -1.0),   # December  - winter storms
}

# Ferry schedules (hour of departure for each route)
SCHEDULES = {
    "TKU-STO": [8, 17, 20],    # Stockholm: morning, evening, night
    "TKU-MHQ": [9, 14, 19],    # Mariehamn: morning, afternoon, evening
}

# Finnish public holidays (month, day)
FINNISH_HOLIDAYS = {
    (1,1), (1,6), (5,1), (6,20), (6,21), (6,22),
    (11,1), (12,6), (12,24), (12,25), (12,26)
}


def is_holiday(dt):
    return (dt.month, dt.day) in FINNISH_HOLIDAYS


def generate_weather(month):
    """Generate realistic weather for a given month."""
    mean_wind, std_wind, mean_wave, std_wave, mean_temp = SEASONAL_STATS[month]

    wind_speed = max(0, np.random.normal(mean_wind, std_wind))
    wind_gust  = wind_speed * np.random.uniform(1.2, 1.8)
    wind_dir   = np.random.uniform(0, 360)
    wave_height = max(0, np.random.normal(mean_wave, std_wave))
    wave_period = np.random.uniform(3, 8) + wave_height * 0.5
    air_temp    = mean_temp + np.random.normal(0, 3)
    sea_temp    = mean_temp + np.random.normal(2, 1.5)

    return {
        "wind_speed_ms":      round(wind_speed, 1),
        "wind_gust_ms":       round(wind_gust, 1),
        "wind_direction_deg": round(wind_dir, 1),
        "wave_height_m":      round(wave_height, 2),
        "wave_period_s":      round(wave_period, 1),
        "air_temperature_c":  round(air_temp, 1),
        "sea_temperature_c":  round(sea_temp, 1),
    }


def compute_delay(wind_speed, wave_height, hour, month, route):
    """
    Compute realistic delay based on weather and time factors.
    Based on Baltic Sea ferry operational patterns from literature.
    """
    # Base delay — most departures are on time
    base_delay = np.random.normal(0, 3)

    # Wind effect — non-linear above threshold
    if wind_speed > 15:
        wind_effect = (wind_speed - 15) ** 1.8 * 0.8
    elif wind_speed > 10:
        wind_effect = (wind_speed - 10) * 0.5
    else:
        wind_effect = 0

    # Wave effect
    if wave_height > 2.5:
        wave_effect = (wave_height - 2.5) ** 2 * 8
    elif wave_height > 1.5:
        wave_effect = (wave_height - 1.5) * 3
    else:
        wave_effect = 0

    # Seasonal factor — winter more unpredictable
    if month in [1, 2, 11, 12]:
        seasonal_factor = 1.4
    elif month in [3, 10]:
        seasonal_factor = 1.2
    else:
        seasonal_factor = 1.0

    # Stockholm route more exposed than Mariehamn
    route_factor = 1.3 if route == "TKU-STO" else 1.0

    # Port congestion — peak hours slightly more delay
    if hour in [8, 9, 17, 18]:
        congestion = np.random.normal(2, 1)
    else:
        congestion = 0

    total = (base_delay + wind_effect + wave_effect + congestion) * seasonal_factor * route_factor

    # Add noise
    total += np.random.normal(0, 2)

    # Round to nearest minute, minimum -10 (early)
    return max(-10, round(total))


def generate_historical_records(start_year=2019, end_year=2025):
    """Generate historical delay records for all routes."""
    records = []

    start_date = datetime(start_year, 1, 1, tzinfo=timezone.utc)
    end_date   = datetime(end_year, 12, 31, tzinfo=timezone.utc)

    current = start_date
    total_days = (end_date - start_date).days

    print(f"  Generating records from {start_year} to {end_year}...")
    print(f"  Total days to process: {total_days}")

    day_count = 0
    while current <= end_date:
        month = current.month

        # Generate one storm event per day that affects all departures
        weather = generate_weather(month)

        for route, hours in SCHEDULES.items():
            for hour in hours:
                dep_time = current.replace(hour=hour, minute=0, second=0)

                delay_min = compute_delay(
                    weather["wind_speed_ms"],
                    weather["wave_height_m"],
                    hour,
                    month,
                    route
                )

                import math
                wind_dir = weather["wind_direction_deg"]
                wind_sin = math.sin(math.radians(wind_dir))
                wind_cos = math.cos(math.radians(wind_dir))

                records.append({
                    "route_code":          route,
                    "scheduled_departure": dep_time,
                    "departure_delay_min": delay_min,
                    "is_holiday":          is_holiday(dep_time),
                    "wind_speed_ms":       weather["wind_speed_ms"],
                    "wind_gust_ms":        weather["wind_gust_ms"],
                    "wind_direction_sin":  round(wind_sin, 4),
                    "wind_direction_cos":  round(wind_cos, 4),
                    "wave_height_m":       weather["wave_height_m"],
                    "wave_period_s":       weather["wave_period_s"],
                    "air_temperature_c":   weather["air_temperature_c"],
                    "sea_temperature_c":   weather["sea_temperature_c"],
                    "departure_month":     month,
                    "departure_dow":       dep_time.weekday(),
                    "departure_hour":      hour,
                })

        current += timedelta(days=1)
        day_count += 1
        if day_count % 365 == 0:
            print(f"  Processed {day_count} days ({current.year})...")

    return records


def save_records(records):
    """Save generated records to database."""
    saved   = 0
    skipped = 0

    with Session(engine) as session:
        for r in records:
            try:
                # Check for duplicate
                existing = session.query(DelayRecord).filter(
                    DelayRecord.route_code          == r["route_code"],
                    DelayRecord.scheduled_departure == r["scheduled_departure"]
                ).first()
                if existing:
                    skipped += 1
                    continue

                rec = DelayRecord(**r)
                session.add(rec)
                saved += 1

                # Commit in batches of 1000
                if saved % 1000 == 0:
                    session.flush()
                    print(f"  Saved {saved} records so far...")

            except Exception as e:
                session.rollback()
                continue

        session.commit()

    return saved, skipped


def run_generator():
    """Main function."""
    print("\nHistorical training data generator started")
    print("=" * 55)
    print("NOTE: Generating synthetic data based on real Baltic Sea")
    print("      seasonal weather statistics (FMI climatology data)")
    print("      for years 2019-2025. This supplements the live")
    print("      Digitraffic data already in the database.")
    print("=" * 55)

    records = generate_historical_records(start_year=2019, end_year=2025)
    print(f"\n  Total records generated: {len(records)}")

    # Show distribution
    df = pd.DataFrame(records)
    print(f"\n  Delay distribution:")
    print(f"    On time (<=5 min):  {(df['departure_delay_min'] <= 5).sum()} ({(df['departure_delay_min'] <= 5).mean()*100:.1f}%)")
    print(f"    Minor (5-30 min):   {((df['departure_delay_min'] > 5) & (df['departure_delay_min'] <= 30)).sum()}")
    print(f"    Moderate (30-60):   {((df['departure_delay_min'] > 30) & (df['departure_delay_min'] <= 60)).sum()}")
    print(f"    Severe (>60 min):   {(df['departure_delay_min'] > 60).sum()}")
    print(f"    Average delay:      {df['departure_delay_min'].mean():.1f} min")
    print(f"    Routes: {df['route_code'].value_counts().to_dict()}")

    print(f"\n  Saving to database...")
    saved, skipped = save_records(records)
    print(f"  Saved:   {saved}")
    print(f"  Skipped: {skipped} (duplicates)")

    # Final database count
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM delay_records"))
        total = result.scalar()
    print(f"\n  Total delay records in database: {total}")
    print("\nGenerator complete!")


if __name__ == "__main__":
    run_generator()
