import os
from pathlib import Path
from dotenv import load_dotenv

from sqlalchemy import (
    create_engine, Column, Integer, BigInteger,
    Float, String, Boolean, DateTime, UniqueConstraint
)
from sqlalchemy.orm import declarative_base

# Database connection
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DB_URL = os.getenv("DATABASE_URL")

if not DB_URL:
    raise ValueError("DATABASE_URL is not configured.")

engine = create_engine(DB_URL)
Base = declarative_base()


class WeatherObservation(Base):
    __tablename__ = "weather_observations"

    id               = Column(BigInteger, primary_key=True, autoincrement=True)
    fmisid           = Column(Integer, nullable=False)
    station_name     = Column(String)
    observation_time = Column(DateTime(timezone=True), nullable=False)
    wind_speed_ms    = Column(Float)
    wind_gust_ms     = Column(Float)
    wind_direction_deg = Column(Float)
    wave_height_m    = Column(Float)
    wave_period_s    = Column(Float)
    air_temperature_c  = Column(Float)
    sea_temperature_c  = Column(Float)

    __table_args__ = (
        UniqueConstraint("fmisid", "observation_time", name="uq_station_time"),
    )


class PortCall(Base):
    __tablename__ = "port_calls"

    id                  = Column(BigInteger, primary_key=True, autoincrement=True)
    vessel_mmsi         = Column(String)
    vessel_name         = Column(String)
    port_locode         = Column(String)
    route_code          = Column(String)
    scheduled_departure = Column(DateTime(timezone=True))
    actual_departure    = Column(DateTime(timezone=True))
    scheduled_arrival   = Column(DateTime(timezone=True))
    actual_arrival      = Column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("vessel_mmsi", "scheduled_departure", name="uq_vessel_departure"),
    )


class DelayRecord(Base):
    __tablename__ = "delay_records"

    id                  = Column(BigInteger, primary_key=True, autoincrement=True)
    route_code          = Column(String)
    scheduled_departure = Column(DateTime(timezone=True))
    departure_delay_min = Column(Float)
    is_holiday          = Column(Boolean, default=False)

    # Weather features
    wind_speed_ms      = Column(Float)
    wind_gust_ms       = Column(Float)
    wind_direction_sin = Column(Float)
    wind_direction_cos = Column(Float)
    wave_height_m      = Column(Float)
    wave_period_s      = Column(Float)
    air_temperature_c  = Column(Float)
    sea_temperature_c  = Column(Float)

    # Temporal features
    departure_month    = Column(Integer)
    departure_dow      = Column(Integer)
    departure_hour     = Column(Integer)

    __table_args__ = (
        UniqueConstraint("route_code", "scheduled_departure", name="uq_delay_record"),
    )


def init_db():
    """Create all tables in PostgreSQL."""
    Base.metadata.create_all(engine)
    print("✅ All tables created successfully!")


if __name__ == "__main__":
    init_db()
