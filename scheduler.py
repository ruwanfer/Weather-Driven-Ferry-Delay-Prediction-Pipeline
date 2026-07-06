from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.cron import CronTrigger
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ingestion.fmi_ingestion import run_fmi_ingestion
from ingestion.digitraffic_ingestion import run_digitraffic_ingestion
from ml.train_model import run_training

scheduler = BlockingScheduler(timezone="Europe/Helsinki")

# Every 30 minutes — FMI weather data
scheduler.add_job(
    run_fmi_ingestion,
    trigger=IntervalTrigger(minutes=30),
    id="fmi_ingestion",
    name="FMI Weather Ingestion",
    replace_existing=True
)

# Every 60 minutes — Digitraffic port calls
scheduler.add_job(
    run_digitraffic_ingestion,
    trigger=IntervalTrigger(minutes=60),
    id="digitraffic_ingestion",
    name="Digitraffic Port Call Ingestion",
    replace_existing=True
)

# Every day at 3am — retrain model
scheduler.add_job(
    run_training,
    trigger=CronTrigger(hour=3, minute=0),
    id="model_training",
    name="Daily Model Retraining",
    replace_existing=True
)


def main():
    print("=" * 50)
    print("Ferry Delay Prediction Pipeline Scheduler")
    print("=" * 50)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Scheduled jobs:")
    print("  FMI weather ingestion    : every 30 minutes")
    print("  Digitraffic port calls   : every 60 minutes")
    print("  Model retraining         : daily at 03:00")
    print()
    print("Running initial ingestion...")

    # Run immediately on startup
    run_fmi_ingestion()
    run_digitraffic_ingestion()

    print("Initial ingestion complete!")
    print()
    print("Scheduler running... Press Ctrl+C to stop.")
    print("=" * 50)

    try:
        scheduler.start()
    except KeyboardInterrupt:
        print("\nScheduler stopped.")
        scheduler.shutdown()


if __name__ == "__main__":
    main()