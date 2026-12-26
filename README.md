# Weather-Driven Ferry Delay Prediction Pipeline

![Python](https://img.shields.io/badge/Python-3.12.1-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-64748B)

An end-to-end data engineering and machine learning research prototype for estimating ferry departure delays on selected Baltic Sea routes from Turku, Finland. The project integrates publicly available meteorological and maritime traffic information, automates ingestion and model retraining, and presents predictions and historical analysis through an interactive dashboard.

**Bachelor's thesis | Turku University of Applied Sciences | 2026**

[Read the published thesis on Theseus](https://urn.fi/URN:NBN:fi:amk-2026120738269)

## Project highlights

- Automated ingestion of weather observations and maritime port calls from two independent APIs.
- PostgreSQL relational storage using SQLAlchemy, with uniqueness constraints to help prevent duplicate records.
- Feature engineering combining weather, route and departure-time information.
- Chronological model training, validation and testing using three regression algorithms.
- Scheduled model retraining and serialized model artifacts.
- Interactive Streamlit dashboard with Plotly visualizations, delay estimates, risk categories and model-performance comparisons.

## System architecture

```mermaid
flowchart LR
    FMI["FMI WFS API"] --> WX["Python weather ingestion"]
    DT["Digitraffic Marine API"] --> PC["Python port-call ingestion"]
    WX --> DB[("PostgreSQL")]
    PC --> DB
    DB --> ML["Feature preparation and scikit-learn training"]
    ML --> ART["model.pkl + feature_importance.json"]
    ART --> UI["Streamlit + Plotly dashboard"]
    DB --> UI
    S["APScheduler"] -.-> WX
    S -.-> PC
    S -.-> ML
```

The scheduler coordinates ingestion and training. PostgreSQL stores the data used by both the training pipeline and the dashboard. The dashboard reads the saved model and metadata to generate estimates and display evaluation results.

### Data sources

| Source | Purpose |
| --- | --- |
| [Finnish Meteorological Institute (FMI) Open Data](https://opendata.fmi.fi/) | Wind, gust, direction, temperature, wave height and wave period observations |
| [Fintraffic Digitraffic Marine](https://www.digitraffic.fi/en/marine-traffic/) | Ferry vessel and port-call information, including scheduled and actual departure times when available |

**Selected routes:** Turku–Mariehamn (TKU-MHQ) and Turku–Stockholm (TKU-STO).

### Database design

| Table | Contents |
| --- | --- |
| `weather_observations` | Meteorological measurements by station and observation time |
| `port_calls` | Vessel, route and scheduled/actual port-call timestamps |
| `delay_records` | Departure delay targets and associated weather, route and temporal features |

### Automated orchestration

| Job | Schedule |
| --- | --- |
| FMI weather ingestion | Every 30 minutes |
| Digitraffic port-call ingestion | Every 60 minutes |
| Model retraining | Daily at 03:00 |

The scheduler is configured for the Europe/Helsinki time zone and runs both ingestion jobs at startup. The pipeline is designed to operate as a research prototype on a local environment.

## Machine learning

Three candidate regression models are compared:

- Linear Regression (baseline)
- Random Forest Regression
- Gradient Boosting Regression

The model workflow uses median imputation, feature scaling and chronological partitioning of the data (70% training, 15% validation, 15% testing). The model with the lowest validation RMSE is selected, refitted using the training and validation samples, and evaluated on the reserved test sample. The trained pipeline is saved as `ml/model.pkl` and the feature-importance and evaluation metadata are saved as `ml/feature_importance.json`.

### Published thesis evaluation

Gradient Boosting Regression achieved the following results on the thesis's evaluated test dataset.

| Metric | Value |
| --- | ---: |
| Mean Absolute Error (MAE) | 3.86 minutes |
| Root Mean Squared Error (RMSE) | 4.97 minutes |
| Coefficient of determination (R²) | 0.838 |

The thesis evaluation dataset contained 15,345 records. These figures are dataset-specific, not verified live operational performance. Dashboard figures may differ after retraining or when using a different dataset.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Data ingestion | Python, requests, external APIs |
| Data processing | Pandas, NumPy |
| Data storage | PostgreSQL, SQLAlchemy, psycopg2-binary |
| Configuration | python-dotenv, environment variables |
| Orchestration | APScheduler |
| Model training | scikit-learn, joblib |
| Visualization | Streamlit, Plotly |

## Repository structure

```text
Weather-Driven-Ferry-Delay-Prediction-Pipeline/
├── dashboard/
│   └── dashboard.py
├── db/
│   └── models.py
├── ingestion/
│   ├── digitraffic_ingestion.py
│   └── fmi_ingestion.py
├── ml/
│   └── train_model.py
├── .env.example
├── .gitignore
├── check_ferries.py
├── debug_viking.py
├── evaluate_model.py
├── generate_historical.py
├── load_historical.py
├── requirements.txt
├── scheduler.py
├── show_results.py
└── README.md
```

The model and metadata files are created during training. Local credentials and generated model artifacts should not be committed to the repository.

## Getting started

### 1. Prerequisites

- Python 3.12.1 (tested on Windows) and Git
- PostgreSQL running locally
- Internet connectivity for the public data APIs

Clone the project and create a virtual environment:

```bash
git clone https://github.com/ruwanfer/Weather-Driven-Ferry-Delay-Prediction-Pipeline.git
cd Weather-Driven-Ferry-Delay-Prediction-Pipeline
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Dependencies are pinned to the development environment. The installed environment passed `pip check` with Python 3.12.1 on Windows; other operating systems and Python versions have not been independently tested.

### 2. Configure PostgreSQL

Create a dedicated development database named `ferry_delay` using PostgreSQL or pgAdmin. Copy the configuration template into a local file at the project root.

On Windows (PowerShell):

```powershell
Copy-Item .env.example .env
```

On Linux/macOS:

```bash
cp .env.example .env
```

If you already have a working `.env` file, do not overwrite it. Edit your local `.env` file to match your own PostgreSQL configuration:

```dotenv
DATABASE_URL=postgresql://YOUR_USERNAME:YOUR_PASSWORD@localhost:5432/ferry_delay
```

Substitute your actual local database username and password. URL-encode special characters in credentials if necessary. The database module loads this configuration using python-dotenv. **Never commit your real `.env` file or credentials.** Use a strong password and a dedicated local database user where possible.

Initialize the required tables:

```bash
python db/models.py
```

The expected output indicates that the tables are ready. Initialization creates missing tables without intentionally deleting existing records.

### 3. Populate the database

Start the recurring ingestion jobs:

```bash
python scheduler.py
```

For initial historical data, review `load_historical.py` before running it. It attempts to retrieve historic port calls from Digitraffic and associate them with available weather records. API history availability and completeness can vary.

```bash
python load_historical.py
```

The current historical loader's trailing summary query references a delay column that is not part of the `port_calls` schema; that query needs adjustment before the script can finish cleanly. The committed data should be checked independently.

The repository also includes `generate_historical.py` for simulated historical data. Keep simulated data in a separate test database and do not treat it as verified operational history. Inspect the script before use.

### 4. Train the prediction model

After populating `delay_records` with sufficient usable records, run:

```bash
python ml/train_model.py
```

This creates the serialized prediction pipeline and its evaluation metadata in `ml/`. Train your own model or load only trusted local model files.

### 5. Launch the dashboard

In a separate terminal, with the same environment activated:

```bash
streamlit run dashboard/dashboard.py
```

Open the local URL displayed by Streamlit. The dashboard supports:

- Ferry route selection and departure-hour input
- Current weather observations and estimated delay risk
- Weather trend charts and historical delay analysis
- Feature importance and model comparison
- Summary statistics and stored model metrics

### 6. Model evaluation and reporting

The repository includes `evaluate_model.py` and `show_results.py` as additional evaluation and results-reporting scripts. Review the scripts before running them to confirm their inputs, database requirements and expected outputs. Results from a new run may differ from the published thesis metrics.

## Limitations and future work

This repository is a bachelor's thesis research prototype rather than a production maritime forecasting service.

- The provenance of every thesis evaluation record was not independently confirmed; historical data simulation was also implemented.
- Time-aligned weather observations may not have been available at the intended prediction time. Pre-departure forecasts and strict prediction-time validation are needed.
- Factors such as passenger boarding, port congestion and vessel-specific operational conditions are not fully represented.
- Feature importance indicates predictive association, not causation.
- Additional routes, longer observation periods, automated tests, improved data-quality monitoring, credential lifecycle management and more robust model deployment practices would strengthen the pipeline.

## Author

**Ruwan Gammanage**  
Information and Communications Technology — Data Engineering & Artificial Intelligence  
Turku University of Applied Sciences, Finland  
GitHub: [ruwanfer](https://github.com/ruwanfer)

## Thesis reference

Gammanage, R. (2026). *Weather-driven ferry delay prediction pipeline* [Bachelor's thesis, Turku University of Applied Sciences]. Theseus. https://urn.fi/URN:NBN:fi:amk-2026120738269

## Acknowledgements

Data sources: Finnish Meteorological Institute (FMI) and Fintraffic Digitraffic Marine. Please refer to their respective terms for data reuse and attribution.
