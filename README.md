
# WattWise Campus 

AI-powered energy monitoring and optimization platform for university buildings.

## Features
- Energy consumption dashboard
- 24-hour energy forecasting using Random Forest with calendar feature engineering
- Chronological holdout evaluation with MAE, RMSE, and R² metrics
- Downloadable 24-hour forecast and anomaly reports
- Context-aware anomaly detection (per-building, per-hour baselines) with severity and explanations
- Rolling-origin model comparison: Seasonal Naive, Random Forest and XGBoost with lag features
- Evidence-based recommendations driven by occupancy patterns, off-hours load, and detected anomalies
- Configurable energy cost estimates by building and occupancy state using a user-entered DZD/kWh tariff
- Downloadable estimated cost report with explicit billing limitations

## Technology Stack
- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- Plotly

## Data Disclaimer
This prototype uses synthetic data for demonstration purposes.
No real energy measurements from the University of Saïda are currently used.

## Future Work
Validation with authorized real campus energy data.

## Development V2

V2 development takes place on the `development-v2` branch. The `main` branch remains the stable V1 baseline.

### Current foundation

- Modular Python source package under `src/`.
- Energy dataset validation for the current schema: `timestamp`, `building`, `occupied`, and `consumption`.
- Initial automated tests under `tests/`.
- Dataset quality diagnostics for duplicate building/timestamp readings, hourly gaps, building count, and time coverage.
- Modular forecasting pipeline with chronological train/test evaluation and regression metrics.
- Exportable forecast, anomaly, and estimated energy cost CSV reports.
- Configurable cost analysis based on a user-provided tariff; estimates are not official invoices.
- Dynamic energy recommendations with transparent evidence and priority levels.

### Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pytest
streamlit run app.py
```

On Windows PowerShell, activate the environment with `.venv\\Scripts\\Activate.ps1`.

The current dashboard remains the V1 interface while V2 foundations are introduced incrementally. All demonstration data must continue to be identified as synthetic until validated real measurements are available.

### Uploading campus energy data

The dashboard accepts CSV and Excel (`.xlsx`, `.xls`) files with these required columns:

| Column | Expected values |
|---|---|
| `timestamp` | Date/time readable by pandas, for example `2026-09-01 08:00:00` |
| `building` | Non-empty building name |
| `occupied` | `0` or `1` |
| `consumption` | Numeric energy reading in kWh; non-negative |

Extra columns are ignored. Invalid dates, missing required values, negative readings, and invalid occupancy values are rejected with a validation message. Uploaded data are processed in memory and are not written to a database.


## Technical documentation

See [V2 architecture, data flow, model evaluation, and limitations](docs/ARCHITECTURE.md).
