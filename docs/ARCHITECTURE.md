# WattWise Campus — V2 Architecture

## Purpose

WattWise Campus is an academic prototype for monitoring university-building energy readings, exploring short-horizon demand, flagging unusual observations, and turning the selected data into operational recommendations.

## Processing flow

1. **Ingestion** — CSV and Excel files are loaded in memory.
2. **Validation** — required fields, timestamps, occupancy flags, and non-negative numeric consumption are checked.
3. **Quality diagnostics** — duplicate building/timestamp pairs, gaps longer than one hour, building count, and time coverage are summarized.
4. **Analytics** — dashboard KPIs and building/time visualizations are calculated from the selected period.
5. **Forecasting** — calendar and occupancy features feed a Random Forest regressor. A chronological holdout is used to report MAE, RMSE, and R² before a final model is fitted on all available rows for the next-24-hour demonstration forecast.
6. **Anomaly detection** — Isolation Forest flags unusual readings in the current selection.
7. **Recommendations** — transparent rules use occupied/unoccupied averages, building comparisons, and anomaly counts to prioritize follow-up actions.
8. **Export** — forecast and anomaly tables can be downloaded as CSV.

## Source layout

- `app.py` — Streamlit user interface and orchestration.
- `src/data/ingestion.py` — file loading.
- `src/data/validation.py` — schema and value validation.
- `src/data/quality.py` — dataset quality diagnostics.
- `src/models/forecasting.py` — feature engineering, chronological evaluation, training, and future features.
- `src/analytics/recommendations.py` — evidence-based recommendation rules.
- `tests/` — automated tests for data processing, forecasting, quality checks, and recommendations.

## Input schema

| Field | Type | Meaning |
|---|---|---|
| `timestamp` | datetime | Time of the energy reading |
| `building` | string | Building identifier |
| `occupied` | 0 or 1 | Whether the building is considered occupied |
| `consumption` | non-negative number | Energy reading in kWh |

The current prototype expects hourly readings for meaningful hourly-gap diagnostics and next-day forecasting. The ingestion layer validates values but does not yet resample irregular readings.

## Model evaluation

The forecasting evaluation uses a time-ordered holdout: earlier timestamps train the evaluation model and later timestamps form the test set. Random shuffling is intentionally avoided to reduce temporal leakage. MAE and RMSE are expressed in kWh; R² is a goodness-of-fit statistic and may be negative on weak forecasts.

The final demonstration forecast is fitted on the full currently loaded dataset. The dashboard also displays Random Forest feature importance as a model diagnostic, not as causal evidence. Its validation metrics are not a guarantee of future performance.

## Important limitations

- The bundled demonstration dataset is synthetic and must never be presented as measured University of Saïda consumption.
- Real-world accuracy has not been established. Authorized meter data and an operational pilot are required.
- The occupancy schedule used for future predictions is a simple weekday 08:00–18:00 assumption.
- Forecasts are exploratory and are not a substitute for meter verification or engineering decisions.
- Recommendations identify patterns for human review; they do not automatically control campus equipment.
- Uploaded data are processed in memory and are not persisted to a database.
