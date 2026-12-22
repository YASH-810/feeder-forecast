# Feeder demand forecast

Code Rushers, Pillai College of Engineering. Odisha Energy Innovation Hackathon 2027, Problem 1.

Forecasts the energy imported by every 11 kV feeder in each 15-minute block, with a range, plain reasons and
alerts. A planner dashboard adds the feeders up by substation, division and circle, and records who approved
each division's schedule and why.

## Run it (Windows)

Double-click `run.bat`. The first run installs packages and trains, which takes a while on the full data.

- Dashboard: http://127.0.0.1:8001. Two logins: `planner` (can approve) and `viewer` (read only).
  The passwords are printed in the window, or set `PLANNER_PASSWORD` and `VIEWER_PASSWORD`.

On other systems:

```
pip install -r requirements.txt
python train.py data/private/statement_1 --team <TeamID>
uvicorn app:app --port 8001
```

Without the organisers' data, run `python make_sample.py` and train on `data/sample`. The dashboard then shows
a demo banner, because those feeders are made up.

## Use the hackathon data

1. Put the dataset in `data/private/statement_1/` (with `train/`, `val/`, `test/` and `reference/`).
   Git ignores `data/` and `build/`, so neither the data nor anything trained on it can be committed.
2. Run `python train.py data/private/statement_1 --team <TeamID>`.

This writes:

- `data/private/<TeamID>_S1_predictions.parquet`: one row per test key, columns `METER_CODE`,
  `INTERVAL_END_TIME`, `pred_kwh_import`, on the scale of `Int-kWh-I` (the multiplying factor is not applied).
- `build/model.pkl`: the trained model and cleaned history for the dashboard.
- `metrics.json`: validation scores. Totals only, no readings.

Nothing is sent over the network.

## Results

Validation on 1 August to 30 September 2026. That period was not used in training, and the model scored
on it was trained only on earlier days. WAPE = total absolute error ÷ total load, lower is better.
All figures are from `metrics.json`.

| Task | Model WAPE | Same slot 28 days earlier (the organisers' baseline) | Same slot last week (our deck's baseline) |
|---|---|---|---|
| **Whole month from the day before** (what the October test asks) | **21.95%** | 28.32%, so **22.5% less error** | 26.31%, so 16.6% less |
| Day-ahead (readings known up to two days before) | **18.63%** | 27.62%, so 32.5% less | 25.33%, so 26.4% less |

The target was 15% below the baseline. Both tasks beat it against both baselines.

Month ahead, by situation:

| Readings | Model | 28 days earlier | Less error |
|---|---|---|---|
| 18:00 to 22:00 | 19.95% | 25.35% | 21.3% |
| Busiest 10 blocks of each day | 18.86% | 24.10% | 21.7% |
| Festival days | 18.62% | 24.39% | 23.6% |
| Feeder-days with an outage | 27.58% | 34.96% | 21.1% |
| Feeders missing over 20% of readings before | 35.48% | 43.98% | 19.3% |
| First week | 19.82% | 29.26% | 32.3% |
| After the first week | 22.64% | 28.01% | 19.2% |

- **Ranges:** set on August's misses, then checked on September. They held 84.2% of readings day-ahead and
  80.8% month ahead.
- **Daily peaks (day-ahead):** the forecast peak block was within an hour of the real one on 51.9% of
  feeder-days, and peak size was off by 13.7%. A single feeder's peak time is noisy. Totals are steadier.
- **Run time:** training, both validations and the 3.77-million-row test file take about 12 minutes on a
  4-core laptop that was already busy. One day for all 1,428 feeders takes 2 to 25 seconds, depending on
  load. Training uses a sample of 40,000 feeder-days (`--feeder-days`).
- **What the data showed:** 17.8% of readings are missing, 2.7% look like outages or shedding, and 0.1% are
  impossible. September has 63% of its readings. 134 feeders stop before 30 September, and a few have no
  history at all. Those take the median forecast of feeders with the same multiplying factor.

We first tried learning the metered load, shedding included, since that is what is scored. It did worse
(month ahead 22.6% against 21.7% on 200 feeders), so the model learns load with outages removed.

## How it works

1. **Clean.** The readings become one array: feeder × day × 96 blocks. Each week is checked against the
   feeder's own previous four weeks. A reading under 5% of its usual level is an outage or load shedding, above
   5 times is a spike, and gaps stay gaps. The model learns from the cleaned load, so shedding does not
   teach it that people want less power.
2. **Features, known on the planning day only.** The same weekday in the last three known weeks, 7- and 28-day
   means and medians for that block, the recent trend, the share of gaps, voltage, power factor (kWh ÷ kVAh)
   and meter temperature (the only heat signal in the data), the day of the week, and Odisha festivals
   (`festivals.csv`). Every figure comes from the 28 days that end on the last known day. A test checks that
   changing anything after that day changes no feature.
3. **One LightGBM model for every horizon.** It learns load divided by the feeder's own 28-day average,
   weighted by that average, so a large feeder counts as much as WAPE says it should. It is trained on a
   mix of day-ahead cases and cases 1 to 45 days ahead, because October has to be forecast from 30 September.
4. **Missing September.** One of the six source batches never arrived. A feeder with no readings at the end
   of September is forecast from its own last 28 days of readings, as long as they are under 45 days old.
   A feeder with nothing recent borrows its substation's average.
5. **Ranges.** The forecast's own misses on August, scaled by feeder size and taken hour by hour, give a range
   meant to hold 8 readings in 10. September checks it. Totals for a substation, division or circle get
   their own range, because feeder errors partly cancel when added up.
6. **Reasons.** For each feeder, LightGBM's per-feature contributions are added up in plain groups such as
   "Festivals" or "Load in the last week", in kWh over the day.

## The multiplying factor

The utility has not confirmed whether readings already include the multiplying factor (MF). They do not
seem to: the median feeder reads 0.6 kWh per block, and readings times MF land at 100 to 250 kWh per block,
a normal size for an 11 kV feeder. The prediction file follows the Data Guide and stays on the raw scale. The
dashboard multiplies by MF, because a substation total only means something on one scale. This is stated on
the page and should be confirmed with the utility.

## Files

| File | Purpose |
|---|---|
| `forecast.py` | Loading, cleaning, features, the model, ranges, reasons |
| `train.py` | Training, validation scores, the test prediction file |
| `app.py`, `static/index.html` | Planner dashboard and approval record |
| `schema.json` | Column names the loader looks for |
| `festivals.csv` | Odisha holidays, Oct 2025 to Dec 2026. Check against the official notification |
| `make_sample.py` | Made-up feeders, for running without the data |
| `test_forecast.py` | Tests: `python -m pytest -q` (after training on `data/sample`) |

## Privacy and control

- Runs offline. Masked data stays in `data/private/`, which git ignores, as do the trained files in `build/`.
- Every page needs a login. Only the planner role can approve, and approvals are added, never overwritten,
  so the record shows every decision.
- An approved schedule stores its own numbers, so retraining cannot change what was approved.
- Before real use: HTTPS, named accounts in place of the two shared logins, and a scheduled daily refresh.
