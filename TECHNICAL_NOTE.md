# Technical note: feeder demand forecast

Code Rushers, Pillai College of Engineering. Odisha Energy Innovation Hackathon 2027, problem 1.

We forecast energy imported (Int-kWh-I) by every 11 kV feeder for each 15-minute block, a day ahead and a whole month ahead. Each forecast comes with a likely range and plain-language reasons. A planner's dashboard adds the forecasts up to substation, division and circle, flags unusual feeders and records the planner's approval. The October 2026 file has one forecast for each of the 3,771,493 test keys.

**Headline.** On August and September 2026, which the scored model never saw, the month-ahead forecast (how October is scored) had a WAPE of **21.95%**. The organisers' baseline, the same slot 28 days earlier, had **28.32%**, so the error is **22.5% lower**. Day-ahead it was **18.63%** against 27.62%, a third lower. Both beat the 15% target. At the level where power is scheduled, the error is smaller still: 8.9% for the whole network a month ahead, against 13.0% for the baseline.

## What the data showed

These figures come from the training and validation data, and they shaped the design.

1. **17.8% of readings are missing, and 2.7% look like outages or load shedding.** September has only 63% of its readings: 134 feeders stop before 30 September, and 76 have nothing after 1 September. A model that learns from the raw readings learns the outages, not the demand.
2. **The readings do not include the multiplying factor (MF).** The median feeder reads 0.6 kWh per block. Multiplied by MF, the feeders read a plausible 100 to 250 kWh per block, and the network totals about 9,600 GWh a year. That is about 79% of the 12,181 GWh that OERC reports as the 2025-26 energy input of TP Central Odisha, whose circles these are. As the Data Guide says, we forecast on the meter's own scale and do not apply MF. The dashboard applies MF only to show megawatts, and says so on the page.
3. **The two guides name different baselines.** The Applicant Guide says the same slot one week earlier, and the Data Guide says 28 days earlier. We report both.
4. **Some test feeders have little or no history.** 15,358 test rows (0.4%) belong to feeders with no usable readings.

## Method

**Cleaning.** Each reading is compared with the same feeder's previous 28 days. A reading below 5% of the feeder's median is treated as an outage. One above 5 times the median, or below zero, is treated as impossible. The model learns from cleaned load. We tried learning the metered load, outages included, and it was worse a month ahead: 22.6% against 21.7% on 200 feeders.

**Features.** For each feeder:

- the same block on the same weekday in each of the last three known weeks, and their median
- the last known day, and 3-day and 7-day load levels
- 28-day and 7-day averages, spread and daily shape
- the share of missing readings, overall and in that block
- voltage, power factor and meter temperature (TermTemp)
- the block, the weekday, and the days to and from the nearest festival, using a hand-built Odisha calendar (Raja, Ratha Yatra, Ganesh Puja, Nuakhai, Durga Puja and others)
- the **lead**: how many days ahead the forecast is

Every feature is computed only from days before the last known day, so the model never sees the future. Tests check this for every lead from 1 to 31 days.

**Model.** One LightGBM model covers all feeders: squared error, 200 trees, 63 leaves. It learns each block's load divided by the feeder's own 28-day average, weighted by feeder size, so large and small feeders share one model. It is trained on 40,000 sampled feeder-days, with leads from 1 to 45 days, so the same model serves day-ahead and month-ahead forecasts.

**Ranges.** The model's own misses on August, relative to feeder size, give a low and high value for each hour of the day, separately for the first week and later. September is used only to check them. For substation, division and circle totals, the range comes from how far actual totals strayed from forecast totals, because feeder errors partly cancel.

**Feeders with gaps.** A feeder with no readings in the last 28 days is forecast from its own last good month. A feeder with no usable history takes the median forecast of feeders with the same MF.

**Reasons.** LightGBM's per-feature contributions are grouped into plain factors, such as "Same weekday in recent weeks", "Festivals" and "Gaps and outages". Each is shown in kWh over the day, against the feeder's 28-day average.

## Results

The scored model was trained only on data up to 31 July. It was scored on 1 August to 30 September 2026. Settings were fixed before scoring. Feeder WAPE is total absolute error divided by total load, on the meter's own scale.

| Validation readings | Model | Same slot, 28 days earlier | Less error | Same slot, last week | Less error |
|---|---|---|---|---|---|
| **Month ahead (the October task)** | **21.95%** | 28.32% | **22.5%** | 26.31% | 16.6% |
| Day-ahead (readings up to 2 days before) | 18.63% | 27.62% | 32.5% | 25.33% | 26.4% |
| Month ahead, 18:00 to 22:00 | 19.95% | 25.35% | 21.3% | 23.13% | 13.7% |
| Month ahead, busiest 2½ hours of each day | 18.86% | 24.10% | 21.7% | 22.18% | 14.9% |
| Month ahead, festival days | 18.62% | 24.39% | 23.6% | 21.44% | 13.1% |
| Month ahead, feeder-days with an outage | 27.58% | 34.96% | 21.1% | 33.18% | 16.9% |
| Month ahead, feeders missing over 20% of readings before | 35.48% | 43.98% | 19.3% | 42.44% | 16.4% |

MAE a month ahead is 0.246 kWh per block, against 0.318 for the 28-day baseline.

**Totals.** Forecasts add up exactly by substation, division and circle. Feeder errors partly cancel, so totals are more accurate. This table uses loads multiplied by MF, over feeders with readings.

| WAPE of totals | Month ahead | 28 days earlier | Last week | Day-ahead | Last week |
|---|---|---|---|---|---|
| Substation | 16.1% | 21.4% | 19.6% | 14.8% | 19.8% |
| Division | 10.4% | 14.6% | 12.8% | 11.1% | 14.0% |
| Circle | 9.5% | 13.5% | 11.5% | 10.4% | 12.9% |
| Whole network | 8.9% | 13.0% | 10.9% | 10.0% | 12.3% |

**Ranges and peaks.**

- **Ranges:** they were set to hold 90% of August readings. In September they held 84.2% day-ahead and 80.8% a month ahead.
- **Peak timing:** day-ahead, the forecast peak block came within an hour of each feeder's real peak on 51.9% of feeder-days.
- **Peak size:** the peak's size was off by 13.7%.

**Limits.**

- **Gappy feeders:** feeders with gaps beat both baselines, but at 35% they remain the weakest group.
- **Weather:** the data has no weather, so heatwave and monsoon weeks are learnt only from recent load.

## Running it every day

- **Run time:** one command (`train.py`) trains, validates and writes the October file in about 12 minutes on a 4-core laptop. A day's forecast for all 1,428 feeders takes 2 to 25 seconds, depending on what else the machine is doing.
- **Refresh:** each night, after meter data arrives, the next day's forecast and the month ahead are recomputed. The model is retrained weekly, which takes about 3 minutes, and retrained on the full year at each month end.
- **Output:** the October file is Parquet with `METER_CODE`, `INTERVAL_END_TIME` and `pred_kwh_import`. `check_submission.py` confirms one row per test key, with no gaps and no negative values. The dashboard exports each approved schedule as CSV.
- **Setup:** `run.bat` installs everything and starts the dashboard. The README gives the steps. There are 27 tests, including no-future-leakage checks, run on made-up data.

## Value and business case

**Where the money is.** A DISCOM's power is scheduled a day ahead and block by block. As the Applicant Guide notes, the gap between schedule and actual draw is charged under the national deviation settlement rules. What is not charged is often bought or sold at short notice. Both costs scale with forecast error at the level that is scheduled.

**Measured effect.** For the whole network, day-ahead, the model cuts error from 12.25% to 9.99% of energy, compared with repeating last week. On about 9,600 GWh a year, that is **217 GWh a year less error**.

**Assumptions.** These are ours, not regulation:

- Only part of that cut becomes money, because planners already do better than a naive baseline and errors partly net out at state level.
- We count 10%, 20% or 40% of it.
- Each kWh counted costs ₹0.75, ₹1.00 or ₹1.50. That is the deviation charge, or the premium of short-notice purchase over planned purchase.
- Setup for one DISCOM is ₹1.2 crore: a three-month pilot in one circle (₹25 lakh), then integration with the meter data and scheduling systems, HTTPS and single sign-on, a security audit, a server and training.
- Running costs are ₹60 lakh a year: two support engineers, hosting, retraining and audits.
- Year 1 delivers half the yearly saving. The discount rate is 10%, over 5 years.

| Scenario | Saving a year | Cash flow, years 0 to 5 (₹ crore) | NPV | IRR | Payback |
|---|---|---|---|---|---|
| Low (10%, ₹0.75) | ₹1.6 crore | −1.2, 0.2, 1.0, 1.0, 1.0, 1.0 | ₹2.0 crore | 52% | 24 months |
| Central (20%, ₹1.00) | ₹4.3 crore | −1.2, 1.6, 3.7, 3.7, 3.7, 3.7 | ₹11.0 crore | 191% | 10 months |
| High (40%, ₹1.50) | ₹13.0 crore | −1.2, 5.9, 12.4, 12.4, 12.4, 12.4 | ₹39.9 crore | 573% | 3 months |

Return on the five-year cost is 74%, 365% and 1,294% respectively.

**Break-even.** The running cost is covered if the forecast removes **6 GWh a year** of costly error at ₹1 per kWh. That is 2.8% of the 217 GWh measured.

**Who pays, and how it grows.**

- **Who pays:** the DISCOM pays from its operations budget, and the saving lands in power purchase and deviation cost.
- **Pilot:** start with one circle, where control-room staff check forecasts against actuals for a month before relying on them.
- **Growth:** the same code runs unchanged for a whole DISCOM. Odisha's three other DISCOMs have the same feeder meters, so each needs only its own feeder list and a retrain.
- **Other uses:** feeder forecasts also feed transformer loading, planned shutdowns and demand response.

## Security, privacy and the human in charge

- **Data:** the challenge data, trained models and prediction files never enter the repository; git ignores them. Training runs offline on one machine, and the dashboard reads only the trained model. Only totals were ever printed while building, so no readings or feeder records went to any online tool.
- **Access:** the dashboard needs a login. Viewers can read. Only planners can approve, and their passwords are set by environment variable or generated at start-up.
- **Decisions:** the model only recommends. A planner accepts each division's forecast or changes it by up to ±30%. Any change needs a reason. Every decision is stored with user, time, reason and note in an append-only table.
- **Explanations:** every feeder forecast shows its factors in kWh, plus a range, so staff can see when to doubt it.
- **Before live use:** add HTTPS, single sign-on or named accounts, and rate limiting.

## Before live use, confirm

- **MF:** that the multiplying factor applies as we read it. It changes the megawatts shown, not the scored forecasts.
- **Festival dates:** the 2026 dates for Diwali and Kumar Purnima in `festivals.csv`.
- **Deviation charges:** the charge rates and tolerance bands in the notified CERC regulations and Odisha's own rules, to replace our ₹ per kWh assumption.

Sources: [OERC performance review of TPCODL to March 2026](https://orierc.org/CuteSoft_Client/writereaddata/upload/PerfomanceTPCODLuptoMar2026.pdf) (energy input); the Applicant Guide and Data Guide. Deviation charges are set by the CERC Deviation Settlement Mechanism Regulations, 2024, which we did not model rule by rule.
