"""Write data/sample: SYNTHETIC feeders in the organisers' folder layout.

Lets anyone run the project without the private dataset. Scores on this data say nothing about real accuracy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PLACES = {"Bhubaneswar Circle": ["Bhubaneswar", "Khurda"], "Cuttack Circle": ["Cuttack", "Athagarh"],
          "Paradeep Circle": ["Paradeep", "Jagatsinghpur"]}


def bump(x, centre, width):
    return np.exp(-(((x - centre + 12) % 24 - 12) / width) ** 2)


def simulate(per_substation=5, seed=11, start="2025-10-01", end="2026-10-31"):
    """(master, dates, kwh, voltage, pf, rng). Arrays are feeder x day x block."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    n, hour = len(dates), np.arange(96) / 4
    fest = pd.read_csv(ROOT / "festivals.csv", parse_dates=["date"]).set_index("date")["major"].reindex(dates)
    major, holiday = (fest == 1).to_numpy(), fest.notna().to_numpy() | (dates.day_of_week == 6)
    doy = dates.day_of_year.to_numpy()
    heat = .5 + .5 * np.sin(2 * np.pi * (doy - 60) / 365)      # peaks near the start of June
    spell = np.zeros(n)
    for i in range(1, n):
        spell[i] = .8 * spell[i - 1] + rng.normal(0, .05)       # hot and wet spells nobody records
    shape = {
        "home": .5 + .35 * bump(hour, 7, 2) + 1.0 * bump(hour, 20, 2.6) + .2 * bump(hour, 14, 3),
        "shop": .3 + 1.0 * bump(hour, 13, 4) + .6 * bump(hour, 19, 2),
        "factory": .8 + .25 * bump(hour, 12, 4),
        "farm": .25 + .9 * bump(hour, 5, 3) + .3 * bump(hour, 20, 2)}
    master, kwh = [], []
    for circle, divisions in PLACES.items():
        for division in divisions:
            for s in (1, 2):
                for _ in range(per_substation):
                    kind = rng.choice(list(shape), p=[.5, .2, .15, .15])
                    master.append((f"SYN{len(master):04d}", f"{division} S/S {s}", division, circle, 1))
                    level = rng.lognormal(np.log(300), .5)      # kWh per block, about 1.2 MW
                    heat_use = {"home": .7, "shop": .5, "factory": .1, "farm": .2}[kind]
                    day = 1 + heat_use * (heat - .4) + (heat_use + .1) * spell + np.cumsum(rng.normal(0, .008, n))
                    if kind == "farm":
                        day += .5 * np.cos(2 * np.pi * (doy - 30) / 365)
                    day *= np.where(holiday, {"home": 1.05, "shop": .75, "factory": .7, "farm": 1}[kind], 1)
                    day *= np.where(major, 1.12 if kind == "home" else .85, 1)
                    kwh.append(level * np.maximum(day, .1)[:, None] * shape[kind] * rng.normal(1, .05, (n, 96)))
    kwh = np.array(kwh, "float32")
    volt = rng.normal(11, .15, kwh.shape).astype("float32")
    pf = rng.normal(.93, .02, kwh.shape).clip(.6, 1).astype("float32")
    F = len(kwh)
    for _ in range(F * n // 12):                                # outages and load shedding, more often in the evening
        f, d, b, length = rng.integers(F), rng.integers(n), int(rng.normal(74, 16)) % 96, rng.integers(2, 14)
        kwh[f, d, b:b + length] = volt[f, d, b:b + length] = 0
    for _ in range(F * n // 60):                                # meter spikes
        kwh[rng.integers(F), rng.integers(n), rng.integers(96)] *= rng.uniform(8, 20)
    return pd.DataFrame(master, columns=["feeder_code", "substation", "division", "circle", "mf"]), dates, kwh, volt, pf, rng


def main():
    master, dates, kwh, volt, pf, rng = simulate()
    out, F = ROOT / "data/sample", len(master)
    (out / "reference").mkdir(parents=True, exist_ok=True)
    master.to_parquet(out / "reference/feeder_master.parquet", index=False)
    month_of = dates.strftime("%Y-%m").to_numpy()
    lost = rng.random(kwh.shape[:2]) < np.where(month_of == "2026-09", .2, .01)
    for month in np.unique(month_of):
        d = np.flatnonzero(month_of == month)
        t = (dates[d].to_numpy()[:, None] + np.arange(96) * np.timedelta64(15, "m")).ravel()
        split = "test" if month == "2026-10" else "val" if month >= "2026-08" else "train"
        table = pd.DataFrame({"feeder_code": np.repeat(master["feeder_code"].to_numpy(), len(t)), "reading_time": np.tile(t, F)})
        if split != "test":
            table["kwh"] = kwh[:, d].ravel().round(2)
            table["voltage"] = volt[:, d].ravel().round(2)
            table["pf"] = pf[:, d].ravel().round(3)
            table["temperature"] = np.repeat(30 + 8 * np.sin(2 * np.pi * (dates[d].day_of_year.to_numpy() - 60) / 365), 96)[None].repeat(F, 0).ravel().round(1)
            table = table[~np.repeat(lost[:, d], 96, axis=1).ravel()]
        folder = out / split / "feeder_load_survey"
        folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(folder / f"{month}.parquet", index=False)
    print(f"Wrote {out}: {F} synthetic feeders, {len(dates)} days")


if __name__ == "__main__":
    main()
