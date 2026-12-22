"""Train, score and forecast the test month. Runs fully offline.

    python train.py data/private/statement_1 --team TEAM01

1. Fit on days before the validation split (Aug to Sep 2026), then score that split two ways: day-ahead,
   and a whole month from the last day before it, which is what the hidden October test asks for.
2. Fit again on every day and write data/private/<team>_S1_predictions.parquet for the test keys.
Writes build/model.pkl for the app (build/model_sample.pkl on made-up data) and metrics.json (totals only).
"""
import argparse
import json
import pickle
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import forecast as fc

ROOT = Path(__file__).parent
TARGET = 15
METERED = False  # learn true demand, outages removed: it scored better on validation than learning the metered load


def compare(actual, pred, bases, mask):
    """WAPE and MAE of the model and of each baseline on the readings in `mask`."""
    y = actual[mask]
    if not len(y) or y.sum() <= 0:
        return None
    level = float(y.mean(dtype="float64"))
    mae = float(np.abs(pred[mask] - y).mean(dtype="float64"))
    out = {"readings": int(len(y)), "model_wape_pct": round(100 * mae / level, 2), "model_mae_kwh": round(mae, 4)}
    for name, b in bases.items():
        e = float(np.abs(b[mask] - y).mean(dtype="float64"))
        out[name] = {"wape_pct": round(100 * e / level, 2), "mae_kwh": round(e, 4),
                     "improvement_pct": round(100 * (e - mae) / e, 1) if e else None}
    return out


def scales(h, f, known):
    """Each feeder's 28-day average up to `known`, exactly as forecast.features works it out."""
    pad = lambda a: np.concatenate([np.zeros((len(a), 1)), a.cumsum(axis=1)], axis=1)
    total, n = pad(np.nansum(h.clean, axis=2, dtype="float64")), pad((~np.isnan(h.clean)).sum(axis=2))
    t = total[f, known + 1] - total[f, known + 1 - fc.WINDOW]
    c = n[f, known + 1] - n[f, known + 1 - fc.WINDOW]
    return np.where((c > 0) & (t > 0), t / np.maximum(c, 1), np.nan)


def official_baseline(h, f, d, weekly):
    """The organisers' rule: the same slot 28 days earlier. Gaps fall back to the weekly baseline."""
    lag = h.raw[f, d - 28]
    return np.where(np.isnan(lag), weekly, lag)


def score(h, model, days, months, lead, cut, near=None):
    """Score one task. Ranges are learnt on `cut` days and checked on the rest.
    Returns scores, the range for this task (hour x low/high) and the spread of totals at each level."""
    F = len(h.info)
    f, d, L = np.repeat(np.arange(F), len(days)), np.tile(days, F), np.tile(lead, F)
    shape = (F, len(days), fc.BLOCKS)
    mid = fc.predict(model, h, f, d, L)[..., 1].reshape(shape)
    weekly = np.nan_to_num(fc.baseline(h, f, d, L))  # a baseline with nothing to repeat says 0
    bases = {"same_slot_last_week": weekly.reshape(shape),
             "same_slot_28_days_earlier": official_baseline(h, f, d, weekly).reshape(shape)}
    actual, flag = h.raw[:, days], h.flag[:, days]
    got = ~np.isnan(actual) & (flag != fc.SPIKE)

    def on(keep):
        return compare(actual, mid, bases, got & keep)

    day_mask = lambda m: np.broadcast_to(m[None, :, None], shape)
    total = np.nansum(actual, axis=0)
    busy = total >= np.sort(total, axis=1)[:, -10][:, None]
    before = h.flag[:, days[0] - fc.WINDOW:days[0]]
    s = {"all": on(np.ones(shape, bool)), **{m: on(day_mask(months == m)) for m in np.unique(months)},
         "evening_peak_18_to_22": on(np.broadcast_to((np.arange(fc.BLOCKS) // 4 >= 18) & (np.arange(fc.BLOCKS) // 4 < 22), shape)),
         "busiest_10_blocks_of_each_day": on(np.broadcast_to(busy[None], shape)),
         "festival_days": on(day_mask(h.cal[days, 1] > 0)),
         "feeder_days_with_an_outage": on(np.broadcast_to((flag == fc.OUTAGE).any(axis=2)[..., None], shape)),
         "feeders_with_gaps_before": on(np.broadcast_to(((before == fc.MISSING).mean(axis=(1, 2)) > .2)[:, None, None], shape)),
         "first_week": on(day_mask(lead <= 7)), "after_first_week": on(day_mask(lead > 7))}

    # Ranges: past misses relative to feeder size, by hour of day.
    known = d - fc.own_lead(h, f, d, L)
    scale = scales(h, f, known).reshape(F, len(days))[..., None]
    miss = (np.where(got, actual, np.nan) - mid) / scale
    far = lead > 7
    use = cut & far if near is not None else cut
    by_hour = miss[:, use].reshape(F, use.sum(), 24, 4).transpose(2, 0, 1, 3).reshape(24, -1)
    band = np.nanquantile(by_hour, fc.RANGE, axis=1).T  # 24 x 2
    hour = np.arange(fc.BLOCKS) // 4
    b = np.where(far[:, None, None], band[hour][None], (band if near is None else near)[hour][None])  # days x 96 x 2
    lo, hi = np.minimum(mid + b[None, ..., 0] * scale, mid), np.maximum(mid + b[None, ..., 1] * scale, mid)
    t = np.where(got, actual, np.nan)[:, ~cut]
    inside = (t >= np.maximum(lo, 0)[:, ~cut]) & (t <= hi[:, ~cut])
    s["range_coverage_pct"] = round(float(100 * inside[~np.isnan(t)].mean()), 1)

    full = got.sum(axis=2) >= 90
    if full.any():
        A, P = np.where(got, actual, 0)[full], mid[full]
        s["daily_peak"] = {"feeder_days": int(full.sum()),
                           "time_within_1_hour_pct": round(float(100 * (np.abs(A.argmax(1) - P.argmax(1)) <= 4).mean()), 1),
                           "size_wape_pct": round(float(100 * np.abs(A.max(1) - P.max(1)).sum() / A.max(1).sum()), 1)}

    # Feeder errors partly cancel in a total, so adding feeder ranges would be far too wide.
    # Learn how far actual / forecast strays for each group instead.
    mf = h.info["mf"].fillna(1).to_numpy()[:, None, None] if "mf" in h.info else 1
    A, P = (np.where(got, actual, 0) * mf)[:, cut], (np.where(got, mid, 0) * mf)[:, cut]
    spread = {}
    for level in [*fc.LEVELS, "network"]:
        key = h.info[level].to_numpy() if level != "network" else np.zeros(F)
        a, p = (np.stack([x[key == g].sum(axis=0) for g in np.unique(key)]) for x in (A, P))
        ratio = a[p > 0] / p[p > 0]
        spread[level] = [round(float(min(1, np.quantile(ratio, fc.RANGE[0]))), 4), round(float(max(1, np.quantile(ratio, fc.RANGE[1]))), 4)]
    return s, band, spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="folder holding train/, val/, test/ and reference/")
    ap.add_argument("--team", default="TEAM", help="team id for the prediction file name")
    ap.add_argument("--feeder-days", type=int, default=40000, help="training sample size")
    args = ap.parse_args()
    begin = time.perf_counter()

    def tick(what):
        print(f"[{time.perf_counter() - begin:6.1f}s] {what}", flush=True)

    h = fc.load(args.folder)
    F, vs = len(h.info), h.val_start
    synthetic = bool(h.info["feeder"].str.startswith("SYN").all())
    tick(f"loaded {F} feeders, {h.date(0):%d %b %Y} to {h.date(h.last):%d %b %Y}")
    if vs < fc.WINDOW + fc.TRAIN_LEAD + 1:
        raise SystemExit("Not enough days before the validation split to train on.")
    val_model = fc.fit(h, vs, args.feeder_days, metered=METERED)
    tick("fitted the validation model")

    days = np.arange(vs, h.last + 1)
    months = np.array([h.date(d).strftime("%Y-%m") for d in days])
    first_of = {m: days[months == m][0] for m in np.unique(months)}
    cut = months == months[0] if len(first_of) > 1 else days < vs + len(days) // 2
    tasks = {"day_ahead": np.full(len(days), fc.DAY_AHEAD),
             "month_ahead": np.array([d - first_of[m] + 1 for d, m in zip(days, months)])}
    scores, bands, spread = {}, [], {}
    for task, lead in tasks.items():
        scores[task], band, spread[task] = score(h, val_model, days, months, lead, cut, bands[0] if bands else None)
        bands.append(band)
        a = scores[task]["all"]
        tick(f"{task}: WAPE {a['model_wape_pct']}%; same slot last week {a['same_slot_last_week']['wape_pct']}%; "
             f"28 days earlier {a['same_slot_28_days_earlier']['wape_pct']}%")

    model = fc.fit(h, h.last + 1, args.feeder_days, metered=METERED)
    tick("fitted the final model")
    t0 = time.perf_counter()
    fc.predict(model, h, np.arange(F), h.last + fc.DAY_AHEAD, fc.DAY_AHEAD, bands)
    metrics = {
        "synthetic": synthetic, "trained_on": date.today().isoformat(), "target_improvement_pct": TARGET, "feeders": F,
        "train_days": [str(h.date(0).date()), str(h.date(vs - 1).date())],
        "validation_days": [str(h.date(vs).date()), str(h.date(h.last).date())],
        "ranges_learnt_on": "the first validation month; coverage is checked on the second",
        "scores": scores,
        "readings_pct": {k: round(float(100 * np.mean([(x == v).mean() for x in h.flag])), 2)
                         for k, v in (("missing", fc.MISSING), ("outage", fc.OUTAGE), ("spike_or_negative", fc.SPIKE))},
        "one_day_forecast_seconds": round(time.perf_counter() - t0, 2)}
    (ROOT / "build").mkdir(exist_ok=True)
    with open(ROOT / ("build/model_sample.pkl" if synthetic else "build/model.pkl"), "wb") as out:
        pickle.dump({"history": h, "model": model, "val_model": val_model, "band": np.stack(bands), "spread": spread,
                     "metrics": metrics}, out, protocol=5)
    if not synthetic:
        (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    write_test(args.folder, h, model, args.team)
    tick("done")
    if synthetic:
        print("SYNTHETIC DATA: do not quote these scores as results.")


def write_test(folder, h, model, team):
    """One forecast per distinct key in test/, keys exactly as given, as the Data Guide asks."""
    schema = fc.read_schema()
    files = fc.tables(folder, schema)[0]["test"]
    if not files:
        return print("No test/ readings found, so no test forecast was written.")
    code = pd.Series(range(len(h.info)), index=h.info["feeder"])
    parts, cache = [], {}
    for path, col in files:
        keys = pd.read_parquet(path, columns=[col["feeder"], col["time"]]).drop_duplicates()
        t = fc.when(keys[col["time"]], schema)
        day, slot = np.unique((t.dt.normalize() - h.start).dt.days.to_numpy(), return_inverse=True)
        block = (t.dt.hour * 4 + t.dt.minute // 15).to_numpy()
        f = keys[col["feeder"]].astype(str).map(code)
        for x in day:
            if x not in cache:
                cache[x] = fc.predict(model, h, np.arange(len(code)), x, x - h.last if x > h.last else fc.DAY_AHEAD)[..., 1]
        table = np.stack([cache[x] for x in day])
        p = table[slot, f.fillna(0).astype(int).to_numpy(), block]
        new = f.isna().to_numpy()
        if new.any():
            p[new] = np.median(table, axis=1)[slot[new], block[new]]
            print(f"{new.sum()} test rows are for feeders with no history. They use the median feeder.")
        parts.append(keys.assign(pred_kwh_import=p.astype("float64").round(4)))
    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=list(keys.columns[:2]))
    assert np.isfinite(out["pred_kwh_import"]).all() and (out["pred_kwh_import"] >= 0).all()
    dest = Path(folder).parent / f"{team}_S1_predictions.parquet"
    out.to_parquet(dest, index=False)
    print(f"Wrote {dest} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
