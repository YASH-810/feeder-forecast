"""Load feeder readings, clean them, build features and forecast.

Readings live in one array: feeder x day x 96 blocks. Every feature is taken from the 28 days
ending on the last known day, so a forecast cannot see the future.
`lead` = target day minus last known day. A day-ahead schedule is drawn up on the morning before
delivery, when the last complete day is two days before delivery, so DAY_AHEAD = 2.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
BLOCKS, WINDOW, DAY_AHEAD, MAX_LEAD, TRAIN_LEAD = 96, 28, 2, 31, 45
ELEC = ("voltage", "pf", "temp")
OK, MISSING, OUTAGE, SPIKE = 0, 1, 2, 3
LEVELS = ["substation", "division", "circle"]
RANGE = (.05, .95)  # set on August misses; September shows how much this really holds
# feature -> the group it is explained under
GROUPS = {
    "block": "Time of day", "dow": "Weekday or weekend", "weekend": "Weekday or weekend",
    "festival": "Festivals", "to_festival": "Festivals", "since_festival": "Festivals",
    "ref_festival": "Festivals", "lead": "How far ahead",
    "same_day_1": "Same weekday in recent weeks", "same_day_2": "Same weekday in recent weeks",
    "same_day_3": "Same weekday in recent weeks", "median_same": "Same weekday in recent weeks",
    "median28": "Usual daily shape", "mean28": "Usual daily shape", "sd28": "Usual daily shape",
    "mean7": "Load in the last week", "smooth7": "Load in the last week", "last_day": "Load in the last week",
    "level3": "Load in the last week", "level7": "Load in the last week",
    "log_scale": "Feeder size and type", "peakiness": "Feeder size and type",
    "gap_share": "Gaps and outages", "slot_gap_share": "Gaps and outages",
    "voltage": "Voltage, power factor and meter heat", "pf": "Voltage, power factor and meter heat",
    "temp": "Voltage, power factor and meter heat"}
FEATURES = list(GROUPS)


# ---------------------------------------------------------------- loading
def read_schema():
    return json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))


def pick(names, key, schema):
    lower = {n.lower().strip(): n for n in names}
    return next((lower[c.lower()] for c in schema["columns"][key] if c.lower() in lower), None)


def tables(folder, schema):
    """Sort parquet files into survey files per split and the feeder master, by their columns."""
    folder = Path(folder)
    survey, master, seen = {"train": [], "val": [], "test": []}, None, []
    for path in sorted(folder.rglob("*.parquet")):
        names = pq.read_schema(path).names
        col = {k: pick(names, k, schema) for k in schema["columns"]}
        split = next((s for s in survey if s in path.relative_to(folder).parts[:-1]), None)
        seen.append(f"  {path.relative_to(folder)}: {', '.join(names)}")
        if col["feeder"] and col["time"] and split and (col["kwh"] or split == "test"):
            survey[split].append((path, col))
        elif col["feeder"] and col["substation"] and not col["time"]:
            master = (path, col)
    if not survey["train"]:
        raise SystemExit("No feeder readings recognised. Add the column names to schema.json. Files seen:\n"
                         + ("\n".join(seen) or f"  none in {folder}"))
    return survey, master


@dataclass
class History:
    info: pd.DataFrame      # feeder, substation, division, circle. Row number = feeder index
    start: pd.Timestamp     # day 0
    val_start: int          # first validation day
    raw: np.ndarray         # readings as metered
    clean: np.ndarray       # readings with outages and spikes removed: an estimate of true demand
    flag: np.ndarray        # OK, MISSING, OUTAGE or SPIKE
    elec: np.ndarray        # feeder x day x ELEC, daily means
    cal: np.ndarray         # day x (dow, festival, to_festival, since_festival)
    seen: np.ndarray        # feeder x day: the latest day up to then with any reading, -1 if none

    @property
    def last(self):
        return self.raw.shape[1] - 1

    def date(self, d):
        return self.start + pd.Timedelta(days=int(d))

    def index(self, day):
        return (pd.Timestamp(day) - self.start).days


def when(series, schema):
    """Block start times. With "auto", a column named like INTERVAL_END_TIME holds block ends."""
    t = pd.to_datetime(series)
    marks = schema["timestamp_marks"]
    if marks == "end" or (marks == "auto" and "end" in str(series.name).lower()):  # 00:15 means the block from 00:00
        t = t - pd.Timedelta(minutes=15)
    return t


def load(folder, schema=None):
    schema = schema or read_schema()
    survey, master = tables(folder, schema)
    codes, parts, elec_parts, val_first = {}, [], [], None
    for split in ("train", "val"):
        for path, col in survey[split]:
            use = [col[k] for k in ("feeder", "time", "kwh", "kvah", "voltage", "pf", "temp") if col[k]]
            d = pd.read_parquet(path, columns=use).dropna(subset=[col["feeder"], col["time"]])
            ids, names = pd.factorize(d[col["feeder"]].astype(str))
            f = np.array([codes.setdefault(n, len(codes)) for n in names], dtype="int32")[ids]
            t = when(d[col["time"]], schema)
            stamp = t.to_numpy().astype("datetime64[D]").astype("int32")
            block = (t.dt.hour * 4 + t.dt.minute // 15).to_numpy("int8")
            num = {k: pd.to_numeric(d[col[k]], errors="coerce").to_numpy("float32") if col[k] else np.float32(np.nan)
                   for k in ("kwh", "kvah", "voltage", "pf", "temp")}
            if not col["pf"] and col["kvah"]:
                with np.errstate(all="ignore"):
                    num["pf"] = np.where(num["kvah"] > 0, num["kwh"] / num["kvah"], np.nan).astype("float32")
            parts.append((f, stamp, block, num["kwh"] * np.float32(schema["kwh_per_unit"])))
            means = pd.DataFrame({"f": f, "d": stamp, **{k: num[k] for k in ELEC}})
            elec_parts.append(means.groupby(["f", "d"], as_index=False).mean())
            if split == "val":
                val_first = min(stamp.min(), stamp.min() if val_first is None else val_first)
    first, final = min(p[1].min() for p in parts), max(p[1].max() for p in parts)
    shape = (len(codes), int(final - first) + 1)
    raw = np.full((*shape, BLOCKS), np.nan, "float32")
    for f, stamp, block, kwh in parts:
        raw[f, stamp - first, block] = kwh  # a repeated reading replaces the earlier one
    elec = np.full((*shape, len(ELEC)), np.nan, "float32")
    for e in elec_parts:
        elec[e["f"].to_numpy(), e["d"].to_numpy() - first] = e[list(ELEC)].to_numpy()

    info = pd.DataFrame({"feeder": list(codes)})
    if master:
        path, col = master
        m = pd.read_parquet(path)
        m = m.assign(_f=m[col["feeder"]].astype(str)).drop_duplicates("_f").set_index("_f")
        for k in (*LEVELS, "mf"):
            if col[k]:
                info[k] = info["feeder"].map(m[col[k]])
    for k in LEVELS:
        info[k] = info[k].astype(object).fillna("Not recorded").astype(str) if k in info else "Not recorded"
    if schema["multiply_by_mf"]:
        if "mf" not in info or info["mf"].isna().any():
            raise SystemExit("multiply_by_mf is on, but some feeders have no multiplying factor in the master.")
        raw *= info["mf"].to_numpy("float32")[:, None, None]
    val_start = int(val_first - first) if val_first is not None else shape[1] - 61
    return build(info, pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(first)), val_start, raw, elec)


def build(info, start, val_start, raw, elec=None):
    clean, flag = clean_readings(raw)
    if elec is None:
        elec = np.full((*raw.shape[:2], len(ELEC)), np.nan, "float32")
    has = (~np.isnan(clean)).any(axis=2)
    seen = np.maximum.accumulate(np.where(has, np.arange(raw.shape[1]), -1), axis=1).astype("int32")
    return History(info, start, val_start, raw, clean, flag, elec, calendar(start, raw.shape[1] + 70), seen)


def median_days(a):
    """Median over axis 1, skipping gaps. Sorting puts NaN last, which is far faster than nanmedian."""
    s, n = np.sort(a, axis=1), (~np.isnan(a)).sum(axis=1)
    mid = np.take_along_axis(s, np.maximum(n - 1, 0)[:, None] // 2, axis=1)[:, 0]
    return np.where(n > 0, mid, np.nan)


def clean_readings(raw):
    """Flag gaps, outages and spikes against each feeder's own previous four weeks."""
    flag = np.zeros(raw.shape, "int8")
    for w in range(0, raw.shape[1], 7):
        # The first week has no past, so it is judged against itself. No forecast is scored there.
        ref = raw[:, max(0, w - WINDOW):w] if w else raw[:, :7]
        usual = median_days(ref)[:, None]
        level = mean(ref, (1, 2))[:, None, None]
        now, fl = raw[:, w:w + 7], flag[:, w:w + 7]
        fl[now < .05 * usual] = OUTAGE
        fl[((now > 5 * np.fmax(usual, level)) & (level > 0)) | (now < 0)] = SPIKE
        fl[np.isnan(now)] = MISSING
    return np.where(flag == OK, raw, np.float32(np.nan)), flag


def calendar(start, n):
    fest = pd.read_csv(ROOT / "festivals.csv", parse_dates=["date"])
    days = pd.date_range(start, periods=n)
    kind = pd.Series(1 + fest["major"].to_numpy(), index=fest["date"]).reindex(days).fillna(0).to_numpy()
    big = np.array([(d - start).days for d in fest.loc[fest["major"] == 1, "date"]])
    diff = big[None] - np.arange(n)[:, None]
    ahead = np.where(diff >= 0, diff, 99).min(axis=1).clip(max=7)
    behind = np.where(diff <= 0, -diff, 99).min(axis=1).clip(max=7)
    return np.stack([days.day_of_week, kind, ahead, behind], axis=1).astype("float32")


# ---------------------------------------------------------------- features
def mean(a, axis):
    ok = ~np.isnan(a)
    n = ok.sum(axis=axis)
    total = np.where(ok, a, 0).sum(axis=axis, dtype="float64")
    return np.where(n > 0, total / np.maximum(n, 1), np.nan).astype("float32")


def arrays(*xs):
    return np.broadcast_arrays(*(np.atleast_1d(x) for x in xs))


def first_week(lead):
    """Days back from the target to the most recent same weekday that is already known."""
    return 7 * np.ceil(lead / 7).astype(int)


def features(h, f, d, lead):
    """(n x 96 x features, scale). f, d, lead are arrays: feeder index, target day, days ahead."""
    f, d, lead = arrays(f, d, lead)
    known = d - lead
    if known.min() < WINDOW - 1 or known.max() > h.last or lead.min() < 1:
        raise ValueError("a forecast needs 28 days of history and a target after the last known day")
    days = known[:, None] + np.arange(1 - WINDOW, 1)
    W, flags = h.clean[f[:, None], days], h.flag[f[:, None], days]
    n = np.arange(len(f))
    scale = mean(W, (1, 2))
    unit = np.where(scale > 0, scale, np.nan)
    first = first_week(lead)
    same = [W[n, WINDOW - 1 - (first + 7 * k - lead)] for k in range(3)]
    m7, m28 = mean(W[:, -7:], 1), mean(W, 1)
    padded = np.concatenate([m7[:, -2:], m7, m7[:, :2]], axis=1)
    smooth = mean(np.stack([padded[:, i:i + BLOCKS] for i in range(5)]), 0)
    cal, ref = h.cal[d], h.cal[d - first]
    elec = mean(h.elec[f[:, None], days[:, -7:]], 1)
    gap = flags != OK

    def row(v):
        return np.repeat(np.asarray(v, "float32")[:, None], BLOCKS, axis=1)

    def rel(a):
        return a / unit[:, None]

    out = dict(
        block=np.tile(np.arange(BLOCKS, dtype="float32"), (len(f), 1)), dow=row(cal[:, 0]), weekend=row(cal[:, 0] >= 5),
        festival=row(cal[:, 1]), to_festival=row(cal[:, 2]), since_festival=row(cal[:, 3]), ref_festival=row(ref[:, 1]),
        lead=row(lead), same_day_1=rel(same[0]), same_day_2=rel(same[1]), same_day_3=rel(same[2]),
        median_same=rel(median_days(np.stack(same, axis=1))), median28=rel(median_days(W)), mean28=rel(m28), sd28=rel(np.sqrt(np.maximum(mean(W * W, 1) - m28 * m28, 0))),
        mean7=rel(m7), smooth7=rel(smooth), last_day=rel(W[:, -1]),
        level3=row(mean(W[:, -3:], (1, 2)) / unit), level7=row(mean(W[:, -7:], (1, 2)) / unit),
        log_scale=row(np.log(unit)), peakiness=row(np.fmax.reduce(m28, axis=1) / unit),
        gap_share=row(gap.mean(axis=(1, 2))), slot_gap_share=gap.mean(axis=1),
        voltage=row(elec[:, 0]), pf=row(elec[:, 1]), temp=row(elec[:, 2]))
    return np.stack([out[k] for k in FEATURES], axis=2).astype("float32"), scale


# ---------------------------------------------------------------- models
def fit(h, end, feeder_days=60000, seed=0, metered=False):
    """One LightGBM model, trained on target days before `end`. Targets are divided by feeder size and
    weighted by it, so the loss counts kWh the way WAPE does."""
    X, y, w = training_rows(h, end, feeder_days, seed, metered)
    params = dict(objective="l2", learning_rate=.08, num_leaves=63, min_data_in_leaf=200, feature_fraction=.8,
                  bagging_fraction=.8, bagging_freq=1, verbosity=-1, seed=seed, num_threads=max(1, (os.cpu_count() or 2) - 1))
    data = lgb.Dataset(X, y, weight=w / w.mean(), feature_name=FEATURES, params=params)
    return lgb.train(params, data, num_boost_round=200)


def training_rows(h, end, feeder_days, seed=0, metered=False):
    """A random sample of (features, target / feeder scale, feeder scale). Half is day-ahead, half is
    1 to 45 days ahead (a feeder whose latest readings are missing is forecast from further back)."""
    rng = np.random.default_rng(seed)
    n = min(feeder_days, h.raw.shape[0] * end)
    f = rng.integers(0, h.raw.shape[0], n)
    lead = np.where(rng.random(n) < .5, DAY_AHEAD, rng.integers(1, TRAIN_LEAD + 1, n))
    d = rng.integers(WINDOW - 1 + lead, end)
    Xs, ys, ws = [], [], []
    for s in range(0, n, 3000):
        c = slice(s, s + 3000)
        X, scale = features(h, f[c], d[c], lead[c])
        y = np.where(h.flag[f[c], d[c]] == OUTAGE, 0, h.raw[f[c], d[c]]) if metered else h.clean[f[c], d[c]]
        y = np.where(h.flag[f[c], d[c]] == SPIKE, np.nan, y)
        keep = ~np.isnan(y) & (scale > 0)[:, None] & (rng.random(y.shape) < .25)
        Xs.append(X[keep])
        ys.append((y / np.where(scale > 0, scale, 1)[:, None])[keep])
        ws.append(np.repeat(scale[:, None], BLOCKS, axis=1)[keep])
    return tuple(map(np.concatenate, (Xs, ys, ws)))


def predict(model, h, f, d, lead, band=None):
    """kWh per block as n x 96 x (low, mid, high).
    `band` (from train.py) holds past misses relative to feeder size: [near or far, hour, low or high].
    Without it, low = mid = high."""
    f, d, lead = arrays(f, d, lead)
    lead = own_lead(h, f, d, lead)
    out = np.empty((len(f), BLOCKS, 3), "float32")
    hour = np.arange(BLOCKS) // 4
    for s in range(0, len(f), 3000):
        c = slice(s, s + 3000)
        X, scale = features(h, f[c], d[c], lead[c])
        mid = model.predict(X.reshape(-1, len(FEATURES))).reshape(-1, BLOCKS)
        if band is None:
            p = np.stack([mid] * 3, axis=2)
        else:
            b = np.asarray(band)[(lead[c] > 7).astype(int)][:, hour]  # n x 96 x 2
            p = np.stack([np.minimum(mid + b[..., 0], mid), mid, np.maximum(mid + b[..., 1], mid)], axis=2)
        p = np.maximum(p, 0) * scale[:, None, None]
        out[c] = np.where((scale == 0)[:, None, None], 0, p)  # switched off for four weeks
    return fill_unknown(h, f, d, out)


def own_lead(h, f, d, lead):
    """A feeder with no readings on the last known day is forecast from its own latest readings,
    if those are recent enough to be worth more than its substation's average."""
    seen = h.seen[f, d - lead]
    return np.where((seen >= WINDOW - 1) & (d - seen <= TRAIN_LEAD), d - seen, lead)


def fill_unknown(h, f, d, out):
    """Feeders with no usable readings take the median forecast of feeders with the same multiplying factor,
    since readings are on the meter's own scale and that scale follows the factor. The median, because
    WAPE rewards it and feeder sizes are very uneven."""
    lost = np.isnan(out[:, 0, 1])
    group = (h.info["mf"] if "mf" in h.info else h.info["substation"]).to_numpy()[f]
    for i in np.flatnonzero(lost):
        have = (d == d[i]) & ~lost
        alike = have & (group == group[i])
        pool = alike if alike.any() else have
        out[i] = np.median(out[pool], axis=0) if pool.any() else 0
    return out


def baseline(h, f, d, lead):
    """The deck baseline: the same block one week earlier, or the latest such week already known.
    A missing reading falls back to the week before, then to the 28-day average, then stays NaN."""
    f, d, lead = arrays(f, d, lead)
    out = np.full((len(f), BLOCKS), np.nan, "float32")
    for k in range(3):
        out = np.where(np.isnan(out), h.raw[f, d - first_week(lead) - 7 * k], out)
    for s in range(0, len(f), 3000):
        c = slice(s, s + 3000)
        gap = np.isnan(out[c])
        if gap.any():
            days = (d - lead)[c][:, None] + np.arange(1 - WINDOW, 1)
            out[c] = np.where(gap, mean(h.clean[f[c][:, None], days], 1), out[c])
    return out


def explain(model, h, f, d, lead):
    """What moved this feeder's forecast away from its 28-day average, in kWh over the day."""
    f, d, lead = arrays(f, d, lead)
    X, scale = features(h, f, d, own_lead(h, f, d, lead))
    if not scale[0] > 0:
        return []
    c = model.predict(X[0], pred_contrib=True) * scale[0]
    total = {}
    for i, name in enumerate(FEATURES):
        total[GROUPS[name]] = total.get(GROUPS[name], 0) + float(c[:, i].sum())
    # The model starts from the average training feeder, not exactly this feeder's own average. Show that gap openly.
    total["Model starting point"] = float(c[:, -1].sum() - scale[0] * BLOCKS)
    return sorted(({"factor": k, "kwh": round(v, 1)} for k, v in total.items()), key=lambda r: -abs(r["kwh"]))
