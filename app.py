"""Planner dashboard. Run with run.bat or `uvicorn app:app`. Needs build/model.pkl from train.py."""
import csv
import io
import json
import os
import pickle
import secrets
import sqlite3
import threading
from contextlib import closing
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field, model_validator

import forecast as fc

ROOT = Path(__file__).parent
DB = Path(os.environ.get("FEEDER_DB", ROOT / "approvals.db"))
_real = ROOT / "build/model.pkl"
with open(os.environ.get("FEEDER_MODEL") or (_real if _real.exists() else ROOT / "build/model_sample.pkl"), "rb") as _f:
    B = pickle.load(_f)
H: fc.History = B["history"]
F = len(H.info)
# Readings are on the meter's own scale. Times the multiplying factor they land at a believable 11 kV feeder size,
# so the dashboard shows that, and totals add up across feeders. Scoring and the test file stay on the raw scale.
MF = H.info["mf"].fillna(1).to_numpy("float64") if "mf" in H.info else np.ones(F)
FESTIVALS = {r["date"]: r["name"] for r in csv.DictReader(open(ROOT / "festivals.csv", encoding="utf-8"))}
REASONS = {"as_forecast": "Forecast accepted", "weather": "Weather expected", "event": "Festival or local event",
           "planned_outage": "Planned outage", "industry": "Industry told us", "local_knowledge": "Local knowledge"}
Level = Literal["network", "circle", "division", "substation", "feeder"]

PASSWORDS = {}
for _user in ("planner", "viewer"):
    PASSWORDS[_user] = os.environ.get(f"{_user.upper()}_PASSWORD") or secrets.token_urlsafe(9)
    if not os.environ.get(f"{_user.upper()}_PASSWORD"):
        print(f"  Login for this run:  user {_user}  password {PASSWORDS[_user]}", flush=True)


def login(cred: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())]):
    want = PASSWORDS.get(cred.username, "")
    if not (secrets.compare_digest(cred.password.encode(), want.encode()) and want):
        raise HTTPException(401, "Wrong login", {"WWW-Authenticate": "Basic"})
    return cred.username


def planner(user: Annotated[str, Depends(login)]):
    if user != "planner":
        raise HTTPException(403, "Only a planner can approve a schedule.")
    return user


app = FastAPI(title="Feeder demand forecast", dependencies=[Depends(login)], docs_url=None, redoc_url=None, openapi_url=None)


def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    # Rows are only ever added, so earlier decisions stay on record. The newest row for a division counts.
    con.execute("""CREATE TABLE IF NOT EXISTS approvals(
        id INTEGER PRIMARY KEY, day TEXT, division TEXT, adjust_pct REAL, reason TEXT, note TEXT,
        kwh TEXT, user TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return closing(con)


def mw(kwh):
    return np.round(np.asarray(kwh, "float64") * 4 / 1000, 3).tolist()


def clock(block):
    return f"{int(block) // 4:02d}:{int(block) % 4 * 15:02d}"


def day_index(day: date):
    d = H.index(day)
    if not H.val_start <= d <= H.last + fc.MAX_LEAD:
        raise HTTPException(404, f"Choose a day from {H.date(H.val_start):%d %b %Y} to {H.date(H.last + fc.MAX_LEAD):%d %b %Y}.")
    return d


@lru_cache(8)
def forecast_day(d):
    """Everything known on the planning morning for day d. Past days use the model that never saw them."""
    known = min(d - fc.DAY_AHEAD, H.last)
    lead, f = d - known, np.arange(F)
    model = B["val_model"] if d <= H.last else B["model"]
    p = fc.predict(model, H, f, d, lead, B["band"]) * MF[:, None, None]
    base = fc.baseline(H, f, d, lead) * MF[:, None]
    W, flag = H.clean[:, known - 27:known + 1], H.flag[:, known - 27:known + 1]
    seen = ~np.isnan(W).all(axis=(1, 2))
    top = np.nan_to_num(W, nan=-1).max(axis=(1, 2)) * MF
    now, month = fc.mean(W[:, -3:], (1, 2)), fc.mean(W, (1, 2))
    shift = np.where(month > 0, now / np.where(month > 0, month, 1) - 1, 0)
    gaps = (flag[:, -7:] == fc.MISSING).mean(axis=(1, 2))
    outs = (flag[:, -7:] == fc.OUTAGE).sum(axis=(1, 2)) / 4
    spikes = (flag[:, -7:] == fc.SPIKE).sum(axis=(1, 2))
    alerts = []
    for i in range(F):
        a = []
        if not seen[i]:
            a.append(("data", "No readings for 28 days. Uses the substation average."))
        else:
            if p[i, :, 2].max() > top[i] > 0:
                a.append(("peak", f"Could pass its 28-day peak of {top[i] * 4 / 1000:.2f} MW near {clock(p[i, :, 2].argmax())}"))
            if abs(np.nan_to_num(shift[i])) > .3:
                a.append(("load", f"Load {abs(shift[i]):.0%} {'above' if shift[i] > 0 else 'below'} its 28-day average for three days"))
            if gaps[i] > .1:
                a.append(("data", f"{gaps[i]:.0%} of last week's readings are missing"))
            if outs[i] >= 6:
                a.append(("outage", f"Off or shed for {outs[i]:.0f} hours last week"))
            if spikes[i]:
                a.append(("data", f"{spikes[i]} impossible reading{'s' if spikes[i] > 1 else ''} last week"))
        alerts.append([{"kind": k, "text": t} for k, t in a])
    return {"d": d, "known": known, "lead": lead, "p": p, "base": base, "alerts": alerts, "model": model}


threading.Thread(target=forecast_day, args=(H.last + fc.DAY_AHEAD,), daemon=True).start()  # the page opens on this day


def members(level, name):
    if level == "network":
        return np.arange(F)
    ix = np.flatnonzero(H.info[level].to_numpy() == name)
    if not len(ix):
        raise HTTPException(404, f"No {level} called {name}.")
    return ix


def total(v, level, ix):
    """(low, mid, high) kWh for a group. Group ranges come from how past group totals missed."""
    if level == "feeder":
        return v["p"][ix[0]].T
    mid = v["p"][ix, :, 1].sum(axis=0)
    lo, hi = B["spread"]["day_ahead" if v["lead"] <= 7 else "month_ahead"][level]
    return np.stack([mid * lo, mid, mid * hi])


def last_week(v, ix):
    """The same weekday's metered load, or None when too many of these feeders have no reading then:
    a total with feeders missing would look like a fall in demand."""
    b = v["base"][ix]
    has = ~np.isnan(b).any(axis=1)
    mid = v["p"][ix, :, 1].sum(axis=1)
    if mid.sum() <= 0 or mid[has].sum() < .97 * mid.sum():
        return None, None
    return b[has].sum(axis=0), mid[has].sum()


def summary(v, level, name, ix):
    lo, mid, hi = total(v, level, ix)
    base, matched = last_week(v, ix)
    return {"level": level, "name": name, "feeders": len(ix), "mwh": round(float(mid.sum()) / 1000, 2),
            "peak_mw": round(float(mid.max()) * 4 / 1000, 2), "peak_high_mw": round(float(hi.max()) * 4 / 1000, 2),
            "peak_time": clock(mid.argmax()),
            "change_pct": round(float(100 * (matched / base.sum() - 1)), 1) if base is not None and base.sum() > 0 else None,
            "alert_feeders": sum(bool(v["alerts"][i]) for i in ix)}


@app.get("/api/info")
def info(user: Annotated[str, Depends(login)]):
    return {"user": user, "metrics": B["metrics"], "mf_applied": bool((MF != 1).any()), "reasons": REASONS, "first_day": str(H.date(H.val_start).date()),
            "last_reading": str(H.date(H.last).date()), "last_day": str(H.date(H.last + fc.MAX_LEAD).date())}


@app.get("/api/day/{day}")
def day_view(day: date, level: Level = "network", name: str = ""):
    """One place on one day: its 96 blocks, the level below it, and the alerts inside it."""
    v = forecast_day(day_index(day))
    ix = members(level, name)
    lo, mid, hi = total(v, level, ix)
    out = {**summary(v, level, name, ix), "day": str(day), "known_until": str(H.date(v["known"]).date()), "lead": v["lead"],
           "festival": FESTIVALS.get(str(day)), "low": mw(lo), "mid": mw(mid), "high": mw(hi),
           "last_week": None if last_week(v, ix)[0] is None else mw(last_week(v, ix)[0]), "actual": None}
    if v["d"] <= H.last:
        a = H.raw[ix, v["d"]] * MF[ix, None]
        # A total with feeders missing is not a total, so those blocks stay blank.
        out["actual"] = [None if np.isnan(x) else round(float(x) * 4 / 1000, 3) for x in a.sum(axis=0)]
    order = ["network", "circle", "division", "substation", "feeder"]
    out["parents"] = [{"level": k, "name": str(H.info[k].iloc[ix[0]])} for k in order[1:order.index(level)]] if level != "network" else []
    out["children"] = []
    if level != "feeder":
        child = order[order.index(level) + 1]
        names = H.info[child].to_numpy()[ix]
        out["children"] = [summary(v, child, str(n), ix[names == n]) for n in np.unique(names)]
        for c in out["children"]:
            if c["level"] == "feeder":
                c["alerts"] = v["alerts"][members("feeder", c["name"])[0]]
        out["children"].sort(key=lambda c: -c["mwh"])
    else:
        out["reasons"] = [{**r, "kwh": round(r["kwh"] * MF[ix[0]], 1)} for r in fc.explain(v["model"], H, ix[0], v["d"], v["lead"])]
        out["average_mwh"] = round(float(np.nan_to_num(fc.mean(H.clean[ix, v["known"] - 27:v["known"] + 1], None))) * MF[ix[0]] * 96 / 1000, 3)
    out["alerts"] = [{"feeder": H.info["feeder"].iloc[i], "substation": H.info["substation"].iloc[i], **a}
                     for i in ix for a in v["alerts"][i]]
    return out


def latest(day):
    with db() as con:
        rows = con.execute("SELECT * FROM approvals WHERE id IN (SELECT MAX(id) FROM approvals WHERE day=? GROUP BY division)", (str(day),))
        return {r["division"]: dict(r) for r in rows}


@app.get("/api/schedule/{day}")
def schedule(day: date):
    v = forecast_day(day_index(day))
    done = latest(day)
    out = []
    for name in sorted(H.info["division"].unique()):
        s = summary(v, "division", name, members("division", name))
        a = done.get(name)
        if a:
            kwh = sum(json.loads(a.pop("kwh")))
            a = {**a, "reason": REASONS[a["reason"]], "mwh": round(kwh / 1000, 2)}
        out.append({**s, "approval": a})
    return {"day": str(day), "open": v["d"] > H.last, "divisions": out}


class Approval(BaseModel):
    division: str
    adjust_pct: float = Field(0, ge=-30, le=30, allow_inf_nan=False)
    reason: Literal[tuple(REASONS)] = "as_forecast"
    note: str = Field("", max_length=300)

    @model_validator(mode="after")
    def reason_for_change(self):
        if self.adjust_pct and self.reason == "as_forecast":
            raise ValueError("Give a reason for changing the forecast.")
        return self


@app.put("/api/schedule/{day}")
def approve(day: date, a: Approval, user: Annotated[str, Depends(planner)]):
    d = day_index(day)
    if d <= H.last:
        raise HTTPException(409, "This day has already been metered, so its schedule cannot be approved.")
    kwh = forecast_day(d)["p"][members("division", a.division), :, 1].sum(axis=0) * (1 + a.adjust_pct / 100)
    # The approved numbers are stored, so retraining the model later cannot change them.
    with db() as con, con:
        con.execute("INSERT INTO approvals(day,division,adjust_pct,reason,note,kwh,user) VALUES(?,?,?,?,?,?,?)",
                    (str(day), a.division, a.adjust_pct, a.reason, a.note.strip(), json.dumps(np.round(kwh.astype(float), 2).tolist()), user))
    return {"ok": True}


@app.get("/api/schedule/{day}/csv")
def schedule_csv(day: date):
    v = forecast_day(day_index(day))
    done = latest(day)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["day", "block", "from", "division", "status", "schedule_kwh", "schedule_mw"])
    for name in sorted(H.info["division"].unique()):
        a = done.get(name)
        kwh = json.loads(a["kwh"]) if a else v["p"][members("division", name), :, 1].sum(axis=0)
        for b, x in enumerate(kwh):
            w.writerow([day, b + 1, clock(b), name, "approved" if a else "not approved", round(float(x), 2), round(float(x) * 4 / 1000, 3)])
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="schedule_{day}.csv"'})


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")
