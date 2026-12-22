"""Run: python -m pytest -q   (needs build/model_sample.pkl: python make_sample.py, then python train.py data/sample)"""
import os
import tempfile

os.environ["FEEDER_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["FEEDER_MODEL"] = os.path.join(os.path.dirname(__file__), "build", "model_sample.pkl")  # never the real data
os.environ["PLANNER_PASSWORD"], os.environ["VIEWER_PASSWORD"] = "test-planner", "test-viewer"

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as web
import forecast as fc
import train

http = TestClient(web.app)
PLANNER, VIEWER = ("planner", "test-planner"), ("viewer", "test-viewer")
START = pd.Timestamp("2026-01-05")
FUTURE = str(web.H.date(web.H.last + 2).date())


def toy(days=80, feeders=3):
    rng = np.random.default_rng(0)
    raw = (100 * (1 + np.arange(feeders))[:, None, None] * (1 + .3 * np.sin(np.arange(96) / 15)) * rng.normal(1, .02, (feeders, days, 96)))
    info = pd.DataFrame({"feeder": [f"SYN{i}" for i in range(feeders)], "substation": "S", "division": "D", "circle": "C"})
    return raw.astype("float32"), info


@pytest.mark.parametrize("lead", [1, 2, 7, 8, 14, 31])
def test_no_feature_or_baseline_sees_the_future(lead):
    raw, info = toy()
    changed = raw.copy()
    changed[:, 70 - lead + 1:] = 5  # rewrite everything after the last known day
    a, b = fc.build(info, START, 60, raw), fc.build(info, START, 60, changed)
    np.testing.assert_array_equal(fc.features(a, [0, 1], 70, lead)[0], fc.features(b, [0, 1], 70, lead)[0])
    np.testing.assert_array_equal(fc.baseline(a, [0, 1], 70, lead), fc.baseline(b, [0, 1], 70, lead))


def test_features_refuse_a_day_that_is_not_known_yet():
    raw, info = toy()
    with pytest.raises(ValueError):
        fc.features(fc.build(info, START, 60, raw), 0, 85, 2)


@pytest.mark.parametrize("lead,back", [(1, 7), (2, 7), (7, 7), (8, 14), (15, 21), (31, 35)])
def test_same_weekday_lag(lead, back):
    raw, info = toy()
    h = fc.build(info, START, 60, raw)
    X, scale = fc.features(h, 0, 75, lead)
    np.testing.assert_allclose(X[0, :, fc.FEATURES.index("same_day_1")] * scale[0], raw[0, 75 - back], rtol=1e-4)
    np.testing.assert_allclose(fc.baseline(h, 0, 75, lead)[0], raw[0, 75 - back])


def test_cleaning_flags():
    raw, _ = toy()
    raw[0, 50, 10], raw[0, 50, 11], raw[0, 50, 12], raw[0, 50, 13] = 0, np.nan, 5000, -3
    clean, flag = fc.clean_readings(raw)
    assert flag[0, 50, 10:14].tolist() == [fc.OUTAGE, fc.MISSING, fc.SPIKE, fc.SPIKE]
    assert np.isnan(clean[0, 50, 10:14]).all() and (flag != fc.OK).sum() == 4


def test_score_scale_matches_features():
    raw, info = toy()
    raw[1, 40:44] = np.nan
    h = fc.build(info, START, 60, raw)
    known = np.array([45, 60])
    want = np.stack([fc.features(h, np.arange(3), k + 2, 2)[1] for k in known], axis=1)
    got = train.scales(h, np.repeat(np.arange(3), 2), np.tile(known, 3)).reshape(3, 2)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_wape_by_hand():
    s = train.compare(np.array([10., 30.]), np.array([12., 28.]), {"b": np.array([20., 30.])}, np.array([True, True]))
    assert (s["model_wape_pct"], s["b"]["wape_pct"], s["model_mae_kwh"], s["b"]["improvement_pct"]) == (10, 25, 2, 60)


def test_official_baseline_is_28_days_back_with_weekly_fallback():
    raw, info = toy()
    raw[0, 40, :3] = np.nan
    h = fc.build(info, START, 60, raw)
    weekly = fc.baseline(h, 0, 68, 2)
    got = train.official_baseline(h, np.array([0]), np.array([68]), weekly)[0]
    np.testing.assert_array_equal(got[3:], raw[0, 40, 3:])
    np.testing.assert_array_equal(got[:3], raw[0, 61, :3])


def test_submission_check_catches_bad_files():
    import check_submission as cs
    test = pd.DataFrame({"METER_CODE": ["A", "A", "B"], "INTERVAL_END_TIME": pd.to_datetime(["2026-10-01 00:15", "2026-10-01 00:30", "2026-10-01 00:15"])})
    good = test.assign(pred_kwh_import=[1., 2., 3.])
    assert cs.problems(good, test) == []
    bad = pd.concat([good.iloc[:2], good.iloc[:1]]).assign(pred_kwh_import=[1., np.nan, -1.])
    assert cs.problems(bad, test) == ["1 duplicate keys", "1 test keys missing", "1 empty or non-finite values", "1 negative values"]


def frame(path, **cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_parquet(path)


def test_loader_reads_other_names_units_and_block_ends(tmp_path):
    t = pd.date_range("2026-01-05 00:15", periods=96 * 3, freq="15min")
    frame(tmp_path / "train/x/a.parquet", FDR_CODE="A", Interval_End_Time=t, KWH_IMP=np.arange(288.))
    frame(tmp_path / "reference/m.parquet", FDR_CODE=["A"], SS_NAME=["Sub"], MF=[10])
    schema = fc.read_schema()
    schema["columns"]["time"].append("Interval_End_Time")
    h = fc.load(tmp_path, {**schema, "multiply_by_mf": True})
    assert h.raw.shape == (1, 3, 96) and h.raw[0, 1, 0] == 960
    assert h.info["substation"][0] == "Sub" and h.info["division"][0] == "Not recorded"


def test_loader_says_which_columns_it_saw(tmp_path):
    frame(tmp_path / "train/a.parquet", mystery=[1])
    with pytest.raises(SystemExit, match="mystery"):
        fc.load(tmp_path)


def test_feeder_without_history_takes_the_median_of_its_kind():
    h = web.H
    lost = fc.History(**{**h.__dict__, "clean": h.clean.copy(), "seen": h.seen.copy()})
    lost.clean[0], lost.seen[0] = np.nan, -1
    f = np.arange(len(h.info))
    p = fc.predict(web.B["model"], lost, f, h.last + 2, 2)
    near = (h.info["mf"] == h.info["mf"][0]).to_numpy() & (f != 0)
    np.testing.assert_allclose(p[0], np.median(p[near], axis=0), rtol=1e-4)


def test_feeder_with_a_recent_gap_uses_its_own_older_readings():
    raw, info = toy(days=100)
    raw[1, 85:] = np.nan  # the last 15 days are missing, as in September
    h = fc.build(info, START, 60, raw)
    assert fc.own_lead(h, np.array([0, 1]), np.array([101, 101]), np.array([2, 2])).tolist() == [2, 17]
    raw[1, :] = np.nan
    h = fc.build(info, START, 60, raw)
    assert fc.own_lead(h, np.array([1]), np.array([101]), np.array([2])).tolist() == [2]  # nothing to fall back on


def test_day_view_adds_up_at_every_level():
    top = http.get(f"/api/day/{FUTURE}", auth=VIEWER).json()
    assert len(top["mid"]) == 96 and top["actual"] is None
    assert all(a <= b <= c for a, b, c in zip(top["low"], top["mid"], top["high"]))
    node = top
    while node["children"]:
        assert sum(c["mwh"] for c in node["children"]) == pytest.approx(node["mwh"], abs=.02 * len(node["children"]))
        c = node["children"][0]
        node = http.get(f"/api/day/{FUTURE}", params={"level": c["level"], "name": c["name"]}, auth=VIEWER).json()
    assert node["level"] == "feeder"
    gap = sum(r["kwh"] for r in node["reasons"]) / 1000
    assert gap == pytest.approx(node["mwh"] - node["average_mwh"], abs=.02)  # reasons explain the whole difference


def test_past_day_shows_metered_load_and_cannot_be_approved():
    past = str(web.H.date(web.H.val_start + 3).date())
    assert http.get(f"/api/day/{past}", params={"level": "feeder", "name": web.H.info["feeder"][0]}, auth=VIEWER).json()["actual"]
    r = http.put(f"/api/schedule/{past}", json={"division": web.H.info["division"][0]}, auth=PLANNER)
    assert r.status_code == 409


def test_logins_and_roles():
    body = {"division": web.H.info["division"][0]}
    for path in ("/", "/api/info", f"/api/day/{FUTURE}", f"/api/schedule/{FUTURE}/csv"):
        assert http.get(path).status_code == 401
    assert http.get("/api/info", auth=("planner", "wrong")).status_code == 401
    assert http.get("/api/info", auth=("nobody", "")).status_code == 401
    assert http.put(f"/api/schedule/{FUTURE}", json=body, auth=VIEWER).status_code == 403


def test_approval_needs_a_reason_and_reaches_the_csv():
    name = web.H.info["division"][0]
    url = f"/api/schedule/{FUTURE}"
    assert http.put(url, json={"division": name, "adjust_pct": 5}, auth=PLANNER).status_code == 422
    assert http.put(url, json={"division": name, "adjust_pct": 90, "reason": "event"}, auth=PLANNER).status_code == 422
    assert http.put(url, json={"division": "Nowhere"}, auth=PLANNER).status_code == 404
    assert http.put(url, json={"division": name}, auth=PLANNER).status_code == 200
    assert http.put(url, json={"division": name, "adjust_pct": 10, "reason": "event"}, auth=PLANNER).status_code == 200
    row = next(d for d in http.get(url, auth=VIEWER).json()["divisions"] if d["name"] == name)
    assert row["approval"]["mwh"] == pytest.approx(row["mwh"] * 1.1, abs=.02)
    lines = [x.split(",") for x in http.get(url + "/csv", auth=VIEWER).text.splitlines()[1:]]
    mine = [x for x in lines if x[3] == name]
    assert len(mine) == 96 and {x[4] for x in mine} == {"approved"}
    assert sum(float(x[5]) for x in mine) / 1000 == pytest.approx(row["approval"]["mwh"], abs=.02)
    assert "not approved" in {x[4] for x in lines}


def test_day_out_of_range():
    assert http.get("/api/day/2031-01-01", auth=VIEWER).status_code == 404
