"""Sky cover, wind and infrared taken from the source year (scripts 04d, 08, 09)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "legacy" / "scripts"
FIELDS = ("dry_bulb_temperature,relative_humidity,global_horizontal_radiation,wind_speed,"
          "wind_direction,total_sky_cover,opaque_sky_cover,horizontal_infrared_radiation")


def _load(name, alias):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_percent_is_not_read_as_oktas():
    m = _load("04d_merge_cloudcover_to_hourly_obs_v4.py", "m04d")
    got = m.series_to_epw_tenths(pd.Series([0, 5, 8, 50, 100, np.nan]), "percent_0_100").tolist()
    assert got == [0, 0, 1, 5, 10, 99]
    assert m.series_to_epw_tenths(pd.Series([4.0, 8.0]), "oktas_0_8").tolist() == [5, 10]


def test_daily_values_stay_on_their_day_and_short_gaps_are_filled():
    m = _load("04d_merge_cloudcover_to_hourly_obs_v4.py", "m04d")
    cloud = pd.DataFrame({"datetime_local_std": ["2003-08-01 01:00", "2003-08-02 01:00", "2003-08-04 01:00"],
                          "cloudcover_raw": [0, 100, 50]})
    hours = pd.Series(pd.date_range("2003-08-01", periods=120, freq="h"))
    got = m.build_daily_cloud_series(cloud, hours)
    assert set(got[:24]) == {0} and set(got[24:48]) == {100} and set(got[48:72]) == {75}
    assert got[96:].isna().all()


def test_infrared_rises_with_temperature_humidity_and_cloud():
    m = _load("09_write_epw_v4.py", "m09")
    base = m.horizontal_infrared(16, 12, 0)
    assert base == pytest.approx(325, abs=2)
    assert m.horizontal_infrared(24, 16, 0) > base
    assert m.horizontal_infrared(16, 16, 0) > base
    assert m.horizontal_infrared(16, 12, 10) > base


def _files(tmp_path):
    t = pd.date_range("2001-01-01", periods=8760, freq="h")
    ghi = np.clip(700 * np.sin((t.hour.to_numpy() - 7) / 10 * np.pi), 0, None)
    head = ["LOCATION,X,ZH,CHE,TMYx,066600,47.38,8.57,1.0,556.0", "DESIGN CONDITIONS,1,x",
            "TYPICAL/EXTREME PERIODS,1,x", "GROUND TEMPERATURES,1,x", "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
            "COMMENTS 1,a", "COMMENTS 2,b", "DATA PERIODS,1,1,Data,Sunday,1/1,12/31"]
    rows = [f"2015,{x.month},{x.day},{x.hour + 1},0,?,10.0,5.0,71,95000,0,0,300,0,0,0,0,0,0,0,200,2.0,3,3,"
            "20,777,9,999999999,10,0.1,0,88,0.2,0,0" for x in t]
    (tmp_path / "ref.epw").write_text("\n".join(head + rows) + "\n")
    hourly = pd.DataFrame({"source_year": 2003, "month": t.month, "day": t.day, "hour": t.hour, "tas": 22.0,
                           "hurs": 60.0, "rsds": ghi, "sfcWind": 4.0, "windDir": 90.0,
                           "total_sky_cover_tenths": 8.0, "opaque_sky_cover_tenths": 8.0})
    hourly.loc[5, "sfcWind"] = np.nan
    hourly.loc[6, ["total_sky_cover_tenths", "opaque_sky_cover_tenths"]] = 99.0
    hourly.to_csv(tmp_path / "xmy.csv", index=False)
    (tmp_path / "meta.json").write_text(json.dumps(
        {"latitude": 47.38, "longitude": 8.57, "timezone": 1.0, "elevation": 556.0}))


def _run(tmp_path, *extra):
    subprocess.run([sys.executable, str(SCRIPTS / "08_complete_epw_fields_v4.py"), "--hourly-table", "xmy.csv",
                    "--station-metadata", "meta.json", "--output", "ready.csv"], cwd=tmp_path, check=True)
    subprocess.run([sys.executable, str(SCRIPTS / "09_write_epw_v4.py"), "--completed-hourly", "ready.csv",
                    "--reference-epw", "ref.epw", "--output-epw", "out.epw", *extra], cwd=tmp_path, check=True)
    lines = (tmp_path / "out.epw").read_text().splitlines()[8:]
    return pd.DataFrame([x.split(",") for x in lines])[[9, 12, 20, 21, 22, 23]].astype(float)


def test_epw_uses_source_year_values(tmp_path):
    _files(tmp_path)
    d = _run(tmp_path, "--morphed-fields", FIELDS)
    d.columns = ["pressure", "ir", "wd", "ws", "total", "opaque"]
    assert len(d) == 8760 and set(d["pressure"]) == {95000}
    ok = d.drop(index=[5, 6])
    assert set(ok["ws"]) == {4.0} and set(ok["wd"]) == {90.0} and set(ok["opaque"]) == {8.0}
    assert ok["ir"].min() > 380
    assert d.loc[5, "ws"] == 2.0 and d.loc[5, "wd"] == 200.0      # missing wind keeps the reference
    assert d.loc[6, "opaque"] == 3.0 and 340 < d.loc[6, "ir"] < ok["ir"].min()
    meta = json.loads((tmp_path / "out.epw.metadata.json").read_text())
    assert meta["validation"]["passed"] and meta["field_policy"]["wind_speed"] == "source_year"


def test_default_writer_still_inherits(tmp_path):
    _files(tmp_path)
    d = _run(tmp_path)
    assert set(d[12]) == {300.0} and set(d[21]) == {2.0} and set(d[23]) == {3.0}


def test_cloud_parser_uses_mean_cover_not_yes_no_flags():
    m = _load("04c_parse_cloudcover_observations_v4.py", "m04c")
    df = pd.DataFrame({"nto000d0": [0, 55, 100], "nto002d0": [1, 0, 0], "nto008d0": [0, 0, 1]})
    assert m.find_cloud_column(df) == "nto000d0"
    assert m.find_cloud_column(df[["nto008d0", "nto002d0", "nto000d0"]]) == "nto000d0"
    with pytest.raises(ValueError):
        m.find_cloud_column(df[["nto002d0", "nto008d0"]])
