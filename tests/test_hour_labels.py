"""Hourly label harmonisation (MeteoSwiss interval change on 2018-01-01)."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "legacy" / "scripts"


def _load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name[:2] + "_mod", SCRIPTS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_values_from_2018_move():
    m = _load("04_parse_meteoswiss_hourly_v4.py")
    raw = pd.Series(pd.to_datetime(["2003-08-01 12:00", "2017-12-31 23:00", "2018-01-01 00:00",
                                    "2018-01-01 01:00", "2018-08-01 12:00"], utc=True))
    got = m.harmonize_hour_labels(raw).dt.strftime("%Y-%m-%d %H").tolist()
    assert got == ["2003-08-01 12", "2017-12-31 23", "2018-01-01 00", "2018-01-01 00", "2018-08-01 11"]


def test_no_gap_across_the_change():
    m = _load("04_parse_meteoswiss_hourly_v4.py")
    raw = pd.Series(pd.date_range("2017-12-30", "2018-01-03", freq="h", tz="UTC"))
    got = m.harmonize_hour_labels(raw).drop_duplicates(keep="last")
    assert (got.sort_values().diff().dropna() == pd.Timedelta(hours=1)).all()


def test_interval_centre():
    m = _load("08_complete_epw_fields_v4.py")
    assert (m.interval_centre_minutes(2003), m.interval_centre_minutes(2018)) == (10, 30)
