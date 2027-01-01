"""Tests for 07b heat-dimensions selectors (synthetic data; no network)."""
import importlib.util, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "legacy" / "scripts"
spec = importlib.util.spec_from_file_location("hd", SCRIPTS / "07b_select_xmy_heat_dimensions_v4_1.py")
hd = importlib.util.module_from_spec(spec); sys.path.insert(0, str(SCRIPTS)); spec.loader.exec_module(hd)


def make_daily(chains_years):
    """chains_years: {(chain, year): (tmean, tmin) arrays for 92 JJA days}; other months mild."""
    rows = []
    for (c, y), (tm, tn) in chains_years.items():
        for i, d in enumerate(pd.date_range(f"{y}-06-01", periods=92)):
            rows.append(dict(station_id="x", model_chain=c, ref_state="ref", target_state="gwl2.0", year=y,
                             month=d.month, day=d.day, tas_daily_mean=tm[i], tmax_daily=tm[i] + 5,
                             tmin_daily=tn[i], cdh_daily_sum=0.0))
    return pd.DataFrame(rows)


def base_arrays():
    return np.full(92, 20.0), np.full(92, 14.0)


def test_each_selector_and_ties():
    cy = {}
    for k, name in enumerate(["A", "B", "C", "D", "E"]):
        cy[(name, 2003)] = base_arrays()
    # A: longest hot run 10 d
    tm, tn = base_arrays(); tm[10:20] = 26; cy[("A", 2003)] = (tm, tn)
    # B: also 10 d (tie on primary), second run 5 d -> wins on secondary
    tm, tn = base_arrays(); tm[10:20] = 26; tm[40:45] = 26; cy[("B", 2003)] = (tm, tn)
    # C: 12 tropical nights in one run, hottest 3-night mean
    tm, tn = base_arrays(); tn[30:42] = 22; cy[("C", 2003)] = (tm, tn)
    # D: most hot days (scattered, 1-day) and highest 3-day Tmean
    tm, tn = base_arrays(); tm[::2] = 27; cy[("D", 2003)] = (tm, tn)
    M = hd.daily_metrics(make_daily(cy), 25.0, 3, [6, 7, 8])
    M["seasonal_wcdh"] = 0.0
    def top(p):
        metric, sec, *_ = hd.SELECTORS[p]
        r = hd.ordered(M, metric, sec).iloc[0]; return r.model_chain
    assert top("heatdims_persistence_hotspell") == "B"          # tie with A resolved by 2nd run
    assert top("heatdims_night_persistence") == "C"
    assert top("heatdims_hot_day_count") == "D"
    t = hd.tie_report(M, "persistence_hotspell", "hotspell_2nd")
    assert t["n_tied_on_primary"] >= 2 and t["resolved_by"] == "within-dimension secondary"
    assert M.loc[M.model_chain == "C", "tropical_night_count"].iloc[0] == 12


def test_tropical_night_count_and_tie():
    cy = {}
    # A: 12 tropical nights in one run; B: 12 in two runs -> wins the tie; C: fewer nights
    tm, tn = base_arrays(); tn[10:22] = 21; cy[("A", 2003)] = (tm, tn)
    tm, tn = base_arrays(); tn[10:16] = 21; tn[40:46] = 21; cy[("B", 2003)] = (tm, tn)
    tm, tn = base_arrays(); tn[10:21] = 21; cy[("C", 2003)] = (tm, tn)
    M = hd.daily_metrics(make_daily(cy), 25.0, 3, [6, 7, 8])
    metric, sec, *_ = hd.SELECTORS["heatdims_tropical_night_count"]
    top = hd.ordered(M, metric, sec).iloc[0]
    assert (top.model_chain, top.tropical_night_count, top.tropical_night_episodes) == ("B", 12, 2)
    assert hd.tie_report(M, metric, sec)["resolved_by"] == "within-dimension secondary"


def test_profile_lists_match_selectors():
    from swfgenerator.epw_ddy import HEATDIMS_PROFILES
    batch = (SCRIPTS / "run_batch_pipeline_v4_1.py").read_text(encoding="utf-8")
    assert set(HEATDIMS_PROFILES) == set(hd.SELECTORS)
    assert all(f'"{p}"' in batch for p in hd.SELECTORS)


def test_full_tie_resolved_by_name_then_year():
    cy = {}
    for c in ["Z", "A"]:
        for y in (2015, 2003):
            tm, tn = base_arrays(); tm[10:14] = 26; cy[(c, y)] = (tm, tn)
    M = hd.daily_metrics(make_daily(cy), 25.0, 3, [6, 7, 8])
    top = hd.ordered(M, "persistence_hotspell", "hotspell_2nd").iloc[0]
    assert (top.model_chain, top.source_year) == ("A", 2003)
    assert hd.tie_report(M, "persistence_hotspell", "hotspell_2nd")["resolved_by"] == "chain name / observed year order"


def test_no_tropical_nights_is_degenerate_not_crash():
    M = hd.daily_metrics(make_daily({("A", 2003): base_arrays()}), 25.0, 3, [6, 7, 8])
    assert M["night_persistence"].iloc[0] == 0 and M["hot_day_count"].iloc[0] == 0
