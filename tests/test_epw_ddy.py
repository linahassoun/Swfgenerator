"""Per-EPW DDY modes (chain / single-year) built on the unchanged 09b script."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("psychrolib")

from swfgenerator import epw_ddy
from swfgenerator.config import Config, StationConfig
from swfgenerator.paths import legacy_scripts_dir

if not (legacy_scripts_dir() / "09b_compute_design_conditions.py").is_file():  # pragma: no cover
    pytest.skip("legacy 09b script missing", allow_module_level=True)

CODE, STATE, REF = "tst", "gwl2.0", "ref91-20"


def _cfg(root: Path) -> Config:
    st = StationConfig(code=CODE, name="Test Station", latitude=47.0, longitude=8.0,
                       elevation_m=555.6, timezone_utc_offset=1.0)
    return Config(path=root / "c.yaml", station=st, ref_state=REF, gwls=[STATE],
                  baseline_start_year=1991, baseline_end_year=2020,
                  profiles=["seasonal_warm"], data_source_mode="api", cache_enabled=False,
                  cache_dir=root / "cache", cache_refresh=False,
                  output_root=root / "outputs", morphed_fields=[],
                  require_reference_epw=True, db_bin_width_c=0.5,
                  allow_reference_fallback=True,
                  timestamp_semantics="hour_ending_local_standard_time")


def _year_frame(year: int, chain: str, rng, offset: float) -> pd.DataFrame:
    idx = pd.date_range("2001-01-01", periods=8760, freq="h")
    doy = idx.dayofyear.to_numpy()
    tas = (9 + offset - 11 * np.cos(2 * np.pi * (doy - 15) / 365)
           + 5 * np.sin(2 * np.pi * (idx.hour.to_numpy() - 9) / 24)
           + rng.normal(0, 2, len(idx)))
    return pd.DataFrame({
        "model_chain": chain, "year": year, "month": idx.month, "day": idx.day,
        "hour": idx.hour, "tas_future": tas,
        "hurs_future": np.clip(70 + rng.normal(0, 12, len(idx)), 20, 100),
        "pres_future": 94800.0, "sfcWind_future": 3.0, "windDir_future": 200.0,
        "rsds_future": 200.0})


def _write_epw(path: Path, df: pd.DataFrame) -> None:
    head = ["LOCATION,Test,ZH,CHE,x,1,47.0,8.0,1.0,555.6", "DESIGN CONDITIONS,0",
            "TYPICAL/EXTREME PERIODS,0", "GROUND TEMPERATURES,0", "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
            "COMMENTS 1,t", "COMMENTS 2,t", "DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31"]
    rows = []
    for _, r in df.iterrows():
        f = ["0"] * 35
        f[0], f[1], f[2], f[3], f[4] = "2001", str(r.month), str(r.day), str(r.hour + 1), "60"
        f[6], f[7] = f"{r.tas_future:.1f}", f"{r.tas_future - 3:.1f}"
        f[8], f[9] = f"{r.hurs_future:.0f}", "94800"
        f[13], f[20], f[21] = "200", "200", "3.0"
        rows.append(",".join(f))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    rng = np.random.default_rng(1)
    pool = pd.concat([_year_frame(2000 + y, c, rng, off)
                      for c, off in (("A-chain", 0.0), ("B-chain", 2.0)) for y in range(9)])
    pdir = root / "data_processed" / "hourly_future_candidates"
    pdir.mkdir(parents=True)
    pool.to_csv(pdir / f"hourly_future_candidates_{CODE}_{REF}_to_{STATE}_v4.csv", index=False)
    xdir = root / "data_processed" / "xmy"
    xdir.mkdir(parents=True)
    ydf = _year_frame(2004, "B-chain", rng, 2.0)
    pd.DataFrame({"source_model_chain": "B-chain", "source_year": 2004,
                  "month": ydf.month}).to_csv(
        xdir / f"xmy_seasonal_warm_{CODE}_{REF}_to_{STATE}_v4.csv", index=False)
    for prof in ("fry", "seasonal_warm"):
        _write_epw(root / "outputs" / "epw" / f"{prof}_{CODE}_{REF}_to_{STATE}.epw", ydf)
    return root


@pytest.fixture()
def cfg(project, monkeypatch):
    monkeypatch.setattr(epw_ddy, "project_root", lambda: project)
    return _cfg(project)


def test_single_year_epw_reader(project):
    df = epw_ddy.read_epw_hourly(project / "outputs" / "epw" / f"fry_{CODE}_{REF}_to_{STATE}.epw")
    assert len(df) == 8760 and df["hour"].min() == 0 and df["hour"].max() == 23
    assert set(df["chain"]) == {epw_ddy.SINGLE_YEAR_LABEL}


def test_reader_rejects_short_epw(tmp_path):
    p = tmp_path / "x.epw"
    p.write_text("DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31\n1,1,1,1,60\n")
    with pytest.raises(epw_ddy.EpwDdyError):
        epw_ddy.read_epw_hourly(p)


def test_chain_mode_matches_direct_09b_and_skips_fry(cfg, project, tmp_path):
    results = epw_ddy.stage_per_epw_ddy(cfg, modes=["chain"], dry_run=False, force=False)
    by = {r.epw: r for r in results}
    fry, xmy = by[f"fry_{CODE}_{REF}_to_{STATE}"], by[f"seasonal_warm_{CODE}_{REF}_to_{STATE}"]
    assert fry.status == "skipped" and "chain" in fry.note
    assert xmy.status == "written"
    ddy = xmy.ddy.read_text()
    assert ddy.startswith("! MULTI-YEAR design-day file") and "B-chain" in ddy.splitlines()[0] + ddy
    meta = json.loads((xmy.ddy.parent / f"{xmy.epw}_per_epw_ddy.json").read_text())
    assert meta["chains"] == ["B-chain"] and meta["n_years"] == 9

    # Same numbers as running the validated 09b directly on that chain's pool.
    pool = pd.read_csv(project / "data_processed" / "hourly_future_candidates" /
                       f"hourly_future_candidates_{CODE}_{REF}_to_{STATE}_v4.csv")
    sub = tmp_path / "b.csv"
    pool[pool["model_chain"] == "B-chain"].to_csv(sub, index=False)
    subprocess.run([sys.executable, str(legacy_scripts_dir() / "09b_compute_design_conditions.py"),
                    "--mode", "future", "--input", str(sub), "--station", "Test.Station",
                    "--elevation", "555.6", "--outdir", str(tmp_path), "--out-prefix", "direct",
                    "--allow-reference-fallback"], check=True, capture_output=True)
    ours = json.loads((xmy.ddy.parent / f"{xmy.epw}_design_conditions.json").read_text())
    ref = json.loads((tmp_path / "direct_design_conditions.json").read_text())
    assert ours["design_conditions"] == ref["design_conditions"]
    assert ours["design_conditions"]["extremes"]["return_periods"] is not None


def test_single_year_mode_is_labelled_and_has_no_return_periods(cfg):
    results = epw_ddy.stage_per_epw_ddy(cfg, modes=["single-year"], dry_run=False, force=False)
    assert [r.status for r in results] == ["written", "written"]    # FRY and XMY
    for r in results:
        assert r.ddy.read_text().startswith("! SINGLE-YEAR, APPROXIMATE")
        payload = json.loads((r.ddy.parent / f"{r.epw}_design_conditions.json").read_text())
        dc = payload["design_conditions"]
        assert dc["n_years_per_chain"] == 1 and dc["extremes"]["return_periods"] is None
        csv = (r.ddy.parent / f"{r.epw}_design_conditions.csv").read_text()
        assert "T_max_" not in csv and "T_min_" not in csv and "DB_99.6" in csv
        assert (r.ddy.parent / f"{r.epw}_per_epw_ddy.json").is_file()


def test_gwl_ddy_location_untouched_and_existing_not_overwritten(cfg, project):
    epw_ddy.stage_per_epw_ddy(cfg, modes=["single-year"], dry_run=False, force=False)
    gwl_ddy = project / "outputs" / "design_conditions" / f"{CODE}_{STATE}.ddy"
    assert not gwl_ddy.exists()                      # stage never writes the GWL DDY
    again = epw_ddy.stage_per_epw_ddy(cfg, modes=["single-year"], dry_run=False, force=False)
    assert all(r.status == "skipped" and "exists" in r.note for r in again)


def test_unknown_mode_and_missing_epw(cfg):
    with pytest.raises(epw_ddy.EpwDdyError):
        epw_ddy.stage_per_epw_ddy(cfg, modes=["bogus"], dry_run=False, force=False)
    cfg.profiles = ["peak_event"]
    res = epw_ddy.stage_per_epw_ddy(cfg, modes=["single-year"], dry_run=True, force=False)
    assert any("EPW not found" in r.note for r in res)


def test_cli_surface():
    from swfgenerator.cli import build_parser
    a = build_parser().parse_args(["per-epw-ddy", "--config", "x.yaml", "--mode", "chain", "--gwl", "2.0"])
    assert a.mode == "chain" and a.gwl == ["2.0"]
    b = build_parser().parse_args(["station", "sma", "--per-epw-ddy", "both"])
    assert b.per_epw_ddy == "both"
    assert build_parser().parse_args(["station", "sma"]).per_epw_ddy is None   # off by default
