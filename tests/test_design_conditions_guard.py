"""The design-conditions overwrite guard works per output prefix (station + GWL)."""
from pathlib import Path

import pytest

import swfgenerator.orchestrator as orch
from swfgenerator.config import Config, StationConfig

SUFFIXES = ("_design_conditions.json", ".ddy", "_validation.md")


def make_cfg(tmp_path: Path, gwls):
    station = StationConfig(code="tst", name="Test Station", latitude=47.0, longitude=8.0,
                            elevation_m=500.0, timezone_utc_offset=1.0)
    return Config(
        path=tmp_path / "cfg.yaml", station=station, ref_state="ref91-20", gwls=list(gwls),
        baseline_start_year=1991, baseline_end_year=2020, profiles=["seasonal_warm"],
        data_source_mode="api", cache_enabled=True, cache_dir=tmp_path / "cache",
        cache_refresh=False, output_root=tmp_path / "outputs", morphed_fields=[],
        require_reference_epw=True, db_bin_width_c=0.5, allow_reference_fallback=False,
        timestamp_semantics="hour_ending_local_standard_time",
    )


@pytest.fixture
def calls(monkeypatch):
    """Replace the subprocess call: record the GWL prefix and write the 09b outputs."""
    recorded = []

    def fake_run(cmd, *, dry_run):
        if dry_run:
            return
        prefix = cmd.argv[cmd.argv.index("--out-prefix") + 1]
        out = Path(cmd.argv[cmd.argv.index("--outdir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        for suffix in SUFFIXES:
            (out / f"{prefix}{suffix}").write_text("x")
        recorded.append(prefix)

    monkeypatch.setattr(orch, "_run", fake_run)
    monkeypatch.setattr(orch, "resolve_reference_ddy", lambda station: None)
    return recorded


GWLS = ["gwl1.5", "gwl2.0", "gwl2.5", "gwl3.0"]


def test_all_gwls_are_written_in_one_run(tmp_path, calls):
    orch.stage_design_conditions(make_cfg(tmp_path, GWLS), dry_run=False, force=False)
    assert calls == [f"tst_{g}" for g in GWLS]


def test_rerun_skips_finished_gwls_without_error(tmp_path, calls, capsys):
    cfg = make_cfg(tmp_path, GWLS)
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    calls.clear()
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    assert calls == []
    assert capsys.readouterr().out.count("[skip]") == 4


def test_only_missing_gwl_is_run(tmp_path, calls):
    cfg = make_cfg(tmp_path, GWLS)
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    calls.clear()
    (cfg.output_root / "design_conditions" / "tst_gwl2.0.ddy").unlink()
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    assert calls == ["tst_gwl2.0"]


def test_incomplete_output_is_regenerated(tmp_path, calls):
    cfg = make_cfg(tmp_path, ["gwl2.0"])
    out = cfg.output_root / "design_conditions"
    out.mkdir(parents=True)
    (out / "tst_gwl2.0_design_conditions.json").write_text("x")   # run stopped before the .ddy
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    assert calls == ["tst_gwl2.0"]


def test_force_regenerates_everything(tmp_path, calls):
    cfg = make_cfg(tmp_path, GWLS)
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    calls.clear()
    orch.stage_design_conditions(cfg, dry_run=False, force=True)
    assert calls == [f"tst_{g}" for g in GWLS]


def test_other_station_outputs_do_not_block(tmp_path, calls):
    cfg = make_cfg(tmp_path, ["gwl2.0"])
    out = cfg.output_root / "design_conditions"
    out.mkdir(parents=True)
    for suffix in SUFFIXES:
        (out / f"other_gwl2.0{suffix}").write_text("x")
    orch.stage_design_conditions(cfg, dry_run=False, force=False)
    assert calls == ["tst_gwl2.0"]
