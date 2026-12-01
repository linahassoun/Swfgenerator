"""Batch runner: cloud-cover sources are tried once per station, satellite CFC is opt-in.

The batch script is loaded from legacy/scripts and run through main() with every
subprocess step replaced by a recorder, so no network or data is needed.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "legacy" / "scripts" / "run_batch_pipeline_v4_1.py"
CLOUD_SCRIPTS = ("04b", "04c", "04d", "04e", "04f")


def load_batch():
    spec = importlib.util.spec_from_file_location("batch_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Harness:
    """Runs main() with fake stages. Records (script prefix, station) and the hourly file used."""

    def __init__(self, tmp_path, monkeypatch, capsys):
        self.tmp_path, self.monkeypatch, self.capsys = tmp_path, monkeypatch, capsys
        self.calls = []                    # (prefix, station)
        self.hourly_used = {}              # (script prefix, station, gwl index) -> --hourly-obs value
        self.visual = set()                # stations with visual cloud observations
        self.sat_extract_ok = False        # does 04f succeed
        self.pool_runs = {}                # station -> list of --hourly-obs values passed to 05
        monkeypatch.chdir(tmp_path)
        (tmp_path / "ref.epw").write_text("epw")

    def _arg(self, cmd, flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def _record(self, cmd):
        prefix = Path(cmd[1]).name.split("_")[0]
        station = self._arg(cmd, "--station") or self._arg(cmd, "--station-id")
        self.calls.append((prefix, station))
        return prefix, station

    def install(self, batch):
        def fake_run(cmd, dry_run=False):
            prefix, _ = self._record(cmd)
            if prefix == "05":
                out = self._arg(cmd, "--output")             # .../hourly_future_candidates_<station>_...
                station = Path(out).name.split("_")[3]
                self.pool_runs.setdefault(station, []).append(self._arg(cmd, "--hourly-obs"))

        def fake_run_optional(cmd, dry_run=False):
            prefix, station = self._record(cmd)
            if prefix == "04b":
                return station in self.visual
            if prefix == "04f":
                return self.sat_extract_ok
            if prefix == "04d":                               # merge writes the cloud-enriched file
                out = Path(self._arg(cmd, "--output"))
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("x")
            return True

        self.monkeypatch.setattr(batch, "run", fake_run)
        self.monkeypatch.setattr(batch, "run_optional", fake_run_optional)
        self.monkeypatch.setattr(batch, "ensure_station_metadata",
                                 lambda station, dry_run=False: Path("station_metadata") / f"{station}.json")

    def run(self, *extra, stations="reh", gwls="gwl1.5,gwl2.0,gwl2.5"):
        batch = load_batch()
        self.install(batch)
        argv = ["run_batch_pipeline_v4_1.py", "--stations", stations, "--gwls", gwls,
                "--reference-epw", "ref.epw", *extra]
        self.monkeypatch.setattr(sys, "argv", argv)
        code = batch.main()
        self.out = self.capsys.readouterr().out
        return code

    def count(self, prefix, station=None):
        return sum(1 for p, s in self.calls if p == prefix and (station is None or s == station))


@pytest.fixture
def h(tmp_path, monkeypatch, capsys):
    return Harness(tmp_path, monkeypatch, capsys)


def test_station_without_cloud_data_is_tried_once_not_per_gwl(h):
    assert h.run() == 0
    assert h.count("04b") == 1                                   # visual lookup: once for 3 GWLs
    assert h.count("04e") == 0 and h.count("04f") == 0           # no satellite download
    assert h.pool_runs["reh"] == ["data_processed/hourly_obs/hourly_obs_reh_v4.csv"] * 3
    assert "satellite CFC not enabled" in h.out
    assert h.out.count("already found unavailable") == 2         # GWL 2 and 3


def test_satellite_is_tried_once_when_enabled_and_failing(h):
    assert h.run("--cloudcover-satellite") == 0
    assert (h.count("04b"), h.count("04e"), h.count("04f")) == (1, 1, 1)
    assert h.pool_runs["reh"] == ["data_processed/hourly_obs/hourly_obs_reh_v4.csv"] * 3


def test_satellite_success_uses_cloud_file(h):
    h.sat_extract_ok = True
    assert h.run("--cloudcover-satellite", "--skip-existing") == 0
    assert (h.count("04b"), h.count("04e"), h.count("04f"), h.count("04d")) == (1, 1, 1, 1)
    assert h.pool_runs["reh"] == ["data_processed/hourly_obs/hourly_obs_reh_v4_cloud.csv"] * 3


def test_visual_observations_still_work_by_default(h):
    h.visual = {"sma"}
    assert h.run("--skip-existing", stations="sma") == 0
    assert h.count("04b") == 1 and h.count("04c") == 1 and h.count("04d") == 1   # later GWLs reuse the file
    assert h.count("04e") == 0
    assert h.pool_runs["sma"] == ["data_processed/hourly_obs/hourly_obs_sma_v4_cloud.csv"] * 3
    assert "cloud-cover-enriched" in h.out


def test_failure_memory_is_per_station(h):
    h.visual = {"sma"}
    assert h.run("--skip-existing", stations="reh,sma") == 0
    assert h.count("04b", "reh") == 1 and h.count("04b", "sma") == 1
    assert h.pool_runs["reh"] == ["data_processed/hourly_obs/hourly_obs_reh_v4.csv"] * 3
    assert h.pool_runs["sma"] == ["data_processed/hourly_obs/hourly_obs_sma_v4_cloud.csv"] * 3


def test_skip_mode_runs_no_cloud_steps(h):
    assert h.run("--cloudcover-mode", "skip") == 0
    assert all(h.count(s) == 0 for s in CLOUD_SCRIPTS)
    assert h.pool_runs["reh"] == ["data_processed/hourly_obs/hourly_obs_reh_v4.csv"] * 3


def test_required_mode_fails_without_an_enabled_source(h):
    assert h.run("--cloudcover-mode", "required") == 1
    assert "satellite CFC not enabled" in h.out and "[FAILED] station=reh" in h.out
    assert "reh" not in h.pool_runs                              # stopped before the candidate pool


def test_required_mode_passes_with_visual_observations(h):
    h.visual = {"sma"}
    assert h.run("--cloudcover-mode", "required", "--skip-existing", stations="sma") == 0


def test_help_documents_the_flag(h, capsys):
    batch = load_batch()
    h.monkeypatch.setattr(sys, "argv", ["run_batch_pipeline_v4_1.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        batch.main()
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert "--cloudcover-satellite" in text and "27 GB" in text
