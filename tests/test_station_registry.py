"""Station registry and the `swfgenerator station` command."""
import json
import zipfile
from pathlib import Path

import pytest

from swfgenerator import cli, registry as reg
from swfgenerator.orchestrator import OrchestratorError

DDY_TEMPLATE = (
    "Site:Location,\r\n"
    "  {name},      !- Name\r\n"
    "  {lat},      !- Latitude {{N+ S-}}\r\n"
    "  {lon},      !- Longitude {{E+ W-}}\r\n"
    "  1.0,      !- Time Zone Relative to GMT {{GMT+/-}}\r\n"
    "  {elev};      !- Elevation {{m}}\r\n"
)
REH_STEM = "CHE_ZH_Zurich.Affoltern.066640_TMYx.2011-2025"
SMA_STEM = "CHE_ZH_Zurich.Fluntern.066600_TMYx.2011-2025"
VAD_STEM = "LIE_VA_Vaduz.069900_TMYx.2011-2025"


def write_reference(root: Path, folder: str, stem: str, lat, lon, elev, epw=b"EPW-DATA"):
    d = root / "data" / "reference" / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.ddy").write_bytes(
        DDY_TEMPLATE.format(name=stem, lat=lat, lon=lon, elev=elev).encode())
    (d / f"{stem}.epw").write_bytes(epw)


CATALOG = {"stations": [
    {"code": "reh", "name": "Zürich / Affoltern (REH)", "latitude": 47.428, "longitude": 8.518},
    {"code": "sma", "name": "Zürich / Fluntern (SMA)", "latitude": 47.378, "longitude": 8.566},
    {"code": "vad", "name": "Vaduz (VAD)", "latitude": 47.127, "longitude": 9.518},
    {"code": "xyz", "name": "No Files (XYZ)", "latitude": 46.0, "longitude": 8.0},
]}
ELIGIBILITY = [
    {"code": "reh", "eligible": "True", "stage": "eligible"},
    {"code": "sma", "eligible": "True", "stage": "eligible"},
    {"code": "vad", "eligible": "True", "stage": "eligible"},
    {"code": "xyz", "eligible": "True", "stage": "eligible"},
    {"code": "hoe", "eligible": "False", "stage": "baseline_span",
     "flagged_variables": "tas,hurs,rsds,sfcWind"},
    {"code": "nablau", "eligible": "False", "stage": "smn_inventory",
     "missing_hourly": "tas,hurs,rsds,sfcWind"},
    {"code": "abe", "eligible": "False", "stage": "ch2025_variables"},
]
URLS = {f"{s}.zip": f"https://example.org/{s}.zip" for s in (REH_STEM, SMA_STEM, VAD_STEM)}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temporary project root with reference files, a built registry, and project_root patched."""
    write_reference(tmp_path, "reh", REH_STEM, 47.43, 8.52, 444.4)
    write_reference(tmp_path, "zurich", SMA_STEM, 47.38, 8.57, 557.6)
    write_reference(tmp_path, "vad", VAD_STEM, 47.13, 9.52, 458.5)
    data, warnings = reg.build_registry(
        catalog=CATALOG, eligibility_rows=ELIGIBILITY,
        reference_root=tmp_path / "data" / "reference", zip_urls=URLS)
    path = tmp_path / "data" / "stations_registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(reg, "project_root", lambda: tmp_path)
    return tmp_path, data, warnings


# ---------------------------------------------------------------- helpers

def test_read_ddy_location(tmp_path):
    write_reference(tmp_path, "a", "S", 47.43, 8.52, 444.4)
    assert reg.read_ddy_location(tmp_path / "data/reference/a/S.ddy") == (47.43, 8.52, 444.4)


def test_read_ddy_location_rejects_garbage(tmp_path):
    p = tmp_path / "x.ddy"
    p.write_text("nothing here")
    with pytest.raises(reg.RegistryError):
        reg.read_ddy_location(p)


def test_ascii_name():
    assert reg.ascii_name("Zürich / Affoltern (REH)") == "Zurich Affoltern (REH)"
    assert reg.ascii_name("Genève / Cointrin (GVE)") == "Geneve Cointrin (GVE)"


def test_sha256_newline_normalisation(tmp_path):
    lf, crlf = tmp_path / "lf.ddy", tmp_path / "crlf.ddy"
    lf.write_bytes(b"a\nb\n")
    crlf.write_bytes(b"a\r\nb\r\n")
    assert reg.sha256_file(lf) != reg.sha256_file(crlf)
    assert reg.sha256_file(lf, normalize_newlines=True) == reg.sha256_file(crlf, normalize_newlines=True)


def test_parse_zip_links_resolves_relative_urls():
    page = ('<a href="GR_Graubunden/CHE_GR_Davos.067840_TMYx.2011-2025.zip">x</a>'
            '<a href="CHE_BE_Bern%20Zoll.066310_TMYx.zip">y</a><a href="other.html">z</a>')
    links = reg.parse_zip_links(page, "https://climate.onebuilding.org/A/CHE/index.html")
    assert links["CHE_GR_Davos.067840_TMYx.2011-2025.zip"] == \
        "https://climate.onebuilding.org/A/CHE/GR_Graubunden/CHE_GR_Davos.067840_TMYx.2011-2025.zip"
    assert "CHE_BE_Bern Zoll.066310_TMYx.zip" in links and len(links) == 2


# ---------------------------------------------------------------- builder / loader

def test_build_registry_contents(project):
    _, data, warnings = project
    by_code = {s["code"]: s for s in data["stations"]}
    assert sorted(by_code) == ["reh", "sma", "vad"]
    assert warnings and "xyz" in warnings[0]                   # no reference files for xyz
    reh = by_code["reh"]
    assert reh["wmo"] == "066640" and reh["elevation_m"] == 444.4 and reh["reference_dir"] == "reh"
    assert reh["reference_url"] == URLS[f"{REH_STEM}.zip"] and reh["name"] == "Zürich / Affoltern (REH)"
    sma = by_code["sma"]
    assert sma["reference_dir"] == "zurich" and sma["elevation_m"] == 555.6   # alias + thesis elevation
    assert data["excluded"]["hoe"].startswith("hourly series do not span 1991-2020")
    assert "tas, hurs, rsds, sfcWind" in data["excluded"]["hoe"]
    assert "SMN inventory" in data["excluded"]["nablau"]
    assert "xyz" in data["excluded"] and "abe" not in data["excluded"]


def test_missing_url_is_reported(project):
    root, _, _ = project
    _, warnings = reg.build_registry(
        catalog=CATALOG, eligibility_rows=ELIGIBILITY[:1],
        reference_root=root / "data" / "reference", zip_urls={})
    assert any("no download URL" in w for w in warnings)


def test_registry_round_trip_and_lookup(project):
    reh = reg.load_registry().get("REH")                      # case-insensitive
    assert reh.code == "reh" and reh.ascii_name == "Zurich Affoltern (REH)" and reh.country == "CHE"
    assert reg.load_registry().get("vad").country == "LIE"
    assert reg.load_registry().baseline == (1991, 2020)


def test_unknown_station_suggests_close_matches(project):
    with pytest.raises(reg.RegistryError, match="Close matches: reh"):
        reg.load_registry().get("rey")


def test_excluded_station_explains_why(project):
    with pytest.raises(reg.RegistryError, match="do not span 1991-2020"):
        reg.load_registry().get("hoe")


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(schema_version=99), "schema_version"),
    (lambda d: d["stations"][0].update(wmo="66640"), "6 digits"),
    (lambda d: d["stations"][0].update(epw_sha256="abc"), "SHA-256"),
    (lambda d: d["stations"][0].update(code="REH"), "lower case"),
    (lambda d: d["stations"].append(dict(d["stations"][0])), "twice"),
    (lambda d: d["stations"][0].pop("name"), "missing name"),
])
def test_load_rejects_invalid_registry(project, mutate, message):
    root, data, _ = project
    mutate(data)
    bad = root / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(reg.RegistryError, match=message):
        reg.load_registry(bad)


def test_load_missing_file(tmp_path):
    with pytest.raises(reg.RegistryError, match="not found"):
        reg.load_registry(tmp_path / "none.json")


# ---------------------------------------------------------------- reference files

def make_zip(path: Path, stem: str, epw=b"EPW-DATA", extra=True):
    ddy = DDY_TEMPLATE.format(name=stem, lat=47.43, lon=8.52, elev=444.4).encode()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{stem}/{stem}.epw", epw)              # inside a sub-folder
        zf.writestr(f"{stem}.ddy", ddy)
        if extra:
            zf.writestr(f"{stem}.stat", "not needed")
            zf.writestr("../evil.epw", "zip-slip attempt")


def test_download_extracts_only_reference_files(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    epw, ddy = reg.reference_paths(entry)
    epw.unlink()
    ddy.unlink()
    zip_src = root / "src.zip"
    make_zip(zip_src, REH_STEM)
    calls = []
    out = reg.ensure_reference_files(
        entry, download=lambda url, dest: (calls.append(url), dest.write_bytes(zip_src.read_bytes())),
        log=lambda m: None)
    assert out == (epw, ddy) and calls == [entry.reference_url]
    assert sorted(p.name for p in epw.parent.iterdir()) == sorted([epw.name, ddy.name])   # no .stat, no .part
    assert not (root / "evil.epw").exists() and not (root.parent / "evil.epw").exists()


def test_existing_files_are_not_downloaded_or_overwritten(project):
    entry = reg.load_registry().get("reh")
    epw, ddy = reg.reference_paths(entry)
    ddy.write_bytes(ddy.read_bytes().replace(b"\r\n", b"\n"))   # LF checkout of the same DDY
    before = ddy.read_bytes()

    def boom(url, dest):
        raise AssertionError("must not download")

    reg.ensure_reference_files(entry, download=boom, log=lambda m: None)
    assert ddy.read_bytes() == before                           # hash accepted despite LF/CRLF


def test_only_missing_file_is_replaced(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    epw, ddy = reg.reference_paths(entry)
    epw.unlink()
    ddy_before = ddy.read_bytes()
    zip_src = root / "src.zip"
    make_zip(zip_src, REH_STEM)
    reg.ensure_reference_files(entry, download=lambda u, d: d.write_bytes(zip_src.read_bytes()),
                               log=lambda m: None)
    assert epw.is_file() and ddy.read_bytes() == ddy_before


def test_hash_mismatch_is_an_error(project):
    entry = reg.load_registry().get("reh")
    epw, _ = reg.reference_paths(entry)
    epw.write_bytes(b"tampered")
    with pytest.raises(reg.RegistryError, match="does not match the registry hash"):
        reg.ensure_reference_files(entry, log=lambda m: None)
    reg.ensure_reference_files(entry, verify=False, log=lambda m: None)   # --no-verify


def test_download_with_wrong_content_is_an_error(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    epw, _ = reg.reference_paths(entry)
    epw.unlink()
    zip_src = root / "src.zip"
    make_zip(zip_src, REH_STEM, epw=b"different upstream file")
    with pytest.raises(reg.RegistryError, match="does not match the registry hash"):
        reg.ensure_reference_files(entry, download=lambda u, d: d.write_bytes(zip_src.read_bytes()),
                                   log=lambda m: None)


def test_archive_without_the_files_is_an_error(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    reg.reference_paths(entry)[0].unlink()
    zip_src = root / "src.zip"
    with zipfile.ZipFile(zip_src, "w") as zf:
        zf.writestr("readme.txt", "nothing useful")
    with pytest.raises(reg.RegistryError, match="not found in the downloaded archive"):
        reg.ensure_reference_files(entry, download=lambda u, d: d.write_bytes(zip_src.read_bytes()),
                                   log=lambda m: None)


def test_dry_run_never_downloads(project):
    entry = reg.load_registry().get("reh")
    reg.reference_paths(entry)[0].unlink()
    lines = []

    def boom(url, dest):
        raise AssertionError("must not download")

    reg.ensure_reference_files(entry, download=boom, dry_run=True, log=lines.append)
    assert lines and lines[0].startswith("[would download]")


def test_missing_files_without_url_is_an_error(project):
    root, data, _ = project
    data["stations"][0]["reference_url"] = None
    p = root / "nourl.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    entry = reg.load_registry(p).get("reh")
    reg.reference_paths(entry)[0].unlink()
    with pytest.raises(reg.RegistryError, match="no download URL"):
        reg.ensure_reference_files(entry, log=lambda m: None)


# ---------------------------------------------------------------- metadata

def test_metadata_written_with_real_elevation_and_wmo(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    path = reg.ensure_station_metadata(entry, log=lambda m: None)
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert path == root / "station_metadata" / "reh.json"
    assert meta["elevation"] == 444.4 and meta["wmo"] == "066640" and meta["country"] == "CHE"
    assert meta["city"] == "Zürich / Affoltern (REH)" and meta["timezone"] == 1.0
    # the keys the legacy batch writes itself
    assert {"city", "state", "country", "source", "wmo", "latitude", "longitude", "timezone",
            "elevation", "comments_1"} <= set(meta)


def test_existing_matching_metadata_is_left_alone(project):
    entry = reg.load_registry().get("reh")
    path = reg.ensure_station_metadata(entry, log=lambda m: None)
    mtime = path.stat().st_mtime_ns
    lines = []
    reg.ensure_station_metadata(entry, log=lines.append)
    assert path.stat().st_mtime_ns == mtime and lines == []


def test_stale_metadata_is_reported_not_overwritten(project):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    path = root / "station_metadata" / "reh.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"elevation": 0.0, "wmo": ""}), encoding="utf-8")   # legacy auto-file
    lines = []
    reg.ensure_station_metadata(entry, log=lines.append)
    assert json.loads(path.read_text())["elevation"] == 0.0
    assert "differs from the registry" in lines[0] and "--refresh-metadata" in lines[0]
    reg.ensure_station_metadata(entry, refresh=True, log=lambda m: None)
    assert json.loads(path.read_text(encoding="utf-8"))["elevation"] == 444.4


def test_metadata_dry_run_writes_nothing(project):
    root, _, _ = project
    reg.ensure_station_metadata(reg.load_registry().get("reh"), dry_run=True, log=lambda m: None)
    assert not (root / "station_metadata").exists()


# ---------------------------------------------------------------- config / outputs

def test_config_for_station(project):
    root, _, _ = project
    cfg = reg.config_for_station(reg.load_registry().get("reh"), ["gwl2.0"])
    assert cfg.station.code == "reh" and cfg.station.name == "Zurich Affoltern (REH)"
    assert cfg.station.elevation_m == 444.4 and cfg.station.source_ids == {"wmo": "066640", "meteoswiss": "reh"}
    assert cfg.station.reference_epw == root / "data/reference/reh" / f"{REH_STEM}.epw"
    assert cfg.station.reference_ddy == root / "data/reference/reh" / f"{REH_STEM}.ddy"
    assert cfg.gwls == ["gwl2.0"] and cfg.ref_state == "ref91-20"
    assert (cfg.baseline_start_year, cfg.baseline_end_year) == (1991, 2020)
    assert cfg.output_root == root / "outputs" and cfg.cache_dir == root / "cache"
    assert cfg.require_reference_epw and not cfg.allow_reference_fallback
    assert cfg.profiles == ["seasonal_warm", "peak_event", "sustained_heat", "nocturnal_heat"]


def test_expected_outputs_use_legacy_names(project):
    root, _, _ = project
    cfg = reg.config_for_station(reg.load_registry().get("reh"), ["gwl1.5", "2.0"])
    names = [str(p.relative_to(root)).replace("\\", "/") for p in reg.expected_outputs(cfg)]
    assert len(names) == 2 * (5 + 2)
    assert "outputs/epw/fry_reh_ref91-20_to_gwl1.5.epw" in names
    assert "outputs/epw/nocturnal_heat_reh_ref91-20_to_gwl2.0.epw" in names
    assert "outputs/design_conditions/reh_gwl1.5.ddy" in names
    assert "outputs/run_reh_gwl2.0/run_summary.json" in names


def test_sma_uses_its_alias_folder(project):
    root, _, _ = project
    epw, ddy = reg.reference_paths(reg.load_registry().get("sma"))
    assert epw.parent == root / "data/reference/zurich"


# ======================================================================
# `swfgenerator station`
# ======================================================================



@pytest.fixture
def full_calls(monkeypatch):
    """Replace the real workflow with a recorder that can also create the expected files."""
    calls = {"cfg": None, "dry_run": None, "force": None, "create": True}

    def fake_full(cfg, *, dry_run, force):
        calls.update(cfg=cfg, dry_run=dry_run, force=force)
        if calls["create"] and not dry_run:
            for p in reg.expected_outputs(cfg):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x")

    monkeypatch.setitem(cli.STAGES, "full", fake_full)
    return calls


def test_parser_accepts_station_command():
    args = cli.build_parser().parse_args(["station", "reh", "--gwl", "2.0", "--dry-run", "--force"])
    assert (args.command, args.target, args.gwl, args.dry_run, args.force) == \
        ("station", "reh", ["2.0"], True, True)


def test_station_list(project, capsys):
    assert cli.main(["station", "list"]) == 0
    out = capsys.readouterr().out
    assert "reh" in out and "066640" in out and "444.4" in out and "local" in out
    assert "3 stations." in out and "hoe" in out and "do not span" in out


def test_unknown_station_exits_2(project, capsys):
    assert cli.main(["station", "rey"]) == 2
    assert "Close matches: reh" in capsys.readouterr().err


def test_excluded_station_exits_2(project, capsys):
    assert cli.main(["station", "hoe"]) == 2
    assert "not supported" in capsys.readouterr().err


def test_missing_registry_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reg, "project_root", lambda: tmp_path)
    assert cli.main(["station", "reh"]) == 2
    assert "registry not found" in capsys.readouterr().err


def test_invalid_gwl_exits_2(project, full_calls, capsys):
    assert cli.main(["station", "reh", "--gwl", "abc"]) == 2
    assert full_calls["cfg"] is None


def test_successful_run(project, full_calls, capsys):
    root, _, _ = project
    assert cli.main(["station", "reh"]) == 0
    cfg = full_calls["cfg"]
    assert cfg.gwls == ["gwl1.5", "gwl2.0", "gwl2.5", "gwl3.0"] and cfg.station.code == "reh"
    assert full_calls["dry_run"] is False and full_calls["force"] is False
    assert "28 of 28 expected files present" in capsys.readouterr().out
    assert json.loads((root / "station_metadata" / "reh.json").read_text(encoding="utf-8"))["elevation"] == 444.4


def test_gwl_selection_and_force(project, full_calls, capsys):
    assert cli.main(["station", "reh", "--gwl", "gwl2.0", "--gwl", "3.0", "--overwrite"]) == 0
    assert full_calls["cfg"].gwls == ["gwl2.0", "gwl3.0"] and full_calls["force"] is True
    assert "14 of 14" in capsys.readouterr().out


def test_missing_outputs_give_exit_1_and_are_listed(project, full_calls, capsys):
    full_calls["create"] = False
    assert cli.main(["station", "reh", "--gwl", "gwl2.0"]) == 1
    out = capsys.readouterr().out
    assert "0 of 7 expected files present" in out and "run_summary.json" in out


def test_workflow_failure_exits_1_but_still_reports(project, monkeypatch, capsys):
    def failing(cfg, *, dry_run, force):
        raise OrchestratorError("Stage failed (exit 1): boom")

    monkeypatch.setitem(cli.STAGES, "full", failing)
    assert cli.main(["station", "reh", "--gwl", "gwl2.0"]) == 1
    captured = capsys.readouterr()
    assert "boom" in captured.err and "missing:" in captured.out


def test_dry_run_writes_nothing_and_does_not_check_outputs(project, full_calls, capsys):
    root, _, _ = project
    assert cli.main(["station", "reh", "--dry-run"]) == 0
    assert full_calls["dry_run"] is True
    assert not (root / "station_metadata").exists() and "expected files" not in capsys.readouterr().out


def test_reference_files_are_downloaded_when_missing(project, full_calls, monkeypatch, capsys):
    root, _, _ = project
    entry = reg.load_registry().get("reh")
    epw, ddy = reg.reference_paths(entry)
    epw.unlink()
    ddy.unlink()
    src = root / "src.zip"
    make_zip(src, REH_STEM)
    monkeypatch.setattr(reg, "_download", lambda url, dest: dest.write_bytes(src.read_bytes()))
    assert cli.main(["station", "reh", "--gwl", "gwl2.0"]) == 0
    assert epw.is_file() and ddy.is_file()
    assert "[download]" in capsys.readouterr().out


def test_hash_mismatch_exits_2_and_no_run(project, full_calls, capsys):
    reg.reference_paths(reg.load_registry().get("reh"))[0].write_bytes(b"tampered")
    assert cli.main(["station", "reh"]) == 2
    assert "registry hash" in capsys.readouterr().err and full_calls["cfg"] is None
    assert cli.main(["station", "reh", "--no-verify"]) == 0


# ======================================================================
# registry builder CLI
# ======================================================================

def test_build_cli_end_to_end(project, capsys):
    root, _, _ = project
    cat = root / "catalog.json"
    cat.write_text(json.dumps(CATALOG), encoding="utf-8")
    elig = root / "eligibility.csv"
    elig.write_text(
        "code,eligible,stage,missing_hourly,flagged_variables\n"
        "reh,True,eligible,,\nsma,True,eligible,,\nvad,True,eligible,,\n"
        "hoe,False,baseline_span,,\"tas,hurs\"\n", encoding="utf-8-sig")
    index = root / "index.html"                         # file:// index with relative links
    index.write_text(f'<a href="ZH/{REH_STEM}.zip">a</a><a href="ZH/{SMA_STEM}.zip">b</a>')
    out = root / "built.json"
    base = ["build", "--catalog", str(cat), "--eligibility", str(elig), "--index-url", index.as_uri(),
            "--output", str(out)]

    assert reg.main(base) == 1                          # Vaduz has no URL yet
    assert not out.exists() and "no download URL" in capsys.readouterr().err
    vad_url = f"https://example.org/LIE/{VAD_STEM}.zip"
    assert reg.main(base + ["--zip-url", f"{VAD_STEM}={vad_url}"]) == 0
    built = reg.load_registry(out)
    assert sorted(built.stations) == ["reh", "sma", "vad"] and built.stations["vad"].reference_url == vad_url
    assert built.stations["sma"].elevation_m == 555.6 and list(built.excluded) == ["hoe"]
    assert reg.main(base + ["--allow-missing-url"]) == 0
    assert reg.load_registry(out).stations["vad"].reference_url is None
