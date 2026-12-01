"""Station registry: the committed list of stations the workflow supports.

``data/stations_registry.json`` holds, for every eligible station, everything needed to
run it without a hand-written config: name, coordinates, elevation, WMO id, and the
OneBuilding reference file (name, download URL, SHA-256 of the EPW and DDY).

* ``swfgenerator station <code>`` reads the registry (see :mod:`swfgenerator.cli`).
* ``python -m swfgenerator.registry build ...`` regenerates it from the local reference
  files, the CH2025 catalog and the eligibility report (:mod:`swfgenerator.eligibility`).

The registry also records why stations were excluded, so a missing station can be
explained instead of just reported as unknown.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import html as htmllib
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import RESERVED_HINTS, Config, StationConfig
from .paths import project_root

SCHEMA_VERSION = 1
REGISTRY_RELPATH = Path("data") / "stations_registry.json"
DEFAULT_GWLS = ["gwl1.5", "gwl2.0", "gwl2.5", "gwl3.0"]
DEFAULT_PROFILES = ["seasonal_warm", "peak_event", "sustained_heat", "nocturnal_heat"]
# Zurich/SMA keeps the reference folder name and the elevation used in the thesis runs.
DEFAULT_FOLDER_ALIASES = {"sma": "zurich"}
DEFAULT_ELEVATION_OVERRIDES = {"sma": 555.6}
CHE_INDEX_URL = "https://climate.onebuilding.org/WMO_Region_6_Europe/CHE_Switzerland/index.html"

_WMO_RE = re.compile(r"\.(\d{6})_TMYx")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path, *, normalize_newlines: bool = False) -> str:
    """SHA-256 of a file. ``normalize_newlines`` makes CRLF and LF checkouts compare equal."""
    data = Path(path).read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def ascii_name(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[/,]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_ddy_location(path: Path) -> Tuple[float, float, float]:
    """(latitude, longitude, elevation_m) from the Site:Location block of a DDY."""
    found: Dict[str, float] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        low = line.lower()
        for key in ("latitude", "longitude", "elevation"):
            if key not in found and re.search(rf"!-\s*{key}\b", low):
                m = re.match(r"\s*([-+]?[0-9.]+)\s*[,;]", line)
                if m:
                    found[key] = float(m.group(1))
        if len(found) == 3:
            break
    if len(found) != 3:
        raise RegistryError(f"Could not read latitude/longitude/elevation from {path}")
    return found["latitude"], found["longitude"], found["elevation"]


def parse_zip_links(page: str, base_url: str) -> Dict[str, str]:
    """{zip file name: absolute URL} for every .zip link on an OneBuilding index page."""
    out: Dict[str, str] = {}
    for href in re.findall(r'href="([^"]+?\.zip)"', page):
        url = urllib.parse.urljoin(base_url, htmllib.unescape(href))
        out[urllib.parse.unquote(url.rsplit("/", 1)[-1])] = url
    return out


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "swfgenerator-registry/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


# --------------------------------------------------------------------------
# Registry data model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class StationEntry:
    code: str
    name: str                      # CH2025 catalog name (may contain accents)
    latitude: float
    longitude: float
    elevation_m: float
    wmo: str                       # 6-digit WMO id from the reference file name
    timezone_utc_offset: float
    reference_stem: str            # OneBuilding file name without extension
    reference_url: Optional[str]
    reference_dir: str             # folder below data/reference
    epw_sha256: str
    ddy_sha256: str                # of the DDY with newlines normalised to LF

    @property
    def ascii_name(self) -> str:
        return ascii_name(self.name)

    @property
    def country(self) -> str:
        return self.reference_stem[:3]


@dataclass
class Registry:
    stations: Dict[str, StationEntry]
    excluded: Dict[str, str]
    baseline: Tuple[int, int]
    meta: Dict[str, object] = field(default_factory=dict)

    def get(self, code: str) -> StationEntry:
        key = code.strip().lower()
        if key in self.stations:
            return self.stations[key]
        if key in self.excluded:
            raise RegistryError(f"Station '{key}' is not supported: {self.excluded[key]}.")
        close = difflib.get_close_matches(key, list(self.stations), n=3, cutoff=0.5)
        hint = f" Close matches: {', '.join(close)}." if close else ""
        raise RegistryError(
            f"Unknown station '{code}'.{hint} Run 'swfgenerator station list' for the supported "
            "stations, or 'python -m swfgenerator.eligibility' to check a station's data.")


def _entry_from_dict(d: Mapping[str, object], index: int) -> StationEntry:
    required = ("code", "name", "latitude", "longitude", "elevation_m", "wmo", "timezone_utc_offset",
                "reference_stem", "reference_dir", "epw_sha256", "ddy_sha256")
    missing = [k for k in required if d.get(k) is None]
    if missing:
        raise RegistryError(f"Registry entry {index}: missing {', '.join(missing)}")
    code = str(d["code"])
    if code != code.lower():
        raise RegistryError(f"Registry entry {index}: code '{code}' must be lower case")
    if not re.fullmatch(r"\d{6}", str(d["wmo"])):
        raise RegistryError(f"Registry entry {code}: wmo must be 6 digits, got '{d['wmo']}'")
    for key in ("epw_sha256", "ddy_sha256"):
        if not _SHA_RE.match(str(d[key])):
            raise RegistryError(f"Registry entry {code}: {key} is not a SHA-256 hex digest")
    return StationEntry(
        code=code, name=str(d["name"]), latitude=float(d["latitude"]), longitude=float(d["longitude"]),
        elevation_m=float(d["elevation_m"]), wmo=str(d["wmo"]),
        timezone_utc_offset=float(d["timezone_utc_offset"]), reference_stem=str(d["reference_stem"]),
        reference_url=(str(d["reference_url"]) if d.get("reference_url") else None),
        reference_dir=str(d["reference_dir"]), epw_sha256=str(d["epw_sha256"]),
        ddy_sha256=str(d["ddy_sha256"]))


def load_registry(path: Optional[Path] = None) -> Registry:
    path = Path(path) if path else project_root() / REGISTRY_RELPATH
    if not path.is_file():
        raise RegistryError(
            f"Station registry not found: {path}. Build it with "
            "'python -m swfgenerator.registry build --help'.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"Station registry is not valid JSON ({path}): {exc}") from exc
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise RegistryError(f"Unsupported registry schema_version {raw.get('schema_version')!r} "
                            f"(expected {SCHEMA_VERSION}).")
    stations: Dict[str, StationEntry] = {}
    for i, item in enumerate(raw.get("stations") or []):
        entry = _entry_from_dict(item, i)
        if entry.code in stations:
            raise RegistryError(f"Registry lists station '{entry.code}' twice")
        stations[entry.code] = entry
    base = raw.get("baseline") or {}
    return Registry(stations=stations, excluded=dict(raw.get("excluded") or {}),
                    baseline=(int(base.get("start_year", 1991)), int(base.get("end_year", 2020))),
                    meta={k: raw.get(k) for k in ("generated_utc", "note")})


# --------------------------------------------------------------------------
# Reference files
# --------------------------------------------------------------------------

def reference_paths(entry: StationEntry, root: Optional[Path] = None) -> Tuple[Path, Path]:
    d = (root or project_root()) / "data" / "reference" / entry.reference_dir
    return d / f"{entry.reference_stem}.epw", d / f"{entry.reference_stem}.ddy"


def _verify(entry: StationEntry, epw: Path, ddy: Path) -> None:
    for path, expected, norm in ((epw, entry.epw_sha256, False), (ddy, entry.ddy_sha256, True)):
        actual = sha256_file(path, normalize_newlines=norm)
        if actual != expected:
            raise RegistryError(
                f"{path.name} does not match the registry hash for '{entry.code}' "
                f"(expected {expected[:12]}..., found {actual[:12]}...). The file was edited or "
                "the upstream file changed. Delete it to download again, or rebuild the registry "
                "if the change is intended.")


def _extract_missing(zip_path: Path, dest: Path, stem: str, names: Sequence[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    remaining = set(names)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            base = Path(info.filename).name          # drop directories (no zip-slip)
            if base in remaining:
                (dest / base).write_bytes(zf.read(info))
                remaining.discard(base)
    if remaining:
        raise RegistryError(f"{', '.join(sorted(remaining))} not found in the downloaded archive "
                            f"for '{stem}'.")


def ensure_reference_files(entry: StationEntry, root: Optional[Path] = None, *,
                           download: Optional[Callable[[str, Path], None]] = None,
                           dry_run: bool = False, verify: bool = True,
                           log: Callable[[str], None] = print) -> Tuple[Path, Path]:
    """Make sure the reference EPW and DDY exist locally and match the registry hashes.

    Existing files are never overwritten (a tracked DDY stays untouched); only missing
    files are extracted from the downloaded archive.
    """
    epw, ddy = reference_paths(entry, root)
    missing = [p for p in (epw, ddy) if not p.is_file()]
    if missing:
        names = ", ".join(p.name for p in missing)
        if not entry.reference_url:
            raise RegistryError(
                f"Reference file(s) missing for '{entry.code}' ({names}) and the registry has no "
                f"download URL. Place them in {epw.parent}.")
        if dry_run:
            log(f"[would download] {entry.reference_url} -> {epw.parent} ({names})")
            return epw, ddy
        log(f"[download] reference files for {entry.code}: {entry.reference_url}")
        epw.parent.mkdir(parents=True, exist_ok=True)
        zip_path = epw.parent / f"{entry.reference_stem}.zip.part"
        try:
            (download or _download)(entry.reference_url, zip_path)
            _extract_missing(zip_path, epw.parent, entry.reference_stem, [p.name for p in missing])
        finally:
            if zip_path.exists():
                zip_path.unlink()
    if verify:
        _verify(entry, epw, ddy)
    return epw, ddy


# --------------------------------------------------------------------------
# Station metadata (replaces the elevation-0 file the legacy batch would generate)
# --------------------------------------------------------------------------

def metadata_dict(entry: StationEntry) -> Dict[str, object]:
    """Same keys as the legacy batch's auto-generated metadata, with real elevation and WMO."""
    return {
        "city": entry.name, "state": "", "country": entry.country,
        "source": "swfgenerator station registry", "wmo": entry.wmo,
        "latitude": entry.latitude, "longitude": entry.longitude,
        "timezone": entry.timezone_utc_offset, "elevation": entry.elevation_m,
        "comments_1": "Generated from data/stations_registry.json",
    }


def ensure_station_metadata(entry: StationEntry, root: Optional[Path] = None, *,
                            dry_run: bool = False, refresh: bool = False,
                            log: Callable[[str], None] = print) -> Path:
    """Write ``station_metadata/<code>.json`` before the legacy batch runs.

    The batch only generates this file when it is missing, and it generates it with
    elevation 0 and no WMO id (the CH2025 catalog has neither). An existing file is kept
    unless ``refresh`` is set; a mismatch with the registry is reported.
    """
    path = (root or project_root()) / "station_metadata" / f"{entry.code}.json"
    if path.is_file() and not refresh:
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
        elev, wmo = current.get("elevation"), str(current.get("wmo") or "")
        if elev is None or abs(float(elev) - entry.elevation_m) > 0.05 or wmo != entry.wmo:
            log(f"[warn] {path.name} differs from the registry (elevation {elev} vs "
                f"{entry.elevation_m} m, wmo '{wmo}' vs '{entry.wmo}'). Keeping the existing file; "
                "use --refresh-metadata to overwrite it.")
        return path
    if dry_run:
        log(f"[would write] {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata_dict(entry), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Config and expected outputs for a station run
# --------------------------------------------------------------------------

def config_for_station(entry: StationEntry, gwls: Sequence[str], root: Optional[Path] = None, *,
                       baseline: Tuple[int, int] = (1991, 2020)) -> Config:
    """Build the workflow Config in memory (same defaults as the example YAML)."""
    root = root or project_root()
    epw, ddy = reference_paths(entry, root)
    station = StationConfig(
        code=entry.code, name=entry.ascii_name, latitude=entry.latitude,
        longitude=entry.longitude, elevation_m=entry.elevation_m,
        timezone_utc_offset=entry.timezone_utc_offset,
        source_ids={"wmo": entry.wmo, "meteoswiss": entry.code},
        reference_epw=epw, reference_ddy=ddy)
    return Config(
        path=root / REGISTRY_RELPATH, station=station, ref_state="ref91-20", gwls=list(gwls),
        baseline_start_year=baseline[0], baseline_end_year=baseline[1],
        profiles=list(DEFAULT_PROFILES), data_source_mode="api", cache_enabled=True,
        cache_dir=root / "cache", cache_refresh=False, output_root=root / "outputs",
        morphed_fields=["dry_bulb_temperature", "relative_humidity", "global_horizontal_radiation"],
        require_reference_epw=True, db_bin_width_c=0.5, allow_reference_fallback=False,
        timestamp_semantics="hour_ending_local_standard_time", raw={},
        reserved=dict(RESERVED_HINTS))


def expected_outputs(cfg: Config) -> List[Path]:
    """Files a finished run leaves behind (names as written by the legacy batch)."""
    root = cfg.output_root.parent
    code, out = cfg.station.code, []
    for gwl in cfg.gwls:
        state = gwl if gwl.startswith("gwl") else f"gwl{gwl}"
        for key in ["fry", *cfg.profiles]:
            out.append(root / "outputs" / "epw" / f"{key}_{code}_{cfg.ref_state}_to_{state}.epw")
        out.append(cfg.output_root / "design_conditions" / f"{code}_{state}.ddy")
        out.append(root / "outputs" / f"run_{code}_{state}" / "run_summary.json")
    return out


# --------------------------------------------------------------------------
# Building the registry
# --------------------------------------------------------------------------

def _exclusion_reason(row: Mapping[str, str], baseline: Tuple[int, int]) -> str:
    if row.get("stage") == "smn_inventory":
        return ("required hourly variables missing from the SMN inventory: "
                f"{row.get('missing_hourly') or 'all'}")
    return (f"hourly series do not span {baseline[0]}-{baseline[1]} "
            f"({(row.get('flagged_variables') or '').replace(',', ', ')})")


def build_registry(*, catalog: Mapping[str, object], eligibility_rows: Sequence[Mapping[str, str]],
                   reference_root: Path, zip_urls: Mapping[str, str],
                   baseline: Tuple[int, int] = (1991, 2020),
                   folder_aliases: Optional[Mapping[str, str]] = None,
                   elevation_overrides: Optional[Mapping[str, float]] = None,
                   note: str = "") -> Tuple[dict, List[str]]:
    """Assemble the registry dict from local reference files. Returns (registry, warnings)."""
    aliases = DEFAULT_FOLDER_ALIASES if folder_aliases is None else folder_aliases
    overrides = DEFAULT_ELEVATION_OVERRIDES if elevation_overrides is None else elevation_overrides
    cat = {str(s["code"]).lower(): s for s in catalog["stations"]}
    stations: List[dict] = []
    excluded: Dict[str, str] = {}
    warnings: List[str] = []

    for row in sorted(eligibility_rows, key=lambda r: r["code"]):
        code = row["code"].strip().lower()
        if str(row.get("eligible")).strip().lower() != "true":
            if row.get("stage") in ("smn_inventory", "baseline_span"):
                excluded[code] = _exclusion_reason(row, baseline)
            continue

        folder = aliases.get(code, code)
        d = Path(reference_root) / folder
        ddys = sorted(d.glob("*.ddy")) if d.is_dir() else []
        epws = sorted(d.glob("*.epw")) if d.is_dir() else []
        if len(ddys) != 1 or len(epws) != 1 or ddys[0].stem != epws[0].stem:
            excluded[code] = f"no matching reference EPW/DDY pair in data/reference/{folder}"
            warnings.append(f"{code}: expected one .epw and one .ddy with the same name in {d}")
            continue
        stem = ddys[0].stem
        wmo = _WMO_RE.search(stem)
        if not wmo or code not in cat:
            excluded[code] = "reference file name has no WMO id or station missing from the catalog"
            warnings.append(f"{code}: cannot read WMO id from '{stem}' or not in the CH2025 catalog")
            continue
        _, _, elevation = read_ddy_location(ddys[0])
        url = zip_urls.get(f"{stem}.zip")
        if url is None:
            warnings.append(f"{code}: no download URL found for {stem}.zip")
        stations.append({
            "code": code, "name": cat[code].get("name") or code.upper(),
            "latitude": float(cat[code]["latitude"]), "longitude": float(cat[code]["longitude"]),
            "elevation_m": float(overrides.get(code, elevation)), "wmo": wmo.group(1),
            "timezone_utc_offset": 1.0, "reference_stem": stem, "reference_url": url,
            "reference_dir": folder, "epw_sha256": sha256_file(epws[0]),
            "ddy_sha256": sha256_file(ddys[0], normalize_newlines=True),
        })

    return ({"schema_version": SCHEMA_VERSION,
             "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "baseline": {"start_year": baseline[0], "end_year": baseline[1]},
             "note": note, "stations": stations, "excluded": dict(sorted(excluded.items()))},
            warnings)


def _kv(values: Sequence[str], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for v in values:
        if "=" not in v:
            raise SystemExit(f"{what}: expected KEY=VALUE, got '{v}'")
        k, val = v.split("=", 1)
        out[k.strip()] = val.strip()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swfgenerator.registry",
                                 description="Station registry tools.")
    sub = ap.add_subparsers(dest="command", metavar="<command>")
    b = sub.add_parser("build", help="Build data/stations_registry.json from local reference files.")
    b.add_argument("--catalog", required=True, type=Path, help="CH2025 station catalog JSON.")
    b.add_argument("--eligibility", required=True, type=Path,
                   help="CSV written by 'python -m swfgenerator.eligibility --output ...'.")
    b.add_argument("--reference-root", type=Path, default=None,
                   help="Folder with one sub-folder per station (default: data/reference).")
    b.add_argument("--index-url", action="append", default=None,
                   help=f"OneBuilding index page(s) to read zip links from (default: {CHE_INDEX_URL}).")
    b.add_argument("--zip-url", action="append", default=[], metavar="STEM=URL",
                   help="Explicit download URL for one reference file (for example Vaduz).")
    b.add_argument("--alias", action="append", default=None, metavar="CODE=FOLDER",
                   help="Reference folder name when it differs from the code (default: sma=zurich).")
    b.add_argument("--elevation", action="append", default=None, metavar="CODE=METRES",
                   help="Elevation override (default: sma=555.6, the thesis value).")
    b.add_argument("--baseline-start-year", type=int, default=1991)
    b.add_argument("--baseline-end-year", type=int, default=2020)
    b.add_argument("--allow-missing-url", action="store_true")
    b.add_argument("--note", default="")
    b.add_argument("--output", type=Path, default=None, help="Default: data/stations_registry.json")
    args = ap.parse_args(argv)
    if args.command != "build":
        ap.print_help()
        return 0

    root = project_root()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    with args.eligibility.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    zip_urls: Dict[str, str] = {}
    for url in (args.index_url or [CHE_INDEX_URL]):
        req = urllib.request.Request(url, headers={"User-Agent": "swfgenerator-registry/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            zip_urls.update(parse_zip_links(resp.read().decode("utf-8", errors="replace"), url))
    for stem, url in _kv(args.zip_url, "--zip-url").items():
        zip_urls[f"{stem}.zip"] = url
    aliases = dict(DEFAULT_FOLDER_ALIASES)
    aliases.update(_kv(args.alias or [], "--alias"))
    overrides = dict(DEFAULT_ELEVATION_OVERRIDES)
    overrides.update({k: float(v) for k, v in _kv(args.elevation or [], "--elevation").items()})

    registry, warnings = build_registry(
        catalog=catalog, eligibility_rows=rows,
        reference_root=args.reference_root or root / "data" / "reference", zip_urls=zip_urls,
        baseline=(args.baseline_start_year, args.baseline_end_year),
        folder_aliases=aliases, elevation_overrides=overrides, note=args.note)

    for w in warnings:
        print(f"[warn] {w}")
    if any(s["reference_url"] is None for s in registry["stations"]) and not args.allow_missing_url:
        print("[ERROR] some stations have no download URL (see warnings). Pass --zip-url STEM=URL "
              "for them, or --allow-missing-url.", file=sys.stderr)
        return 1
    out = args.output or root / REGISTRY_RELPATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_registry(out)                                  # the file must load back cleanly
    print(f"{len(registry['stations'])} stations, {len(registry['excluded'])} excluded -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
