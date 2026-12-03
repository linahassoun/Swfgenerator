"""Station eligibility: which CH2025 stations can drive the weather-file workflow.

Each stage only looks at the stations that passed the previous one:

1. CH2025 catalog   - every required scenario variable is published for the station.
2. SMN inventory    - every required hourly observation variable exists for the station.
3. Baseline span    - for every hourly variable, at least one accepted series starts on
                      or before the first baseline hour and runs to the last one.

Reference-file availability (EPW/DDY) is a separate, later check.

Run it as a script::

    python -m swfgenerator.eligibility --catalog data_processed/ch2025_stations.json \
        --output data_processed/station_eligibility.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

CH2025_REQUIRED: Tuple[str, ...] = ("tas", "hurs", "rsds", "tasmax", "tasmin")

# Hourly observation variable -> accepted SMN parameter codes (any one is enough).
HOURLY_PARAMETERS: Dict[str, Tuple[str, ...]] = {
    "tas": ("tre200h0",),
    "hurs": ("ure200h0",),
    "rsds": ("gre000h0",),
    "sfcWind": ("fkl010h0", "fu3010h0"),
}

INVENTORY_URL = ("https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/"
                 "ogd-smn_meta_datainventory.csv")
_DATE_FORMAT = "%d.%m.%Y %H:%M"

STAGE_CH2025 = "ch2025_variables"
STAGE_INVENTORY = "smn_inventory"
STAGE_BASELINE = "baseline_span"
STAGE_ELIGIBLE = "eligible"


@dataclass
class StationEligibility:
    code: str
    name: str
    missing_ch2025: List[str]
    in_smn_inventory: bool
    missing_hourly: List[str]
    flagged_variables: List[str]                 # hourly variables not spanning the baseline
    series: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def ch2025_ok(self) -> bool:
        return not self.missing_ch2025

    @property
    def has_all_hourly(self) -> bool:
        return not self.missing_hourly

    @property
    def stage(self) -> str:
        """First stage the station fails, or ``eligible``."""
        if not self.ch2025_ok:
            return STAGE_CH2025
        if not self.has_all_hourly:
            return STAGE_INVENTORY
        if self.flagged_variables:
            return STAGE_BASELINE
        return STAGE_ELIGIBLE

    @property
    def eligible(self) -> bool:
        return self.stage == STAGE_ELIGIBLE


def baseline_bounds(start_year: int, end_year: int) -> Tuple[datetime, datetime]:
    """First and last hour of the baseline (hourly data, so the last hour is 23:00)."""
    return datetime(start_year, 1, 1, 0, 0), datetime(end_year, 12, 31, 23, 0)


def parse_inventory(text: str) -> List[Dict[str, str]]:
    """Parse the SMN data inventory CSV (semicolon separated)."""
    return list(csv.DictReader(io.StringIO(text.lstrip("\ufeff")), delimiter=";"))


def _period(row: Mapping[str, str]) -> Tuple[datetime, Optional[datetime]]:
    start = datetime.strptime((row.get("data_since") or "").strip(), _DATE_FORMAT)
    till = (row.get("data_till") or "").strip()
    return start, (datetime.strptime(till, _DATE_FORMAT) if till else None)


def _label(parameter: str, start: datetime, end: Optional[datetime]) -> str:
    end_text = "open" if end is None else end.strftime("%Y-%m-%d %H:%M")
    return f"{parameter}: {start.strftime('%Y-%m-%d %H:%M')} -> {end_text}"


def evaluate_station(code: str, name: str, ch2025_variables: Sequence[str],
                     inventory_rows: Sequence[Mapping[str, str]],
                     baseline_start: datetime, baseline_end: datetime) -> StationEligibility:
    """Apply the three checks to one station.

    ``inventory_rows`` are the inventory rows of this station (any parameter).
    """
    have = set(ch2025_variables or [])
    missing_ch2025 = [v for v in CH2025_REQUIRED if v not in have]

    by_parameter: Dict[str, List[Mapping[str, str]]] = {}
    for row in inventory_rows:
        by_parameter.setdefault((row.get("parameter_shortname") or "").strip(), []).append(row)

    missing_hourly: List[str] = []
    flagged: List[str] = []
    series: Dict[str, List[str]] = {}
    for variable, accepted in HOURLY_PARAMETERS.items():
        rows = [(p, r) for p in accepted for r in by_parameter.get(p, [])]
        if not rows:
            missing_hourly.append(variable)
            continue
        spans, labels = False, []
        for parameter, row in rows:
            try:
                start, end = _period(row)
            except ValueError:
                labels.append(f"{parameter}: unreadable dates")
                continue
            labels.append(_label(parameter, start, end))
            if start <= baseline_start and (end is None or end >= baseline_end):
                spans = True
        series[variable] = labels
        if not spans:
            flagged.append(variable)

    return StationEligibility(code=code, name=name, missing_ch2025=missing_ch2025,
                              in_smn_inventory=bool(inventory_rows),
                              missing_hourly=missing_hourly, flagged_variables=flagged,
                              series=series)


def build_report(catalog: Mapping[str, object], inventory: Sequence[Mapping[str, str]],
                 baseline_start_year: int = 1991,
                 baseline_end_year: int = 2020) -> List[StationEligibility]:
    """Evaluate every station of the CH2025 catalog."""
    start, end = baseline_bounds(baseline_start_year, baseline_end_year)
    index: Dict[str, List[Mapping[str, str]]] = {}
    for row in inventory:
        index.setdefault((row.get("station_abbr") or "").strip().upper(), []).append(row)
    return [
        evaluate_station(st["code"], st.get("name", ""), st.get("available_variables") or [],
                         index.get(str(st["code"]).upper(), []), start, end)
        for st in catalog["stations"]
    ]


def funnel(report: Sequence[StationEligibility]) -> List[Tuple[str, int, List[str]]]:
    """(label, remaining, removed station codes) for each stage."""
    after_ch = [s for s in report if s.ch2025_ok]
    after_inv = [s for s in after_ch if s.has_all_hourly]
    after_span = [s for s in after_inv if not s.flagged_variables]

    def removed(before, after):
        keep = {s.code for s in after}
        return [s.code.upper() for s in before if s.code not in keep]

    return [
        ("CH2025 catalog stations", len(report), []),
        ("all required CH2025 variables", len(after_ch), []),
        ("all required hourly variables in SMN inventory", len(after_inv),
         removed(after_ch, after_inv)),
        ("hourly series span the baseline", len(after_span), removed(after_inv, after_span)),
    ]


def eligible_codes(report: Sequence[StationEligibility]) -> List[str]:
    return [s.code for s in report if s.eligible]


def write_csv(report: Sequence[StationEligibility], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "name", "stage", "eligible", "missing_ch2025", "missing_hourly",
                    "flagged_variables", "series_periods"])
        for s in report:
            w.writerow([s.code, s.name, s.stage, s.eligible, ",".join(s.missing_ch2025),
                        ",".join(s.missing_hourly), ",".join(s.flagged_variables),
                        " | ".join(f"{v}: {'; '.join(l)}" for v, l in s.series.items())])


def _load_inventory(source: Optional[str], url: str) -> Tuple[List[Dict[str, str]], str]:
    if source:
        raw = Path(source).read_bytes()
        origin = source
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "swfgenerator-eligibility/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        origin = url
    digest = hashlib.sha256(raw).hexdigest()[:12]
    rows = parse_inventory(raw.decode("utf-8-sig", errors="replace"))
    return rows, f"{origin} ({len(rows)} rows, sha256 {digest}...)"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m swfgenerator.eligibility",
        description="Which CH2025 stations have the data the workflow needs.")
    ap.add_argument("--catalog", required=True, type=Path,
                    help="CH2025 station catalog JSON (from 00_discover_ch2025_stations_v4_1.py).")
    ap.add_argument("--inventory", default=None,
                    help="Local copy of ogd-smn_meta_datainventory.csv (downloaded if omitted).")
    ap.add_argument("--inventory-url", default=INVENTORY_URL)
    ap.add_argument("--baseline-start-year", type=int, default=1991)
    ap.add_argument("--baseline-end-year", type=int, default=2020)
    ap.add_argument("--output", type=Path, default=None, help="Write the per-station report as CSV.")
    args = ap.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    inventory, origin = _load_inventory(args.inventory, args.inventory_url)
    report = build_report(catalog, inventory, args.baseline_start_year, args.baseline_end_year)

    start, end = baseline_bounds(args.baseline_start_year, args.baseline_end_year)
    print(f"Inventory: {origin}")
    print(f"Baseline:  {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M}\n")
    previous = None
    for label, count, removed in funnel(report):
        delta = "" if previous is None else f"  (-{previous - count})"
        names = f": {', '.join(removed)}" if removed else ""
        print(f"{count:>5}  {label}{delta}{names}")
        previous = count
    if args.output:
        write_csv(report, args.output)
        print(f"\nReport written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
