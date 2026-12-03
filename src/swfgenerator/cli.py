"""swfgenerator command-line interface.

The CLI only parses arguments and delegates to :mod:`swfgenerator.orchestrator`.
It contains no climate/EPW/DDY algorithms.
"""
from __future__ import annotations

import argparse
import re
import sys
from typing import List, Optional

from . import __version__
from .config import SELECTOR_SETS, ConfigError, load_config
from .epw_ddy import EpwDdyError, stage_per_epw_ddy
from .orchestrator import STAGES, OrchestratorError
from .registry import (DEFAULT_GWLS, RegistryError, config_for_station, ensure_reference_files,
                       ensure_station_metadata, expected_outputs, load_registry,
                       reference_paths)
from .stations import station_summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swfgenerator",
        description="Future Swiss weather file generator (FRY/XMY EPW + ASHRAE-style "
                    "design conditions / DDY). Config-driven; station-agnostic core.",
    )
    p.add_argument("--version", action="version", version=f"swfgenerator {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    common_help = {
        "fetch": "Acquire CH2025 / MeteoSwiss data (API by default).",
        "build-candidates": "Build the multi-year hourly future candidate pool.",
        "select-years": "Select FRY and XMY profiles from the candidate pool.",
        "write-epw": "Write reference-based morphed EPW files (requires reference EPW).",
        "design-conditions": "Compute ASHRAE-style design conditions and write DDY.",
        "validate": "Run validation gates (Gumbel + psychrometrics).",
        "summary": "Build the run summary artifacts.",
        "full": "Run the full workflow end to end.",
    }
    for name in ["full", "fetch", "build-candidates", "select-years", "write-epw",
                 "design-conditions", "validate", "summary"]:
        sp = sub.add_parser(name, help=common_help[name], description=common_help[name])
        sp.add_argument("--config", required=True, help="Path to a YAML workflow config.")
        sp.add_argument("--dry-run", action="store_true",
                        help="Print the stage commands without executing them.")
        sp.add_argument("--gwl", action="append", metavar="GWL",
                        help="Run only these global warming levels (e.g. gwl2.0 or 2.0). "
                             "Repeat the option or comma-separate; overrides scenario.gwls "
                             "from the config.")
        sp.add_argument("--selector-set", choices=SELECTOR_SETS, default=None,
                        help="XMY selector set: cdh-windows (default), heat-dimensions or both. "
                             "Overrides selector_set in the config.")
        force = sp.add_mutually_exclusive_group()
        force.add_argument("--force", action="store_true",
                           help="Overwrite existing outputs (default: do not overwrite).")
        force.add_argument("--overwrite", action="store_true", help="Alias of --force.")

    st = sub.add_parser(
        "station", help="Generate every file for one station from the station registry.",
        description="Generate FRY/XMY EPWs, design conditions (DDY) and the run summary for one "
                    "station, for all GWLs or the ones given with --gwl. Use 'station list' to "
                    "see the supported stations. Reference files are downloaded when missing.")
    st.add_argument("target", metavar="CODE|list", help="Station code (for example reh), or 'list'.")
    st.add_argument("--gwl", action="append", metavar="GWL",
                    help="Run only these global warming levels (default: " + ", ".join(DEFAULT_GWLS) +
                         "). Repeat the option or comma-separate.")
    st.add_argument("--selector-set", choices=SELECTOR_SETS, default="cdh-windows",
                    help="XMY selector set: cdh-windows (default), heat-dimensions or both.")
    st.add_argument("--dry-run", action="store_true",
                    help="Print the stage commands (and any download) without executing them.")
    st_force = st.add_mutually_exclusive_group()
    st_force.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    st_force.add_argument("--overwrite", action="store_true", help="Alias of --force.")
    st.add_argument("--per-epw-ddy", choices=["chain", "single-year", "both"], default=None,
                    help="After the normal run, also write a DDY next to every EPW "
                         "(see 'per-epw-ddy --help'). Off by default.")
    st.add_argument("--refresh-metadata", action="store_true",
                    help="Overwrite station_metadata/<code>.json with the registry values.")
    st.add_argument("--no-verify", action="store_true",
                    help="Do not check reference files against the registry hashes.")
    st.add_argument("--registry", default=None,
                    help="Path to a station registry JSON (default: data/stations_registry.json).")

    pe = sub.add_parser(
        "per-epw-ddy", help="Write a DDY for every EPW (opt-in; GWL DDY unchanged).",
        description="Write one DDY per EPW. 'chain': multi-year DDY of the model chain the "
                    "XMY was drawn from (defensible; not possible for FRY). 'single-year': "
                    "DDY from the EPW's own 8760 hours (approximate, no return periods). "
                    "Output: <output_root>/design_conditions/per_epw/<mode>/<epw-stem>.ddy")
    pe.add_argument("--config", required=True, help="Path to a YAML workflow config.")
    pe.add_argument("--mode", choices=["chain", "single-year", "both"], default="both")
    pe.add_argument("--gwl", action="append", metavar="GWL")
    pe.add_argument("--selector-set", choices=SELECTOR_SETS, default=None,
                    help="XMY selector set: cdh-windows, heat-dimensions or both (default: config).")
    pe.add_argument("--dry-run", action="store_true")
    pe.add_argument("--force", action="store_true", help="Overwrite existing per-EPW DDYs.")

    info = sub.add_parser("info", help="Print resolved config + station summary.",
                          description="Print resolved config + station summary.")
    info.add_argument("--config", required=True)
    return p


def _parse_gwls(values: Optional[List[str]]) -> List[str]:
    """Normalise --gwl values ("2.0", "gwl2.0", "gwl1.5,gwl2.0") to ["gwl2.0", ...]."""
    out: List[str] = []
    for value in values or []:
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            state = part if part.startswith("gwl") else f"gwl{part}"
            if not re.fullmatch(r"gwl\d+(\.\d+)?", state):
                raise ConfigError(f"Invalid --gwl value '{part}' (expected e.g. gwl2.0 or 2.0)")
            if state not in out:
                out.append(state)
    return out


def _run_stage(name: str, args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
        gwl_override = _parse_gwls(getattr(args, "gwl", None))
    except ConfigError as exc:
        print(f"[ERROR] config: {exc}", file=sys.stderr)
        return 2
    if gwl_override:
        cfg.gwls = gwl_override
    if getattr(args, "selector_set", None):
        cfg.selector_set = args.selector_set
    force = bool(getattr(args, "force", False) or getattr(args, "overwrite", False))
    try:
        STAGES[name](cfg, dry_run=bool(args.dry_run), force=force)
    except (OrchestratorError, ConfigError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def _station_list(registry) -> int:
    print(f"{'code':<8}{'elev_m':>8}  {'wmo':<7}{'reference':<10}name")
    for entry in sorted(registry.stations.values(), key=lambda e: e.code):
        epw, ddy = reference_paths(entry)
        local = "local" if epw.is_file() and ddy.is_file() else "download"
        print(f"{entry.code:<8}{entry.elevation_m:>8.1f}  {entry.wmo:<7}{local:<10}{entry.name}")
    print(f"\n{len(registry.stations)} stations.")
    if registry.excluded:
        print("Not supported:")
        for code, reason in sorted(registry.excluded.items()):
            print(f"  {code:<8}{reason}")
    return 0


def _run_station(args: argparse.Namespace) -> int:
    try:
        registry = load_registry(args.registry)
        if args.target == "list":
            return _station_list(registry)
        entry = registry.get(args.target)
        gwls = _parse_gwls(args.gwl) or list(DEFAULT_GWLS)
        dry_run = bool(args.dry_run)
        force = bool(args.force or args.overwrite)
        ensure_reference_files(entry, dry_run=dry_run, verify=not args.no_verify)
        ensure_station_metadata(entry, dry_run=dry_run, refresh=args.refresh_metadata)
        cfg = config_for_station(entry, gwls, baseline=registry.baseline)
        cfg.selector_set = args.selector_set
    except (RegistryError, ConfigError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    failure = None
    try:
        STAGES["full"](cfg, dry_run=dry_run, force=force)
    except OrchestratorError as exc:
        failure = exc
        print(f"[ERROR] {exc}", file=sys.stderr)
    if dry_run:
        return 1 if failure else 0

    if args.per_epw_ddy and not failure:
        if _per_epw(cfg, args.per_epw_ddy, dry_run=False, force=force):
            failure = EpwDdyError("per-EPW DDY step failed")

    outputs = expected_outputs(cfg)
    missing = [p for p in outputs if not p.is_file()]
    print(f"\n{entry.code}: {len(outputs) - len(missing)} of {len(outputs)} expected files present "
          f"({', '.join(gwls)})")
    for p in missing:
        print(f"  missing: {p}")
    return 1 if (failure or missing) else 0


def _per_epw(cfg, mode: str, *, dry_run: bool, force: bool) -> int:
    modes = ["chain", "single-year"] if mode == "both" else [mode]
    try:
        stage_per_epw_ddy(cfg, modes=modes, dry_run=dry_run, force=force)
    except EpwDdyError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "station":
        return _run_station(args)

    if args.command == "per-epw-ddy":
        try:
            cfg = load_config(args.config)
            gwls = _parse_gwls(args.gwl)
        except ConfigError as exc:
            print(f"[ERROR] config: {exc}", file=sys.stderr)
            return 2
        if gwls:
            cfg.gwls = gwls
        if args.selector_set:
            cfg.selector_set = args.selector_set
        return _per_epw(cfg, args.mode, dry_run=args.dry_run, force=args.force)

    if args.command == "info":
        try:
            cfg = load_config(args.config)
        except ConfigError as exc:
            print(f"[ERROR] config: {exc}", file=sys.stderr)
            return 2
        import json
        print(json.dumps({
            "config": str(cfg.path),
            "station": station_summary(cfg.station),
            "ref_state": cfg.ref_state,
            "gwls": cfg.gwls,
            "profiles": cfg.profiles,
            "selector_set": cfg.selector_set,
            "data_source_mode": cfg.data_source_mode,
            "cache": {"enabled": cfg.cache_enabled, "dir": str(cfg.cache_dir),
                      "refresh": cfg.cache_refresh},
            "output_root": str(cfg.output_root),
            "allow_reference_fallback": cfg.allow_reference_fallback,
            "timestamp_semantics": cfg.timestamp_semantics,
            "reserved_fields": cfg.reserved,
        }, indent=2, default=str))
        return 0

    return _run_stage(args.command, args)


if __name__ == "__main__":
    raise SystemExit(main())
