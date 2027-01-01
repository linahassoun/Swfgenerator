"""Per-EPW design-day files (opt-in; the validated GWL DDY path is not touched).

The standard workflow writes ONE multi-year DDY per station x GWL
(``<code>_<gwl>.ddy``). This module adds a DDY next to every EPW, in two modes that
are kept in separate folders and labelled in the file header:

``chain``        Multi-year DDY of the model chain(s) the EPW was drawn from. The
                 candidate pool is filtered to that chain (30 baseline years) and
                 passed unchanged to the validated ``09b`` script, so every QC gate,
                 return period and the reference-DDY template behave exactly as for
                 the GWL DDY. This is the defensible per-EPW DDY. Not available for a
                 profile whose source chains cannot be identified (for example FRY,
                 which may mix chains): that profile is reported as skipped.

``single-year``  DDY from the EPW's own 8760 hours. APPROXIMATE: percentiles of one
                 synthetic year, no Gumbel return periods (09b needs >= 8 years), not
                 comparable to the GWL DDY. Provided because some tools want a DDY
                 for exactly the weather the building is simulated with.

Both modes call ``09b_compute_design_conditions.py --mode future`` on a filtered or
derived input table; no climate algorithm is reimplemented here.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .config import Config
from .paths import legacy_script, project_root
from .stations import resolve_reference_ddy

MODES = ("chain", "single-year")
SINGLE_YEAR_LABEL = "single-year-epw"

HEATDIMS_PROFILES = ["heatdims_seasonal_warm", "heatdims_intensity_3day",
                     "heatdims_persistence_hotspell", "heatdims_hot_day_count",
                     "heatdims_night_persistence", "heatdims_night_intensity",
                     "heatdims_tropical_night_count"]


def xmy_profiles(cfg):
    """XMY profile names for the configured selector set(s)."""
    sel = getattr(cfg, "selector_set", "cdh-windows")
    return (list(cfg.profiles) if sel in ("cdh-windows", "both") else []) + \
           (HEATDIMS_PROFILES if sel in ("heat-dimensions", "both") else [])

# EPW data-line columns (0-based), EnergyPlus Auxiliary Programs, "Data Fields".
_EPW_COLS = {"month": 1, "day": 2, "hour": 3, "DB": 6, "DP": 7, "RH": 8, "P": 9,
             "GHI": 13, "WD": 20, "WS": 21}

SINGLE_YEAR_BANNER = """\
SINGLE-YEAR, APPROXIMATE design-day file derived from ONE year of weather ({epw}).
Percentiles are taken over these 8760 hours only. Gumbel return periods and
extreme-annual statistics are NOT computed (they need >= 8 years). Do not compare these
values with the multi-year GWL DDY ({code}_{gwl}.ddy) or with ASHRAE tables. One year is
not a climatology: for the XMY profiles it was chosen as an extreme year, so its tails can be
far hotter than the multi-year design values; for FRY it is a typical year. Tau, wind and
object structure are inherited from the reference DDY.
"""

CHAIN_BANNER = """\
MULTI-YEAR design-day file for the model chain(s) behind {epw}: {chains}.
Computed from {n_years} baseline years of that chain by the validated 09b routine
(same gates and method as the GWL DDY {code}_{gwl}.ddy, which averages 21 chains).
It describes the chain's climate at {gwl}, NOT the single weather year inside the EPW.
"""


class EpwDdyError(RuntimeError):
    pass


@dataclass
class Result:
    epw: str
    mode: str
    status: str                      # "written" | "skipped" | "failed"
    ddy: Optional[Path] = None
    note: str = ""


@dataclass
class Plan:
    epw: Path
    profile: str
    gwl: str
    stem: str = ""


def _state(gwl: str) -> str:
    return gwl if gwl.startswith("gwl") else f"gwl{gwl}"


def epw_dir(cfg: Config) -> Path:
    return cfg.output_root.parent / "outputs" / "epw"


def out_dir(cfg: Config, mode: str) -> Path:
    return cfg.output_root / "design_conditions" / "per_epw" / mode.replace("-", "_")


def plan_epws(cfg: Config) -> List[Plan]:
    plans = []
    for gwl in cfg.gwls:
        state = _state(gwl)
        for profile in ["fry", *xmy_profiles(cfg)]:
            stem = f"{profile}_{cfg.station.code}_{cfg.ref_state}_to_{state}"
            plans.append(Plan(epw_dir(cfg) / f"{stem}.epw", profile, state, stem))
    return plans


# --------------------------------------------------------------------------
# EPW reading (single-year mode)
# --------------------------------------------------------------------------

def read_epw_hourly(path: Path) -> pd.DataFrame:
    """Hourly table of one EPW, in the column names 09b resolves."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        first = next(i for i, ln in enumerate(lines) if ln.upper().startswith("DATA PERIODS"))
    except StopIteration as exc:
        raise EpwDdyError(f"{path.name}: no DATA PERIODS line; not an EPW") from exc
    rows = [ln.split(",") for ln in lines[first + 1:] if ln.strip()]
    if len(rows) != 8760:
        raise EpwDdyError(f"{path.name}: expected 8760 data rows, found {len(rows)}")
    df = pd.DataFrame({k: pd.to_numeric([r[i] for r in rows], errors="coerce")
                       for k, i in _EPW_COLS.items()})
    df["year"] = 2001                      # one synthetic, non-leap year
    df["hour"] = df["hour"] - 1            # EPW hours are 1..24
    df["chain"] = SINGLE_YEAR_LABEL
    return df[["year", "month", "day", "hour", "chain", "DB", "RH", "P", "WS", "WD", "GHI"]]


# --------------------------------------------------------------------------
# Chain identification and pool filtering (chain mode)
# --------------------------------------------------------------------------

def xmy_source_csv(cfg: Config, profile: str, state: str) -> Path:
    return (project_root() / "data_processed" / "xmy" /
            f"xmy_{profile}_{cfg.station.code}_{cfg.ref_state}_to_{state}_v4.csv")


def source_chains(cfg: Config, plan: Plan) -> List[str]:
    """Model chains the EPW's hours come from, or [] when they cannot be identified."""
    if plan.profile == "fry":
        return []
    path = xmy_source_csv(cfg, plan.profile, plan.gwl)
    if not path.is_file():
        return []
    df = pd.read_csv(path, usecols=["source_model_chain"])
    return sorted(df["source_model_chain"].dropna().astype(str).unique().tolist())


def pool_path(cfg: Config, state: str) -> Path:
    return (project_root() / "data_processed" / "hourly_future_candidates" /
            f"hourly_future_candidates_{cfg.station.code}_{cfg.ref_state}_to_{state}_v4.csv")


def filter_pool(pool: Path, chains: Sequence[str], dest: Path, *, chunksize: int = 500_000) -> int:
    """Write the rows of ``pool`` belonging to ``chains`` to ``dest``; return the row count."""
    wanted = set(chains)
    n, first = 0, True
    for chunk in pd.read_csv(pool, chunksize=chunksize):
        sub = chunk[chunk["model_chain"].astype(str).isin(wanted)]
        if len(sub):
            sub.to_csv(dest, mode="w" if first else "a", header=first, index=False)
            first = False
            n += len(sub)
    return n


# --------------------------------------------------------------------------
# Running 09b
# --------------------------------------------------------------------------

def _run_09b(cfg: Config, input_csv: Path, outdir: Path, prefix: str) -> None:
    argv = [
        sys.executable or "python3", str(legacy_script("09b_compute_design_conditions.py")),
        "--mode", "future", "--input", str(input_csv),
        "--station", cfg.station.name.replace(" ", "."),
        "--elevation", str(cfg.station.elevation_m),
        "--db-bin-width", str(cfg.db_bin_width_c),
        "--timestamp-semantics", cfg.timestamp_semantics,
        "--outdir", str(outdir), "--out-prefix", prefix,
    ]
    ref_ddy = resolve_reference_ddy(cfg.station)
    if ref_ddy is not None:
        argv += ["--reference-ddy", str(ref_ddy)]
    if cfg.allow_reference_fallback:
        argv += ["--allow-reference-fallback"]
    print("        $ " + " ".join(argv))
    proc = subprocess.run(argv, cwd=str(project_root()))
    if proc.returncode != 0:
        raise EpwDdyError(f"09b failed (exit {proc.returncode}) for {prefix}")


def _prepend_banner(ddy: Path, banner: str) -> None:
    text = ddy.read_text(encoding="utf-8")
    ddy.write_text("".join(f"! {ln}\n" for ln in banner.strip().splitlines()) + "!\n" + text,
                   encoding="utf-8")


def _sanitize_single_year(outdir: Path, stem: str) -> None:
    """Remove the return periods 09b emits for one year.

    09b only gates Gumbel on the per-chain step; its cross-chain average recomputes
    return periods unconditionally, so with a single year they are all equal to the
    annual maximum (standard deviation 0). They are meaningless, so they are dropped
    from the JSON and CSV and flagged in the report.
    """
    note = "Gumbel return periods not computed: a single year gives no standard deviation."
    jpath = outdir / f"{stem}_design_conditions.json"
    payload = json.loads(jpath.read_text(encoding="utf-8"))
    ext = payload["design_conditions"].get("extremes", {})
    ext["return_periods"] = None
    ext["warning"] = note
    jpath.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")

    cpath = outdir / f"{stem}_design_conditions.csv"
    keep = [ln for ln in cpath.read_text(encoding="utf-8").splitlines()
            if not (ln.startswith("extremes,") and ",T_m" in ln)]
    cpath.write_text("\n".join(keep) + "\n", encoding="utf-8")

    rpath = outdir / f"{stem}_validation.md"
    rpath.write_text(
        "> **SINGLE-YEAR, APPROXIMATE.** Any `T_max_*yr` / `T_min_*yr` values below are not "
        "meaningful (all equal the annual extreme) and were removed from the JSON and CSV.\n\n"
        + rpath.read_text(encoding="utf-8"), encoding="utf-8")


def _write_label(outdir: Path, stem: str, payload: Dict) -> None:
    (outdir / f"{stem}_per_epw_ddy.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def build_one(cfg: Config, plan: Plan, mode: str, *, force: bool, dry_run: bool) -> Result:
    outdir = out_dir(cfg, mode)
    target = outdir / f"{plan.stem}.ddy"
    if not plan.epw.is_file():
        return Result(plan.stem, mode, "skipped", note=f"EPW not found: {plan.epw}")
    if target.is_file() and not force:
        return Result(plan.stem, mode, "skipped", target, "exists (use --force to regenerate)")

    if mode == "chain":
        chains = source_chains(cfg, plan)
        if not chains:
            return Result(plan.stem, mode, "skipped", note=(
                "source chain(s) not identifiable for this profile "
                "(FRY mixes chains); use the GWL DDY or single-year mode"))
        pool = pool_path(cfg, plan.gwl)
        if not pool.is_file():
            return Result(plan.stem, mode, "skipped", note=f"candidate pool not found: {pool}")
        print(f"[per-epw-ddy] {plan.stem}: chain mode, chains={', '.join(chains)}")
        if dry_run:
            return Result(plan.stem, mode, "skipped", note="dry run")
        outdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "chain_pool.csv"
            n = filter_pool(pool, chains, tmp)
            if n == 0:
                return Result(plan.stem, mode, "failed", note=f"no pool rows for chains {chains}")
            n_years = int(pd.read_csv(tmp, usecols=["year"])["year"].nunique())
            _run_09b(cfg, tmp, outdir, plan.stem)
        banner = CHAIN_BANNER.format(epw=plan.epw.name, chains=", ".join(chains), n_years=n_years,
                                     code=cfg.station.code, gwl=plan.gwl)
        meta = {"mode": "chain", "epw": plan.epw.name, "chains": chains, "n_years": n_years}
    else:
        print(f"[per-epw-ddy] {plan.stem}: single-year mode")
        if dry_run:
            return Result(plan.stem, mode, "skipped", note="dry run")
        outdir.mkdir(parents=True, exist_ok=True)
        hourly = read_epw_hourly(plan.epw)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "epw_hours.csv"
            hourly.to_csv(tmp, index=False)
            _run_09b(cfg, tmp, outdir, plan.stem)
        _sanitize_single_year(outdir, plan.stem)
        banner = SINGLE_YEAR_BANNER.format(epw=plan.epw.name, code=cfg.station.code, gwl=plan.gwl)
        meta = {"mode": "single-year", "epw": plan.epw.name, "approximate": True,
                "return_periods": "not computed (single year)"}

    _prepend_banner(target, banner)
    _write_label(outdir, plan.stem, meta)
    return Result(plan.stem, mode, "written", target)


def stage_per_epw_ddy(cfg: Config, *, modes: Sequence[str], dry_run: bool, force: bool) -> List[Result]:
    for m in modes:
        if m not in MODES:
            raise EpwDdyError(f"unknown per-EPW DDY mode '{m}' (choose from {', '.join(MODES)})")
    results: List[Result] = []
    for plan in plan_epws(cfg):
        for mode in modes:
            try:
                res = build_one(cfg, plan, mode, force=force, dry_run=dry_run)
            except EpwDdyError as exc:
                res = Result(plan.stem, mode, "failed", note=str(exc))
            results.append(res)
            tail = f"  ({res.note})" if res.note else ""
            print(f"[per-epw-ddy] {res.status:<8}{mode:<12}{res.epw}{tail}")
    n = {s: sum(r.status == s for r in results) for s in ("written", "skipped", "failed")}
    print(f"[per-epw-ddy] written={n['written']} skipped={n['skipped']} failed={n['failed']}")
    if n["failed"]:
        raise EpwDdyError(f"{n['failed']} per-EPW DDY file(s) failed")
    return results
