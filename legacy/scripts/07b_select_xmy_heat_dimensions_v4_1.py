#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07b_select_xmy_heat_dimensions_v4_1.py

Select XMY files for the "heat-dimensions" selector set from a future candidate archive.
Same inputs and same output schema as 07_select_xmy_profiles_from_candidate_pool_v4_1.py,
so the downstream EPW stages are unchanged.

Selector set "heat-dimensions": one selector per non-redundant dimension of heat extremeness.
All thresholds follow MeteoSwiss / CH2025 definitions (summer = JJA, daily resolution).

  heatdims_seasonal_warm          warm-season CIBSE adaptive WCDH (hourly; identical to the
                                  "cdh-windows" seasonal_warm metric, from script 07)
  heatdims_intensity_3day         highest 3-day running mean of daily Tmean
  heatdims_persistence_hotspell   longest run of days with Tmean >= base
  heatdims_hot_day_count          number of days with Tmean >= base
  heatdims_night_persistence      longest run of consecutive tropical nights (Tmin >= 20 C)
  heatdims_night_intensity        highest 3-night running mean of daily Tmin
  heatdims_tropical_night_count   number of tropical nights (Tmin >= 20 C)

Rank 1 only. Tie-break: (1) within-dimension secondary, (2) chain name ascending then
observed year ascending. Every rank-1 tie is written to the manifest.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SET_NAME = "heat-dimensions"
PREFIX = "heatdims_"
DEFAULT_BASE_C = 25.0
HIGH_ELEVATION_M = 800.0
TROPICAL_NIGHT_C = 20.0

# profile -> (metric column, secondary column or None, description, unit)
SELECTORS: Dict[str, Tuple[str, Optional[str], str, str]] = {
    "heatdims_seasonal_warm": ("seasonal_wcdh", None, "warm-season CIBSE adaptive WCDH", "WCDH (degC2 h)"),
    "heatdims_intensity_3day": ("intensity_3day", None, "highest 3-day mean of daily Tmean", "degC"),
    "heatdims_persistence_hotspell": ("persistence_hotspell", "hotspell_2nd", "longest run of days with Tmean >= base", "days"),
    "heatdims_hot_day_count": ("hot_day_count", "hot_episodes", "number of days with Tmean >= base", "days"),
    "heatdims_night_persistence": ("night_persistence", "night_run_2nd", "longest run of consecutive tropical nights (Tmin >= 20 C)", "nights"),
    "heatdims_night_intensity": ("night_intensity", None, "highest 3-night mean of daily Tmin", "degC"),
    "heatdims_tropical_night_count": ("tropical_night_count", "tropical_night_episodes", "number of tropical nights (Tmin >= 20 C)", "nights"),
}
SET_DESCRIPTION = ("One selector per dimension of heat extremeness (intensity, persistence, frequency, "
                   "night persistence, night intensity, night frequency, seasonal burden), MeteoSwiss-based thresholds.")


def _load_mod07():
    spec = importlib.util.spec_from_file_location(
        "select07", HERE / "07_select_xmy_profiles_from_candidate_pool_v4_1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    spec.loader.exec_module(mod)
    return mod


def runs(mask) -> List[Tuple[int, int]]:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate(([0], m.view(np.int8), [0])))
    return [(int(s), int(e)) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def rolling_mean_max(x: np.ndarray, w: int) -> float:
    if len(x) < w:
        return float("nan")
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    return float(np.max((c[w:] - c[:-w]) / w))


def top_two(lengths: List[int]) -> Tuple[int, int]:
    s = sorted(lengths, reverse=True)
    return (s[0] if s else 0), (s[1] if len(s) > 1 else 0)


def daily_metrics(daily: pd.DataFrame, base_c: float, min_days: int, warm_months: List[int]) -> pd.DataFrame:
    rows = []
    for (chain, year), g in daily.groupby(["model_chain", "year"], sort=False):
        g = g.sort_values(["month", "day"], kind="stable")
        g = g[g["month"].astype(int).isin(warm_months)]
        if g.empty:
            continue
        tm = pd.to_numeric(g["tas_daily_mean"], errors="coerce").to_numpy(float)
        tn = pd.to_numeric(g["tmin_daily"], errors="coerce").to_numpy(float)
        tmx = pd.to_numeric(g["tmax_daily"], errors="coerce").to_numpy(float)
        hot = tm >= base_c
        ev = runs(hot)
        long1, long2 = top_two([e - s for s, e in ev])
        trop = tn >= TROPICAL_NIGHT_C
        tn_runs = runs(trop)
        n1, n2 = top_two([e - s for s, e in tn_runs])
        rows.append({
            "model_chain": str(chain), "source_year": int(year),
            "intensity_3day": rolling_mean_max(tm, 3),
            "persistence_hotspell": long1, "hotspell_2nd": long2,
            "hot_day_count": int(hot.sum()),
            "hot_episodes": sum(1 for s, e in ev if e - s >= min_days),
            "night_persistence": n1, "night_run_2nd": n2,
            "night_intensity": rolling_mean_max(tn, 3),
            "tropical_night_count": int(trop.sum()),
            "tropical_night_episodes": sum(1 for s, e in tn_runs if e - s >= min_days),
            # reported indicators (not selectors)
            "night_excess_degC": float(np.sum(np.clip(tn - TROPICAL_NIGHT_C, 0, None))),
            "tmax_ge_30_days": int((tmx >= 30.0).sum()),
            "event_total_excess_degC_days": float(max(
                [np.sum(np.clip(tm[s:e] - base_c, 0, None)) for s, e in ev if e - s >= min_days], default=0.0)),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No warm-season candidate years found.")
    return out


def ordered(M: pd.DataFrame, metric: str, secondary: Optional[str]) -> pd.DataFrame:
    cols = [metric] + ([secondary] if secondary else []) + ["model_chain", "source_year"]
    asc = [False] * (len(cols) - 2) + [True, True]
    return M.sort_values(cols, ascending=asc, kind="mergesort", na_position="last").reset_index(drop=True)


def tie_report(M: pd.DataFrame, metric: str, secondary: Optional[str]) -> Dict[str, Any]:
    top = ordered(M, metric, secondary).iloc[0]
    t1 = M[np.isclose(M[metric], top[metric])]
    t2 = t1[t1[secondary] == top[secondary]] if secondary else t1
    if len(t1) == 1:
        resolved = "no tie"
    elif len(t2) == 1:
        resolved = "within-dimension secondary"
    else:
        resolved = "chain name / observed year order"
    return {
        "tied_on_primary": [{"model_chain": r.model_chain, "source_year": int(r.source_year),
                             **({secondary: float(getattr(r, secondary))} if secondary else {})}
                            for r in t1.sort_values(["model_chain", "source_year"]).itertuples()],
        "n_tied_on_primary": int(len(t1)),
        "n_tied_after_secondary": int(len(t2)),
        "resolved_by": resolved,
    }


def observed_percentile_base(hourly_obs: Path, percentile: float, start: int, end: int) -> float:
    """P<percentile> of observed JJA daily mean temperature over the baseline years."""
    df = pd.read_csv(hourly_obs)
    cols = {c.lower(): c for c in df.columns}
    tcol = next((cols[c] for c in ("tas", "temp", "temperature", "tas_obs", "air_temperature") if c in cols), None)
    need = [c for c in ("year", "month", "day") if c not in cols]
    if tcol is None or need:
        raise ValueError(f"Cannot compute observed percentile from {hourly_obs}: need year/month/day and a "
                         f"temperature column; found {list(df.columns)}. Pass --tmean-base-c instead.")
    d = df.rename(columns={cols["year"]: "year", cols["month"]: "month", cols["day"]: "day"})
    d = d[d["year"].between(start, end) & d["month"].isin([6, 7, 8])]
    dm = d.groupby(["year", "month", "day"])[tcol].mean()
    return float(np.percentile(dm.dropna(), percentile))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Select heat-dimensions XMY files.")
    p.add_argument("--candidate-pool", required=True)
    p.add_argument("--candidate-daily-summary", required=True)
    p.add_argument("--output-dir", default="./data_processed/xmy")
    p.add_argument("--synthetic-year", type=int, default=2001)
    p.add_argument("--warm-month-start", type=int, default=6)
    p.add_argument("--warm-month-end", type=int, default=8)
    p.add_argument("--wcdh-alpha", type=float, default=0.8)
    p.add_argument("--tmean-base-c", type=float, default=None, help="Daily-mean hot-day base (default 25, MeteoSwiss level 3).")
    p.add_argument("--min-days", type=int, default=3)
    p.add_argument("--elevation-m", type=float, default=None)
    p.add_argument("--hourly-obs", default=None, help="Observed hourly file; used only for the >=800 m percentile base.")
    p.add_argument("--high-elevation-percentile", type=float, default=93.0)
    p.add_argument("--baseline-start-year", type=int, default=1991)
    p.add_argument("--baseline-end-year", type=int, default=2020)
    p.add_argument("--profiles", default=",".join(SELECTORS))
    p.add_argument("--chunksize", type=int, default=500_000)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    m7 = _load_mod07()
    log = m7.log
    try:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pool = Path(args.candidate_pool)
        daily = m7.load_daily_summary(Path(args.candidate_daily_summary))
        station = sorted(daily["station_id"].dropna().astype(str).unique())[0]
        ref_state = sorted(daily["ref_state"].dropna().astype(str).unique())[0]
        target_state = sorted(daily["target_state"].dropna().astype(str).unique())[0]
        warm = list(range(args.warm_month_start, args.warm_month_end + 1))
        requested = [x.strip() for x in args.profiles.split(",") if x.strip()]
        for r in requested:
            if r not in SELECTORS:
                raise ValueError(f"Unknown heat-dimensions selector '{r}'. Available: {list(SELECTORS)}")

        # Threshold: 25 C, or the local percentile fallback at >= 800 m.
        if args.tmean_base_c is not None:
            base, base_rule = float(args.tmean_base_c), "explicit --tmean-base-c"
        elif args.elevation_m is not None and args.elevation_m >= HIGH_ELEVATION_M:
            if not args.hourly_obs:
                raise ValueError(f"Station at {args.elevation_m:g} m needs --hourly-obs (or --tmean-base-c) "
                                 "for the local percentile base.")
            base = observed_percentile_base(Path(args.hourly_obs), args.high_elevation_percentile,
                                            args.baseline_start_year, args.baseline_end_year)
            base_rule = (f"P{args.high_elevation_percentile:g} of observed JJA daily mean, "
                         f"{args.baseline_start_year}-{args.baseline_end_year} (station >= {HIGH_ELEVATION_M:g} m)")
        else:
            base, base_rule = DEFAULT_BASE_C, "MeteoSwiss level 3 (25 C)"
        log(f"[1/5] hot-day base Tmean = {base:.2f} C ({base_rule}); min event length {args.min_days} d")

        log("[2/5] Seasonal WCDH (hourly, as in script 07) ...")
        daily_adapt = m7.add_adaptive_temperature_columns(daily, alpha=args.wcdh_alpha)
        metrics07, day_lookup = m7.build_candidate_year_metrics(daily_adapt, warm, 30.0, TROPICAL_NIGHT_C, 3, 5, args.min_days)
        metrics07 = m7.enrich_metrics_from_hourly_archive(pool, metrics07, day_lookup, 22, 6, [20.0], args.chunksize)

        log("[3/5] Daily-resolution dimension metrics ...")
        M = daily_metrics(daily, base, args.min_days, warm)
        M = M.merge(metrics07[["model_chain", "source_year", "seasonal_wcdh"]], on=["model_chain", "source_year"], how="left")
        if (M["tropical_night_count"] == 0).all():
            log("      [WARN] no tropical nights at this station/GWL: night selectors are degenerate (ties on 0).")

        log("[4/5] Ranking (rank 1 only) and extracting XMY years ...")
        sel_rows, rank_parts, paths, ties = [], [], {}, {}
        for prof in requested:
            metric, sec, desc, unit = SELECTORS[prof]
            rk = ordered(M, metric, sec)
            rk["profile"] = prof
            rk["selector_set"] = SET_NAME
            rk["primary_metric"] = metric
            rk["primary_metric_value"] = rk[metric]
            rk["metric_unit"] = unit
            rk["stress_function"] = desc
            rk["selection_unit"] = "full_year_candidate:model_chain+source_year"
            rk["rank_within_profile"] = np.arange(1, len(rk) + 1)
            top = rk.iloc[0]
            ties[prof] = tie_report(M, metric, sec)
            log(f"      {prof}: {metric}={top[metric]}, chain={top['model_chain']}, year={int(top['source_year'])} ({ties[prof]['resolved_by']})")
            xmy = m7.stream_full_year_xmy(pool, top, prof, args.synthetic_year, args.chunksize)
            p = out_dir / f"xmy_{prof}_{station}_{ref_state}_to_{target_state}_v4.csv"
            m7.save_csv(xmy, p)
            paths[prof] = str(p)
            sel_rows.append(top)
            rank_parts.append(rk)

        base_name = f"xmy_heatdims_{station}_{ref_state}_to_{target_state}_v4"
        sel = pd.DataFrame(sel_rows).reset_index(drop=True)
        sel_path = out_dir / f"{base_name}_selections.csv"
        m7.save_csv(sel, sel_path)
        m7.save_csv(pd.concat(rank_parts, ignore_index=True), out_dir / f"{base_name}_rankings.csv")
        m7.save_csv(M, out_dir / f"{base_name}_candidate_year_metrics.csv")

        # Coincident chain-years across selectors of this set.
        key = sel["model_chain"] + "|" + sel["source_year"].astype(int).astype(str)
        coincident = {p: [q for q, k2 in zip(sel["profile"], key) if k2 == k and q != p]
                      for p, k in zip(sel["profile"], key)}
        cmp_df = pd.DataFrame({
            "selector_set": SET_NAME, "profile": sel["profile"], "metric": sel["primary_metric"],
            "value": sel["primary_metric_value"], "model_chain": sel["model_chain"],
            "source_year": sel["source_year"].astype(int),
            "coincides_with": ["; ".join(coincident[p]) for p in sel["profile"]],
            "resolved_by": [ties[p]["resolved_by"] for p in sel["profile"]],
        })
        cmp_path = out_dir / f"{base_name}_selector_comparison.csv"
        m7.save_csv(cmp_df, cmp_path)

        manifest = {
            "selector_set": SET_NAME, "description": SET_DESCRIPTION,
            "thresholds": {"tmean_base_c": base, "tmean_base_rule": base_rule, "min_event_days": args.min_days,
                           "tropical_night_c": TROPICAL_NIGHT_C, "warm_months": warm,
                           "extremeness_rank": 1, "wcdh_alpha": args.wcdh_alpha},
            "tie_break": "within-dimension secondary, then model_chain ascending, then source_year ascending",
            "selectors": {p: {"metric": SELECTORS[p][0], "definition": SELECTORS[p][2],
                              "selected": {"model_chain": str(sel.loc[sel['profile'] == p, 'model_chain'].iloc[0]),
                                           "source_year": int(sel.loc[sel['profile'] == p, 'source_year'].iloc[0])},
                              "tie": ties[p], "coincides_with": coincident[p]} for p in requested},
            "outputs": {"xmy_files": paths, "selections": str(sel_path), "comparison": str(cmp_path)},
        }
        (out_dir / f"{base_name}_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        log("[5/5] Done.")
        log(f"Selections: {sel_path}")
        return 0
    except Exception as exc:  # noqa: BLE001
        log(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
