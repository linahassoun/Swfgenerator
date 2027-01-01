# Swfgenerator

Research-grade engine for generating **future Swiss weather files** (FRY =
Future Representative Year, XMY = eXtreme Meteorological Year) plus
**ASHRAE-style climatic design conditions / DDY** for building performance
simulation (Honeybee / OpenStudio / EnergyPlus).

The pipeline applies CH2025 climate deltas to MeteoSwiss observations
(Delta Morphing) at Global Warming Levels (GWL), and produces EPW + DDY bundles
with validation reports and machine-readable summaries. An optional static
**frontend dashboard** visualizes the generated results.

## Architecture

```
src/swfgenerator/      # computational engine (config-driven, station-agnostic)
  cli.py               #   argument parsing -> orchestrator (no algorithms here)
  config.py            #   YAML config loader + schema
  stations.py          #   Switzerland-wide station registry / reference resolution
  orchestrator.py      #   stage ordering; invokes validated legacy scripts (subprocess)
  registry.py          #   station registry, reference download/verification, expected outputs
  epw_ddy.py           #   opt-in per-EPW DDYs (chain / single-year modes)
  design_conditions.py #   thin adapter re-exporting validated 09b functions
  resources/reference/ #   bundled reference DDY templates (Zurich, Basel)
legacy/scripts/        # original, VALIDATED numbered pipeline (00..13, 09b, run_batch)
configs/examples/      # example workflow configs (Zurich/SMA as example only)
data/reference/        # versioned reference DDY templates (+ README)
frontend/              # optional visualization dashboard (consumes JSON/CSV outputs)
docs/                  # release notes / methodology
tests/                 # validation-first test suite
```

The Python package is the **computational engine**; the frontend is a
**visualization layer** that consumes the generated JSON / CSV / reports. There
is no backend server, database, or task queue.

## Install

```bash
python3 -m pip install -e .
python3 -c "import swfgenerator; print(swfgenerator.__version__)"
swfgenerator --help
```

## CLI

```bash
swfgenerator info              --config configs/examples/zurich_gwl2.yaml
swfgenerator full              --config configs/examples/zurich_gwl2.yaml
swfgenerator fetch             --config configs/examples/zurich_gwl2.yaml
swfgenerator build-candidates  --config configs/examples/zurich_gwl2.yaml
swfgenerator select-years      --config configs/examples/zurich_gwl2.yaml
swfgenerator write-epw         --config configs/examples/zurich_gwl2.yaml
swfgenerator design-conditions --config configs/examples/zurich_gwl2.yaml
swfgenerator validate          --config configs/examples/zurich_gwl2.yaml
swfgenerator summary           --config configs/examples/zurich_gwl2.yaml
```

All stages support `--dry-run` (print the exact commands) and `--force` /
`--overwrite` (off by default — existing outputs are not clobbered). Paths are
resolved from the project root / config / packaged resources, never from the
current working directory.

## Station workflow and XMY selector sets

One command generates every file for one station from the station registry
(`data/stations_registry.json`), for the default GWLs or the ones given with `--gwl`:

```bash
swfgenerator station list                       # supported stations
swfgenerator station sma --gwl gwl2.0 --dry-run # print the commands only
swfgenerator station sma --gwl gwl2.0           # FRY + XMY EPWs, DDY, run summary
```

Reference EPW/DDY files are downloaded when missing. Finished stages are skipped on a
rerun; `--force` regenerates everything, including the slow data fetch. Selecting an XMY
streams the candidate pool once per selector, so the selection step takes minutes.

### XMY selector sets

The candidate pool holds every combination of a CH2025 model chain (a global-model /
regional-model pair; 21 at SMA gwl2.0) and an observed year of the baseline period
(1991-2020): 630 candidates. An XMY is the single most extreme candidate ("rank 1")
for one definition of extremeness, written out as an intact 8760-hour EPW. Two sets of
definitions are available. `--selector-set` (or `selector_set:` in the config) chooses
which are generated:

| Set | Selectors | Output prefix |
|---|---|---|
| `cdh-windows` (default) | `seasonal_warm`, `peak_event`, `sustained_heat`, `nocturnal_heat` (see below) | none, e.g. `peak_event_...` |
| `heat-dimensions` | `seasonal_warm`, `intensity_3day`, `persistence_hotspell`, `hot_day_count`, `night_persistence`, `night_intensity`, `tropical_night_count` (see below) | `heatdims_` |
| `both` | all of the above | both prefixes |

```bash
swfgenerator station sma --gwl gwl2.0 --selector-set heat-dimensions
swfgenerator station sma --gwl gwl2.0 --selector-set both
```

**`cdh-windows`.** CDH = cooling degree-hours above 26 C unless stated.
- `seasonal_warm`: highest warm-season (June-August) WCDH, a CIBSE adaptive-comfort measure
  that sums the squared hourly excess of temperature over a running-mean comfort
  temperature (`0.33 * Trm + 18.8`, alpha 0.8).
- `peak_event`: highest CDH summed over any 3 consecutive days.
- `sustained_heat`: highest total CDH of a single heatwave event, where an event is a run of
  at least 3 days with daily maximum >= 30 C.
- `nocturnal_heat`: highest summer night-time CDH above 20 C (hours 22:00-06:00).

**`heat-dimensions`.** One selector per aspect of a hot summer, all on June-August daily
values, with thresholds taken from MeteoSwiss. A hot day has a daily mean >= 25 C, a
tropical night has a daily minimum >= 20 C, and an event lasts at least 3 days.
- `seasonal_warm`: the same WCDH as above.
- `intensity_3day`: highest mean of the daily mean temperature over 3 consecutive days.
- `persistence_hotspell`: longest run of consecutive hot days.
- `hot_day_count`: number of hot days.
- `night_persistence`: longest run of consecutive tropical nights.
- `night_intensity`: highest mean of the daily minimum over 3 consecutive nights.
- `tropical_night_count`: number of tropical nights.

Ties at rank 1 are resolved in this order: first a within-dimension secondary (second-longest
run for `persistence_hotspell` and `night_persistence`, number of distinct hot episodes for
`hot_day_count`, number of distinct runs of at least 3 tropical nights for
`tropical_night_count`; the other selectors are continuous and have none), then model-chain name
and observed year in ascending order. Every rank-1 tie is recorded in the manifest.

Stations at 800 m or above are meant to use the P93 of the observed June-August daily
mean as the hot-day base instead of 25 C. This path has not yet been run on a
high-elevation station: it reads the observed hourly file and expects year, month, day and
a temperature column. Pass `--tmean-base-c` to `07b_select_xmy_heat_dimensions_v4_1.py`
to set the base directly. At such stations tropical nights barely occur, so the night
selectors tie on zero; the script warns when that happens.

Per station and GWL, `data_processed/xmy/` receives a selections file and a candidate-year
metrics file. For `heat-dimensions` it also receives `*_manifest.json` (set description,
thresholds, ties) and `*_selector_comparison.csv` (one row per selector, listing which
selectors picked the same chain-year).

Different definitions can select the same chain-year. Each selector still gets its own EPW,
so check the comparison file before simulating two identical files twice.

### Per-EPW design days (opt-in)

```bash
swfgenerator per-epw-ddy --config configs/examples/zurich_gwl2.yaml --gwl gwl2.0 --selector-set both --mode chain
```

- `chain`: multi-year DDY of the model chain the EPW was drawn from (that chain's 30
  baseline years, through the validated `09b` routine). It describes the chain's climate
  at the GWL, not the single year in the EPW, so EPWs from the same chain get the same
  DDY. FRY is skipped in this mode because it mixes chains.
- `single-year`: DDY from the EPW's own 8760 hours, FRY included. Approximate: no return
  periods, not comparable to the GWL DDY.

The GWL DDY (`outputs/design_conditions/<code>_<gwl>.ddy`) uses all chains and does not
depend on the selector set. Per-EPW DDYs go to
`outputs/design_conditions/per_epw/chain/` and `.../single_year/`.


## Station switching

Stations are driven by config, not hardcoded. Edit the `station:` block (code,
name, lat/lon, elevation, timezone, source ids, optional reference EPW/DDY) or
point `--config` at another file. Zurich/SMA appears only in the example config,
tests, docs, and bundled reference resources. If a station has no reference DDY,
future design-day generation **fails by default** rather than silently borrowing
another station's values; an explicit `design_conditions.reference_fallback.allow`
is required to override.

## Data access

The default workflow fetches CH2025 / MeteoSwiss data via the existing API /
remote-access stages (`00`, `01`, `04*`). Cache is configurable (`data_source.cache`).
Local files are optional overrides for debugging, not a default requirement.

## Validated behavior (must not regress)

- **EPW writer** (`legacy/scripts/09_write_epw_v4.py`): reference-based carrier;
  morphs DB/RH/GHI; derives DP/DHI/DNI; inherits pressure/wind/sky/visibility/
  weather/precipitation; solar-closure / night-zero / DHI<=GHI / DNI-cap
  diagnostics; batch EPW export requires `--reference-epw`.
- **Design conditions** (`legacy/scripts/09b_compute_design_conditions.py`):
  future mode uses the multi-year morphed pool (never a single FRY/XMY/EPW year);
  per-chain-then-average; psychrolib; pressure from elevation (never 101325 Pa);
  Gumbel with sqrt(6)/pi; reference DDY required unless explicit fallback; Zurich
  reference DDY = 114 objects, generated functional subset = 72, Honeybee
  survivors = 31, 6 ClearSky, annual cooling July tau 0.407/2.321, month-specific
  monthly tau; no silent fallback.

These algorithms are wrapped, not reimplemented. See `legacy/scripts/README_LEGACY.md`.

## Tests

```bash
python3 -m pytest tests
```

Covers the Gumbel table, Zurich DDY parser counts/tau, reference-fallback policy,
config loading / station-agnostic core, and CLI dry-run. Heavy end-to-end runs
are marked `integration` and deselected by default.

## Known limitations / TODO

- The new CLI's data->EPW chain currently delegates to the monolithic legacy
  `run_batch_pipeline_v4_1.py`; granular single-stage execution of that chain is
  a TODO. Design-conditions, validate, and summary are wired directly.
- `epw_writer.morphed_fields` and `data_source.local_overrides` are reserved
  config fields (surfaced via `swfgenerator info`), not yet wired per-stage.
- `summary` currently shows the legacy script contract; wiring its output paths
  from `output.root` is a TODO.
- `legacy/scripts/07b_select_xmy_heat_dimensions_v4_1.py` is new and not part of the
  validated original chain. It reuses script 07's WCDH and extraction functions. Its unit
  tests use synthetic data; on SMA gwl2.0 its selections were checked against an independent
  daily-resolution diagnostic (the seasonal selector uses hourly WCDH, so it can differ from
  a daily proxy).
- The run summary (`run_summary.json`) is built from one XMY selections file: the
  `cdh-windows` file in `cdh-windows` and `both` runs, the `heat-dimensions` file in
  `heat-dimensions` runs. In `both` runs the `heatdims_*` selectors are not wired into its
  selection cards and scores.
- The 800 m or above hot-day base (observed-percentile fallback) has not been exercised on a
  real high-elevation station.
