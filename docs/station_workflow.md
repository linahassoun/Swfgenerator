# Station workflow

Generate every file for one station with one command:

```
swfgenerator station list                  # supported stations (and why others are not)
swfgenerator station reh                   # all GWLs: FRY + 4 XMY EPWs, DDY, run summary
swfgenerator station reh --gwl gwl2.0      # only some GWLs (repeat or comma-separate)
swfgenerator station reh --dry-run         # print what would run, change nothing
```

`station <code>` does the following, in order:

1. Looks the station up in `data/stations_registry.json`.
2. Downloads the OneBuilding reference EPW/DDY if they are missing and checks them against the
   SHA-256 values in the registry (`--no-verify` skips the check).
3. Writes `station_metadata/<code>.json` with the registry's elevation and WMO id. The legacy
   batch would otherwise create that file with elevation 0 and no WMO id.
4. Runs the full workflow for the chosen GWLs. Finished design-condition outputs are skipped;
   `--force` regenerates them.
5. Lists any expected file that is missing. The exit code is 0 only if everything is present.

Existing YAML configs and the stage commands (`full`, `design-conditions`, ...) still work.

## Which stations are supported

A station needs (a) all of `tas, hurs, rsds, tasmax, tasmin` in CH2025, (b) the hourly SMN
variables, with series covering the baseline (1991-2020), and (c) a reference EPW/DDY.
`python -m swfgenerator.eligibility` evaluates (a) and (b) and records the SHA-256 of the
inventory it used. Stations that fail (b) are listed with the reason in `station list`.

## Rebuilding the registry

```
python -m swfgenerator.eligibility --catalog frontend/data/stations_catalog.json --output station_eligibility.csv
python -m swfgenerator.registry build --catalog frontend/data/stations_catalog.json \
    --eligibility station_eligibility.csv \
    --zip-url LIE_VA_Vaduz.069900_TMYx.2011-2025=<download URL>
```

The builder reads the reference files in `data/reference/<code>/` (SMA lives in `zurich/`),
takes elevation and WMO id from them, finds the download URLs on the OneBuilding index page,
and records the file hashes. SMA keeps the thesis elevation of 555.6 m.

## Cloud cover

The batch looks for cloud-cover data for the hourly observation table: first the station's
own visual observations (cheap), then a fallback. Satellite-derived cloud cover is **off by
default**; enable it with `run_batch_pipeline_v4_1.py --cloudcover-satellite`. It needs
`pip install xarray netCDF4`, downloads about 27 GB of NetCDF files, and covers 2004-2020 only.

In the runs checked so far (SMA with visual observations, REH without), the sky cover and
horizontal infrared in the final EPW were identical to the reference EPW. The cloud columns
appear in the intermediate tables and in the dashboard's cloud chart, not in the EPW or
DDY files, and the selection of FRY and XMY years does not use them. A station without any
cloud source is tried once per run, not once per GWL.

## Known limits

- Solar optical depths (tau) are inherited from the station's present-day reference DDY.
- Stations without cloud-cover observations use the fallback sky-cover handling.
- The reference files come from Climate.OneBuilding.org; check its terms before redistributing them.
