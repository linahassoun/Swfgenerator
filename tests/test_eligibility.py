"""Station eligibility funnel (CH2025 variables -> SMN inventory -> baseline span)."""
import csv
import json
from datetime import datetime

import pytest

from swfgenerator import eligibility as el

START, END = el.baseline_bounds(1991, 2020)
ALL_CH = ["hurs", "pr", "rsds", "sfcwind", "tas", "tasmax", "tasmin"]


def row(station, parameter, since, till=""):
    return {"station_abbr": station, "parameter_shortname": parameter,
            "data_since": since, "data_till": till}


def full_station(code, since="01.01.1980 00:00", till=""):
    return [row(code, p, since, till)
            for p in ("tre200h0", "ure200h0", "gre000h0", "fkl010h0", "fu3010h0")]


def evaluate(rows, ch=ALL_CH):
    return el.evaluate_station("xyz", "Test (XYZ)", ch, rows, START, END)


def test_baseline_bounds_are_hourly():
    assert START == datetime(1991, 1, 1, 0, 0)
    assert END == datetime(2020, 12, 31, 23, 0)


def test_complete_station_is_eligible():
    res = evaluate(full_station("XYZ"))
    assert res.eligible and res.stage == el.STAGE_ELIGIBLE


def test_missing_ch2025_variable_fails_first_stage():
    res = evaluate(full_station("XYZ"), ch=["pr"])
    assert res.stage == el.STAGE_CH2025
    assert set(res.missing_ch2025) == {"tas", "hurs", "rsds", "tasmax", "tasmin"}


def test_station_not_in_inventory_fails_second_stage():
    res = evaluate([])
    assert not res.in_smn_inventory
    assert res.stage == el.STAGE_INVENTORY
    assert res.missing_hourly == ["tas", "hurs", "rsds", "sfcWind"]


def test_missing_single_variable_is_named():
    rows = [r for r in full_station("XYZ") if r["parameter_shortname"] != "gre000h0"]
    res = evaluate(rows)
    assert res.stage == el.STAGE_INVENTORY and res.missing_hourly == ["rsds"]


def test_series_starting_after_baseline_start_is_flagged():
    # Like HOE: tas starts 1991-11-22, rsds 1992-04-01.
    rows = [row("XYZ", "tre200h0", "22.11.1991 10:00"), row("XYZ", "ure200h0", "22.11.1991 10:00"),
            row("XYZ", "gre000h0", "01.04.1992 00:00"), row("XYZ", "fkl010h0", "22.11.1991 10:00")]
    res = evaluate(rows)
    assert res.stage == el.STAGE_BASELINE
    assert res.flagged_variables == ["tas", "hurs", "rsds", "sfcWind"]
    assert res.series["tas"] == ["tre200h0: 1991-11-22 10:00 -> open"]


def test_start_exactly_at_baseline_start_spans():
    assert evaluate(full_station("XYZ", since="01.01.1991 00:00")).eligible


def test_start_one_hour_late_is_flagged():
    res = evaluate(full_station("XYZ", since="01.01.1991 01:00"))
    assert res.stage == el.STAGE_BASELINE


def test_discontinued_series_is_flagged():
    assert evaluate(full_station("XYZ", till="31.12.2019 23:00")).stage == el.STAGE_BASELINE


def test_end_boundary():
    assert evaluate(full_station("XYZ", till="31.12.2020 23:00")).eligible
    assert evaluate(full_station("XYZ", till="31.12.2020 22:00")).stage == el.STAGE_BASELINE


def test_either_wind_parameter_is_enough():
    rows = [r for r in full_station("XYZ") if r["parameter_shortname"] != "fkl010h0"]
    rows.append(row("XYZ", "fkl010h0", "01.01.2005 00:00"))     # late series
    assert evaluate(rows).eligible                              # fu3010h0 spans the baseline


def test_wind_flagged_when_neither_parameter_spans():
    rows = [r for r in full_station("XYZ") if not r["parameter_shortname"].startswith("f")]
    rows += [row("XYZ", "fkl010h0", "01.01.2005 00:00"), row("XYZ", "fu3010h0", "01.01.2006 00:00")]
    res = evaluate(rows)
    assert res.flagged_variables == ["sfcWind"]


def test_unreadable_date_is_not_a_crash_and_does_not_span():
    rows = [r for r in full_station("XYZ") if r["parameter_shortname"] != "tre200h0"]
    rows.append(row("XYZ", "tre200h0", "not a date"))
    res = evaluate(rows)
    assert res.flagged_variables == ["tas"]
    assert res.series["tas"] == ["tre200h0: unreadable dates"]


def test_parse_inventory_handles_semicolons_and_bom():
    text = "\ufeffstation_abbr;parameter_shortname;data_since;data_till\nSMA;tre200h0;01.01.1980 00:00;\n"
    rows = el.parse_inventory(text)
    assert rows == [{"station_abbr": "SMA", "parameter_shortname": "tre200h0",
                     "data_since": "01.01.1980 00:00", "data_till": ""}]


def catalog(*codes_and_vars):
    return {"stations": [{"code": c, "name": f"{c.upper()} name", "available_variables": v}
                         for c, v in codes_and_vars]}


def test_build_report_matches_codes_case_insensitively_and_builds_funnel():
    cat = catalog(("sma", ALL_CH), ("hoe", ALL_CH), ("nabx", ALL_CH), ("abe", ["pr"]))
    inv = (full_station("SMA")
           + [row("HOE", p, "22.11.1991 10:00") for p in ("tre200h0", "ure200h0", "gre000h0", "fkl010h0")])
    report = el.build_report(cat, inv)
    assert {s.code: s.stage for s in report} == {
        "sma": el.STAGE_ELIGIBLE, "hoe": el.STAGE_BASELINE,
        "nabx": el.STAGE_INVENTORY, "abe": el.STAGE_CH2025}
    steps = el.funnel(report)
    assert [(label, n) for label, n, _ in steps] == [
        ("CH2025 catalog stations", 4), ("all required CH2025 variables", 3),
        ("all required hourly variables in SMN inventory", 2),
        ("hourly series span the baseline", 1)]
    assert steps[2][2] == ["NABX"] and steps[3][2] == ["HOE"]
    assert el.eligible_codes(report) == ["sma"]


def test_baseline_years_are_a_parameter():
    cat = catalog(("hoe", ALL_CH))
    inv = [row("HOE", p, "22.11.1991 10:00") for p in ("tre200h0", "ure200h0", "gre000h0", "fkl010h0")]
    assert el.build_report(cat, inv, 1991, 2020)[0].stage == el.STAGE_BASELINE
    assert el.build_report(cat, inv, 1992, 2020)[0].stage == el.STAGE_ELIGIBLE


def test_main_end_to_end(tmp_path, capsys):
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(catalog(("sma", ALL_CH), ("abe", ["pr"]))), encoding="utf-8")
    inv_path = tmp_path / "inventory.csv"
    lines = ["station_abbr;parameter_shortname;data_since;data_till"]
    lines += [f"{r['station_abbr']};{r['parameter_shortname']};{r['data_since']};{r['data_till']}"
              for r in full_station("SMA")]
    inv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_path = tmp_path / "out" / "eligibility.csv"

    code = el.main(["--catalog", str(cat_path), "--inventory", str(inv_path),
                    "--output", str(out_path)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Baseline:  1991-01-01 00:00 -> 2020-12-31 23:00" in printed
    assert "hourly series span the baseline" in printed

    with out_path.open(encoding="utf-8-sig") as fh:
        rows = {r["code"]: r for r in csv.DictReader(fh)}
    assert rows["sma"]["eligible"] == "True" and rows["abe"]["stage"] == el.STAGE_CH2025
