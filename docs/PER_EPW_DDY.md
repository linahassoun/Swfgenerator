# A DDY for every EPW (opt-in)

The standard run writes one **multi-year DDY per station x GWL** (`<code>_<gwl>.ddy`).
That file is unchanged. This optional step adds a DDY next to each EPW, in two modes.

| | `chain` | `single-year` |
|---|---|---|
| Built from | all 30 baseline years of the model chain(s) the XMY was drawn from | the EPW's own 8760 hours |
| Method | the validated `09b` routine on the filtered candidate pool (same gates, tau/wind/structure from the reference DDY) | the same `09b` routine on one year |
| Return periods (Gumbel) | yes | **no** (needs >= 8 years) |
| Comparable to the GWL DDY / ASHRAE tables | yes, in kind (one chain instead of 21) | **no**, one selected year (XMY years are chosen as extremes, so tails run hotter than multi-year values) |
| FRY | skipped (FRY can mix chains) | yes |
| Use it for | sizing that should match the XMY's climate | tools that insist on a DDY for exactly the simulated weather |

`chain` describes the chain's climate at the GWL, not the single year inside the EPW.
`single-year` is an approximation and says so in its header and `*_per_epw_ddy.json`.

## Run

```powershell
# after a normal run, for one config
swfgenerator per-epw-ddy --config configs\zurich_gwl2.yaml --mode both
swfgenerator per-epw-ddy --config configs\zurich_gwl2.yaml --mode chain --gwl 2.0

# or as part of a station run
swfgenerator station sma --gwl gwl2.0 --per-epw-ddy both
```

Options: `--mode chain|single-year|both` (default `both`), `--gwl`, `--dry-run`, `--force`
(existing files are skipped otherwise).

## Output

```
outputs/design_conditions/<code>_<gwl>.ddy                      GWL DDY (unchanged)
outputs/design_conditions/per_epw/chain/<epw-stem>.ddy          + _design_conditions.json/.csv, _validation.md, _per_epw_ddy.json
outputs/design_conditions/per_epw/single_year/<epw-stem>.ddy    same set
```

`<epw-stem>` is the EPW file name without `.epw`, so each DDY pairs with its EPW.

## Notes

- The EPW's own `DESIGN CONDITIONS` header line is not changed by this step.
- Chains are read from `data_processed/xmy/xmy_<profile>_<code>_<ref>_to_<gwl>_v4.csv`
  (`source_model_chain`); the pool is `data_processed/hourly_future_candidates/...`.
- `09b` computes return periods in its cross-chain average even for one year (all equal
  to the annual maximum). Single-year mode removes them from the JSON and CSV.
