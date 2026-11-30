# Research plan

Duration: 3 to 6 months. The 3-month version covers Phases 1 to 4. Phases 5 and 6 extend it to 6 months.

Status (2026-11-30): literature review, bibliography, pre-registered protocol, site table (1,376 sites), covariates for 197 sites, model, grid and detector code with tests exist. No model has been fitted or trained. This plan states intent and not results. Differences between the protocol and the code are listed in the protocol deviation log.

## Aim

Measure how well satellite-derived and gridded covariates predict reef fish biomass at survey sites, how well the predictions transfer to unsurveyed reefs, and how much uncertainty an upscaled map carries. Add an underwater-video counting baseline as a separate component.

## Phase 1: data audit (weeks 1 to 3)

- Identify open reef fish survey tables that need no login, and record licence, citation, coverage and size for each.
- Decide the primary source and the fallback described in `docs/experimental_protocol.md`, Section 2.
- Obtain length-weight parameters, record the version, and measure the share of biomass that depends on genus-level or family-level fallback.
- Output: `docs/data_card.md` (sources, licences, units), a first `sites` table, and a count of sites per region and year.
- Stop condition: if fewer than 100 sites meet the inclusion rules, report this and switch to the reduced analysis in Section 7 of the protocol.

## Phase 2: covariates (weeks 3 to 6)

- Build the per-site covariate table: SST, chlorophyll-a, depth, distance to coast, human population, travel time, Sentinel-2 habitat metrics.
- Check each covariate against known ranges and plot maps for visual inspection.
- Test for temporal leakage: no covariate window may end after the survey date.
- Output: `src.covariates.build`, unit tests, a covariate table saved with a hash.

## Phase 3: spatial cross-validation and baselines (weeks 6 to 9)

- Implement block construction, repeated fold assignment and the random k-fold reference.
- Fit M0, M0b, M1 and M2 and report spatial-CV RMSE and R2.
- Output: a first results table and the optimism gap between random and spatial CV (hypothesis H1).

## Phase 4: tree models, intervals and group analysis (weeks 9 to 13)

- Fit M3 and M4 with nested tuning.
- Compute the three interval types and their coverage on held-out blocks.
- Run drop-group and single-group analyses.
- Output: results for hypotheses H2 to H4, written up as they came out, including null results.

## Phase 5: upscaling (weeks 13 to 18)

- Prepare the reef prediction grid and its covariates.
- Predict, compute the area of applicability, and aggregate uncertainty by block resampling.
- Output: map figures with masked cells, a table of total predicted biomass inside the area of applicability with intervals, and the share of cells outside it.

## Phase 6: video baseline and write-up (weeks 18 to 24)

- Use the Brackish detection dataset (0.54 GB, downloaded); DeepFish (7.6 GB) is deferred.
- Train and evaluate the detector and counter on clip-level splits. Report mAP at IoU 0.5 and count MAE.
- Write the final report, with limits, a data availability section and the deviation log.

## Extension: productivity

After the biomass comparison, a productivity response (mass of new tissue per area and time) is planned with growth and mortality assumptions in the manner of the `rfishprod` package. See `docs/experimental_protocol.md`, Section 14. No work has started.

## Deliverables

- Code with tests under `src/` and `tests/`.
- `docs/data_card.md`, `docs/experimental_protocol.md`, results tables under `results/`, figures under `figures/`.
- A short methods report that states what was found, what was not found, and the limits.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| No open regional site table | Use the fallback source and report the regional result as extrapolation |
| Small number of sites | Reduced tuning grids, exploratory label, wider intervals reported |
| Licence restricts reuse | Keep the raw data out of the repository and publish only derived summaries that the licence allows |
| Satellite data gaps over turbid water | Buffer statistics, masking rules in the data card, covariates dropped above 20% missing |
| Video dataset too large for the download limit | Choose a smaller dataset, or leave the component unevaluated and say so |
| Spatial CV optimism or pessimism | Report random and spatial CV together and state the inference target |

## Compute

A single GPU with 8 GB memory is sufficient. The tabular models run on CPU. Only the video detector uses the GPU, in jobs shorter than 10 min.
