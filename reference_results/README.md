# Reference results manifest

This directory holds compact, archived five-seed CSV and JSON summary tables
backing the verification checks in `scripts/reproduce_reference.py`:

- `metrics_final.csv`: unified five-seed (2026--2030) per-region and per-lead
  metrics on 2016--2025 test reef cells across `oisst`, `coraltemp`, and
  `native5km` datasets (ModalCast variance-normalized, basin EOF extensions,
  residual/coherence ablations, and seven SST backbones).
- `neural_reference_metrics.csv`: unified five-seed deep probabilistic and
  remote-sensing SST baseline summaries.
- `postproc31/`: per-region 31-year cross-validated damped-persistence
  post-processing outputs (direct censored EMOS, quantile regression,
  EMOS+ECC, EMOS+Schaake, historical Analog Ensemble) and split audits.
- `crw_calibrated_comparison.json` and `crw_bss_by_year.csv`: matched
  2018--2025 CoralTemp weekly alerts under 0- and 14-day observation lags
  compared against raw and causally recalibrated NOAA CRW Outlook v5.
- `crw_rev_vnorm.json`: potential and actual relative economic value (REV) on
  matched CoralTemp alerts.
- `ecology_fig8_vnorm.json`: deduplicated *in situ* Reef Check ROC-AUC across
  bleaching severity tiers and 38 region--year clusters.
- `spatial_spectra.json`: 2-D spatial power spectrum diagnostics around
  ~1 cycle/degree comparing unnormalized and variance-normalized bilinear
  forcing.
- `l4_propagation.json`: daily Level-4 OISST analysis error propagation into
  84-day DHW CRPS and Alert Level 1 Brier scores.
- `pofd_vnorm_5seed.json`: pooled 84-day hit rates at 5% and 10% POFD.
- `product_break_2016.json`: pre- and post-2016 OISST vs. CoralTemp offset
  diagnostics.
- `extra_manuscript_metrics_vnorm.json`: warming-adjusted climatology skill
  (fixed, linear trend, causal rolling 30-year), reliability curves, Alert
  Level 2 metrics, and initial-state stratification.
- `table1_study_areas.csv` and `learned_modes.csv`: study-province metadata and
  learned modal timescales.
