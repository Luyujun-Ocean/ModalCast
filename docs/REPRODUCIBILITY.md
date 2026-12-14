# Reproducibility runbook

## Level 1: synthetic demo and unit tests (CPU, no external data)

```bash
python scripts/run_demo.py
pytest
```

This validates:

- exact L2-norm variance normalization (`interpolation_sd`) restoring unit
  marginal variance across bilinearly upsampled coarse grids;
- zero-initialized `ModalDecoder` parity with the wrapped SST backbone,
  deterministic seeded ensemble generation, state-dependent spread, and
  basin-scale EOF noise augmentation (`BasinNoise`);
- exact parameter parity of matched MLP/linear residual controls
  (`MatchedResidual`);
- strictly causal multi-band decomposition, historical analog split safety,
  CRW causal recalibration and Murphy decomposition, and paired moving-block
  bootstrap utilities.

## Level 2: archived manuscript reference verification (CPU)

```bash
python scripts/reproduce_reference.py
```

Using the archived five-seed tables under `reference_results/`, this script
verifies the headline metrics reported in the manuscript and writes
`outputs/verification.json`:

1. Unified five-seed 2016--2025 four-region OISST metrics (`0.572` 84-day DHW
   CRPS, `5.87e-2` Alert Level 1 Brier score, `0.052` regional alert-area CRPS,
   `0.235` `twCRPS_4`), unnormalized control (`0.596`), matched MLP/linear
   residual ablations (`0.583`), no-residual ablation (`0.693`), and basin EOF
   extensions (`0.049` alert-area CRPS);
2. Four-region mean 84-day CRPS comparison against all five 31-year damped
   persistence statistical post-processors (cEMOS, quantile regression,
   EMOS+ECC, EMOS+Schaake, and historical Analog Ensemble);
3. Cross-product 0.25-deg CoralTemp retraining (`0.599` 84-day CRPS);
4. Matched 2018--2025 CoralTemp weekly alert skill under a 14-day observation
   lag (`+0.267` BSS vs. `+0.070--0.080` for causally recalibrated NOAA CRW
   Outlook);
5. Checkerboard ~1 cycle/degree spectral power reduction (`94.5%`) and daily
   Level-4 retrieval error propagation (`|Delta CRPS| < 0.0014`);
6. Deduplicated Reef Check severe-bleaching (>30%) pooled ROC-AUC (`0.798`,
   `0.813`, `0.770` at 28, 56, and 84 days) and warming-adjusted rolling
   30-year climatology skill (`+0.224` CRPSS).

## Level 3: full training and evaluation pipeline (GPU + public datasets)

After downloading and building the public datasets listed in `docs/DATA.md`:

1. Train the five-seed variance-normalized ModalCast ensemble (`seeds 2026--2030`,
   regions `SCS`, `CT`, `GBR`, `CAR`):
   ```bash
   python train.py --region GBR --model itransformer --smd --variance_norm \
       --members 8 --loss crps --pred_len 84 --eval_horizons 28,56,84 \
       --seed 2026 --tag modalcast_vnorm
   ```
2. Run multi-seed benchmarks, 31-year DP post-processing, 14-day-lagged CRW
   comparisons, fixed-marginal member-permutation ablations, and Reef Check
   diagnostics via `scripts/review_inference.py`, `scripts/review_postproc.py`,
   `scripts/review_crw.py`, `scripts/review_diagnostics.py`,
   `scripts/fixed_marginal_permutation_ablation.py`, and
   `cloud/run_tgrs_major.py`.
3. Verify the synthetic AR(1) HotSpot analytical propositions with
   `scripts/eaai_synthetic.py` and `scripts/theory_check.py`.

## Release integrity check

```bash
python scripts/audit_release.py
```

Verifies that no manuscript figures, rendered PDFs, embedded documentation
images, credentials, local user paths, or files >= 50 MB are present in the
working tree.
