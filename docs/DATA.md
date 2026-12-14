# Data provenance and access

All input datasets used by ModalCast are publicly available from their original
providers. None of the raw third-party archives or large preprocessed `.npz`
grids (280--630 MB per province) are redistributed in this repository.

## Study provinces and chronological splits

| Code | Province | Primary grid | Split years (Train / Val / Test) |
|---|---|---|---|
| `SCS` | South China Sea | 0.25 deg NOAA OISST v2.1 | 1982--2012 / 2013--2015 / 2016--2025 |
| `CT` | Coral Triangle | 0.25 deg NOAA OISST v2.1 | 1982--2012 / 2013--2015 / 2016--2025 |
| `GBR` | Great Barrier Reef | 0.25 deg OISST + native 5-km CoralTemp subregion | 1982--2012 / 2013--2015 / 2016--2025 |
| `CAR` | Caribbean Sea | 0.25 deg NOAA OISST v2.1 | 1982--2012 / 2013--2015 / 2016--2025 |

All climatologies, anomaly standardizations, damped-persistence coefficients,
and empirical orthogonal function (EOF) bases are fitted strictly within the
chronological training period (`1982--2012`), with zero validation or test
leakage.

## Public data sources and download commands

1. **NOAA OISST v2.1 (daily, 0.25 deg, 1982--2025).**
   Public domain (NOAA NCEI / CoastWatch ERDDAP,
   `https://doi.org/10.25921/RE9P-PT57`).
   ```bash
   python scripts/01_download_oisst.py
   python scripts/01b_fill_gaps.py
   python scripts/02_build_dataset.py
   ```
2. **Climate-mode indices and MJO (ROMI).**
   Derived from OISST (Nino-3.4, DMI, NTA, ATL3) and NOAA PSL Real-time
   OLR-based MJO Index (ROMI):
   ```bash
   python scripts/03_build_climate_indices.py
   python scripts/03b_add_mjo.py
   ```
3. **NOAA Coral Reef Watch 5-km CoralTemp v3.1 and Four-Month Outlook v5.**
   Public domain (NOAA/NESDIS STAR, Skirving et al., 2020,
   `https://doi.org/10.3390/rs12233856`; Liu et al., 2018).
   ```bash
   python scripts/crw_outlook.py fetch
   python scripts/review_data.py
   ```
4. **Reef Check Global Reef Dataset.**
   Provided by the Reef Check Foundation (`https://data.reefcheck.org`,
   CC BY-NC 4.0; accessed via the Aqualink-standardized compilation). Place
   exported CSV files under `data/external/` (kept ignored by `.gitignore`)
   and comply with Reef Check Foundation data-use and citation terms.

## Archived reference results and checkpoints

- `reference_results/` contains compact CSV and JSON summary tables backing
  the manuscript verification script (`scripts/reproduce_reference.py`).
  SHA-256 hashes of every released file are recorded in `MANIFEST.sha256`.
- Full five-seed trained checkpoints and versioned output manifests will be
  publicly archived upon publication; editors and reviewers can request
  temporary archive access through the repository Issues tab during peer
  review.
