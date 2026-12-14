# Verification record

Release verification was completed on 2026-12-15 with Python 3.13.5, NumPy
2.3.5, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, and PyTorch 2.11.0
(CUDA 12.8).

| Check | Result |
|---|---|
| Synthetic demo (`scripts/run_demo.py`) | Pass (27,089 decoder parameters; member-wise vs. mean-SST DHW verified) |
| Unit tests (`pytest`) | 19 passed |
| Archived manuscript reference checks (`scripts/reproduce_reference.py`) | Pass; 24/24 headline checks within tolerance |
| Sensitive-information, local-path, and figure scan (`scripts/audit_release.py`) | Pass |
| Visual / figure / PDF files in repository | None |
| Files at least 50 MB | None |

Generated verification reports are written under the ignored `outputs/`
directory. SHA-256 checksums for every released file are recorded in
`MANIFEST.sha256`.
