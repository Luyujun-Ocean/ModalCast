"""Multi-band features sum to the anomaly and are causal (no data after the issue date).
Run: python tests/test_bands.py [REGION]  (default SCS; needs data/processed/<REGION>_025.npz)"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coral.data import RegionData  # noqa: E402


def main():
    d = RegionData(sys.argv[1] if len(sys.argv) > 1 else "SCS", 84, 28, norm="anom")
    s = d.splits["test"].starts[:8]
    bands = d.batch_bands(s)
    x, _ = d.batch(s)
    err_sum = (bands.sum(1) - x).abs().max().item()
    assert err_sum < 1e-4, err_sum

    # corrupt every day that is in the future for all samples; features must not change
    first = int(s.max())
    d.x[first:] = torch.randn_like(d.x[first:]) * 100
    del d._cx
    err_causal = (d.batch_bands(s) - bands).abs().max().item()
    assert err_causal == 0.0, err_causal
    print(f"PASS: band sum error {err_sum:.1e}, change after corrupting the future {err_causal}")


if __name__ == "__main__":
    main()
