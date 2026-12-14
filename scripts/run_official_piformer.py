#!/usr/bin/env python3
"""Run the unmodified official PiFormer code (third_party/PiFormer) on the 1-deg SCS CSV.

The released repository cannot run as published: exp_main imports PiFormer2-5, which
are not released, and run.py hard-codes CUDA_VISIBLE_DEVICES=4,5,6,7 with multi-GPU
forced on. This wrapper only works around those issues (aliases the missing modules,
single GPU, num_workers=0 on Windows); model, data loader, loss, scheduler, early
stopping and metrics are the official ones.

Usage: python scripts/run_official_piformer.py --len 32 [--seed 1024]
Settings follow the paper (Section 5.3) and run.py's SouthSea block.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "third_party" / "PiFormer"
sys.path.insert(0, str(OFFICIAL))

import models  # noqa: E402
from models import PiFormer  # noqa: E402

for k in range(2, 6):  # unreleased variants referenced by exp_main
    sys.modules[f"models.PiFormer{k}"] = PiFormer
    setattr(models, f"PiFormer{k}", PiFormer)
from exp.exp_main import Exp_Main  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--len", type=int, default=32, help="seq_len = pred_len, as in the paper")
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=20)
    cli = p.parse_args()

    random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)

    args = types.SimpleNamespace(
        is_training=1, model="PiFormer", model_id="repro", data="custom",
        root_path=str(ROOT / "data" / "processed"), data_path="SCS_1deg_1993_2022.csv",
        features="M", target="target", freq="h", checkpoints="./checkpoints/",
        seq_len=cli.len, pred_len=cli.len, d_model=16, d_ff=128, do_predict=False, use_norm=0,
        dropout=0.02, embed="timeF", patch_size=2,
        num_nodes=481, width=20, length=24, patch_width=5, patch_length=6,
        num_workers=0, itr=1, train_epochs=cli.epochs, batch_size=8, patience=5,
        learning_rate=0.001, lradj="TST", use_amp=False, pct_start=0.4,
        use_gpu=torch.cuda.is_available(), gpu=0, use_multi_gpu=False, devices="0",
        test_flop=True,
    )
    out = ROOT / "results" / "repro_official"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)  # the official code writes checkpoints/ results/ test_results/ relative to cwd
    setting = f"SCS1deg_L{cli.len}_seed{cli.seed}"
    exp = Exp_Main(args)
    exp.train(setting)
    exp.test(setting)
    mae, mse, rmse, mape, mspe = np.load(out / "results" / setting / "metrics.npy")
    rec = {"seq_len": cli.len, "pred_len": cli.len, "seed": cli.seed, "mse": float(mse),
           "mae": float(mae), "rmse": float(rmse)}
    (out / f"{setting}.json").write_text(json.dumps(rec, indent=1))
    print("REPRO", rec, flush=True)


if __name__ == "__main__":
    main()
