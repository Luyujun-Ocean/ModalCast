#!/usr/bin/env python3
"""Multi-GPU cloud scheduler & report builder for the TGRS Major Revision experiment suite.

Groups (independently runnable via --groups G1_POSTPROC ...):
  G0_BASE_EXPORTS   Idempotently export base rev_*.npz from bundled eaai checkpoints if absent
  G1_POSTPROC       M3(b) Direct DHW cEMOS, Direct DHW QReg, EMOS+Schaake, EMOS+ECC, AnalogEns
                          (on damped persistence, point iTransformer x3 seeds, ModalCast frozen mu_n x3 seeds)
  G2_NOISE_ABL      M3(a) Exact frozen-mu_n noise swap (time_only, space_only, iid_gauss, post-hoc AR1)
                          + end-to-end time_only & space_only ablations (4 regions x 3 seeds)
  G3_CRW_REALTIME   M4(a)(b)(c) 14-day observation-lag real-time equivalent comparison vs CRW Outlook
                          + reliability diagrams, Murphy Brier decomposition, Liu et al. (2018) audit
  G4_BACKBONE_DIAG  M2(a)(c) Climate-covariate (--telelag) iTransformer point & SMD + 50-epoch regularized
                          point iTransformer diagnostic (4 regions x 3 seeds)
  G5_TAU_INIT       M8(a) Modal timescale initialization sensitivity (tau_init: 30to30, 2to30, 100to400; 4x3)
  G6_TMDM_SEEDS_TW  M3(c) Fair TMDM (frozen pre-trained iTransformer base, lr=3e-4, wd=0.01)
                    M6(c) Extra seeds 2029-2030 for ModalCast full + 5 seeds (2026-2030) for DP+SMD
                    M10(a) Strictly proper threshold-weighted CRPS (--loss_w tw) ModalCast (4x3)
  G7_DIAGNOSTICS    M5(a)(b), M6(b)(d), M7(b), M8(a)(b), M9, M10(c) complete diagnostic suite

Usage on cloud server (from coral_forecast/):
  python cloud/run_tgrs_major.py --dry_run
  python cloud/run_tgrs_major.py --slots 3
  python cloud/run_tgrs_major.py --slots 3 --groups G0_BASE_EXPORTS G1_POSTPROC G2_NOISE_ABL G3_CRW_REALTIME
  python cloud/run_tgrs_major.py --report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_specs as R  # noqa: E402
import run_all as RA  # noqa: E402
import run_revision as RV  # noqa: E402

TAG_ORIG = "eaai"
TAG_MAJ = "tgrsmaj"
SEEDS = [2026, 2027, 2028]
EXTRA_SEEDS = [2029, 2030]
LEAD = 84

IT = "--model itransformer --d_model 256 --eval_horizons 28,56,84"
ENS = " --members 8 --loss crps"
FULL_SPEC = IT + " --decoder modal" + ENS
DET_SPEC = IT

ALL_GROUPS = (
    "G0_BASE_EXPORTS",
    "G1_POSTPROC",
    "G2_NOISE_ABL",
    "G3_CRW_REALTIME",
    "G4_BACKBONE_DIAG",
    "G5_TAU_INIT",
    "G6_TMDM_SEEDS_TW",
    "G7_DIAGNOSTICS",
)

OUT_ROOT = R.ROOT / "results" / "tgrs_major"
SUMMARY_JSON = OUT_ROOT / "summary.json"
SUMMARY_MD = OUT_ROOT / "summary.md"


def orig_stem(region: str, spec: str, seed: int) -> str:
    return R.stem(region, spec, TAG_ORIG, seed, LEAD)


def maj_stem(region: str, spec: str, seed: int, tag: str = TAG_MAJ) -> str:
    return R.stem(region, spec, tag, seed, LEAD)


def export_job(name: str, region: str, src: list[str], out_name: str, requires: list[Path], prio: float, mem: float = 6.0):
    return RV.script_job(
        name,
        ["scripts/rev_members.py", "--region", region, *src],
        [R.ROOT / "exports" / region / out_name],
        requires=requires,
        cost=prio,
        mem=RV.memf(region, mem),
    )


def build(groups):
    jobs = []
    g0_outputs = []
    g1_outputs = []
    g2_outputs = []
    g5_outputs = []

    # ------------------------------------------------------------------ G0: Base exports (skip if present)
    if "G0_BASE_EXPORTS" in groups:
        base_specs = [
            ("full", FULL_SPEC, False),
            ("det", DET_SPEC, True),
            ("gaussnoise", IT + " --decoder modal --noise gauss" + ENS, False),
            ("nores", IT + " --decoder modal --no_residual" + ENS, False),
            ("nsgeo", IT + " --decoder modal --noise_state geo" + ENS, False),
            ("gausshead", IT + " --decoder gauss" + ENS, False),
            ("tokn", IT + " --token_noise" + ENS, False),
        ]
        for r in R.REGIONS:
            for nm, extra, outf in (
                ("dp_ar", ["--ref", "dampedpersist", "--ar"], "rev_ar_dampedpersist_S84.npz"),
                ("lim", ["--ref", "lim"], "rev_lim_S84.npz"),
            ):
                j = export_job(f"G0_stat/{r}/{nm}", r, extra, outf, [], prio=9950, mem=6)
                jobs.append(j)
                g0_outputs += j.outputs
            for v, spec, is_det in base_specs:
                for s in SEEDS:
                    st = orig_stem(r, spec, s)
                    ckpt = R.ROOT / "checkpoints" / r / f"{st}.pt"
                    if not ckpt.exists():
                        continue
                    if is_det:
                        j = export_job(f"G0_pt/{r}/{st}", r, ["--point", st], f"rev_pt_{st}.npz", [], prio=9900, mem=6)
                    else:
                        j = export_job(f"G0_ens/{r}/{st}", r, ["--run", st], f"rev_ens_{st}.npz", [], prio=9900, mem=6)
                    jobs.append(j)
                    g0_outputs += j.outputs

    # ------------------------------------------------------------------ G1: M3(b) Competitive post-processing
    if "G1_POSTPROC" in groups:
        pp_dir = OUT_ROOT / "postproc"
        for r in R.REGIONS:
            j = RV.script_job(
                f"G1_postproc/{r}/dp",
                ["scripts/tgrs_major_postproc.py", "--region", r, "--source", "dp", "--out_dir", str(pp_dir)],
                [pp_dir / f"postproc_{r}_dp.json"],
                requires=[],
                cost=9600,
                mem=RV.memf(r, 6),
            )
            jobs.append(j); g1_outputs += j.outputs
            for src in ("det", "modal_mu"):
                for s in SEEDS:
                    j = RV.script_job(
                        f"G1_postproc/{r}/{src}_s{s}",
                        ["scripts/tgrs_major_postproc.py", "--region", r, "--source", src,
                         "--seed", str(s), "--out_dir", str(pp_dir)],
                        [pp_dir / f"postproc_{r}_{src}_s{s}.json"],
                        requires=[],
                        cost=9500 - (50 if src == "det" else 0),
                        mem=RV.memf(r, 6),
                    )
                    jobs.append(j); g1_outputs += j.outputs

    # ------------------------------------------------------------------ G2: M3(a) Same-mean-path noise disentanglement
    if "G2_NOISE_ABL" in groups:
        for r in R.REGIONS:
            for s in SEEDS:
                full_st = orig_stem(r, FULL_SPEC, s)
                # (1) Frozen mu_n + post-hoc AR(1) (inference only)
                j_ar = export_job(
                    f"G2_fmean_ar1/{r}/s{s}",
                    r,
                    ["--run", full_st, "--ar", "--name", f"rev_m3a_fmean_ar1_{full_st}"],
                    f"rev_m3a_fmean_ar1_{full_st}.npz",
                    [],
                    prio=9300,
                    mem=6,
                )
                jobs.append(j_ar); g2_outputs += j_ar.outputs

                # (2) Frozen mu_n + noise-only training (time_only, space_only, iid_gauss)
                for vi, nk in enumerate(("time_only", "space_only", "gauss")):
                    spec = (f"{IT} --decoder modal --noise {nk}{ENS} "
                            f"--freeze_mean_from {full_st} --stop_metric dhw_crps")
                    prio = 9200 - 30 * vi
                    jt = RV.train_job(f"G2_fmean_{nk}", r, spec, TAG_MAJ, s, LEAD)
                    jt.cost = prio
                    jt.mem = RV.memf(r, 7)
                    jobs.append(jt)
                    st = maj_stem(r, spec, s)
                    jx = export_job(f"G2X_fmean_{nk}/{r}/s{s}", r, ["--run", st], f"rev_ens_{st}.npz",
                                    jt.outputs, prio=prio + 5, mem=6)
                    jobs.append(jx); g2_outputs += jx.outputs

                # (3) End-to-end trained time_only and space_only (fills main ablation table)
                for vi, nk in enumerate(("time_only", "space_only")):
                    spec = f"{IT} --decoder modal --noise {nk}{ENS}"
                    prio = 8400 - 30 * vi
                    jt = RV.train_job(f"G2_e2e_{nk}", r, spec, TAG_MAJ, s, LEAD)
                    jt.cost += prio
                    jobs.append(jt)
                    st = maj_stem(r, spec, s)
                    jx = export_job(f"G2X_e2e_{nk}/{r}/s{s}", r, ["--run", st], f"rev_ens_{st}.npz",
                                    jt.outputs, prio=prio + 5, mem=6)
                    jobs.append(jx); g2_outputs += jx.outputs

    # ------------------------------------------------------------------ G3: M4 CRW 14-day real-time lag + audit
    if "G3_CRW_REALTIME" in groups:
        crw_out = OUT_ROOT / "crw_realtime" / "crw_realtime_summary.json"
        jobs.append(RV.script_job(
            "G3_crw_realtime",
            ["scripts/tgrs_major_crw_realtime.py", "--out_dir", str(crw_out.parent)],
            [crw_out],
            requires=[],
            cost=9400,
            mem=8.0,
        ))

    # ------------------------------------------------------------------ G4: M2(a)(c) Covariates & long training
    if "G4_BACKBONE_DIAG" in groups:
        for r in R.REGIONS:
            for s in SEEDS:
                # Telelag multivariate climate covariates: point & SMD
                for vi, (lbl, spec, is_det) in enumerate((
                    ("telelag_det", f"{IT} --telelag", True),
                    ("telelag_smd", f"{IT} --telelag --decoder modal{ENS}", False),
                )):
                    prio = 7800 - 30 * vi
                    jt = RV.train_job(f"G4_{lbl}", r, spec, TAG_MAJ, s, LEAD)
                    jt.cost += prio
                    jobs.append(jt)
                    st = maj_stem(r, spec, s)
                    src = ["--point", st] if is_det else ["--run", st]
                    outf = f"rev_pt_{st}.npz" if is_det else f"rev_ens_{st}.npz"
                    jobs.append(export_job(f"G4X_{lbl}/{r}/s{s}", r, src, outf, jt.outputs, prio=prio + 5))

                # Long training (50 epochs, patience 15, wd=0.01, dropout=0.2) point iTransformer
                spec_ep50 = f"{IT} --wd 0.01 --dropout 0.2"
                prio = 7600
                jt = RV.train_job("G4_det_ep50", r, spec_ep50, "tgrsmaj_ep50", s, LEAD,
                                  extra="--epochs 50 --patience 15")
                jt.cost += prio
                jobs.append(jt)
                st = maj_stem(r, spec_ep50, s, tag="tgrsmaj_ep50")
                jobs.append(export_job(f"G4X_det_ep50/{r}/s{s}", r, ["--point", st], f"rev_pt_{st}.npz",
                                       jt.outputs, prio=prio + 5))

    # ------------------------------------------------------------------ G5: M8(a) Tau initialization sensitivity
    if "G5_TAU_INIT" in groups:
        for ti, tau_rng in enumerate(("30,30", "2,30", "100,400")):
            spec = f"{FULL_SPEC} --tau_init {tau_rng}"
            for r in R.REGIONS:
                for s in SEEDS:
                    prio = 7200 - 40 * ti
                    jt = RV.train_job(f"G5_tau_{tau_rng.replace(',', 'to')}", r, spec, TAG_MAJ, s, LEAD)
                    jt.cost += prio
                    jobs.append(jt)
                    st = maj_stem(r, spec, s)
                    jx = export_job(f"G5X_tau_{tau_rng.replace(',', 'to')}/{r}/s{s}", r,
                                    ["--run", st], f"rev_ens_{st}.npz", jt.outputs, prio=prio + 5)
                    jobs.append(jx); g5_outputs += jx.outputs

    # ------------------------------------------------------------------ G6: TMDM fair tune, extra seeds, proper tw loss
    if "G6_TMDM_SEEDS_TW" in groups:
        for r in R.REGIONS:
            # 1) Fair TMDM: frozen pre-trained iTransformer base + tuned diffusion head
            for s in SEEDS:
                det_st = orig_stem(r, DET_SPEC, s)
                spec_td = (f"{IT} --decoder diffusion{ENS} --lr 0.0003 --wd 0.01 "
                           f"--freeze_base_from {det_st} --stop_metric dhw_crps")
                prio = 6800
                jt = RV.train_job("G6_tmdm_fair", r, spec_td, TAG_MAJ, s, LEAD)
                jt.cost += prio
                jobs.append(jt)
                st = maj_stem(r, spec_td, s)
                jobs.append(export_job(f"G6X_tmdm_fair/{r}/s{s}", r, ["--run", st], f"rev_ens_{st}.npz",
                                       jt.outputs, prio=prio + 5))

            # 2) Proper threshold-weighted CRPS (--loss_w tw) ModalCast x 3 seeds
            for s in SEEDS:
                spec_tw = f"{FULL_SPEC} --loss_w tw"
                prio = 6600
                jt = RV.train_job("G6_tw_full", r, spec_tw, TAG_MAJ, s, LEAD)
                jt.cost += prio
                jobs.append(jt)
                st = maj_stem(r, spec_tw, s)
                jobs.append(export_job(f"G6X_tw_full/{r}/s{s}", r, ["--run", st], f"rev_ens_{st}.npz",
                                       jt.outputs, prio=prio + 5))

            # 3) Extra seeds 2029, 2030 for ModalCast full (5-seed total with 2026-2028)
            for s in EXTRA_SEEDS:
                prio = 6400
                jt = RV.train_job("G6_extra_full", r, FULL_SPEC, TAG_ORIG, s, LEAD)
                jt.cost += prio
                jobs.append(jt)
                st = orig_stem(r, FULL_SPEC, s)
                jobs.append(export_job(f"G6X_extra_full/{r}/s{s}", r, ["--run", st], f"rev_ens_{st}.npz",
                                       jt.outputs, prio=prio + 5))

            # 4) 5-seed DP + SMD (2026..2030)
            dp_dir = R.ROOT / "results" / "tgrs_rev2" / "dp_smd"
            jobs.append(RV.script_job(
                f"G6_dp_smd_5seeds/{r}",
                ["scripts/run_dp_smd.py", "--regions", r, "--seeds", "2026", "2027", "2028", "2029", "2030"],
                [dp_dir / f"dp_smd_{r}_seed{s}.json" for s in (2026, 2027, 2028, 2029, 2030)],
                requires=[],
                cost=6300,
                mem=RV.memf(r, 6),
            ))

    # ------------------------------------------------------------------ G7: Complete diagnostics suite (M5-M10c)
    if "G7_DIAGNOSTICS" in groups:
        diag_dir = OUT_ROOT / "diagnostics"
        task_deps = {
            "m5_refs": g0_outputs + g1_outputs,
            "m5_zero": [],
            "m6_dm_fdr": g0_outputs + g1_outputs,
            "m6_reefcheck": g0_outputs,
            "m7_events": g0_outputs,
            "m8_physics": g5_outputs,
            "m9_spatial": g2_outputs,
            "m10_rs": g0_outputs,
        }
        for ti, (tname, deps) in enumerate(task_deps.items()):
            jobs.append(RV.script_job(
                f"G7_diag/{tname}",
                ["scripts/tgrs_major_diagnostics.py", "--task", tname, "--out_dir", str(diag_dir)],
                [diag_dir / f"{tname}.json"],
                requires=deps,
                cost=5000 - 10 * ti,
                mem=6.0 if tname in ("m5_zero", "m8_physics", "m9_spatial") else 3.0,
            ))

    return jobs


# ==============================================================================
# Unified report builder (--report)
# ==============================================================================
def summarize_export(npz_path: Path, json_path: Path | None = None) -> dict:
    d = np.load(npz_path)
    leads = list(d["leads"])
    i28, i56, i84 = leads.index(28), leads.index(56), leads.index(84)
    dhw_obs, dhw_fc, dhw_crps = d["dhw_obs"], d["dhw_fc"], d["dhw_crps"]
    p4, p8 = d["p4"], d["p8"]
    o4, o8 = (dhw_obs >= 4.0).astype(np.float64), (dhw_obs >= 8.0).astype(np.float64)
    err84 = dhw_fc[:, i84] - dhw_obs[:, i84]
    rmse84 = float(np.sqrt(np.mean(err84 ** 2)))
    sd84 = float(np.sqrt(np.mean(d["dhw_sd"][:, i84] ** 2))) if "dhw_sd" in d else float("nan")
    rec = json.loads(json_path.read_text()) if (json_path and json_path.exists()) else {}
    return {
        "ocean_sst_rmse_1_84": float(np.sqrt(np.nanmean(d["sst_se"][:, :84]))) if "sst_se" in d else float("nan"),
        "reef_sst_rmse_1_84": rec.get("test", {}).get("reef", {}).get("rmse", float("nan")),
        "crps_28": float(np.mean(dhw_crps[:, i28])),
        "crps_56": float(np.mean(dhw_crps[:, i56])),
        "crps_84": float(np.mean(dhw_crps[:, i84])),
        "bs4_84_x100": float(np.mean((p4[:, i84] - o4[:, i84]) ** 2) * 100.0),
        "bs8_84_x100": float(np.mean((p8[:, i84] - o8[:, i84]) ** 2) * 100.0),
        "dhw_rmse_84": rmse84,
        "ssr_84": sd84 / max(rmse84, 1e-9) if np.isfinite(sd84) else float("nan"),
        "area4_crps_84": float(np.mean(d["area4_crps"][:, i84])) if "area4_crps" in d else float("nan"),
        "pool1_crps_84": float(np.mean(d["pool1_crps"][:, i84])) if "pool1_crps" in d else float("nan"),
        "es_dhw_84": float(np.mean(d["es_dhw"][:, i84])) if "es_dhw" in d else float("nan"),
        "vs_sst": float(np.nanmean(d["vs_sst"])) if "vs_sst" in d else float("nan"),
    }


def agg_runs(spec_fn, prefix="rev_ens", seeds=SEEDS, tag=TAG_MAJ):
    rows, missing = [], []
    for r in R.REGIONS:
        for s in seeds:
            st = spec_fn(r, s)
            npz = R.ROOT / "exports" / r / f"{prefix}_{st}.npz"
            js = R.ROOT / "results" / r / f"{st}.json"
            if not npz.exists():
                missing.append(f"{r}/{npz.name}")
                continue
            rows.append({"region": r, "seed": s, **summarize_export(npz, js)})
    if not rows:
        return {"n_runs": 0, "missing": missing, "mean": {}}
    keys = [k for k in rows[0] if k not in ("region", "seed")]
    return {
        "n_runs": len(rows),
        "missing": missing,
        "mean": {k: float(np.nanmean([row[k] for row in rows])) for k in keys},
        "runs": rows,
    }


def report():
    summary = {}
    md = ["# TGRS Major Revision Experiment Summary\n"]

    # 1. G1 Post-processing baselines (M3b)
    pp_dir = OUT_ROOT / "postproc"
    pp_summary = {}
    for src in ("dp", "det", "modal_mu"):
        src_seeds = [2026] if src == "dp" else SEEDS
        by_m = {}
        for r in R.REGIONS:
            for s in src_seeds:
                tag = "dp" if src == "dp" else f"{src}_s{s}"
                p = pp_dir / f"postproc_{r}_{tag}.json"
                if not p.exists():
                    continue
                rec = json.loads(p.read_text())
                for mname, md_m in rec["methods"].items():
                    if "84" in md_m:
                        by_m.setdefault(mname, []).append(md_m["84"])
        pp_summary[src] = {
            mname: {k: float(np.nanmean([x[k] for x in vals if k in x])) for k in vals[0]}
            for mname, vals in by_m.items()
        }
    summary["G1_postproc_84d"] = pp_summary
    md.append("## G1 (M3b): Competitive Post-Processing Baselines (84d, 4-region mean)\n")
    md.append("| Source | Method | CRPS 84d | BS4 (x100) | DHW RMSE | SSR | Area4 CRPS |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for src, ms in pp_summary.items():
        for mname, v in ms.items():
            md.append(f"| {src} | {mname} | {v.get('crps', float('nan')):.4f} | "
                      f"{v.get('bs4_x100', float('nan')):.2f} | {v.get('dhw_rmse', float('nan')):.3f} | "
                      f"{v.get('ssr', float('nan')):.2f} | {v.get('area4_crps', float('nan')):.4f} |")

    # 2. G2 / G4 / G5 / G6 Neural runs
    neural_groups = {
        "ref_full_3s": (lambda r, s: orig_stem(r, FULL_SPEC, s), "rev_ens", SEEDS),
        "G2_fmean_ar1": (lambda r, s: orig_stem(r, FULL_SPEC, s), "rev_m3a_fmean_ar1", SEEDS),
        "G2_fmean_timeonly": (lambda r, s: maj_stem(r, f"{IT} --decoder modal --noise time_only{ENS} --freeze_mean_from {orig_stem(r, FULL_SPEC, s)} --stop_metric dhw_crps", s), "rev_ens", SEEDS),
        "G2_fmean_spaceonly": (lambda r, s: maj_stem(r, f"{IT} --decoder modal --noise space_only{ENS} --freeze_mean_from {orig_stem(r, FULL_SPEC, s)} --stop_metric dhw_crps", s), "rev_ens", SEEDS),
        "G2_fmean_gauss": (lambda r, s: maj_stem(r, f"{IT} --decoder modal --noise gauss{ENS} --freeze_mean_from {orig_stem(r, FULL_SPEC, s)} --stop_metric dhw_crps", s), "rev_ens", SEEDS),
        "G2_e2e_timeonly": (lambda r, s: maj_stem(r, f"{IT} --decoder modal --noise time_only{ENS}", s), "rev_ens", SEEDS),
        "G2_e2e_spaceonly": (lambda r, s: maj_stem(r, f"{IT} --decoder modal --noise space_only{ENS}", s), "rev_ens", SEEDS),
        "G4_telelag_det": (lambda r, s: maj_stem(r, f"{IT} --telelag", s), "rev_pt", SEEDS),
        "G4_telelag_smd": (lambda r, s: maj_stem(r, f"{IT} --telelag --decoder modal{ENS}", s), "rev_ens", SEEDS),
        "G4_det_ep50": (lambda r, s: maj_stem(r, f"{IT} --wd 0.01 --dropout 0.2", s, tag="tgrsmaj_ep50"), "rev_pt", SEEDS),
        "G5_tau_30to30": (lambda r, s: maj_stem(r, f"{FULL_SPEC} --tau_init 30,30", s), "rev_ens", SEEDS),
        "G5_tau_2to30": (lambda r, s: maj_stem(r, f"{FULL_SPEC} --tau_init 2,30", s), "rev_ens", SEEDS),
        "G5_tau_100to400": (lambda r, s: maj_stem(r, f"{FULL_SPEC} --tau_init 100,400", s), "rev_ens", SEEDS),
        "G6_tmdm_fair": (lambda r, s: maj_stem(r, f"{IT} --decoder diffusion{ENS} --lr 0.0003 --wd 0.01 --freeze_base_from {orig_stem(r, DET_SPEC, s)} --stop_metric dhw_crps", s), "rev_ens", SEEDS),
        "G6_tw_full": (lambda r, s: maj_stem(r, f"{FULL_SPEC} --loss_w tw", s), "rev_ens", SEEDS),
        "G6_full_5seeds": (lambda r, s: orig_stem(r, FULL_SPEC, s), "rev_ens", SEEDS + EXTRA_SEEDS),
    }
    summary["neural_runs"] = {}
    md.append("\n## G2 / G4 / G5 / G6: Neural Ablations & Controls (4-region mean)\n")
    md.append("| Variant | Runs | SST RMSE | CRPS 28/56/84 | BS4 84 (x100) | RMSE 84 | SSR 84 | Area4 CRPS 84 |")
    md.append("|---|---:|---:|---|---:|---:|---:|---:|")
    for name, (fn, pref, sds) in neural_groups.items():
        res = agg_runs(fn, pref, sds)
        summary["neural_runs"][name] = res
        m = res["mean"]
        if m:
            md.append(
                f"| {name} | {res['n_runs']}/{4*len(sds)} | {m['ocean_sst_rmse_1_84']:.3f} | "
                f"{m['crps_28']:.3f}/{m['crps_56']:.3f}/{m['crps_84']:.3f} | "
                f"{m['bs4_84_x100']:.2f} | {m['dhw_rmse_84']:.3f} | {m['ssr_84']:.2f} | {m['area4_crps_84']:.4f} |"
            )

    # 3. G6 DP+SMD 5 seeds
    dp_dir = R.ROOT / "results" / "tgrs_rev2" / "dp_smd"
    dp_recs = []
    for r in R.REGIONS:
        for s in (2026, 2027, 2028, 2029, 2030):
            p = dp_dir / f"dp_smd_{r}_seed{s}.json"
            if p.exists():
                dp_recs.append(json.loads(p.read_text()))
    if dp_recs:
        keys = ("ocean_sst_rmse_1_84", "crps_28", "crps_56", "crps_84", "bs4_84_x100", "rmse_84", "ssr_84", "area4_crps_84")
        dp_mean = {k: float(np.mean([rec["test"][k] for rec in dp_recs])) for k in keys}
        summary["G6_dp_smd_5seeds"] = {"n_runs": len(dp_recs), "mean": dp_mean}
        md.append(f"\n**DP + SMD ({len(dp_recs)}/20 runs)**: CRPS84={dp_mean['crps_84']:.4f}, "
                  f"BS4={dp_mean['bs4_84_x100']:.2f}, RMSE84={dp_mean['rmse_84']:.3f}, SSR={dp_mean['ssr_84']:.2f}\n")

    # 4. G3 CRW Real-Time Lag
    crw_p = OUT_ROOT / "crw_realtime" / "crw_realtime_summary.json"
    if crw_p.exists():
        crw_d = json.loads(crw_p.read_text())
        summary["G3_crw_realtime"] = crw_d
        md.append("\n## G3 (M4): CRW Real-Time Lag (0d vs 14d) Brier Score (x100)\n")
        md.append("| Lag | Event | Lead | ModalCast | DP+AR | LIM | CRW Outlook |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for lm, by_e in crw_d.get("comparison", {}).items():
            for ev in ("al1_week", "coraltemp"):
                for L, dL in by_e.get(ev, {}).items():
                    ms = dL["models"]
                    md.append(f"| {lm} | {ev} | {L} | {ms['full']['bs_x100']:.2f} | "
                              f"{ms['dp_ar']['bs_x100']:.2f} | {ms['lim']['bs_x100']:.2f} | {ms['crw']['bs_x100']:.2f} |")

    # 5. G7 Diagnostics links
    diag_dir = OUT_ROOT / "diagnostics"
    summary["G7_diagnostics_files"] = sorted(p.name for p in diag_dir.glob("*.json")) if diag_dir.exists() else []
    md.append(f"\n## G7 Diagnostics completed ({len(summary['G7_diagnostics_files'])}/8): "
              + ", ".join(summary["G7_diagnostics_files"]) + "\n")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    SUMMARY_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved -> {SUMMARY_JSON} and {SUMMARY_MD}")


ONLY = []


def build_jobs(regions=R.REGIONS, _param_region=None):
    groups = [g for g in ALL_GROUPS if not ONLY or g in ONLY]
    return build(groups)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
        sys.exit(0)
    if "--groups" in sys.argv:
        i = sys.argv.index("--groups")
        k = i + 1
        while k < len(sys.argv) and not sys.argv[k].startswith("--"):
            ONLY.append(sys.argv[k])
            k += 1
        del sys.argv[i:k]
    RA.build_jobs = build_jobs
    if "--no_repro" not in sys.argv:
        sys.argv.append("--no_repro")
    RA.main()
