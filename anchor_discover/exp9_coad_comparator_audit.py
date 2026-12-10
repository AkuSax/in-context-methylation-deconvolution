"""Exp 9: TCGA-COAD paired comparator & RPC-anchoring audit (frozen predeclaration)."""
from __future__ import annotations

import json
import os
from dataclasses import replace

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import data
from .config import DATA_ROOT, DiscoverConfig, OUT_DIR, RAW_DIR
from .exp5_singleton_and_closedloop_fix import fit
from .exp7_independent_validation import low_priority, polarity_scores
from .exp8_coad_unam_lo import load as load_coad, purity as load_purity

CFG = DiscoverConfig()
OUT = OUT_DIR / "exp9_coad_comparator_audit"
N_BOOT = 10000
SEED = 20261124

# Exact 44 published Aran et al. (2015) LUMP CpGs verified from RnBeads lump.hg19$probes450 + RnBeads.hg19 probes450.RData
LUMP_44_PROBES = [
    "cg21164509", "cg08854008", "cg23114964", "cg00450164", "cg10559416", "cg26842802",
    "cg22331159", "cg23553480", "cg02167021", "cg09606470", "cg25384897", "cg03431741",
    "cg03436397", "cg14913777", "cg05305434", "cg05199874", "cg10511890", "cg13912307",
    "cg26427109", "cg09302355", "cg25574765", "cg24796554", "cg21376733", "cg00240653",
    "cg02053964", "cg14076977", "cg00933696", "cg05769344", "cg05798125", "cg07641284",
    "cg01138020", "cg07002058", "cg19466818", "cg27215100", "cg20695297", "cg17518965",
    "cg02997560", "cg00880290", "cg20170223", "cg03841065", "cg07598052", "cg04915566",
    "cg13030790", "cg02026204",
]


def make_static_anchor(anchor):
    """Exact isolation of RPC anchoring: replace only R @ W_stage1.T with static r_bar."""
    r_bar = anchor.ref_mean.mean(axis=1, keepdims=True).astype(np.float32)
    e_static = (anchor.B_auto - r_bar).astype(np.float32)
    w_unif = np.full_like(anchor.W_stage1, 1.0 / len(anchor.types))
    return replace(anchor, W_stage1=w_unif, E_auto=e_static)


def fast_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores))


def patient_cluster_boot_auroc(df: pd.DataFrame, score_cols: list[str], n_boot: int = N_BOOT, seed: int = SEED):
    """Patient-cluster bootstrap keeping each patient's tumor and normal arrays together."""
    patients = np.array(sorted(df["patient"].unique()))
    n_p = len(patients)
    p_to_rows = [np.flatnonzero(df["patient"].to_numpy() == p) for p in patients]
    y_all = (df["type"].to_numpy() == "tumor").astype(np.int8)
    S = {c: df[c].to_numpy(dtype=np.float64) for c in score_cols}

    rng = np.random.default_rng(seed)
    boot = {c: np.empty(n_boot, dtype=np.float64) for c in score_cols}
    n_skipped = 0
    done = 0
    while done < n_boot:
        draw = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([p_to_rows[i] for i in draw])
        y = y_all[idx]
        if y.min() == y.max():
            n_skipped += 1
            continue
        for c in score_cols:
            boot[c][done] = roc_auc_score(y, S[c][idx])
        done += 1
    return boot, n_skipped


def paired_win_rate(t_vals: np.ndarray, n_vals: np.ndarray) -> float:
    return float(np.mean((t_vals > n_vals).astype(float) + 0.5 * (t_vals == n_vals).astype(float)))


def main() -> None:
    low_priority()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)

    anno = data.load_anno_autosomal()
    adult = data.load_reference_gse167998()
    betas = load_coad()

    # Verify LUMP coverage
    lump_avail = [p for p in LUMP_44_PROBES if p in betas.index]
    lump_mean = betas.loc[lump_avail].mean(axis=0).to_numpy(dtype=np.float64)
    lump_unclipped = lump_mean / 0.85
    lump_clipped = np.minimum(lump_unclipped, 1.0)

    # Fit frozen Stage-1 anchor and exact static-reference ablation
    anchor = fit(adult, betas, anno)
    static_anchor = make_static_anchor(anchor)
    del betas

    sc_anc = polarity_scores(anchor)
    sc_sta = polarity_scores(static_anchor).add_prefix("static_")

    df = sc_anc.join(sc_sta)
    df["CETYGO"] = anchor.diagnostics.loc[df.index, "cetygo"].to_numpy()
    df["RPC_resid_rms"] = anchor.diagnostics.loc[df.index, "rpc_resid_rms"].to_numpy()
    df["LUMP_unclipped"] = pd.Series(lump_unclipped, index=anchor.samples).reindex(df.index).to_numpy()
    df["LUMP_clipped"] = pd.Series(lump_clipped, index=anchor.samples).reindex(df.index).to_numpy()
    df["patient"] = df.index.str[:12]
    df["type"] = np.where(df.index.str[13:15] == "01", "tumor", "normal")
    df["purity"] = load_purity().reindex(df.index).to_numpy()
    df.to_csv(OUT / "sample_scores.csv")

    score_cols = [
        "unam_lo_q99", "static_unam_lo_q99",
        "CETYGO", "RPC_resid_rms", "LUMP_unclipped", "LUMP_clipped",
        "unam_hi_q99", "static_unam_hi_q99", "unam_lo_mean_raw", "static_unam_lo_mean_raw",
    ]
    ext_comps = ["CETYGO", "RPC_resid_rms", "LUMP_unclipped"]

    # 1. Primary: Tumor vs Adjacent Normal AUROC (patient-clustered bootstrap)
    y_all = (df["type"].to_numpy() == "tumor").astype(np.int8)
    boot_auc, n_skipped = patient_cluster_boot_auroc(df, score_cols, n_boot=N_BOOT, seed=SEED)
    auc_rows = []
    for c in score_cols:
        pt = fast_auroc(y_all, df[c].to_numpy())
        auc_rows.append(dict(
            score=c, n_tumor=int(y_all.sum()), n_normal=int((1 - y_all).sum()),
            n_patients=int(df["patient"].nunique()), auroc=pt,
            ci_lo=float(np.quantile(boot_auc[c], 0.025)),
            ci_hi=float(np.quantile(boot_auc[c], 0.975)),
            median_tumor=float(df.loc[df.type == "tumor", c].median()),
            median_normal=float(df.loc[df.type == "normal", c].median()),
        ))
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(OUT / "tumor_vs_normal_auroc.csv", index=False)

    # Pairwise differences vs unam_lo_q99
    diff_rows = []
    for comp in ext_comps + ["LUMP_clipped", "static_unam_lo_q99", "unam_hi_q99", "unam_lo_mean_raw"]:
        d_pt = fast_auroc(y_all, df["unam_lo_q99"].to_numpy()) - fast_auroc(y_all, df[comp].to_numpy())
        d_b = boot_auc["unam_lo_q99"] - boot_auc[comp]
        diff_rows.append(dict(
            contrast=f"unam_lo_q99 minus {comp}",
            diff_auroc=float(d_pt),
            ci_lo=float(np.quantile(d_b, 0.025)),
            ci_hi=float(np.quantile(d_b, 0.975)),
            passes_obs_005_and_ci_gt_0=bool(d_pt >= 0.05 and np.quantile(d_b, 0.025) > 0.0),
            passes_ci_gt_005=bool(np.quantile(d_b, 0.025) > 0.05),
        ))
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(OUT / "tumor_vs_normal_diffs.csv", index=False)

    ext_sub = diff_df[diff_df["contrast"].isin([f"unam_lo_q99 minus {m}" for m in ext_comps])]
    primary_pass = bool(ext_sub["passes_obs_005_and_ci_gt_0"].all())
    strong_pass = bool(ext_sub["passes_ci_gt_005"].all())

    # 2. Secondary A: 38 matched within-patient tumor vs normal pairs
    norm_df = df[df["type"] == "normal"].set_index("patient")
    tum_df = df[df["type"] == "tumor"].drop_duplicates("patient").set_index("patient")
    paired_p = sorted(norm_df.index.intersection(tum_df.index))
    rng_p = np.random.default_rng(SEED)
    p_draws = rng_p.integers(0, len(paired_p), size=(N_BOOT, len(paired_p)))
    pair_rows, pair_boots = [], {}
    for c in score_cols:
        tv = tum_df.loc[paired_p, c].to_numpy()
        nv = norm_df.loc[paired_p, c].to_numpy()
        wins = (tv > nv).astype(float) + 0.5 * (tv == nv).astype(float)
        b_wr = wins[p_draws].mean(axis=1)
        pair_boots[c] = b_wr
        pair_rows.append(dict(
            score=c, n_pairs=len(paired_p), n_tumor_gt_normal=int((tv > nv).sum()),
            n_ties=int((tv == nv).sum()), win_rate=float(wins.mean()),
            ci_lo=float(np.quantile(b_wr, 0.025)), ci_hi=float(np.quantile(b_wr, 0.975)),
            median_diff=float(np.median(tv - nv)),
        ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT / "matched_38_pairs.csv", index=False)

    pair_diff_rows = []
    for comp in ext_comps + ["static_unam_lo_q99", "unam_hi_q99"]:
        d_b = pair_boots["unam_lo_q99"] - pair_boots[comp]
        pt = float(pair_df.set_index("score").loc["unam_lo_q99", "win_rate"] - pair_df.set_index("score").loc[comp, "win_rate"])
        pair_diff_rows.append(dict(
            contrast=f"unam_lo_q99 minus {comp}",
            diff_win_rate=pt, ci_lo=float(np.quantile(d_b, 0.025)), ci_hi=float(np.quantile(d_b, 0.975)),
        ))
    pd.DataFrame(pair_diff_rows).to_csv(OUT / "matched_38_pairs_diffs.csv", index=False)

    # 3. Secondary B: 273 primary tumors vs ABSOLUTE purity
    tum_pur = df[(df["type"] == "tumor") & df["purity"].notna()].copy()
    x_pur = tum_pur["purity"].to_numpy(dtype=np.float64)
    rng_u = np.random.default_rng(SEED)
    u_draws = rng_u.integers(0, len(tum_pur), size=(N_BOOT, len(tum_pur)))
    pur_rows, pur_boots = [], {}
    for c in score_cols:
        xv = tum_pur[c].to_numpy(dtype=np.float64)
        rho = float(stats.spearmanr(xv, x_pur).statistic)
        b_rho = np.array([stats.spearmanr(xv[idx], x_pur[idx]).statistic for idx in u_draws])
        pur_boots[c] = b_rho
        pur_rows.append(dict(
            score=c, n_tumors=len(tum_pur), spearman_purity=rho,
            ci_lo=float(np.quantile(b_rho, 0.025)), ci_hi=float(np.quantile(b_rho, 0.975)),
            n_clipped_eq1=int((xv >= 1.0 - 1e-12).sum()),
        ))
    pur_df = pd.DataFrame(pur_rows)
    pur_df.to_csv(OUT / "purity_273_spearman.csv", index=False)

    pur_diff_rows = []
    for base, comp in [
        ("unam_lo_q99", "LUMP_unclipped"), ("unam_lo_q99", "CETYGO"), ("unam_lo_q99", "RPC_resid_rms"),
        ("unam_lo_q99", "static_unam_lo_q99"), ("unam_hi_q99", "LUMP_unclipped"),
        ("unam_hi_q99", "static_unam_hi_q99"), ("LUMP_unclipped", "LUMP_clipped"),
    ]:
        d_b = pur_boots[base] - pur_boots[comp]
        pt = float(pur_df.set_index("score").loc[base, "spearman_purity"] - pur_df.set_index("score").loc[comp, "spearman_purity"])
        pur_diff_rows.append(dict(
            contrast=f"{base} minus {comp}", diff_spearman=pt,
            ci_lo=float(np.quantile(d_b, 0.025)), ci_hi=float(np.quantile(d_b, 0.975)),
        ))
    pd.DataFrame(pur_diff_rows).to_csv(OUT / "purity_273_diffs.csv", index=False)

    summary = dict(
        n_arrays=int(len(df)), n_patients=int(df["patient"].nunique()),
        n_tumor=int(y_all.sum()), n_normal=int((1 - y_all).sum()),
        n_paired_patients=int(len(paired_p)), n_tumor_with_purity=int(len(tum_pur)),
        lump_probes_total=len(LUMP_44_PROBES), lump_probes_available=len(lump_avail),
        n_boot=N_BOOT, n_boot_skipped=n_skipped, seed=SEED,
        primary_pass_obs_005_and_ci_gt_0=primary_pass,
        strong_pass_ci_gt_005=strong_pass,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print("\n=== PRIMARY: TUMOR VS NORMAL AUROC ===\n", auc_df.round(4).to_string(index=False), flush=True)
    print("\n=== PRIMARY DIFFS ===\n", diff_df.round(4).to_string(index=False), flush=True)
    print("\n=== SECONDARY A: 38 MATCHED PAIRS ===\n", pair_df.round(4).to_string(index=False), flush=True)
    print("\n=== SECONDARY B: 273 PURITY SPEARMAN ===\n", pur_df.round(4).to_string(index=False), flush=True)
    print("\n=== PURITY DIFFS ===\n", pd.DataFrame(pur_diff_rows).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
