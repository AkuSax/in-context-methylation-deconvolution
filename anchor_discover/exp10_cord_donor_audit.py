"""Exp 10: GSE82084 donor-clustered cord comparator, anchoring & exploratory 1-step attribution audit."""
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
from .annotate import match_to_atlas
from .config import DiscoverConfig, OUT_DIR
from .discover import reconstruct_methylomes, run_anchor_discover
from .exp2_cord_blood import _eval_q
from .exp5_singleton_and_closedloop_fix import constrained_fit, fit
from .exp7_independent_validation import build_mixtures, load_gse82084, low_priority, polarity_scores
from .exp9_coad_comparator_audit import make_static_anchor

CFG = DiscoverConfig()
OUT = OUT_DIR / "exp10_cord_donor_audit"
N_BOOT = 10000
SEED = 20261124


def donor_cluster_boot_auroc(df: pd.DataFrame, score_cols: list[str], n_boot: int = N_BOOT, seed: int = SEED):
    donors = np.array(sorted(df["donor"].unique()))
    g = len(donors)
    d_to_rows = [np.flatnonzero(df["donor"].to_numpy() == d) for d in donors]
    y_all = (df["arm"].to_numpy() == "nRBC").astype(np.int8)
    S = {c: df[c].to_numpy(dtype=np.float64) for c in score_cols}
    rng = np.random.default_rng(seed)
    boot = {c: np.empty(n_boot, dtype=np.float64) for c in score_cols}
    for b in range(n_boot):
        draw = rng.integers(0, g, size=g)
        idx = np.concatenate([d_to_rows[i] for i in draw])
        y = y_all[idx]
        for c in score_cols:
            boot[c][b] = roc_auc_score(y, S[c][idx])
    return boot


def eval_q_subset(q: np.ndarray, ref_mean: np.ndarray, probes: np.ndarray, q_truth: pd.Series, mask: np.ndarray | None = None) -> dict:
    if mask is not None:
        return _eval_q(q[mask], ref_mean[mask], probes[mask], q_truth)
    return _eval_q(q, ref_mean, probes, q_truth)


def one_step_ols_profile(anchor, s_vec: np.ndarray) -> np.ndarray:
    """Centered OLS slope of E_auto on s_vec (W_1 untouched), reconstructed as r_bar + slope."""
    r_bar = anchor.ref_mean.mean(axis=1).astype(np.float64)
    sc = s_vec - s_vec.mean()
    denom = float(np.dot(sc, sc))
    if denom < 1e-12:
        return r_bar.astype(np.float32)
    slope = (anchor.E_auto.astype(np.float64) @ sc) / denom
    return np.clip(r_bar + slope, 0.0, 1.0).astype(np.float32)


def main() -> None:
    low_priority()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)

    anno = data.load_anno_autosomal()
    adult = data.load_reference_gse167998()
    betas, lab = load_gse82084()
    mix, truth = build_mixtures(betas, lab)
    del betas

    # Fit Stage-1 anchor jointly on all 56 mixtures? Wait: in exp7 each arm (28) was fit separately,
    # and Stage-1 RPC is strictly singleton (per-sample) once usable_probes is fixed; fit jointly on all 56
    # so both arms share the EXACT same autosomal probe universe and unanimous DMR block index!
    anchor_all = fit(adult, mix, anno)
    static_all = make_static_anchor(anchor_all)

    sc_anc = polarity_scores(anchor_all)
    sc_sta = polarity_scores(static_all).add_prefix("static_")
    df = truth.loc[anchor_all.samples].join(sc_anc).join(sc_sta)
    df["CETYGO"] = anchor_all.diagnostics.loc[df.index, "cetygo"].to_numpy()
    df["RPC_resid_rms"] = anchor_all.diagnostics.loc[df.index, "rpc_resid_rms"].to_numpy()
    df["pair_k"] = [s.split("_")[2] for s in df.index]
    df.to_csv(OUT / "sample_scores.csv")

    score_cols = ["unam_hi_q99", "static_unam_hi_q99", "CETYGO", "RPC_resid_rms", "unam_lo_q99"]
    ext_comps = ["CETYGO", "RPC_resid_rms"]

    # 1. Pooled AUROC + Donor-clustered bootstrap + 7/7 LODO
    y_all = (df["arm"].to_numpy() == "nRBC").astype(np.int8)
    boot_auc = donor_cluster_boot_auroc(df, score_cols, n_boot=N_BOOT, seed=SEED)
    donors = sorted(df["donor"].unique())

    auc_rows = []
    for c in score_cols:
        pt = float(roc_auc_score(y_all, df[c].to_numpy()))
        auc_rows.append(dict(
            score=c, n_nrbc=28, n_null=28, n_donors=len(donors), auroc=pt,
            ci_lo=float(np.quantile(boot_auc[c], 0.025)),
            ci_hi=float(np.quantile(boot_auc[c], 0.975)),
            mean_nrbc_pts=float(100 * df.loc[df.arm == "nRBC", c].mean()),
            mean_null_pts=float(100 * df.loc[df.arm == "null", c].mean()),
        ))
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(OUT / "pooled_auroc.csv", index=False)

    diff_rows, lodo_rows = [], []
    for comp in ext_comps + ["static_unam_hi_q99", "unam_lo_q99"]:
        pt = float(roc_auc_score(y_all, df["unam_hi_q99"].to_numpy()) - roc_auc_score(y_all, df[comp].to_numpy()))
        d_b = boot_auc["unam_hi_q99"] - boot_auc[comp]
        lodos = []
        for d in donors:
            sub = df[df["donor"] != d]
            ys = (sub["arm"].to_numpy() == "nRBC").astype(np.int8)
            ld = float(roc_auc_score(ys, sub["unam_hi_q99"].to_numpy()) - roc_auc_score(ys, sub[comp].to_numpy()))
            lodos.append(ld)
            lodo_rows.append(dict(contrast=f"unam_hi_q99 minus {comp}", dropped_donor=d, lodo_diff_auroc=ld))
        diff_rows.append(dict(
            contrast=f"unam_hi_q99 minus {comp}", diff_auroc=pt,
            ci_lo=float(np.quantile(d_b, 0.025)), ci_hi=float(np.quantile(d_b, 0.975)),
            lodo_min=float(min(lodos)), lodo_max=float(max(lodos)),
            lodo_pos_count=int(sum(v > 0 for v in lodos)),
            passes_cord_rule=bool(pt > 0 and np.quantile(d_b, 0.025) > 0 and all(v > 0 for v in lodos)),
        ))
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(OUT / "pooled_auroc_diffs.csv", index=False)
    pd.DataFrame(lodo_rows).to_csv(OUT / "lodo_diffs.csv", index=False)

    ext_sub = diff_df[diff_df["contrast"].isin([f"unam_hi_q99 minus {m}" for m in ext_comps])]
    cord_pass = bool(ext_sub["passes_cord_rule"].all())

    # 2. Per-donor visibility: matched-pair win rates (4 pairs per donor, ties = 0.5)
    donor_rows = []
    pair_wins = {c: [] for c in score_cols}
    for d in donors:
        row = dict(donor=d, n_pairs=4)
        for c in score_cols:
            wins = []
            for k in ("0", "1", "2", "3"):
                v_pos = float(df.loc[f"mix_{d}_{k}_nRBC", c])
                v_nul = float(df.loc[f"mix_{d}_{k}_null", c])
                w = 1.0 if v_pos > v_nul else (0.5 if v_pos == v_nul else 0.0)
                wins.append(w)
            row[f"{c}_win_rate"] = float(np.mean(wins))
            pair_wins[c].extend(wins)
        donor_rows.append(row)
    overall = dict(donor="ALL_7_DONORS", n_pairs=28)
    for c in score_cols:
        overall[f"{c}_win_rate"] = float(np.mean(pair_wins[c]))
    donor_rows.append(overall)
    donor_df = pd.DataFrame(donor_rows)
    donor_df.to_csv(OUT / "per_donor_matched_pairs.csv", index=False)

    # 3. Within-nRBC-arm ranking (n = 28)
    sub_pos = df[df["arm"] == "nRBC"]
    t_pos = sub_pos["nRBC"].to_numpy()
    rank_rows = []
    for c in score_cols:
        sv = sub_pos[c].to_numpy()
        rank_rows.append(dict(
            score=c, n=len(t_pos),
            pearson_r=float(stats.pearsonr(sv, t_pos).statistic),
            spearman_rho=float(stats.spearmanr(sv, t_pos).statistic),
            slope=float(np.polyfit(t_pos, sv, 1)[0]),
        ))
    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(OUT / "within_nrbc_ranking.csv", index=False)

    # 4. Exploratory: 1-step profile regression (all autosomal probes AND strictly outside score-defining blocks)
    gs = data.load_sorted_cord_gse68456()
    strict = gs.meta["facs strategy"].str.startswith("Stringent")
    nrbc_ids = gs.cell_type.index[(gs.cell_type == "nRBC") & strict.reindex(gs.cell_type.index).fillna(False)]
    q_truth = gs.betas[nrbc_ids].mean(axis=1)
    del gs
    atlas = data.load_wgbs_atlas_gse186458()

    attr_rows = []
    for arm in ("nRBC", "null"):
        ids = truth.index[truth.arm == arm]
        anch = fit(adult, mix[ids], anno)
        sc = polarity_scores(anch)
        hi = sc["unam_hi_q99"].to_numpy()
        # Identify probes strictly OUTSIDE the score-defining unanimous DMR blocks (u_mask)
        bidx = anch.block_index
        u_blk_mask = bidx.multi_block_mask(min_probes=CFG.min_block_probes, classes=("unam_hi", "unam_lo"))
        in_score_blocks = u_blk_mask[bidx.probe_to_block]
        outside_mask = ~in_score_blocks

        # Variant A: 1-step reconstruct_methylomes with W_1 * (1 - s_hi) and u = s_hi (no SVD, no QP)
        q_1step_rec, _ = reconstruct_methylomes(
            anch.B_auto, anch.ref_mean, anch.W_stage1 * (1.0 - hi[:, None]), hi[:, None],
            ridge_delta=CFG.ridge_delta, ridge_q=CFG.ridge_q,
        )
        # Variant B: 1-step centered OLS of E_auto on s_hi (W_1 untouched)
        q_1step_ols = one_step_ols_profile(anch, hi)
        # Comparator: exp7's AD_CP_cap_hi_q99 (uses SVD + QP)
        init = run_anchor_discover(anch, CFG, forced_r=1, use_closed_loop=False)
        _, _, q_cap_qp = constrained_fit(anch, init, hi, False)

        for mname, qvec in [
            ("1step_reconstruct_s_hi", q_1step_rec[:, 0]),
            ("1step_ols_E_on_s_hi", q_1step_ols),
            ("AD_CP_cap_hi_q99_ref", q_cap_qp),
        ]:
            ev_all = eval_q_subset(qvec, anch.ref_mean, anch.probes, q_truth, None)
            ev_out = eval_q_subset(qvec, anch.ref_mean, anch.probes, q_truth, outside_mask)
            m_atlas = match_to_atlas(qvec, anch.ref_mean, anch.probes, atlas, anch.block_index.probe_class)
            ery_row = m_atlas[m_atlas["atlas_type"].astype(str).str.contains("rythro")].iloc[0]
            attr_rows.append(dict(
                arm=arm, method=mname,
                n_probes_all=int(len(anch.probes)), n_probes_outside_score_blocks=int(outside_mask.sum()),
                all_diff_spearman=ev_all["q_diff_spearman"], all_diff_pearson=ev_all["q_diff_pearson"],
                outside_diff_spearman=ev_out["q_diff_spearman"], outside_diff_pearson=ev_out["q_diff_pearson"],
                wgbs_erythroid_cosine=float(ery_row["unam_cosine"]),
            ))
    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(OUT / "exploratory_1step_attribution.csv", index=False)

    summary = dict(
        n_donors=len(donors), n_pairs=28, n_mixtures=56, n_boot=N_BOOT, seed=SEED,
        cord_pass_vs_both_baselines=cord_pass,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print("\n=== POOLED AUROC ===\n", auc_df.round(4).to_string(index=False), flush=True)
    print("\n=== POOLED AUROC DIFFS + LODO ===\n", diff_df.round(4).to_string(index=False), flush=True)
    print("\n=== PER-DONOR 4-PAIR WIN RATES ===\n", donor_df.round(3).to_string(index=False), flush=True)
    print("\n=== WITHIN-nRBC RANKING ===\n", rank_df.round(4).to_string(index=False), flush=True)
    print("\n=== EXPLORATORY 1-STEP ATTRIBUTION ===\n", attr_df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
