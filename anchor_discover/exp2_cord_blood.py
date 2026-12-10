"""Experiment 2: Primary Discovery Validation on GSE127824 Cord Blood (Missing nRBC, Zero nRBC Ref).

Evaluates:
  1. Unsupervised nRBC fraction estimation (r, rho, MAE, RMSE)
  2. Full-genome (~400K autosomal CpG) unsupervised Q_hat recovery vs held-out GSE68456 sorted nRBCs
  3. Closed-loop retained 6-type RMSE vs Stage-1 RPC (8.90 pts baseline) and frozen v6 (8.52 pts)
  4. Stage 3 unsupervised biological attribution (top DMRs/genes + GSE186458 WGBS atlas match)
  5. Head-to-head comparison against reference-based & reference-free comparators + ablations.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy import stats

from .anchor import fit_stage1_anchor, solve_simplex_cp_eq
from .annotate import match_to_atlas, summarize_factor_dmrs, summarize_top_genes
from .baselines import (
    run_medecom_nmf,
    run_naive_resid_pca,
    run_raw_pca,
    run_refactor_pca,
    run_unanchored_nmf,
)
from .config import DECONV_DIR, DiscoverConfig, OUT_DIR
from .data import (
    load_anno_autosomal,
    load_cord_blood_gse127824,
    load_reference_gse167998,
    load_sorted_cord_gse68456,
    load_wgbs_atlas_gse186458,
)
from .discover import run_anchor_discover

if str(DECONV_DIR) not in sys.path:
    sys.path.insert(0, str(DECONV_DIR))
import datasets as deconv_ds  # noqa: E402
import metrics as deconv_metrics  # noqa: E402


COARSE_COLS = ["Gran", "Mono", "B", "CD4T", "CD8T", "NK"]


def _eval_retained(W: np.ndarray, types: list[str], samples: list[str], truth: pd.DataFrame) -> dict[str, float]:
    est = pd.DataFrame(W, index=samples, columns=types)
    est_c = deconv_ds.collapse(est, deconv_ds.TO_COARSE)
    for c in COARSE_COLS:
        if c not in est_c.columns:
            est_c[c] = 0.0
    ov = deconv_metrics.overall(est_c[COARSE_COLS], truth[COARSE_COLS])
    pt = deconv_metrics.per_type(est_c[COARSE_COLS], truth[COARSE_COLS])
    return {
        "retained_rmse_pts": float(ov["rmse_pts"]),
        "retained_mean_type_rmse_pts": float(ov["mean_type_rmse_pts"]),
        "retained_worst_type": str(ov["worst_type"]),
        "retained_worst_rmse_pts": float(ov["worst_type_rmse_pts"]),
        "retained_mean_r": float(ov["mean_pearson_r"]),
        "retained_mean_bias_pts": float(pt["bias_pts"].mean()),
    }


def _eval_u(u_hat: np.ndarray, u_true: np.ndarray, signed: bool = True) -> dict[str, float]:
    u = np.asarray(u_hat, dtype=np.float64)
    t = np.asarray(u_true, dtype=np.float64)
    if u.std() < 1e-12:
        return {"nrbc_r": 0.0, "nrbc_rho": 0.0, "nrbc_mae_pts": 100.0 * float(np.mean(np.abs(u - t))),
                "nrbc_rmse_pts": 100.0 * float(np.sqrt(np.mean((u - t) ** 2)))}
    r = float(np.corrcoef(u, t)[0, 1])
    rho = float(stats.spearmanr(u, t).statistic)
    if not signed:
        r, rho = abs(r), abs(rho)
    return {
        "nrbc_r": r,
        "nrbc_rho": rho,
        "nrbc_mae_pts": 100.0 * float(np.mean(np.abs(u - t))),
        "nrbc_rmse_pts": 100.0 * float(np.sqrt(np.mean((u - t) ** 2))),
        "nrbc_est_mean_pts": 100.0 * float(u.mean()),
    }


def _eval_q(q_hat: np.ndarray | None, ref_mean: np.ndarray, probes: np.ndarray,
            q_true_series: pd.Series, signed: bool = True) -> dict[str, float]:
    if q_hat is None or q_hat.size == 0:
        return {"q_raw_spearman": np.nan, "q_diff_spearman": np.nan, "q_diff_pearson": np.nan}
    p_idx = pd.Index(probes)
    shared = p_idx.intersection(q_true_series.index)
    pos = p_idx.get_indexer(shared)
    qt = q_true_series.loc[shared].to_numpy(np.float64)
    qh = np.asarray(q_hat, dtype=np.float64)[pos]
    rb = ref_mean.mean(axis=1).astype(np.float64)[pos]
    ok = np.isfinite(qt) & np.isfinite(qh)
    raw_sp = float(stats.spearmanr(qh[ok], qt[ok]).statistic)
    dqh = qh[ok] - rb[ok]
    dqt = qt[ok] - rb[ok]
    diff_sp = float(stats.spearmanr(dqh, dqt).statistic)
    diff_pr = float(np.corrcoef(dqh, dqt)[0, 1]) if dqh.std() > 0 else 0.0
    if not signed:
        raw_sp, diff_sp, diff_pr = abs(raw_sp), abs(diff_sp), abs(diff_pr)
    return {
        "q_n_probes": int(ok.sum()),
        "q_raw_spearman": raw_sp,
        "q_diff_spearman": diff_sp,
        "q_diff_pearson": diff_pr,
    }


def main() -> None:
    t0 = time.time()
    out_dir = OUT_DIR / "exp2_cord_blood"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Exp 2] Loading GSE167998 (adult 12-type ref), GSE127824 (cord blood), and held-out GSE68456...", flush=True)
    anno = load_anno_autosomal()
    ref167 = load_reference_gse167998()
    cord = load_cord_blood_gse127824()
    cord_sorted = load_sorted_cord_gse68456()

    # Held-out true sorted nRBC methylome (strictly post-hoc evaluation)
    nrbc_cols = cord_sorted.cell_type.index[cord_sorted.cell_type == "nRBC"]
    q_true_nrbc = cord_sorted.betas[nrbc_cols].mean(axis=1)
    u_true = cord.truth["nRBC"].to_numpy(np.float64)
    print(f"[Exp 2] GSE127824 n={cord.betas.shape[1]}, true nRBC mean={100*u_true.mean():.2f}% "
          f"(range {100*u_true.min():.1f}%-{100*u_true.max():.1f}%)", flush=True)

    cfg = DiscoverConfig()
    anchor = fit_stage1_anchor(ref167.betas, ref167.cell_type, cord.betas, anno, cfg=cfg)
    print(f"[Exp 2] Stage 1 anchor: {len(anchor.probes):,} autosomal probes, {len(anchor.markers)} markers, "
          f"{anchor.block_index.n_blocks:,} DMR blocks", flush=True)

    # 1. Primary Anchor & Discover (gated) + ablations
    res_gated = run_anchor_discover(anchor, cfg, forced_r=None)
    res_r1 = run_anchor_discover(anchor, cfg, forced_r=1)
    res_no_cl = run_anchor_discover(anchor, cfg, forced_r=1, use_closed_loop=False)
    res_no_dmr = run_anchor_discover(anchor, cfg, forced_r=1, use_dmr=False)
    res_no_delta = run_anchor_discover(anchor, cfg, forced_r=1, with_delta=False)
    res_hybrid = run_anchor_discover(anchor, cfg, forced_r=1, mode="hybrid_dmr")

    print(f"[Exp 2] Gated r_hat = {res_gated.r_hat}", flush=True)
    for gc in res_gated.gate_candidates[:3]:
        print(f"  cand {gc.factor_idx}: passed={gc.passed} var={gc.var_explained:.3f} "
              f"sci={gc.adj_corr_within_block:.3f} perm_z={gc.perm_z:.1f} enrich={gc.top1pct_dmr_enrichment:.2f} "
              f"unam_q99={gc.unam_contrast_q99:.3f} u_p95={gc.u_init_p95:.3f} fails={gc.fail_reasons}", flush=True)

    rows = []

    def _add(name: str, W: np.ndarray | None, types: list[str] | None,
             u_hat: np.ndarray | None, q_hat: np.ndarray | None,
             signed_u: bool = True, signed_q: bool = True, r_hat: int | None = None):
        rec: dict = {"method": name, "r_hat": r_hat}
        if W is not None and types is not None:
            rec.update(_eval_retained(W, types, anchor.samples, cord.truth))
        if u_hat is not None:
            rec.update(_eval_u(u_hat, u_true, signed=signed_u))
        if q_hat is not None:
            rec.update(_eval_q(q_hat, anchor.ref_mean, anchor.probes, q_true_nrbc, signed=signed_q))
        rows.append(rec)

    # Reference-based baselines
    W_cp_eq = solve_simplex_cp_eq(anchor.ref_mean[anchor.marker_idx], anchor.B_auto[anchor.marker_idx])
    _add("EpiDISH_RPC (Stage1)", anchor.W_stage1, anchor.types, anchor.diagnostics["rpc_unexplained"].to_numpy(), None)
    _add("CP_eq", W_cp_eq, anchor.types, anchor.diagnostics["cp_unexplained"].to_numpy(), None)
    _add("CETYGO (marker RMS)", anchor.W_stage1, anchor.types, anchor.diagnostics["cetygo"].to_numpy(), None)
    _add("RPC_resid_rms", anchor.W_stage1, anchor.types, anchor.diagnostics["rpc_resid_rms"].to_numpy(), None)

    # Anchor & Discover variants
    u_gated = res_gated.U_final.sum(axis=1) if res_gated.r_hat > 0 else np.zeros(len(u_true))
    q_gated = res_gated.Q_final[:, 0] if res_gated.r_hat > 0 else None
    _add("AnchorDiscover_gated_RPC", res_gated.W_final, anchor.types, u_gated, q_gated, r_hat=res_gated.r_hat)
    _add("AnchorDiscover_gated_CPeq", res_gated.W_final_cp_eq, anchor.types,
         res_gated.U_final_cp_eq.sum(axis=1) if res_gated.r_hat > 0 else np.zeros(len(u_true)), q_gated, r_hat=res_gated.r_hat)
    _add("AnchorDiscover_r1_RPC", res_r1.W_final, anchor.types, res_r1.U_final[:, 0], res_r1.Q_final[:, 0], r_hat=1)
    _add("AnchorDiscover_r1_CPeq", res_r1.W_final_cp_eq, anchor.types, res_r1.U_final_cp_eq[:, 0], res_r1.Q_final[:, 0], r_hat=1)
    _add("Ablation_no_closed_loop", res_no_cl.W_final, anchor.types, res_no_cl.U_final[:, 0], res_no_cl.Q_final[:, 0], r_hat=1)
    _add("Ablation_no_DMR_blocks", res_no_dmr.W_final, anchor.types, res_no_dmr.U_final[:, 0], res_no_dmr.Q_final[:, 0], r_hat=1)
    _add("Ablation_no_delta_offset", res_no_delta.W_final, anchor.types, res_no_delta.U_final[:, 0], res_no_delta.Q_final[:, 0], r_hat=1)
    _add("Ablation_hybrid_all_DMR", res_hybrid.W_final, anchor.types, res_hybrid.U_final[:, 0], res_hybrid.Q_final[:, 0], r_hat=1)
    _add("Singleton_unam_dmr_q99", anchor.W_stage1, anchor.types, res_gated.singleton_scores["unam_dmr_q99"].to_numpy(), None, r_hat=0)
    _add("Singleton_unam_hi_q99", anchor.W_stage1, anchor.types, res_gated.singleton_scores["unam_hi_q99"].to_numpy(), None, r_hat=0)

    # Reference-free comparators (coarse K=6 ref for fair conditioning on n=24, plus K=12)
    ref_coarse = pd.DataFrame(anchor.ref_mean, index=anchor.probes, columns=anchor.types).T.groupby(
        [deconv_ds.TO_COARSE[t] for t in anchor.types], sort=False
    ).mean().T[COARSE_COLS].to_numpy(np.float32)

    nmf6 = run_unanchored_nmf(anchor.B_auto, ref_coarse, r_extra=1, seed=0)
    _add("Unanchored_NMF (K=6+1)", nmf6.W_matched, COARSE_COLS,
         nmf6.U_extra[:, 0] if nmf6.U_extra.shape[1] else np.zeros(len(u_true)),
         nmf6.Q_extra[:, 0] if nmf6.Q_extra is not None and nmf6.Q_extra.shape[1] else None, r_hat=1)

    med6 = run_medecom_nmf(anchor.B_auto, ref_coarse, r_extra=1, seed=0)
    _add("MeDeCom_NMF (K=6+1)", med6.W_matched, COARSE_COLS,
         med6.U_extra[:, 0] if med6.U_extra.shape[1] else np.zeros(len(u_true)),
         med6.Q_extra[:, 0] if med6.Q_extra is not None and med6.Q_extra.shape[1] else None, r_hat=1)

    rpca = run_raw_pca(anchor.B_auto, n_comp=5)
    best_raw_k = int(np.argmax([abs(np.corrcoef(rpca.U_extra[:, k], u_true)[0, 1]) for k in range(rpca.U_extra.shape[1])]))
    _add("Raw_PCA_PC1", None, None, rpca.U_extra[:, 0], None, signed_u=False)
    _add(f"Raw_PCA_best(PC{best_raw_k+1})", None, None, rpca.U_extra[:, best_raw_k], None, signed_u=False)

    refac = run_refactor_pca(anchor.B_auto, k_comp=6, t_sites=500)
    best_rf_k = int(np.argmax([abs(np.corrcoef(refac.U_extra[:, k], u_true)[0, 1]) for k in range(refac.U_extra.shape[1])]))
    _add("ReFACTor_PC1", None, None, refac.U_extra[:, 0], None, signed_u=False)
    _add(f"ReFACTor_best(PC{best_rf_k+1})", None, None, refac.U_extra[:, best_rf_k], None, signed_u=False)

    npca = run_naive_resid_pca(anchor.E_auto, n_comp=5)
    _add("Naive_Resid_PCA_PC1", None, None, npca.U_extra[:, 0],
         np.clip(anchor.ref_mean.mean(axis=1) + npca.Q_extra[:, 0], 0.0, 1.0), signed_u=False, signed_q=False)

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(out_dir / "comparison_table.csv", index=False)

    # Stage 3: Unsupervised Biological Attribution on primary discovered Q_hat
    q_primary = res_r1.Q_final[:, 0]
    top_dmrs = summarize_factor_dmrs(q_primary, anchor.ref_mean, anchor.block_index, min_probes=2, top_n=100)
    top_genes = summarize_top_genes(top_dmrs, top_k=40)
    top_dmrs.to_csv(out_dir / "top_dmrs.csv", index=False)
    top_genes.to_csv(out_dir / "top_genes.csv", index=False)

    # Strictly post-hoc WGBS atlas matching
    wgbs = load_wgbs_atlas_gse186458(probes=anchor.probes)
    atlas_match = match_to_atlas(q_primary, anchor.ref_mean, anchor.probes, wgbs, anchor.block_index.probe_class)
    atlas_match.to_csv(out_dir / "atlas_match.csv", index=False)

    # Save per-sample predictions for inspection
    pred_df = pd.DataFrame({
        "sample": anchor.samples,
        "true_nRBC": u_true,
        "ad_gated_nRBC": u_gated,
        "ad_r1_rpc_nRBC": res_r1.U_final[:, 0],
        "ad_r1_cpeq_nRBC": res_r1.U_final_cp_eq[:, 0],
        "ad_init_nRBC": res_r1.U_init[:, 0],
        "singleton_unam_dmr_q99": res_gated.singleton_scores["unam_dmr_q99"].to_numpy(),
    })
    pred_df.to_csv(out_dir / "per_sample_nrbc.csv", index=False)

    # Per-type breakdown comparing Stage-1 RPC vs AnchorDiscover closed-loop
    pt_rpc = deconv_metrics.per_type(
        deconv_ds.collapse(pd.DataFrame(anchor.W_stage1, index=anchor.samples, columns=anchor.types), deconv_ds.TO_COARSE)[COARSE_COLS],
        cord.truth[COARSE_COLS],
    )
    pt_ad = deconv_metrics.per_type(
        deconv_ds.collapse(pd.DataFrame(res_r1.W_final, index=anchor.samples, columns=anchor.types), deconv_ds.TO_COARSE)[COARSE_COLS],
        cord.truth[COARSE_COLS],
    )
    pt_merged = pt_rpc.merge(pt_ad, on="type", suffixes=("_rpc", "_ad"))
    pt_merged.to_csv(out_dir / "per_type_retained.csv", index=False)

    summary = {
        "n_samples": int(len(anchor.samples)),
        "n_autosomal_probes": int(len(anchor.probes)),
        "n_markers_stage1": int(len(anchor.markers)),
        "n_disc_markers": int(len(res_r1.disc_marker_idx)),
        "gated_r_hat": int(res_gated.r_hat),
        "gate_candidates": [asdict(g) for g in res_gated.gate_candidates],
        "iter_history_r1": res_r1.iter_history,
        "nfia_in_top_genes": bool("NFIA" in set(top_genes["gene"])),
        "top_15_genes": top_genes["gene"].head(15).tolist(),
        "wgbs_top5": atlas_match.head(5).to_dict(orient="records"),
        "comparison": comp_df.to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n=== Exp 2: GSE127824 Cord Blood Benchmark ===", flush=True)
    cols = ["method", "r_hat", "retained_rmse_pts", "nrbc_r", "nrbc_rho", "nrbc_mae_pts",
            "q_raw_spearman", "q_diff_spearman"]
    print(comp_df[cols].round(3).to_string(index=False), flush=True)
    print("\n=== Per-Type Retained RMSE (Stage-1 RPC vs Anchor & Discover) ===", flush=True)
    print(pt_merged[["type", "true_mean_pts_rpc", "rmse_pts_rpc", "bias_pts_rpc", "rmse_pts_ad", "bias_pts_ad"]].round(2).to_string(index=False), flush=True)
    print("\n=== Stage 3: Top 15 Discovered Genes ===", top_genes["gene"].head(15).tolist(), flush=True)
    print("\n=== Stage 3: Post-Hoc WGBS Atlas Top 5 Match ===", flush=True)
    print(atlas_match.head(5).round(3).to_string(index=False), flush=True)
    print(f"\n[Exp 2] Done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
