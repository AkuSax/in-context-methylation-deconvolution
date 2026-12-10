"""Stage 3: Unsupervised biological attribution (top DMRs, genes, and post-hoc WGBS/tissue atlas matching)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .dmr_blocks import DMRBlockIndex, aggregate_to_blocks


def summarize_factor_dmrs(
    q_hat: np.ndarray,
    ref_mean: np.ndarray,
    bidx: DMRBlockIndex,
    min_probes: int = 2,
    top_n: int = 50,
) -> pd.DataFrame:
    """Rank top multi-CpG autosomal DMR blocks where discovered q_hat diverges from known reference R."""
    q = np.asarray(q_hat, dtype=np.float32)
    r_mean = ref_mean.mean(axis=1).astype(np.float32)
    r_min = ref_mean.min(axis=1).astype(np.float32)
    r_max = ref_mean.max(axis=1).astype(np.float32)

    multi = bidx.block_sizes >= min_probes
    if not multi.any():
        multi = np.ones(bidx.n_blocks, dtype=bool)
    idx = np.flatnonzero(multi)

    q_blk = aggregate_to_blocks(q, bidx, block_mask=multi)
    rm_blk = aggregate_to_blocks(r_mean, bidx, block_mask=multi)
    rmin_blk = aggregate_to_blocks(r_min, bidx, block_mask=multi)
    rmax_blk = aggregate_to_blocks(r_max, bidx, block_mask=multi)

    delta_mean = q_blk - rm_blk
    hull_delta = np.where(q_blk < rmin_blk, q_blk - rmin_blk, np.where(q_blk > rmax_blk, q_blk - rmax_blk, 0.0))

    df = pd.DataFrame({
        "block_id": idx,
        "chr": bidx.block_chr[idx],
        "start": bidx.block_start[idx],
        "end": bidx.block_end[idx],
        "span_bp": bidx.block_end[idx] - bidx.block_start[idx],
        "n_probes": bidx.block_sizes[idx],
        "probe_class": bidx.block_class[idx],
        "genes": [bidx.block_genes[i] for i in idx],
        "q_mean": q_blk,
        "ref_mean": rm_blk,
        "delta_from_ref_mean": delta_mean,
        "hull_delta": hull_delta,
        "abs_hull_delta": np.abs(hull_delta),
        "direction": np.where(delta_mean < 0, "hypo", "hyper"),
    })
    df = df.sort_values(["abs_hull_delta", "n_probes"], ascending=[False, False]).head(top_n).reset_index(drop=True)
    return df


def summarize_top_genes(dmr_df: pd.DataFrame, top_k: int = 30) -> pd.DataFrame:
    """Aggregate ranked DMR blocks into a clean gene-level attribution table."""
    rows: list[dict] = []
    for _, r in dmr_df.iterrows():
        genes = [g.strip() for g in str(r["genes"]).split(",") if g.strip()]
        for g in genes:
            rows.append({
                "gene": g,
                "chr": r["chr"],
                "n_probes": int(r["n_probes"]),
                "hull_delta": float(r["hull_delta"]),
                "abs_hull_delta": float(r["abs_hull_delta"]),
                "direction": r["direction"],
            })
    if not rows:
        return pd.DataFrame(columns=["gene", "chr", "n_dmrs", "total_probes", "peak_hull_delta", "direction"])
    gdf = pd.DataFrame(rows)
    out = (
        gdf.groupby("gene", as_index=False)
        .agg(
            chr=("chr", "first"),
            n_dmrs=("n_probes", "count"),
            total_probes=("n_probes", "sum"),
            peak_abs_hull_delta=("abs_hull_delta", "max"),
            mean_hull_delta=("hull_delta", "mean"),
        )
        .sort_values(["peak_abs_hull_delta", "total_probes"], ascending=[False, False])
        .head(top_k)
        .reset_index(drop=True)
    )
    out["direction"] = np.where(out["mean_hull_delta"] < 0, "hypo", "hyper")
    return out


def match_to_atlas(
    q_hat: np.ndarray,
    ref_mean: np.ndarray,
    probes: np.ndarray,
    atlas_df: pd.DataFrame,
    probe_classes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Strictly post-hoc attribution of discovered q_hat against an external methylation atlas.

    Scores each atlas profile by:
      1. Genome-wide Spearman rho and Pearson r of differential profile (q_hat - ref_bar) vs (atlas - ref_bar)
      2. Unanimous-CpG Spearman rho and cosine similarity (most sensitive to distinct lineage DMRs).
    """
    p_idx = pd.Index(probes)
    shared = p_idx.intersection(atlas_df.index)
    if len(shared) < 100:
        return pd.DataFrame(columns=["atlas_type", "n_probes", "diff_spearman", "diff_pearson", "unam_spearman", "unam_cosine"])

    pos = p_idx.get_indexer(shared)
    q = np.asarray(q_hat, dtype=np.float64)[pos]
    r_bar = ref_mean.mean(axis=1).astype(np.float64)[pos]
    dq = q - r_bar
    at = atlas_df.loc[shared].to_numpy(dtype=np.float64)

    unam_mask = (
        np.isin(probe_classes[pos], ("unam_hi", "unam_lo"))
        if probe_classes is not None
        else np.ones(len(pos), dtype=bool)
    )

    rows = []
    for j, name in enumerate(atlas_df.columns):
        a = at[:, j]
        ok = np.isfinite(a) & np.isfinite(dq)
        if ok.sum() < 100:
            continue
        da = a[ok] - r_bar[ok]
        dq_ok = dq[ok]
        sp = float(stats.spearmanr(dq_ok, da).statistic)
        pr = float(np.corrcoef(dq_ok, da)[0, 1]) if da.std() > 0 and dq_ok.std() > 0 else 0.0

        u_ok = ok & unam_mask
        if u_ok.sum() >= 50:
            da_u = a[u_ok] - r_bar[u_ok]
            dq_u = dq[u_ok]
            u_sp = float(stats.spearmanr(dq_u, da_u).statistic)
            den = float(np.linalg.norm(dq_u) * np.linalg.norm(da_u))
            u_cos = float(np.dot(dq_u, da_u) / max(den, 1e-12))
        else:
            u_sp, u_cos = np.nan, np.nan

        rows.append({
            "atlas_type": str(name),
            "n_probes": int(ok.sum()),
            "diff_spearman": sp,
            "diff_pearson": pr,
            "unam_spearman": u_sp,
            "unam_cosine": u_cos,
        })
    return pd.DataFrame(rows).sort_values("unam_cosine", ascending=False).reset_index(drop=True)
