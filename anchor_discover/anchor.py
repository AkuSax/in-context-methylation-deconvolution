"""Stage 1: Autosomal reference anchoring via exact EpiDISH-style RPC and genome-wide residual extraction."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DECONV_DIR, DiscoverConfig
from .dmr_blocks import DMRBlockIndex, build_dmr_blocks, classify_unanimous_probes

if str(DECONV_DIR) not in sys.path:
    sys.path.insert(0, str(DECONV_DIR))

import reference as deconv_ref  # noqa: E402
import solvers as deconv_solvers  # noqa: E402
from rpc_torch import rpc_fit  # noqa: E402


@dataclass
class AnchorResult:
    """Output of Stage 1 genome-wide autosomal reference anchoring."""

    probes: np.ndarray            # (M,) sorted autosomal probes matching block_index
    types: list[str]              # (K,) known cell types
    samples: list[str]            # (N,) bulk sample IDs
    ref_mean: np.ndarray          # (M, K) float32
    ref_sd: np.ndarray            # (M, K) float32
    marker_idx: np.ndarray        # (M_mk,) indices into probes
    markers: np.ndarray           # (M_mk,) probe IDs
    B_auto: np.ndarray            # (M, N) float32 bulk autosomal betas
    W_stage1: np.ndarray          # (N, K) float64 Stage-1 simplex fractions (sum to 1)
    E_auto: np.ndarray            # (M, N) float32 genome-wide residual B - R @ W^T
    block_index: DMRBlockIndex
    diagnostics: pd.DataFrame     # (N, ...) CETYGO, RPC_resid_rms, RPC_unexplained, intercept, scale


def solve_simplex_rpc(
    ref_mat: np.ndarray,
    bulk_mat: np.ndarray,
    chunk_size: int = 128,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run batched EpiDISH-equivalent Huber RPC (ref: M x K, bulk: M x N) -> W (N x K), stats."""
    R = np.asarray(ref_mat, dtype=np.float64)
    B = np.asarray(bulk_mat, dtype=np.float64)
    n = B.shape[1]
    k = R.shape[1]
    fracs = np.empty((n, k), dtype=np.float64)
    slopes_sum = np.empty(n, dtype=np.float64)
    intercept = np.empty(n, dtype=np.float64)
    scale = np.empty(n, dtype=np.float64)
    resid_rms = np.empty(n, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        b_chunk = B[:, start:end].T  # (c, M)
        r_chunk = np.broadcast_to(R[None, :, :], (end - start, R.shape[0], k)).copy()
        fit = rpc_fit(r_chunk, b_chunk)
        fracs[start:end] = fit.fractions.numpy()
        slopes_sum[start:end] = fit.coefficients.clamp_min(0).sum(-1).numpy()
        intercept[start:end] = fit.intercept.numpy()
        scale[start:end] = fit.scale.numpy()
        resid_rms[start:end] = np.sqrt((fit.residuals.numpy() ** 2).mean(axis=-1))

    stats = {
        "rpc_unexplained": 1.0 - slopes_sum,
        "rpc_resid_rms": resid_rms,
        "rpc_intercept": intercept,
        "rpc_scale": scale,
    }
    return fracs, stats


def solve_simplex_cp_eq(ref_mat: np.ndarray, bulk_mat: np.ndarray) -> np.ndarray:
    """Exact constrained projection onto the simplex (w >= 0, sum(w) = 1)."""
    return deconv_solvers.cp_equality(np.asarray(ref_mat, dtype=np.float64), np.asarray(bulk_mat, dtype=np.float64))


def solve_simplex_cp_ineq(ref_mat: np.ndarray, bulk_mat: np.ndarray) -> np.ndarray:
    """Constrained projection with w >= 0, sum(w) <= 1 (Houseman / CETYGO)."""
    return deconv_solvers.cp_inequality(np.asarray(ref_mat, dtype=np.float64), np.asarray(bulk_mat, dtype=np.float64))


def fit_stage1_anchor(
    ref_sorted_betas: pd.DataFrame,
    ref_labels: pd.Series,
    bulk_betas: pd.DataFrame,
    anno_auto: pd.DataFrame,
    cfg: DiscoverConfig = DiscoverConfig(),
    types: list[str] | None = None,
    ref_mean_override: pd.DataFrame | None = None,
    ref_sd_override: pd.DataFrame | None = None,
    markers_override: pd.Index | None = None,
) -> AnchorResult:
    """Fit Stage 1 autosomal anchor and compute genome-wide autosomal residual matrix E.

    Either pass (ref_sorted_betas, ref_labels) to pick autosomal markers and build R, S,
    or pass prebuilt (ref_mean_override, ref_sd_override, markers_override).
    """
    an = anno_auto.set_index("probe") if "probe" in anno_auto.columns else anno_auto
    auto_probes = an.index

    if ref_mean_override is not None:
        shared = bulk_betas.index.intersection(ref_mean_override.index).intersection(auto_probes)
        ok_b = bulk_betas.loc[shared].notna().all(axis=1).to_numpy()
        ok_r = ref_mean_override.loc[shared].notna().all(axis=1).to_numpy()
        usable = shared[ok_b & ok_r]
        ref_mean_df = ref_mean_override.loc[usable]
        ref_sd_df = ref_sd_override.loc[usable] if ref_sd_override is not None else None
        types_use = list(types or ref_mean_df.columns)
        ref_mean_df = ref_mean_df[types_use]
        if ref_sd_df is not None:
            ref_sd_df = ref_sd_df[types_use]
        if markers_override is None:
            raise ValueError("markers_override required when ref_mean_override is supplied")
        markers_idx_pd = pd.Index(markers_override).intersection(usable)
    else:
        usable = deconv_ref.usable_probes(ref_sorted_betas, bulk_betas).intersection(auto_probes)
        ref_sub = ref_sorted_betas.loc[usable]
        markers_idx_pd = deconv_ref.pick_markers(ref_sub, ref_labels, n_per_side=cfg.n_markers_per_side)
        ref_mean_df, ref_sd_df = deconv_ref.build_reference(ref_sub, ref_labels, usable, types=types)
        types_use = list(ref_mean_df.columns)

    # Classify unanimous probes and construct sorted autosomal DMR block index
    p_classes = classify_unanimous_probes(
        ref_mean_df, ref_sd_df, lo=cfg.unam_lo, hi=cfg.unam_hi, max_sd=cfg.unam_max_sd
    )
    bidx = build_dmr_blocks(
        anno_auto=an,
        probes=usable,
        probe_classes=p_classes,
        max_gap_bp=cfg.max_gap_bp,
        max_span_bp=cfg.max_span_bp,
    )

    # Reorder all matrices to exact genomic order of bidx.probes
    ordered_probes = pd.Index(bidx.probes)
    R = ref_mean_df.loc[ordered_probes, types_use].to_numpy(dtype=np.float32)
    S = (
        ref_sd_df.loc[ordered_probes, types_use].to_numpy(dtype=np.float32)
        if ref_sd_df is not None
        else np.zeros_like(R)
    )
    B = bulk_betas.loc[ordered_probes].to_numpy(dtype=np.float32)
    samples = list(bulk_betas.columns)

    marker_mask = ordered_probes.isin(markers_idx_pd)
    marker_idx = np.flatnonzero(marker_mask)
    markers = bidx.probes[marker_idx]

    # Stage 1 exact RPC on autosomal markers
    R_mk = R[marker_idx].astype(np.float64)
    B_mk = B[marker_idx].astype(np.float64)
    W_rpc, rpc_stats = solve_simplex_rpc(R_mk, B_mk)

    # CETYGO diagnostics on autosomal markers
    W_cp_ineq = solve_simplex_cp_ineq(R_mk, B_mk)
    W_cp_eq = solve_simplex_cp_eq(R_mk, B_mk)
    cetygo = np.sqrt(np.mean((B_mk - R_mk @ W_cp_ineq.T) ** 2, axis=0))
    cetygo_eq = np.sqrt(np.mean((B_mk - R_mk @ W_cp_eq.T) ** 2, axis=0))
    cp_unexplained = np.clip(1.0 - W_cp_ineq.sum(axis=1), 0.0, 1.0)

    W_stage1 = W_rpc if cfg.solver == "rpc" else W_cp_eq

    # Genome-wide autosomal residual: E = B - R @ W^T (float32 for memory efficiency)
    pred = R @ W_stage1.astype(np.float32).T
    E = B - pred

    diag = pd.DataFrame(
        {
            "cetygo": cetygo,
            "cetygo_eq": cetygo_eq,
            "cp_unexplained": cp_unexplained,
            **rpc_stats,
        },
        index=pd.Index(samples, name="sample"),
    )

    return AnchorResult(
        probes=bidx.probes,
        types=types_use,
        samples=samples,
        ref_mean=R,
        ref_sd=S,
        marker_idx=marker_idx,
        markers=markers,
        B_auto=B,
        W_stage1=W_stage1,
        E_auto=E,
        block_index=bidx,
        diagnostics=diag,
    )
