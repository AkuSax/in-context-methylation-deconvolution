"""Stage 2: Reference-Anchored Semi-Reference-Free Discovery, Spatial Null Gate & Closed-Loop Re-solving."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .anchor import AnchorResult, solve_simplex_cp_eq, solve_simplex_rpc
from .config import DiscoverConfig
from .dmr_blocks import DMRBlockIndex, aggregate_to_blocks, compute_spatial_coherence


@dataclass
class CandidateFactorGate:
    """Per-candidate factor diagnostic and gate verdict."""

    factor_idx: int
    sv: float
    sv_null_ratio: float
    var_explained: float
    adj_corr_within_block: float
    adj_corr_200bp: float
    spatial_var_ratio: float
    perm_z: float
    perm_p: float
    top1pct_dmr_rate: float
    top1pct_dmr_enrichment: float
    unam_contrast_q99: float
    u_init_mean: float
    u_init_p95: float
    max_collinearity_with_ref: float
    passed: bool
    fail_reasons: list[str] = field(default_factory=list)


@dataclass
class DiscoverResult:
    """Full output of Anchor & Discover Stage 2."""

    r_hat: int
    W_stage1: np.ndarray              # (N, K) Stage-1 known fractions
    W_final: np.ndarray               # (N, K) closed-loop known fractions
    U_final: np.ndarray               # (N, r_hat) closed-loop discovered fractions
    W_final_cp_eq: np.ndarray         # (N, K) CP-eq sensitivity solution
    U_final_cp_eq: np.ndarray         # (N, r_hat) CP-eq sensitivity solution
    U_init: np.ndarray                # (N, r_hat) pre-closed-loop boundary-calibrated fractions
    Q_final: np.ndarray               # (M, r_hat) reconstructed full autosomal methylomes in [0, 1]
    delta_hat: np.ndarray             # (M,) estimated cohort probe offset
    disc_marker_idx: np.ndarray       # indices into anchor.probes of discovered DMR markers
    gate_candidates: list[CandidateFactorGate]
    singleton_scores: pd.DataFrame    # per-sample unanimous DMR tail scores (works for N=1)
    iter_history: list[dict]          # closed-loop convergence trace


def _varimax(Phi: np.ndarray, gamma: float = 1.0, q: int = 30, tol: float = 1e-6) -> np.ndarray:
    """Orthogonal Varimax rotation for sparse, interpretable multi-factor DMR loadings."""
    p, k = Phi.shape
    if k <= 1:
        return np.eye(k, dtype=np.float64)
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(q):
        d_old = d
        Lambda = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (Lambda ** 3 - (gamma / p) * Lambda @ np.diag(np.sum(Lambda ** 2, axis=0))),
            full_matrices=False,
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0 and (d - d_old) / d_old < tol:
            break
    return R


def extract_unanimous_dmr_departures(
    anchor: AnchorResult,
    cfg: DiscoverConfig = DiscoverConfig(),
    use_dmr: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute sign-rectified unanimous departure matrix Y >= 0 and boundary headroom c_b.

    Returns:
      Y: (B_u, N) float64 sign-rectified departure (positive = away from unanimous boundary)
      c_b: (B_u,) float64 physical headroom to opposite [0, 1] boundary
      blk_ids: (B_u,) int32 block IDs (or probe indices if use_dmr=False)
      blk_weights: (B_u,) float64 sqrt(block_size) reliability weights
    """
    bidx = anchor.block_index
    ref_bar = anchor.ref_mean.mean(axis=1)  # (M,)

    if use_dmr:
        u_mask = bidx.multi_block_mask(min_probes=cfg.min_block_probes, classes=("unam_hi", "unam_lo"))
        if u_mask.sum() < 50:
            # Fallback to all unanimous blocks including singletons if panel is small
            u_mask = np.isin(bidx.block_class, ("unam_hi", "unam_lo"))
        blk_ids = np.flatnonzero(u_mask).astype(np.int32)
        E_blk = aggregate_to_blocks(anchor.E_auto, bidx, block_mask=u_mask).astype(np.float64)
        r_blk = aggregate_to_blocks(ref_bar, bidx, block_mask=u_mask).astype(np.float64)
        cls_blk = bidx.block_class[blk_ids]
        blk_weights = np.sqrt(bidx.block_sizes[blk_ids].astype(np.float64))
    else:
        u_mask = np.isin(bidx.probe_class, ("unam_hi", "unam_lo"))
        blk_ids = np.flatnonzero(u_mask).astype(np.int32)
        E_blk = anchor.E_auto[u_mask].astype(np.float64)
        r_blk = ref_bar[u_mask].astype(np.float64)
        cls_blk = bidx.probe_class[blk_ids]
        blk_weights = np.ones(len(blk_ids), dtype=np.float64)

    is_hi = cls_blk == "unam_hi"
    # On unam_hi (ref > 0.92), hypomethylation gives E < 0 -> Y = -E >= 0, headroom = r_blk
    # On unam_lo (ref < 0.08), hypermethylation gives E > 0 -> Y = +E >= 0, headroom = 1 - r_blk
    Y = np.where(is_hi[:, None], -E_blk, E_blk)
    c_b = np.where(is_hi, r_blk, 1.0 - r_blk)
    c_b = np.clip(c_b, 0.2, 1.0)
    return Y, c_b, blk_ids, blk_weights


def compute_singleton_scores(
    Y: np.ndarray,
    c_b: np.ndarray,
    blk_ids: np.ndarray,
    bidx: DMRBlockIndex,
    use_dmr: bool = True,
) -> pd.DataFrame:
    """Zero-cohort-size single-sample unanimous DMR tail scores (works even for N=1)."""
    n = Y.shape[1]
    # Center each sample by its own median across unanimous blocks to cancel global offset
    Y_adj = Y - np.median(Y, axis=0, keepdims=True)
    Y_norm = Y_adj / c_b[:, None]
    cls = bidx.block_class[blk_ids] if use_dmr else bidx.probe_class[blk_ids]
    hi_m = cls == "unam_hi"
    lo_m = cls == "unam_lo"

    q99_all = np.quantile(Y_norm, 0.99, axis=0) if len(Y_norm) > 0 else np.zeros(n)
    q995_all = np.quantile(Y_norm, 0.995, axis=0) if len(Y_norm) > 0 else np.zeros(n)
    q99_hi = np.quantile(Y_norm[hi_m], 0.99, axis=0) if hi_m.any() else np.zeros(n)
    q99_lo = np.quantile(Y_norm[lo_m], 0.99, axis=0) if lo_m.any() else np.zeros(n)
    q99_max = np.maximum(q99_hi, q99_lo)

    return pd.DataFrame(
        {
            "unam_dmr_q99": np.clip(q99_max, 0.0, 1.0),
            "unam_dmr_pooled_q99": np.clip(q99_all, 0.0, 1.0),
            "unam_dmr_q995": np.clip(q995_all, 0.0, 1.0),
            "unam_hi_q99": np.clip(q99_hi, 0.0, 1.0),
            "unam_lo_q99": np.clip(q99_lo, 0.0, 1.0),
        }
    )


def _calibrate_factor_fraction(
    Y: np.ndarray,
    c_b: np.ndarray,
    loading: np.ndarray,
    z_unit: np.ndarray,
    blk_weights: np.ndarray,
    cfg: DiscoverConfig,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Calibrate zero-point and physical [0, 1] fraction scale for a single centered factor.

    Uses active-vs-background unanimous DMR contrast so cohort-constant offsets cancel while
    preserving nonzero cohort-mean missing fraction u_bar.
    """
    n_blk, n_samp = Y.shape
    # Regression slope of Y on unit-variance sample score z_unit: alpha_b = Delta_b * sigma_u
    z_c = z_unit - z_unit.mean()
    z_var = float(np.dot(z_c, z_c) / max(n_samp, 1))
    if z_var < 1e-12:
        return np.zeros(n_samp, dtype=np.float64), 0.0, np.zeros(n_blk, dtype=np.float64)
    alpha = (Y @ z_c) / (n_samp * z_var)  # (B_u,)

    # Align sign so the heavy upper tail of alpha/c_b is positive (departure from unanimous boundary)
    ratio = alpha / c_b
    if abs(np.quantile(ratio, 0.005)) > abs(np.quantile(ratio, 0.995)):
        z_c = -z_c
        alpha = -alpha
        ratio = -ratio

    n_act = int(np.clip(round(cfg.active_top_frac * n_blk), cfg.active_min_blocks, cfg.active_max_blocks))
    n_act = min(n_act, max(10, n_blk // 4))
    act_idx = np.argsort(ratio)[-n_act:]
    act_idx = act_idx[ratio[act_idx] > 0]
    if len(act_idx) < 5:
        return np.zeros(n_samp, dtype=np.float64), 0.0, alpha

    # Background blocks: bottom 50% by |ratio| (inactive for this factor)
    n_bg = max(10, int(cfg.bg_bottom_frac * n_blk))
    bg_idx = np.argsort(np.abs(ratio))[:n_bg]

    # Sample-level background-adjusted contrast on active blocks (amplitude gate statistic)
    bg_per_samp = np.median(Y[bg_idx], axis=0)  # (N,)
    Y_act_adj = Y[act_idx] - bg_per_samp[None, :]
    w_act = np.maximum(ratio[act_idx], 0.0) * blk_weights[act_idx]
    w_act = w_act / max(float(w_act.sum()), 1e-12)
    contrast_samp = (Y_act_adj / c_b[act_idx, None]).T @ w_act  # (N,)
    unam_contrast_q99 = float(np.quantile(np.maximum(contrast_samp, 0.0), 0.99))

    # 1. Physical scale: 95th percentile of active alpha_b / c_b corresponds to tau_max * sigma_u
    gamma = float(np.quantile(ratio[act_idx], 0.95))
    sigma_u = max(0.0, gamma / cfg.tau_max)

    # 2. Zero-point (cohort mean u_bar): median across active blocks of (mean(Y_b) - mean(bg)) / alpha_b * sigma_u
    y_bar_act = Y[act_idx].mean(axis=1) - float(bg_per_samp.mean())
    valid_a = alpha[act_idx] > max(1e-4, 0.1 * float(np.max(alpha[act_idx])))
    if valid_a.any() and sigma_u > 0:
        u_bar_ratio = float(np.median(y_bar_act[valid_a] / alpha[act_idx][valid_a]))
        u_bar = max(0.0, u_bar_ratio * sigma_u)
    else:
        u_bar = 0.0

    # Enforce physical feasibility: u_j = u_bar + sigma_u * z_c >= 0 for nearly all samples
    # If u_bar is smaller than -min(sigma_u * z_c), shift u_bar up slightly only if contrast supports it
    u_raw = u_bar + sigma_u * z_c
    u_cal = np.clip(u_raw, 0.0, 0.95)
    return u_cal, unam_contrast_q99, alpha


def reconstruct_methylomes(
    B_auto: np.ndarray,
    R_full: np.ndarray,
    W: np.ndarray,
    U: np.ndarray,
    ridge_delta: float = 1.0,
    ridge_q: float = 1e-4,
    with_delta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct full autosomal methylomes Q_hat in [0, 1]^(M x r) and probe offset delta_hat (M,).

    Solves D_ij = B_ij - (R @ W^T)_ij ≈ sum_l Q_il U_jl + delta_i vectorized across all M ~ 400K probes.
    """
    n, r = U.shape
    D = B_auto.astype(np.float32) - (R_full.astype(np.float32) @ W.astype(np.float32).T)  # (M, N)
    # Center Q shrinkage around average known reference beta so noisy low-variance probes stay well-behaved
    r_bar = R_full.mean(axis=1, dtype=np.float32)  # (M,)
    D_shrunk = D - np.outer(r_bar, U.sum(axis=1).astype(np.float32))  # residual relative to q_l = r_bar

    if with_delta:
        X = np.column_stack([U.astype(np.float64), np.ones(n, dtype=np.float64)])  # (N, r+1)
        pen = np.diag([ridge_q * n] * r + [ridge_delta])
        XtX_inv = np.linalg.inv(X.T @ X + pen)  # (r+1, r+1)
        P_mat = (XtX_inv @ X.T).astype(np.float32)  # (r+1, N)
        theta = D_shrunk @ P_mat.T  # (M, r+1)
        Q_hat = np.clip(theta[:, :r] + r_bar[:, None], 0.0, 1.0)
        delta_hat = theta[:, r]
    else:
        X = U.astype(np.float64)
        pen = np.eye(r, dtype=np.float64) * (ridge_q * n)
        XtX_inv = np.linalg.inv(X.T @ X + pen)
        P_mat = (XtX_inv @ X.T).astype(np.float32)
        theta = D_shrunk @ P_mat.T
        Q_hat = np.clip(theta + r_bar[:, None], 0.0, 1.0)
        delta_hat = np.zeros(B_auto.shape[0], dtype=np.float32)

    return Q_hat.astype(np.float32), delta_hat.astype(np.float32)


def _select_discovered_dmr_blocks(
    Q_hat: np.ndarray,
    R_full: np.ndarray,
    bidx: DMRBlockIndex,
    cfg: DiscoverConfig,
    use_dmr: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick high-contrast discovered DMR blocks (or probes if use_dmr=False) for closed-loop re-solving.

    Returns (selected_ids, background_mask_per_polarity) where selected_ids are block indices
    (when use_dmr=True) or probe indices (when use_dmr=False).
    """
    m, r = Q_hat.shape
    if use_dmr:
        R_blk = aggregate_to_blocks(R_full, bidx)  # (B, K)
        Q_blk = aggregate_to_blocks(Q_hat, bidx)   # (B, r)
        valid = bidx.block_sizes >= cfg.min_block_probes
        cls = bidx.block_class
        n_units = bidx.n_blocks
    else:
        R_blk = R_full
        Q_blk = Q_hat
        valid = np.ones(m, dtype=bool)
        cls = bidx.probe_class
        n_units = m

    r_min = R_blk.min(axis=1)
    r_max = R_blk.max(axis=1)
    is_unam = np.isin(cls, ("unam_hi", "unam_lo"))

    chosen_set: set[int] = set()
    max_hull_all = np.zeros(n_units, dtype=np.float32)

    for l in range(r):
        q = Q_blk[:, l]
        hull_dist = np.maximum(0.0, r_min - q) + np.maximum(0.0, q - r_max)
        max_hull_all = np.maximum(max_hull_all, hull_dist)
        min_type_dist = np.min(np.abs(R_blk - q[:, None]), axis=1)
        score = hull_dist + 0.25 * min_type_dist + np.where(is_unam, 0.05, 0.0)
        score = np.where(valid, score, -1.0)
        order = np.argsort(-score)
        picked = 0
        for idx in order:
            if score[idx] <= 0.12:
                break
            ii = int(idx)
            if ii in chosen_set:
                continue
            chosen_set.add(ii)
            picked += 1
            if picked >= cfg.n_disc_markers:
                break

    selected = np.array(sorted(chosen_set), dtype=np.int64)
    # Inactive unanimous blocks/probes (bottom 50% hull departure) estimate global boundary compression
    bg_mask = valid & is_unam & (max_hull_all <= np.quantile(max_hull_all[valid & is_unam], 0.50) if (valid & is_unam).any() else False)
    return selected, bg_mask


def _build_closed_loop_disc_rows(
    anchor: AnchorResult,
    Q_cur: np.ndarray,
    disc_units: np.ndarray,
    bg_mask: np.ndarray,
    use_dmr: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (R_disc, Q_disc, B_disc) rows for closed-loop re-solve with background boundary alignment."""
    bidx = anchor.block_index
    if use_dmr:
        R_u = aggregate_to_blocks(anchor.ref_mean, bidx)  # (B, K)
        Q_u = aggregate_to_blocks(Q_cur, bidx)            # (B, r)
        B_u = aggregate_to_blocks(anchor.B_auto, bidx)    # (B, N)
        E_u = aggregate_to_blocks(anchor.E_auto, bidx)    # (B, N)
        cls = bidx.block_class
    else:
        R_u, Q_u, B_u, E_u = anchor.ref_mean, Q_cur, anchor.B_auto, anchor.E_auto
        cls = bidx.probe_class

    # Compute per-sample scalar background shift on inactive unam_hi and unam_lo units
    bg_hi = bg_mask & (cls == "unam_hi")
    bg_lo = bg_mask & (cls == "unam_lo")
    shift_hi = np.median(E_u[bg_hi], axis=0) if bg_hi.any() else np.zeros(B_u.shape[1], dtype=np.float32)
    shift_lo = np.median(E_u[bg_lo], axis=0) if bg_lo.any() else np.zeros(B_u.shape[1], dtype=np.float32)

    R_d = R_u[disc_units].astype(np.float64)
    Q_d = Q_u[disc_units].astype(np.float64)
    B_d = B_u[disc_units].astype(np.float64)
    cls_d = cls[disc_units]

    is_hi = cls_d == "unam_hi"
    is_lo = cls_d == "unam_lo"
    if is_hi.any():
        B_d[is_hi] = np.clip(B_d[is_hi] - shift_hi[None, :], 0.0, 1.0)
    if is_lo.any():
        B_d[is_lo] = np.clip(B_d[is_lo] - shift_lo[None, :], 0.0, 1.0)
    return R_d, Q_d, B_d


def _residualize_batch(mat: np.ndarray, batch_labels: np.ndarray, keep_grand_mean: bool = False) -> np.ndarray:
    """Remove within-batch group mean offsets (columns: features x samples).

    When keep_grand_mean=True, shifts each batch's mean to the cohort grand mean so
    zero-point cohort mean levels are preserved while between-batch shifts vanish.
    """
    out = mat.copy()
    grand = out.mean(axis=1, keepdims=True) if keep_grand_mean else 0.0
    labels = np.asarray(batch_labels)
    for grp in pd.unique(labels):
        mask = labels == grp
        if int(mask.sum()) >= 2:
            out[:, mask] = out[:, mask] - out[:, mask].mean(axis=1, keepdims=True) + grand
        elif int(mask.sum()) == 1:
            out[:, mask] = out[:, mask] - out.mean(axis=1, keepdims=True) + grand
    return out


def _parallel_null_sv0(mat: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """Leading singular value of column-permuted matrix via fast N x N Gram eigenvalues."""
    vals = []
    for _ in range(max(1, n_perm)):
        mp = np.empty_like(mat)
        for col in range(mat.shape[1]):
            mp[:, col] = mat[rng.permutation(mat.shape[0]), col]
        G = mp.T @ mp
        vals.append(float(np.sqrt(max(float(np.linalg.eigvalsh(G)[-1]), 0.0))))
    return float(np.mean(vals))


def run_anchor_discover(
    anchor: AnchorResult,
    cfg: DiscoverConfig = DiscoverConfig(),
    forced_r: int | None = None,
    mode: str = "unam_dmr",
    use_dmr: bool = True,
    use_closed_loop: bool = True,
    with_delta: bool = True,
    use_varimax: bool = True,
    batch_covariates: pd.Series | np.ndarray | None = None,
) -> DiscoverResult:
    """Run Stage 2 Semi-Reference-Free Discovery & Closed-Loop Re-solving on Stage 1 AnchorResult.

    Parameters
    ----------
    forced_r : int | None
        If None, automatically selects r >= 0 via the Spatial Coherence, Deflated Scree & Amplitude Null Gate.
        If int >= 0, forces exactly `forced_r` factors (still computing gate stats for logging).
    mode : "unam_dmr" | "hybrid_dmr"
        "unam_dmr" discovers directions on sign-rectified unanimous DMR blocks;
        "hybrid_dmr" runs SVD on all autosomal multi-CpG DMR residual blocks (useful ablation for near-hull states).
    batch_covariates : pd.Series | np.ndarray | None
        Optional sample-level categorical batch/slide IDs (length N). When supplied, within-batch
        mean shifts are projected out of the discovery matrix and spatial-coherence slopes so
        deposited-array slide artifacts do not hijack biological factors.
    """
    bidx = anchor.block_index
    m, n = anchor.B_auto.shape
    k_ref = len(anchor.types)

    # 1. Build unanimous departure representation + singleton scores (always available)
    Y_unam, c_b, blk_ids_unam, blk_weights = extract_unanimous_dmr_departures(anchor, cfg, use_dmr=use_dmr)
    singleton_df = compute_singleton_scores(Y_unam, c_b, blk_ids_unam, bidx, use_dmr=use_dmr)
    singleton_df.index = pd.Index(anchor.samples, name="sample")
    if batch_covariates is not None:
        b_arr_pre = np.asarray(batch_covariates)
        if len(b_arr_pre) != n:
            raise ValueError(f"batch_covariates length {len(b_arr_pre)} != n_samples {n}")
        Y_unam = _residualize_batch(Y_unam, b_arr_pre, keep_grand_mean=True)

    # Early exit for forced_r == 0 or tiny cohorts (N < min_cohort_n)
    if forced_r == 0 or (forced_r is None and n < cfg.min_cohort_n) or n < 3:
        return DiscoverResult(
            r_hat=0,
            W_stage1=anchor.W_stage1.copy(),
            W_final=anchor.W_stage1.copy(),
            U_final=np.zeros((n, 0), dtype=np.float64),
            W_final_cp_eq=solve_simplex_cp_eq(
                anchor.ref_mean[anchor.marker_idx], anchor.B_auto[anchor.marker_idx]
            ),
            U_final_cp_eq=np.zeros((n, 0), dtype=np.float64),
            U_init=np.zeros((n, 0), dtype=np.float64),
            Q_final=np.zeros((m, 0), dtype=np.float32),
            delta_hat=np.zeros(m, dtype=np.float32),
            disc_marker_idx=np.array([], dtype=np.int64),
            gate_candidates=[],
            singleton_scores=singleton_df,
            iter_history=[],
        )

    # 2. Build cohort-centered discovery matrix (eliminates constant batch/probe offset delta)
    # Apply equal-Frobenius polarity weighting between unam_hi and unam_lo so array probe-density
    # bias (~6x more CpG islands in unam_lo than enhancers in unam_hi) never drowns out either polarity.
    if mode == "unam_dmr":
        F_mat = Y_unam.copy()
        cls_u = bidx.block_class[blk_ids_unam] if use_dmr else bidx.probe_class[blk_ids_unam]
        n_hi = int((cls_u == "unam_hi").sum())
        n_lo = int((cls_u == "unam_lo").sum())
        if n_hi > 0 and n_lo > 0:
            w_pol = np.where(cls_u == "unam_hi", 1.0 / np.sqrt(n_hi), 1.0 / np.sqrt(n_lo))
            w_pol = w_pol * np.sqrt(len(cls_u) / 2.0)
            F_mat = F_mat * w_pol[:, None]
    elif mode == "hybrid_dmr":
        if use_dmr:
            all_mask = bidx.multi_block_mask(min_probes=cfg.min_block_probes)
            F_mat = aggregate_to_blocks(anchor.E_auto, bidx, block_mask=all_mask).astype(np.float64)
        else:
            F_mat = anchor.E_auto.astype(np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    F_c = F_mat - F_mat.mean(axis=1, keepdims=True)
    if batch_covariates is not None:
        b_arr = np.asarray(batch_covariates)
        if len(b_arr) != n:
            raise ValueError(f"batch_covariates length {len(b_arr)} != n_samples {n}")
        F_c = _residualize_batch(F_c, b_arr)
    else:
        b_arr = None

    u_svd, s_svd, vt_svd = np.linalg.svd(F_c, full_matrices=False)
    tot_var = float(np.sum(s_svd ** 2)) + 1e-24
    n_cand = min(cfg.max_factors if forced_r is None else max(forced_r, cfg.max_factors), len(s_svd), n - 2)
    n_cand = max(n_cand, 1)

    # 3. Evaluate each candidate factor against the Spatial Coherence, Deflated Scree & Amplitude Null Gate
    # Sequential deflated parallel analysis prevents a huge leading cancer factor from inflating
    # the permutation noise floor and falsely suppressing genuine secondary biological factors.
    rng_scree = np.random.default_rng(cfg.seed)
    F_rem = F_c.copy()
    E_c = anchor.E_auto - anchor.E_auto.mean(axis=1, keepdims=True)  # float32 (M, N)
    if b_arr is not None:
        E_c = _residualize_batch(E_c, b_arr)
    gate_candidates: list[CandidateFactorGate] = []
    cand_z: list[np.ndarray] = []
    cand_u_init: list[np.ndarray] = []

    for j in range(n_cand):
        null_sv0_j = _parallel_null_sv0(F_rem, cfg.gate_scree_perm, rng_scree)
        z = vt_svd[j]  # unit norm length N
        z_std = z / max(float(z.std()), 1e-12)
        sv_ratio = float(s_svd[j] / max(null_sv0_j, 1e-12))
        # Deflate F_rem for next candidate j+1
        F_rem = F_rem - np.outer(u_svd[:, j] * s_svd[j], vt_svd[j])
        # Fast probe-level regression slope across all ~400K autosomal CpGs
        slope_probe = (E_c @ z_std.astype(np.float32)) / float(n)
        sc = compute_spatial_coherence(
            slope_probe, bidx, min_probes=cfg.min_block_probes, n_perm=cfg.gate_n_perm, seed=cfg.seed + j
        )

        # Calibrate initial fraction via polarity-aware unanimous DMR contrast (pick dominant polarity)
        cls_u = bidx.block_class[blk_ids_unam] if use_dmr else bidx.probe_class[blk_ids_unam]
        hi_m = cls_u == "unam_hi"
        lo_m = cls_u == "unam_lo"
        best_u_cal, best_q99 = np.zeros(n, dtype=np.float64), 0.0
        for pmask in (hi_m, lo_m):
            if int(pmask.sum()) < 20:
                continue
            u_c_p, q99_p, _ = _calibrate_factor_fraction(
                Y_unam[pmask], c_b[pmask], u_svd[: pmask.sum(), j] if mode != "unam_dmr" else u_svd[pmask, j],
                z_std, blk_weights[pmask], cfg,
            )
            if q99_p > best_q99:
                best_u_cal, best_q99 = u_c_p, q99_p
        u_cal, unam_q99 = best_u_cal, best_q99

        # Check collinearity of provisional Q_hat with known reference columns R on markers
        u_col = u_cal[:, None]
        w_tmp = anchor.W_stage1 * np.clip(1.0 - u_cal[:, None], 0.05, 1.0)
        q_prov, _ = reconstruct_methylomes(
            anchor.B_auto[anchor.marker_idx],
            anchor.ref_mean[anchor.marker_idx],
            w_tmp,
            u_col,
            ridge_delta=cfg.ridge_delta,
            ridge_q=cfg.ridge_q,
            with_delta=with_delta,
        )
        qv = q_prov[:, 0].astype(np.float64)
        qv_c = qv - qv.mean()
        R_mk = anchor.ref_mean[anchor.marker_idx].astype(np.float64)
        R_mk_c = R_mk - R_mk.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(R_mk_c, axis=0) * max(np.linalg.norm(qv_c), 1e-12)
        max_collin = float(np.max(np.abs((R_mk_c.T @ qv_c) / np.maximum(norms, 1e-12))))

        fails: list[str] = []
        if sv_ratio < cfg.gate_min_sv_ratio:
            fails.append(f"sv_ratio={sv_ratio:.2f}<{cfg.gate_min_sv_ratio}")
        if sc["adj_corr_within_block"] < cfg.gate_min_sci:
            fails.append(f"sci={sc['adj_corr_within_block']:.3f}<{cfg.gate_min_sci}")
        if sc["perm_z"] < cfg.gate_min_perm_z:
            fails.append(f"perm_z={sc['perm_z']:.1f}<{cfg.gate_min_perm_z}")
        if sc["top1pct_dmr_enrichment"] < cfg.gate_min_top1pct_enrich:
            fails.append(f"enrich={sc['top1pct_dmr_enrichment']:.2f}<{cfg.gate_min_top1pct_enrich}")
        if unam_q99 < cfg.gate_min_unam_q99:
            fails.append(f"unam_q99={unam_q99:.4f}<{cfg.gate_min_unam_q99}")
        if float(np.quantile(u_cal, 0.95)) < cfg.gate_min_u_p95:
            fails.append(f"u_p95={np.quantile(u_cal, 0.95):.4f}<{cfg.gate_min_u_p95}")
        if max_collin > cfg.gate_max_collinearity:
            fails.append(f"collin={max_collin:.3f}>{cfg.gate_max_collinearity}")

        gate_candidates.append(
            CandidateFactorGate(
                factor_idx=j,
                sv=float(s_svd[j]),
                sv_null_ratio=sv_ratio,
                var_explained=float((s_svd[j] ** 2) / tot_var),
                adj_corr_within_block=sc["adj_corr_within_block"],
                adj_corr_200bp=sc["adj_corr_200bp"],
                spatial_var_ratio=sc["spatial_var_ratio"],
                perm_z=sc["perm_z"],
                perm_p=sc["perm_p"],
                top1pct_dmr_rate=sc["top1pct_dmr_rate"],
                top1pct_dmr_enrichment=sc["top1pct_dmr_enrichment"],
                unam_contrast_q99=unam_q99,
                u_init_mean=float(u_cal.mean()),
                u_init_p95=float(np.quantile(u_cal, 0.95)),
                max_collinearity_with_ref=max_collin,
                passed=len(fails) == 0,
                fail_reasons=fails,
            )
        )
        cand_z.append(z_std)
        cand_u_init.append(u_cal)

    if forced_r is None:
        accepted_idx = [c.factor_idx for c in gate_candidates if c.passed]
    else:
        accepted_idx = list(range(min(forced_r, n_cand)))

    r_hat = len(accepted_idx)
    if r_hat == 0:
        return DiscoverResult(
            r_hat=0,
            W_stage1=anchor.W_stage1.copy(),
            W_final=anchor.W_stage1.copy(),
            U_final=np.zeros((n, 0), dtype=np.float64),
            W_final_cp_eq=solve_simplex_cp_eq(
                anchor.ref_mean[anchor.marker_idx], anchor.B_auto[anchor.marker_idx]
            ),
            U_final_cp_eq=np.zeros((n, 0), dtype=np.float64),
            U_init=np.zeros((n, 0), dtype=np.float64),
            Q_final=np.zeros((m, 0), dtype=np.float32),
            delta_hat=np.zeros(m, dtype=np.float32),
            disc_marker_idx=np.array([], dtype=np.int64),
            gate_candidates=gate_candidates,
            singleton_scores=singleton_df,
            iter_history=[],
        )

    # 4. Optional Varimax rotation when r_hat > 1 for sparse multi-factor epigenetic programs
    if r_hat > 1 and use_varimax:
        Phi = u_svd[:, accepted_idx] * s_svd[accepted_idx][None, :]
        rot = _varimax(Phi)
        Z_rot = (vt_svd[accepted_idx, :].T @ rot)  # (N, r_hat)
        cls_u = bidx.block_class[blk_ids_unam] if use_dmr else bidx.probe_class[blk_ids_unam]
        hi_m = cls_u == "unam_hi"
        lo_m = cls_u == "unam_lo"
        U_init_cols = []
        for l in range(r_hat):
            zl = Z_rot[:, l]
            zl = zl / max(float(zl.std()), 1e-12)
            best_u_l, best_q_l = np.zeros(n, dtype=np.float64), 0.0
            for pmask in (hi_m, lo_m):
                if int(pmask.sum()) < 20:
                    continue
                u_c_p, q99_p, _ = _calibrate_factor_fraction(
                    Y_unam[pmask], c_b[pmask], np.ones(int(pmask.sum())), zl, blk_weights[pmask], cfg
                )
                if q99_p > best_q_l:
                    best_u_l, best_q_l = u_c_p, q99_p
            U_init_cols.append(best_u_l)
        U_init = np.column_stack(U_init_cols)
    else:
        U_init = np.column_stack([cand_u_init[i] for i in accepted_idx])

    # Normalize U_init row sums if > 0.95 to stay physically feasible
    u_sum = U_init.sum(axis=1, keepdims=True)
    over = u_sum > 0.95
    if over.any():
        U_init = np.where(over, U_init * (0.95 / np.maximum(u_sum, 1e-12)), U_init)

    # Initial scaled known fractions on (K + r_hat)-simplex
    W_cur = anchor.W_stage1 * np.clip(1.0 - U_init.sum(axis=1, keepdims=True), 0.05, 1.0)
    U_cur = U_init.copy()

    # 5. Full-genome Q reconstruction & closed-loop alternating re-solve
    # If batch_covariates was supplied, align batch means to grand mean in B_work for clean Q & re-solve
    B_work = _residualize_batch(anchor.B_auto, b_arr, keep_grand_mean=True) if b_arr is not None else anchor.B_auto
    Q_cur, delta_cur = reconstruct_methylomes(
        B_work, anchor.ref_mean, W_cur, U_cur,
        ridge_delta=cfg.ridge_delta, ridge_q=cfg.ridge_q, with_delta=with_delta,
    )
    disc_units, bg_mask = _select_discovered_dmr_blocks(Q_cur, anchor.ref_mean, bidx, cfg, use_dmr=use_dmr)
    iter_history: list[dict] = []

    if not use_closed_loop or len(disc_units) == 0:
        W_cp_eq = solve_simplex_cp_eq(anchor.ref_mean[anchor.marker_idx], anchor.B_auto[anchor.marker_idx])
        return DiscoverResult(
            r_hat=r_hat,
            W_stage1=anchor.W_stage1.copy(),
            W_final=W_cur,
            U_final=U_cur,
            W_final_cp_eq=W_cp_eq * np.clip(1.0 - U_cur.sum(axis=1, keepdims=True), 0.05, 1.0),
            U_final_cp_eq=U_cur.copy(),
            U_init=U_init,
            Q_final=Q_cur,
            delta_hat=delta_cur,
            disc_marker_idx=disc_units,
            gate_candidates=gate_candidates,
            singleton_scores=singleton_df,
            iter_history=iter_history,
        )

    W_cp_eq_final = W_cur.copy()
    U_cp_eq_final = U_cur.copy()
    R_orig_mk = anchor.ref_mean[anchor.marker_idx].astype(np.float64)
    B_orig_mk = B_work[anchor.marker_idx].astype(np.float64)

    for it in range(cfg.n_alt_iters):
        Q_orig_mk = Q_cur[anchor.marker_idx].astype(np.float64)
        R_disc, Q_disc, B_disc = _build_closed_loop_disc_rows(anchor, Q_cur, disc_units, bg_mask, use_dmr=use_dmr)
        if b_arr is not None:
            B_disc = np.clip(_residualize_batch(B_disc, b_arr, keep_grand_mean=True), 0.0, 1.0)

        # Give discovered DMR blocks voting weight comparable to ~1 known cell type per factor
        # so Huber RPC does not treat a compact discovered factor as a <5% outlier minority.
        target_disc_rows = max(1, (len(anchor.marker_idx) // max(k_ref, 1)) * r_hat)
        rep = max(1, min(6, int(round(target_disc_rows / max(len(disc_units), 1)))))
        R_aug = np.vstack(
            [np.column_stack([R_orig_mk, Q_orig_mk])]
            + [np.column_stack([R_disc, Q_disc])] * rep
        )
        B_aug = np.vstack([B_orig_mk] + [B_disc] * rep)

        WU_rpc, _ = solve_simplex_rpc(R_aug, B_aug)
        WU_cp = solve_simplex_cp_eq(R_aug, B_aug)

        # For multi-factor (r_hat > 1) closed-loop re-solving, exact simplex CP_eq avoids
        # RPC's unconstrained intercept stealing mass from sparse secondary factors.
        use_cp_solver = (cfg.solver == "cp_eq") or (r_hat > 1)
        W_next = WU_cp[:, :k_ref] if use_cp_solver else WU_rpc[:, :k_ref]
        U_next = WU_cp[:, k_ref:] if use_cp_solver else WU_rpc[:, k_ref:]
        W_cp_eq_final = WU_cp[:, :k_ref]
        U_cp_eq_final = WU_cp[:, k_ref:]

        # Track convergence and residual RMS on augmented panel
        max_delta_u = float(np.max(np.abs(U_next - U_cur)))
        aug_rms = float(np.sqrt(np.mean((B_aug - R_aug @ np.column_stack([W_next, U_next]).T) ** 2)))
        iter_history.append({
            "iter": it + 1,
            "n_disc_markers": int(len(disc_units)),
            "u_mean": [float(x) for x in U_next.mean(axis=0)],
            "max_delta_u": max_delta_u,
            "aug_marker_rms": aug_rms,
        })

        W_cur, U_cur = W_next, U_next
        # Guard against collapsed discovered factor during alternating refinement
        if np.any(U_cur.std(axis=0) < 1e-4):
            break
        Q_cur, delta_cur = reconstruct_methylomes(
            anchor.B_auto, anchor.ref_mean, W_cur, U_cur,
            ridge_delta=cfg.ridge_delta, ridge_q=cfg.ridge_q, with_delta=with_delta,
        )
        disc_units, bg_mask = _select_discovered_dmr_blocks(Q_cur, anchor.ref_mean, bidx, cfg, use_dmr=use_dmr)
        if len(disc_units) == 0 or max_delta_u < 1e-3:
            break

    return DiscoverResult(
        r_hat=r_hat,
        W_stage1=anchor.W_stage1.copy(),
        W_final=W_cur,
        U_final=U_cur,
        W_final_cp_eq=W_cp_eq_final,
        U_final_cp_eq=U_cp_eq_final,
        U_init=U_init,
        Q_final=Q_cur,
        delta_hat=delta_cur,
        disc_marker_idx=disc_units,
        gate_candidates=gate_candidates,
        singleton_scores=singleton_df,
        iter_history=iter_history,
    )
