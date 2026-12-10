"""Classical reference-free & reference-based comparators on the exact same autosomal probe universe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF


@dataclass
class RefFreeResult:
    """Output of a reference-free comparator matched to known reference R."""

    name: str
    W_matched: np.ndarray        # (N, K) matched fractions for known types (or None if PCA-style)
    U_extra: np.ndarray          # (N, r) discovered/unmatched factor score(s)
    Q_extra: np.ndarray | None   # (M, r) full-genome reconstructed profile(s) if available
    all_scores: np.ndarray       # (N, total_k) all component scores


def _project_simplex_cols(H: np.ndarray) -> np.ndarray:
    """Project each column of H (k x N) onto the probability simplex {h >= 0, sum(h) = 1}."""
    k, n = H.shape
    U = np.sort(H, axis=0)[::-1]
    cssv = np.cumsum(U, axis=0) - 1.0
    ind = np.arange(1, k + 1)[:, None]
    cond = U - cssv / ind > 0
    rho = np.sum(cond, axis=0) - 1
    theta = cssv[rho, np.arange(n)] / (rho + 1.0)
    return np.maximum(H - theta[None, :], 0.0)


def _match_components_to_ref(
    T_sub: np.ndarray,
    H_norm: np.ndarray,
    R_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Hungarian-match K of the (K+r) components to known reference columns R_sub."""
    k_ref = R_sub.shape[1]
    k_tot = T_sub.shape[1]
    # Cost matrix: 1 - Pearson correlation between T_sub columns and R_sub columns
    Tc = T_sub - T_sub.mean(axis=0, keepdims=True)
    Rc = R_sub - R_sub.mean(axis=0, keepdims=True)
    Tn = np.maximum(np.linalg.norm(Tc, axis=0), 1e-12)
    Rn = np.maximum(np.linalg.norm(Rc, axis=0), 1e-12)
    corr = (Rc.T @ Tc) / (Rn[:, None] * Tn[None, :])  # (K, K+r)
    row_ind, col_ind = linear_sum_assignment(-corr)
    matched_cols = [int(c) for _, c in sorted(zip(row_ind, col_ind))]
    extra_cols = [c for c in range(k_tot) if c not in matched_cols]
    W_matched = H_norm[matched_cols, :].T  # (N, K)
    U_extra = H_norm[extra_cols, :].T      # (N, r)
    return W_matched, U_extra, extra_cols


def _project_full_genome_q(B: np.ndarray, H_norm: np.ndarray, extra_cols: list[int]) -> np.ndarray:
    """Reconstruct full-genome methylation profiles for extra components via bounded ridge LS."""
    Ht = H_norm.T.astype(np.float64)  # (N, K+r)
    k_tot = Ht.shape[1]
    P = np.linalg.solve(Ht.T @ Ht + 1e-3 * np.eye(k_tot), Ht.T).astype(np.float32)  # (K+r, N)
    T_full = np.clip(B.astype(np.float32) @ P.T, 0.0, 1.0)
    return T_full[:, extra_cols]


def run_unanchored_nmf(
    B_auto: np.ndarray,
    R_full: np.ndarray,
    r_extra: int = 1,
    max_probes: int = 20000,
    seed: int = 0,
) -> RefFreeResult:
    """Unanchored NMF on top-variance autosomal probes with K + r_extra components."""
    k_ref = R_full.shape[1]
    k_tot = min(k_ref + r_extra, B_auto.shape[1] - 1)
    var = np.var(B_auto, axis=1)
    top_idx = np.argsort(-var)[: min(max_probes, B_auto.shape[0])]
    X = np.clip(B_auto[top_idx].astype(np.float64), 0.0, 1.0)

    nmf = NMF(n_components=k_tot, init="nndsvda", max_iter=300, random_state=seed)
    T = nmf.fit_transform(X)   # (M_sub, k_tot)
    H = nmf.components_        # (k_tot, N)

    # Rescale components so T is in [0, 1] scale and H columns sum to 1
    col_scale = np.maximum(np.quantile(T, 0.99, axis=0), 1e-6)
    T_s = np.clip(T / col_scale[None, :], 0.0, 1.0)
    H_s = H * col_scale[:, None]
    H_norm = H_s / np.maximum(H_s.sum(axis=0, keepdims=True), 1e-12)

    W_m, U_e, extra_cols = _match_components_to_ref(T_s, H_norm, R_full[top_idx])
    Q_e = _project_full_genome_q(B_auto, H_norm, extra_cols) if extra_cols else np.zeros((B_auto.shape[0], 0), np.float32)
    return RefFreeResult("Unanchored_NMF", W_m, U_e, Q_e, H_norm.T)


def run_medecom_nmf(
    B_auto: np.ndarray,
    R_full: np.ndarray,
    r_extra: int = 1,
    lam: float = 1e-2,
    max_probes: int = 15000,
    n_iter: int = 50,
    seed: int = 0,
) -> RefFreeResult:
    """MeDeCom-style regularized NMF: min ||B - T H||_F^2 + lam * sum T(1-T), T in [0,1], H in simplex."""
    k_ref = R_full.shape[1]
    k_tot = min(k_ref + r_extra, B_auto.shape[1] - 1)
    var = np.var(B_auto, axis=1)
    top_idx = np.argsort(-var)[: min(max_probes, B_auto.shape[0])]
    X = np.clip(B_auto[top_idx].astype(np.float64), 0.0, 1.0)

    # Warm-start from NMF
    nmf = NMF(n_components=k_tot, init="nndsvda", max_iter=150, random_state=seed)
    T = nmf.fit_transform(X)
    H = nmf.components_
    scale = np.maximum(np.quantile(T, 0.99, axis=0), 1e-6)
    T = np.clip(T / scale[None, :], 0.0, 1.0)
    H = _project_simplex_cols(H * scale[:, None])

    eye_k = 1e-4 * np.eye(k_tot)
    for _ in range(n_iter):
        # Update T with closed-form ridge + bimodality push toward {0, 1}
        HHt = H @ H.T + eye_k
        grad_bimod = lam * (1.0 - 2.0 * T)
        T = np.linalg.solve(HHt, (X @ H.T - 0.5 * grad_bimod).T).T
        T = np.clip(T, 0.0, 1.0)
        # Projected gradient steps on simplex for H
        TtT = T.T @ T + eye_k
        TtX = T.T @ X
        step = 1.0 / max(float(np.linalg.norm(TtT, ord=2)), 1e-6)
        for _ in range(5):
            H = _project_simplex_cols(H - step * (TtT @ H - TtX))

    W_m, U_e, extra_cols = _match_components_to_ref(T, H, R_full[top_idx])
    Q_e = _project_full_genome_q(B_auto, H, extra_cols) if extra_cols else np.zeros((B_auto.shape[0], 0), np.float32)
    return RefFreeResult("MeDeCom_NMF", W_m, U_e, Q_e, H.T)


def run_raw_pca(B_auto: np.ndarray, n_comp: int = 5, max_probes: int = 50000) -> RefFreeResult:
    """Standard PCA on top-variance autosomal probes."""
    var = np.var(B_auto, axis=1)
    top_idx = np.argsort(-var)[: min(max_probes, B_auto.shape[0])]
    X = B_auto[top_idx].astype(np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_comp, vt.shape[0])
    scores = vt[:k].T  # (N, k)
    return RefFreeResult("Raw_PCA", np.zeros((B_auto.shape[1], 0)), scores, None, scores)


def run_refactor_pca(
    B_auto: np.ndarray,
    k_comp: int = 6,
    t_sites: int = 500,
    max_probes: int = 50000,
) -> RefFreeResult:
    """ReFACTor-style sparse PCA (Rahmani et al. 2016) on autosomal probes.

    1. Rank-k SVD of centered B; rank sites by L2 distance between standardized site and rank-k reconstruction.
    2. Select top t_sites lowest-distance sites and run PCA on those sites.
    """
    var = np.var(B_auto, axis=1)
    top_idx = np.argsort(-var)[: min(max_probes, B_auto.shape[0])]
    X = B_auto[top_idx].astype(np.float64)
    sd = X.std(axis=1, keepdims=True)
    ok = sd[:, 0] > 1e-6
    X = X[ok]
    Xs = (X - X.mean(axis=1, keepdims=True)) / sd[ok]
    k_use = min(k_comp, Xs.shape[1] - 1)
    u, s, vt = np.linalg.svd(Xs, full_matrices=False)
    X_hat = (u[:, :k_use] * s[:k_use][None, :]) @ vt[:k_use, :]
    dist = np.sum((Xs - X_hat) ** 2, axis=1)
    sel = np.argsort(dist)[: min(t_sites, len(dist))]
    _, _, vt2 = np.linalg.svd(Xs[sel], full_matrices=False)
    scores = vt2[:k_use].T  # (N, k_use)
    return RefFreeResult("ReFACTor_PCA", np.zeros((B_auto.shape[1], 0)), scores, None, scores)


def run_naive_resid_pca(E_auto: np.ndarray, n_comp: int = 5, max_probes: int = 50000) -> RefFreeResult:
    """Naive PCA on full-genome residual E = B - R W^(0) without unanimous mask, DMR blocks, or re-solve."""
    var = np.var(E_auto, axis=1)
    top_idx = np.argsort(-var)[: min(max_probes, E_auto.shape[0])]
    X = E_auto[top_idx].astype(np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_comp, vt.shape[0])
    scores = vt[:k].T
    # Simple slope reconstruction across full genome for PC1..k
    Ec = E_auto - E_auto.mean(axis=1, keepdims=True)
    Q_slope = (Ec @ scores.astype(np.float32)) / max(float(E_auto.shape[1]), 1.0)
    return RefFreeResult("Naive_Resid_PCA", np.zeros((E_auto.shape[1], 0)), scores, Q_slope, scores)
