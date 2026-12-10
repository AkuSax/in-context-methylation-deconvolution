"""Autosomal unanimous-CpG classification, genomic DMR-block construction, and spatial coherence invariants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AUTOSOMES, CHR_ORDER


@dataclass
class DMRBlockIndex:
    """Sorted autosomal probe universe grouped into polarity-consistent genomic DMR blocks."""

    probes: np.ndarray          # (M,) str, sorted by (chr_num, pos)
    chrom: np.ndarray           # (M,) str
    pos: np.ndarray             # (M,) int64
    gene: np.ndarray            # (M,) str
    probe_class: np.ndarray     # (M,) str: "unam_lo" | "unam_hi" | "variable"
    probe_to_block: np.ndarray  # (M,) int32
    block_ptr: np.ndarray       # (B+1,) int32 CSR pointers into sorted probe arrays
    block_sizes: np.ndarray     # (B,) int32
    block_chr: np.ndarray       # (B,) str
    block_start: np.ndarray     # (B,) int64
    block_end: np.ndarray       # (B,) int64
    block_class: np.ndarray     # (B,) str
    block_genes: list[str]      # (B,) comma-joined unique genes
    max_gap_bp: int
    max_span_bp: int

    @property
    def n_probes(self) -> int:
        return int(len(self.probes))

    @property
    def n_blocks(self) -> int:
        return int(len(self.block_sizes))

    def multi_block_mask(self, min_probes: int = 2, classes: tuple[str, ...] | None = None) -> np.ndarray:
        mask = self.block_sizes >= min_probes
        if classes is not None:
            mask = mask & np.isin(self.block_class, classes)
        return mask

    def block_frame(self, block_mask: np.ndarray | None = None) -> pd.DataFrame:
        idx = np.arange(self.n_blocks) if block_mask is None else np.flatnonzero(block_mask)
        return pd.DataFrame({
            "block_id": idx,
            "chr": self.block_chr[idx],
            "start": self.block_start[idx],
            "end": self.block_end[idx],
            "span_bp": self.block_end[idx] - self.block_start[idx],
            "n_probes": self.block_sizes[idx],
            "probe_class": self.block_class[idx],
            "genes": [self.block_genes[i] for i in idx],
        })


def classify_unanimous_probes(
    ref_mean: pd.DataFrame,
    ref_sd: pd.DataFrame | None = None,
    lo: float = 0.08,
    hi: float = 0.92,
    max_sd: float = 0.05,
) -> pd.Series:
    """Classify each reference CpG as unam_lo, unam_hi, or variable."""
    rm = ref_mean.to_numpy(dtype=np.float32)
    rmax = np.nanmax(rm, axis=1)
    rmin = np.nanmin(rm, axis=1)
    if ref_sd is not None:
        rs = ref_sd.to_numpy(dtype=np.float32)
        with np.errstate(all="ignore"):
            smax = np.nanmax(rs, axis=1)
        sd_ok = np.where(np.isnan(smax), True, smax <= max_sd)
    else:
        sd_ok = np.ones(len(ref_mean), dtype=bool)
    cls = np.full(len(ref_mean), "variable", dtype=object)
    cls[(rmax < lo) & sd_ok] = "unam_lo"
    cls[(rmin > hi) & sd_ok] = "unam_hi"
    return pd.Series(cls, index=ref_mean.index, name="probe_class")


def build_dmr_blocks(
    anno_auto: pd.DataFrame,
    probes: pd.Index | np.ndarray,
    probe_classes: pd.Series | None = None,
    max_gap_bp: int = 300,
    max_span_bp: int = 2000,
) -> DMRBlockIndex:
    """Build autosomal gap-clustered, span-capped, polarity-consistent DMR blocks.

    anno_auto must have index or column 'probe' and columns ['chr', 'pos', 'gene']
    restricted to autosomal cg probes.
    """
    an = anno_auto.set_index("probe") if "probe" in anno_auto.columns else anno_auto
    p_idx = pd.Index(probes)
    shared = p_idx.intersection(an.index)
    if len(shared) == 0:
        raise ValueError("No overlap between probes and autosomal annotation")
    sub = an.loc[shared, ["chr", "pos", "gene"]].copy()
    if not sub["chr"].isin(AUTOSOMES).all():
        bad = sorted(set(sub["chr"]) - AUTOSOMES)
        raise ValueError(f"Non-autosomal chromosomes encountered: {bad}")
    if not sub.index.str.startswith("cg").all():
        raise ValueError("Non-cg probes encountered in DMR block construction")

    sub["chr_num"] = sub["chr"].map(CHR_ORDER).astype(np.int32)
    sub = sub.sort_values(["chr_num", "pos"], kind="mergesort")

    p_arr = sub.index.to_numpy(dtype=str)
    chr_arr = sub["chr"].to_numpy(dtype=str)
    chr_num = sub["chr_num"].to_numpy(dtype=np.int32)
    pos_arr = sub["pos"].to_numpy(dtype=np.int64)
    gene_arr = sub["gene"].fillna("").astype(str).to_numpy(dtype=str)
    if probe_classes is not None:
        cls_arr = probe_classes.reindex(sub.index).fillna("variable").to_numpy(dtype=str)
    else:
        cls_arr = np.full(len(sub), "variable", dtype=str)

    m = len(sub)
    if m == 0:
        raise ValueError("Empty probe list")

    # Initial vectorized breaks on chr change, gap > max_gap_bp, or class change
    new_blk = np.zeros(m, dtype=bool)
    new_blk[0] = True
    new_blk[1:] = (
        (chr_num[1:] != chr_num[:-1])
        | ((pos_arr[1:] - pos_arr[:-1]) > max_gap_bp)
        | (cls_arr[1:] != cls_arr[:-1])
    )
    raw_starts = np.flatnonzero(new_blk)
    raw_ends = np.append(raw_starts[1:], m)

    # Sub-split only the rare blocks whose genomic span exceeds max_span_bp
    spans = pos_arr[raw_ends - 1] - pos_arr[raw_starts]
    if max_span_bp > 0 and np.any(spans > max_span_bp):
        starts_list: list[int] = []
        for s, e, sp in zip(raw_starts, raw_ends, spans):
            if sp <= max_span_bp:
                starts_list.append(int(s))
            else:
                cur = int(s)
                starts_list.append(cur)
                cur_pos = pos_arr[cur]
                for i in range(int(s) + 1, int(e)):
                    if pos_arr[i] - cur_pos > max_span_bp:
                        cur = i
                        cur_pos = pos_arr[i]
                        starts_list.append(cur)
        block_starts = np.asarray(starts_list, dtype=np.int32)
    else:
        block_starts = raw_starts.astype(np.int32)

    block_ptr = np.append(block_starts, np.int32(m))
    block_sizes = np.diff(block_ptr).astype(np.int32)
    n_blk = len(block_sizes)
    probe_to_block = np.repeat(np.arange(n_blk, dtype=np.int32), block_sizes)

    block_chr = chr_arr[block_starts]
    block_start = pos_arr[block_starts]
    block_end = pos_arr[block_ptr[1:] - 1]
    block_class = cls_arr[block_starts]

    # Collect unique gene names per block concisely
    block_genes: list[str] = [""] * n_blk
    nonempty = np.flatnonzero(gene_arr != "")
    if len(nonempty) > 0:
        b_ids = probe_to_block[nonempty]
        g_vals = gene_arr[nonempty]
        tmp: dict[int, set[str]] = {}
        for bid, g in zip(b_ids.tolist(), g_vals.tolist()):
            s = tmp.get(bid)
            if s is None:
                s = set()
                tmp[bid] = s
            for tok in g.split(";"):
                tok = tok.strip()
                if tok:
                    s.add(tok)
        for bid, gset in tmp.items():
            block_genes[bid] = ",".join(sorted(gset))

    return DMRBlockIndex(
        probes=p_arr,
        chrom=chr_arr,
        pos=pos_arr,
        gene=gene_arr,
        probe_class=cls_arr,
        probe_to_block=probe_to_block,
        block_ptr=block_ptr,
        block_sizes=block_sizes,
        block_chr=block_chr,
        block_start=block_start,
        block_end=block_end,
        block_class=block_class,
        block_genes=block_genes,
        max_gap_bp=max_gap_bp,
        max_span_bp=max_span_bp,
    )


def aggregate_to_blocks(
    X: np.ndarray,
    bidx: DMRBlockIndex,
    block_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fast mean aggregation of probe-level array (M,) or (M, N) into DMR blocks."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.shape[0] != bidx.n_probes:
        raise ValueError(f"Expected {bidx.n_probes} probes along axis 0, got {arr.shape[0]}")
    sums = np.add.reduceat(arr, bidx.block_ptr[:-1], axis=0)
    if arr.ndim == 1:
        means = sums / bidx.block_sizes.astype(np.float32)
    else:
        means = sums / bidx.block_sizes.astype(np.float32)[:, None]
    if block_mask is not None:
        return means[block_mask]
    return means


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    a0 = a - a.mean()
    b0 = b - b.mean()
    den = float(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)))
    return float(np.dot(a0, b0) / den) if den > 1e-20 else 0.0


def compute_spatial_coherence(
    probe_vec: np.ndarray,
    bidx: DMRBlockIndex,
    min_probes: int = 2,
    n_perm: int = 50,
    seed: int = 0,
) -> dict[str, float]:
    """Quantify spatial DMR coherence of a probe-level signal vector (M,).

    Returns adjacent within-block correlation, <=200bp adjacent correlation,
    spatial variance ratio (SVR) + permutation z-score/p-value, top-1% DMR rate
    and enrichment over random expectation, and block/probe RMS suppression ratio.
    """
    x = np.asarray(probe_vec, dtype=np.float64)
    if len(x) != bidx.n_probes:
        raise ValueError(f"Expected {bidx.n_probes} probes, got {len(x)}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # 1. Adjacent probe correlations
    same_blk = bidx.probe_to_block[1:] == bidx.probe_to_block[:-1]
    adj_corr_blk = _safe_corr(x[:-1][same_blk], x[1:][same_blk])

    same_chr = bidx.chrom[1:] == bidx.chrom[:-1]
    within_200 = same_chr & ((bidx.pos[1:] - bidx.pos[:-1]) <= 200)
    adj_corr_200 = _safe_corr(x[:-1][within_200], x[1:][within_200])

    # 2. Multi-CpG blocks for SVR, permutation test, and top-1% DMR rate
    multi_blk = bidx.block_sizes >= min_probes
    n_multi_blk = int(multi_blk.sum())
    if n_multi_blk < 10:
        return {
            "adj_corr_within_block": adj_corr_blk,
            "adj_corr_200bp": adj_corr_200,
            "spatial_var_ratio": 0.0,
            "svr_null_mean": 0.0,
            "perm_z": 0.0,
            "perm_p": 1.0,
            "top1pct_dmr_rate": 0.0,
            "top1pct_dmr_enrichment": 0.0,
            "block_to_probe_rms_ratio": 0.0,
            "n_multi_blocks": n_multi_blk,
        }

    # Build contiguous subset of probes belonging to multi-CpG blocks for fast permutation
    multi_probe_mask = multi_blk[bidx.probe_to_block]
    xm = x[multi_probe_mask]
    sizes_m = bidx.block_sizes[multi_blk]
    ptr_m = np.zeros(n_multi_blk, dtype=np.int32)
    ptr_m[1:] = np.cumsum(sizes_m[:-1], dtype=np.int32)

    xm_c = xm - xm.mean()
    tot_ss = float(np.dot(xm_c, xm_c))
    if tot_ss <= 1e-24:
        return {
            "adj_corr_within_block": 0.0,
            "adj_corr_200bp": 0.0,
            "spatial_var_ratio": 0.0,
            "svr_null_mean": 0.0,
            "perm_z": 0.0,
            "perm_p": 1.0,
            "top1pct_dmr_rate": 0.0,
            "top1pct_dmr_enrichment": 0.0,
            "block_to_probe_rms_ratio": 0.0,
            "n_multi_blocks": n_multi_blk,
        }

    blk_means = np.add.reduceat(xm_c, ptr_m) / sizes_m
    between_ss = float(np.dot(sizes_m, blk_means ** 2))
    svr = between_ss / tot_ss

    # Permutation null for SVR
    rng = np.random.default_rng(seed)
    null_svrs = np.empty(n_perm, dtype=np.float64)
    buf = xm_c.copy()
    for p in range(n_perm):
        rng.shuffle(buf)
        bm = np.add.reduceat(buf, ptr_m) / sizes_m
        null_svrs[p] = float(np.dot(sizes_m, bm ** 2)) / tot_ss
    null_mean = float(null_svrs.mean())
    null_sd = float(null_svrs.std(ddof=1)) if n_perm > 1 else 1e-6
    perm_z = float((svr - null_mean) / max(null_sd, 1e-9))
    perm_p = float((1 + np.sum(null_svrs >= svr)) / (n_perm + 1))

    # 3. Top-1% DMR rate and enrichment
    ax = np.abs(xm)
    q99 = np.quantile(ax, 0.99)
    top_mask = (ax >= q99) & (ax > 0)
    top_rate = 0.0
    top_enrich = 0.0
    if top_mask.sum() >= 10:
        top_per_blk = np.add.reduceat(top_mask.astype(np.int32), ptr_m)
        probe_blk_id = np.repeat(np.arange(n_multi_blk, dtype=np.int32), sizes_m)
        top_blk_ids = probe_blk_id[top_mask]
        has_partner = top_per_blk[top_blk_ids] >= 2
        top_rate = float(has_partner.mean())
        p_top = float(top_mask.mean())
        expected_rate = float(np.mean(1.0 - (1.0 - p_top) ** (sizes_m[top_blk_ids] - 1)))
        top_enrich = float(top_rate / max(expected_rate, 1e-9))

    # 4. RMS suppression ratio (multi-CpG block RMS / probe RMS)
    probe_rms = float(np.sqrt(np.mean(xm ** 2)))
    raw_blk_means = np.add.reduceat(xm, ptr_m) / sizes_m
    blk_rms = float(np.sqrt(np.mean(raw_blk_means ** 2)))
    rms_ratio = blk_rms / max(probe_rms, 1e-12)

    return {
        "adj_corr_within_block": float(adj_corr_blk),
        "adj_corr_200bp": float(adj_corr_200),
        "spatial_var_ratio": float(svr),
        "svr_null_mean": null_mean,
        "perm_z": perm_z,
        "perm_p": perm_p,
        "top1pct_dmr_rate": top_rate,
        "top1pct_dmr_enrichment": top_enrich,
        "block_to_probe_rms_ratio": float(rms_ratio),
        "n_multi_blocks": n_multi_blk,
    }
