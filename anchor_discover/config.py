"""Central paths, guardrails, and hyperparameters for Anchor & Discover."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DECONV_DIR = REPO_ROOT / "deconv"
OUT_DIR = Path(__file__).resolve().parent / "results"

DATA_ROOT = Path(os.environ.get("DECONV_DATA_ROOT", REPO_ROOT / "data"))
CACHE_DIR = DATA_ROOT / "cache"
RAW_DIR = DATA_ROOT / "raw"
ANNO_PATH = CACHE_DIR / "anno_450k_hg19.csv"

# Locked confirmatory series: NEVER load or touch in any script.
LOCKED_SERIES = frozenset({"GSE182379"})

AUTOSOMES = frozenset(f"chr{i}" for i in range(1, 23))
CHR_ORDER = {f"chr{i}": i for i in range(1, 23)}


@dataclass(frozen=True)
class DiscoverConfig:
    # Stage 1: autosomal DMR-block & unanimous-CpG representation
    max_gap_bp: int = 300
    max_span_bp: int = 2000
    min_block_probes: int = 2
    unam_lo: float = 0.08
    unam_hi: float = 0.92
    unam_max_sd: float = 0.05
    n_markers_per_side: int = 50

    # Stage 2: anchored semi-reference-free discovery & closed-loop re-solve
    max_factors: int = 5
    min_cohort_n: int = 6
    n_disc_markers: int = 200
    max_probes_per_dmr_marker: int = 3
    n_alt_iters: int = 1
    tau_max: float = 0.90
    ridge_delta: float = 1.0
    ridge_q: float = 1e-4
    active_top_frac: float = 0.015  # top 1.5% unanimous DMR blocks for zero-point contrast
    active_min_blocks: int = 30
    active_max_blocks: int = 250
    bg_bottom_frac: float = 0.50    # bottom 50% loading blocks as background for offset contrast
    solver: str = "rpc"             # primary closed-loop solver: "rpc" or "cp_eq"

    # Spatial Coherence, Scree & Amplitude Null Gate (automatically selects r >= 0)
    gate_min_sv_ratio: float = 1.05     # Horn's parallel analysis: sv[j] / perm_null_sv0
    gate_min_sci: float = 0.40          # within-block adjacent probe corr of factor slope
    gate_min_perm_z: float = 10.0       # spatial variance ratio permutation z-score
    gate_min_top1pct_enrich: float = 3.0
    gate_min_unam_q99: float = 0.045    # 99th-pct sample contrast amplitude (in beta units)
    gate_min_u_p95: float = 0.035       # 95th-pct calibrated fraction across cohort
    gate_max_collinearity: float = 0.96 # max cosine similarity of Q_hat with any R column
    gate_n_perm: int = 50
    gate_scree_perm: int = 10
    seed: int = 20261124
