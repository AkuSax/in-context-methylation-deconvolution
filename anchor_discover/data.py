"""Unified read-only autosomal dataset loaders with hard lock on GSE182379."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ["DECONV_PREPROC"] = "noob"

import numpy as np
import pandas as pd

from .config import ANNO_PATH, AUTOSOMES, CACHE_DIR, CHR_ORDER, DATA_ROOT, DECONV_DIR, LOCKED_SERIES, RAW_DIR

if str(DECONV_DIR) not in sys.path:
    sys.path.insert(0, str(DECONV_DIR))

import datasets as deconv_ds  # noqa: E402
import geo as deconv_geo  # noqa: E402


def assert_not_locked(name: str) -> None:
    """Hard guardrail: refuse any attempt to access locked confirmatory series (GSE182379)."""
    upper = str(name).upper()
    for locked in LOCKED_SERIES:
        if locked.upper() in upper:
            raise PermissionError(f"Access to locked series {locked} is forbidden in Anchor & Discover.")


@dataclass
class CohortData:
    """Uniform autosomal methylation container."""

    name: str
    betas: pd.DataFrame               # probe x sample (float32, autosomal cg probes)
    meta: pd.DataFrame                # sample-indexed metadata
    truth: pd.DataFrame | None = None # sample x cell_type fractions in [0, 1]
    cell_type: pd.Series | None = None
    platform: str = "450K"


_ANNO_CACHE: pd.DataFrame | None = None


def load_anno_autosomal() -> pd.DataFrame:
    """Load anno_450k_hg19.csv restricted to autosomal (chr1-chr22) cg probes, sorted by (chr, pos)."""
    global _ANNO_CACHE
    if _ANNO_CACHE is None:
        an = pd.read_csv(ANNO_PATH)
        an = an[an["chr"].isin(AUTOSOMES) & an["probe"].astype(str).str.startswith("cg")].copy()
        an["chr_num"] = an["chr"].map(CHR_ORDER).astype(np.int32)
        an["pos"] = an["pos"].astype(np.int64)
        an["gene"] = an["gene"].fillna("").astype(str)
        an = an.sort_values(["chr_num", "pos"], kind="mergesort").reset_index(drop=True)
        _ANNO_CACHE = an
    return _ANNO_CACHE


def _filter_autosomal(df: pd.DataFrame, anno_auto: pd.DataFrame | None = None) -> pd.DataFrame:
    an = load_anno_autosomal() if anno_auto is None else anno_auto
    valid = pd.Index(an["probe"])
    keep = df.index.intersection(valid)
    return df.loc[keep]


def _read_noob_bin(prefix: str, strip_epic_v2_suffix: bool = False) -> pd.DataFrame:
    """Read a cached Noob binary matrix (<prefix>.f32.bin/.probes.txt/.samples.txt)."""
    assert_not_locked(prefix)
    vals = CACHE_DIR / f"{prefix}.f32.bin"
    rows = CACHE_DIR / f"{prefix}.probes.txt"
    cols = CACHE_DIR / f"{prefix}.samples.txt"
    if not vals.exists():
        raise FileNotFoundError(f"Missing cached matrix: {vals}")
    probes = rows.read_text().split()
    samples = cols.read_text().split()
    x = np.fromfile(vals, dtype=np.float32).reshape((len(probes), len(samples)), order="F")
    if strip_epic_v2_suffix:
        # Collapse EPIC v2 suffixes (e.g., cg00000029_TC11 -> cg00000029) by mean where duplicated
        base = np.array([p.split("_", 1)[0] for p in probes])
        df = pd.DataFrame(x, index=pd.Index(base, name="probe"), columns=samples)
        if df.index.has_duplicates:
            df = df.groupby(level=0, sort=False).mean()
        return df
    return pd.DataFrame(x, index=pd.Index(probes, name="probe"), columns=samples)


def load_reference_gse167998() -> CohortData:
    """Adult 12-type purified blood reference (GSE167998, Noob, n=56 sorted)."""
    ds = deconv_ds.load("GSE167998").sorted
    return CohortData(
        name="GSE167998_sorted",
        betas=_filter_autosomal(ds.betas),
        meta=ds.meta,
        cell_type=ds.cell_type,
        platform=ds.platform,
    )


def load_cord_blood_gse127824() -> CohortData:
    """Cord blood whole blood mixtures with FACS/CBC truth including nRBC (GSE127824, n=24, Noob)."""
    ds = deconv_ds.load("GSE127824")
    return CohortData(
        name="GSE127824",
        betas=_filter_autosomal(ds.betas),
        meta=ds.meta,
        truth=ds.truth,
        platform=ds.platform,
    )


def load_sorted_cord_gse68456() -> CohortData:
    """Sorted cord blood cell types including 12 nRBC arrays (GSE68456, Noob, n=62).

    STRICTLY HELD OUT for post-hoc evaluation of unsupervised Q_hat recovery.
    """
    _, _, df = deconv_ds._series("GSE68456")
    betas = deconv_ds._noob_betas("GSE68456", df)
    raw_ct = df["cell type"].astype(str)
    ct_map = {
        "nRBC": "nRBC",
        "RBC nRBC": "nRBC",
        "Granulocyte": "Gran",
        "Monocyte": "Mono",
        "B cell": "B",
        "CD4 T cell": "CD4T",
        "CD8 T cell": "CD8T",
        "NK cell": "NK",
        "T cell": "Tcell",
    }
    ct = raw_ct.map(ct_map).fillna(raw_ct)
    return CohortData(
        name="GSE68456_sorted_cord",
        betas=_filter_autosomal(betas),
        meta=df,
        cell_type=ct,
        platform="450K",
    )


def load_gse110554() -> tuple[CohortData, CohortData]:
    """GSE110554: returns (sorted 6-type ref n=37, constructed mixtures n=12)."""
    ds = deconv_ds.load("GSE110554")
    s, m = ds.sorted, ds.mixtures
    return (
        CohortData("GSE110554_sorted", _filter_autosomal(s.betas), s.meta, cell_type=s.cell_type, platform="EPIC"),
        CohortData("GSE110554_mix", _filter_autosomal(m.betas), m.meta, truth=m.truth, platform="EPIC"),
    )


def load_cord_mixtures_gse180970() -> CohortData:
    """GSE180970: 12 constructed cord-blood mixtures of 6 leukocyte types (NO nRBCs)."""
    df = pd.read_csv(RAW_DIR / "GSE180970" / "labels.tsv", sep="\t").set_index("gsm")
    betas = deconv_ds._noob_betas("GSE180970", df)
    truth = pd.DataFrame(
        {
            "Gran": pd.to_numeric(df["neu"]) / 100.0,
            "Mono": pd.to_numeric(df["mono"]) / 100.0,
            "B": pd.to_numeric(df["bcell"]) / 100.0,
            "CD4T": pd.to_numeric(df["cd4t"]) / 100.0,
            "CD8T": pd.to_numeric(df["cd8t"]) / 100.0,
            "NK": pd.to_numeric(df["nk"]) / 100.0,
        },
        index=df.index,
    )
    return CohortData("GSE180970", _filter_autosomal(betas), df, truth=truth, platform="EPIC")


def load_sorted_gse103541() -> CohortData:
    """GSE103541: 135 sorted adult blood samples (5 types x 27 donors, Noob, full genome)."""
    ds = deconv_ds.load("GSE103541")
    return CohortData("GSE103541", _filter_autosomal(ds.betas), ds.meta, cell_type=ds.cell_type, platform="EPIC")


def load_sorted_gse184269() -> CohortData:
    """GSE184269: sorted blood types (Noob, full genome) labelled from frontier_pool_v1.npz."""
    betas = _read_noob_bin("GSE184269_noob")
    betas.columns = [c.split("_", 1)[0] for c in betas.columns]
    fp = np.load(CACHE_DIR / "frontier_pool_v1.npz", allow_pickle=True)
    mask_184 = fp["study"].astype(str) == "GSE184269"
    fp_ct = dict(zip(fp["sample"][mask_184].astype(str), fp["ctype"][mask_184].astype(str)))
    fp_dn = dict(zip(fp["sample"][mask_184].astype(str), fp["donor"][mask_184].astype(str)))
    keep_cols = [c for c in betas.columns if c in fp_ct]
    betas = _filter_autosomal(betas[keep_cols])
    ct = pd.Series([fp_ct[c] for c in keep_cols], index=keep_cols, dtype=object)
    meta = pd.DataFrame({"cell_type": ct, "donor": [fp_dn[c] for c in keep_cols]}, index=keep_cols)
    return CohortData("GSE184269", betas, meta, cell_type=ct, platform="EPIC")


def load_frontier_pool() -> dict:
    """Load frontier_pool_v1.npz (75,062 CpGs x 757 sorted samples across 6 studies)."""
    z = np.load(CACHE_DIR / "frontier_pool_v1.npz", allow_pickle=True)
    an = load_anno_autosomal()
    probes = pd.Index(z["probes"].astype(str))
    keep = probes.isin(pd.Index(an["probe"]))
    return {
        "betas": z["betas"][keep],
        "probes": probes[keep].to_numpy(dtype=str),
        "sample": z["sample"].astype(str),
        "study": z["study"].astype(str),
        "donor": z["donor"].astype(str),
        "ctype": z["ctype"].astype(str),
        "platform": z["platform"].astype(str),
    }


def load_multitissue_gse48472() -> CohortData:
    """GSE48472: 56 samples across 10 human tissues (Noob, 450K)."""
    df = pd.read_csv(RAW_DIR / "GSE48472" / "labels.tsv", sep="\t").set_index("gsm")
    betas = deconv_ds._noob_betas("GSE48472", df)
    return CohortData(
        name="GSE48472_multitissue",
        betas=_filter_autosomal(betas),
        meta=df,
        cell_type=df["tissue"].astype(str),
        platform="450K",
    )


def load_paired_epic_gse286313() -> tuple[CohortData, CohortData, pd.DataFrame]:
    """GSE286313 paired EPIC v1 & EPIC v2 whole blood arrays.

    Returns (v1_cohort, v2_cohort, pairs_df) where pairs_df matches identical donors
    across EPICv1 and EPICv2 (columns: ['donor_key', 'gsm_v1', 'gsm_v2']).
    """
    df = pd.read_csv(RAW_DIR / "GSE286313" / "labels.tsv", sep="\t").set_index("gsm")
    b1 = _read_noob_bin("GSE286313_v1_noob", strip_epic_v2_suffix=False)
    b1.columns = [c.split("_", 1)[0] for c in b1.columns]
    b2 = _read_noob_bin("GSE286313_v2_noob", strip_epic_v2_suffix=True)
    b2.columns = [c.split("_", 1)[0] for c in b2.columns]

    m1 = df.loc[[g for g in df.index if g in b1.columns]].copy()
    m2 = df.loc[[g for g in df.index if g in b2.columns]].copy()
    b1 = _filter_autosomal(b1[list(m1.index)])
    b2 = _filter_autosomal(b2[list(m2.index)])

    # Extract canonical donor key by stripping _EPICv1 / _EPICv2 suffixes
    def _donor_key(title: str) -> str:
        t = str(title)
        for suf in ("_EPICv1_EPICv2", "_EPICv2", "_EPICv1"):
            if t.endswith(suf):
                t = t[: -len(suf)]
        return t

    m1["donor_key"] = [_donor_key(t) for t in m1["title"]]
    m2["donor_key"] = [_donor_key(t) for t in m2["title"]]
    p1 = m1.reset_index()[["donor_key", "gsm"]].drop_duplicates("donor_key")
    p2 = m2.reset_index()[["donor_key", "gsm"]].drop_duplicates("donor_key")
    pairs = p1.merge(p2, on="donor_key", suffixes=("_v1", "_v2"))

    c1 = CohortData("GSE286313_EPICv1", b1, m1, platform="EPICv1")
    c2 = CohortData("GSE286313_EPICv2", b2, m2, platform="EPICv2")
    return c1, c2, pairs


def load_deconvme() -> CohortData:
    """deconvMe HCV PBMC cohort with flow cytometry truth."""
    src = RAW_DIR / "deconvMe"
    m = pd.read_csv(src / "meta_flow.csv", index_col=0)
    tmap = {
        "B cells": "B",
        "Monocytes": "Mono",
        "NK cells": "NK",
        "T cells CD4": "CD4T",
        "T cells CD8": "CD8T",
        "other": "flow_other",
    }
    truth = (
        m.assign(t=m["celltype_rough"].map(tmap))
        .pivot_table(index="ID", columns="t", values="value", aggfunc="sum")
        / 100.0
    )
    patient = m.drop_duplicates("ID").set_index("ID")["patient"].astype(str)
    header = (src / "beta.csv").open().readline().strip().split(",")[1:]
    keep = [c for c in header if c in truth.index]
    betas = pd.read_csv(
        src / "beta.csv",
        index_col=0,
        usecols=[0] + [header.index(c) + 1 for c in keep],
        dtype={c: np.float32 for c in keep},
    )
    betas.index.name = "probe"
    truth = truth.loc[keep]
    meta = pd.DataFrame({"patient": patient.loc[keep]}, index=keep)
    return CohortData("deconvMe_HCV_PBMC", _filter_autosomal(betas), meta, truth=truth, platform="EPIC")


def load_tcga_laml() -> CohortData:
    """TCGA-LAML (n=194, 450K) + cBio clinical covariates (blast %, FAB, cytogenetics, OS/DFS)."""
    work = DATA_ROOT / "laml_2026-11-20"
    b = np.load(work / "beta.npy")
    probes = pd.Index(pd.read_csv(work / "probes.txt", header=None)[0].astype(str), name="probe")
    arrays = list(pd.read_csv(work / "arrays.txt", header=None)[0].astype(str))
    patients = [a[:12] for a in arrays]
    df = pd.DataFrame(b, index=probes, columns=patients)
    df = df.loc[~df.isna().any(axis=1)]
    df = _filter_autosomal(df)

    cb = pd.read_csv(RAW_DIR / "TCGA-LAML" / "cbio_laml_tcga_pub_clinical_PATIENT.csv").set_index("patientId")
    meta = cb.reindex(patients).copy()
    meta["array_id"] = arrays
    return CohortData("TCGA-LAML", df, meta, platform="450K")


def load_ra_gse42861() -> CohortData:
    """GSE42861 RA cohort (n=687 QC-passed) loaded from pre-built autosomal float32 memmap."""
    work = DATA_ROOT / "ra_ewas_2026-11-20"
    res_dir = DECONV_DIR / "results" / "ra_ewas_2026-11-20"
    meta = pd.read_csv(res_dir / "samples.csv", index_col=0)
    uni = pd.Index(pd.read_csv(work / "universe.txt", header=None)[0].astype(str), name="probe")
    n = len(meta)
    mm = np.memmap(work / "beta_u.f32.bin", dtype=np.float32, mode="r", shape=(len(uni), n))
    # Copy into contiguous float32 DataFrame (~1.29 GB, well within 16 GB RAM)
    betas = pd.DataFrame(np.array(mm, dtype=np.float32), index=uni, columns=meta.index)
    betas = _filter_autosomal(betas)
    return CohortData("GSE42861_RA", betas, meta, platform="450K")


def load_glioma_gse180683() -> CohortData:
    """GSE180683 glioma whole blood cohort (n=76, EPIC, Noob) with T-cell flow truth."""
    _, _, df = deconv_ds._series("GSE180683")
    betas = deconv_ds._noob_betas("GSE180683", df)
    truth = pd.DataFrame(
        {
            c: pd.to_numeric(df[c], errors="coerce") / 100.0
            for c in ["cd4nv", "cd4mem", "cd8nv", "cd8mem", "cd4t", "cd8t", "nontcell"]
            if c in df.columns
        },
        index=df.index,
    )
    return CohortData("GSE180683_glioma", _filter_autosomal(betas), df, truth=truth, platform="EPIC")


def load_wgbs_atlas_gse186458(probes: pd.Index | np.ndarray | None = None) -> pd.DataFrame:
    """GSE186458 WGBS blood atlas (mean profile per cell type, strictly for Stage 3 attribution)."""
    vals = CACHE_DIR / "GSE186458_wgbs_blood_cov10.f32.bin"
    p_all = pd.Index((CACHE_DIR / "GSE186458_wgbs_blood_cov10.probes.txt").read_text().split(), name="probe")
    s_all = (CACHE_DIR / "GSE186458_wgbs_blood_cov10.samples.txt").read_text().split()
    x = np.fromfile(vals, dtype=np.float32).reshape((len(p_all), len(s_all)), order="F")
    df = pd.DataFrame(x, index=p_all, columns=s_all)
    if probes is not None:
        df = df.loc[df.index.intersection(pd.Index(probes))]
    else:
        df = _filter_autosomal(df)

    # Group replicates into clean cell-type names (drop whole-blood CNVS-NORM arrays)
    labels = []
    keep_cols = []
    for col in df.columns:
        if "CNVS-NORM" in col:
            continue
        rest = col.split("_", 1)[1]
        ctype = "-".join(rest.split("-")[:-1])
        labels.append(ctype)
        keep_cols.append(col)
    sub = df[keep_cols]
    grouped = sub.T.groupby(np.asarray(labels), sort=True).mean().T
    return grouped.astype(np.float32)
