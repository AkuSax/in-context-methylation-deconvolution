"""Experiment 7: independent (non-GSE127824) validation with frozen settings.

A. GSE82084 (independent lab, never used): real-array cord mixtures built per donor from
   sorted cord granulocytes, T cells, monocytes and nRBC, with exactly known fractions.
   Adult GSE167998 reference with no nRBC. A matched no-nRBC arm is the clean-cord null.
   The discovered profile is scored against GSE68456 nRBC (a third lab) and the
   GSE186458 WGBS atlas. Every threshold is the frozen DiscoverConfig default; nothing is
   tuned here.
B. TCGA-LAML: polarity split. Singleton unam_hi_q99 and unam_lo_q99 (plus uncentered
   polarity means) against measured peripheral-blood and bone-marrow blast %.

  python -m anchor_discover.exp7_independent_validation
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from scipy import stats

from . import data
from .annotate import match_to_atlas
from .config import DiscoverConfig, OUT_DIR, RAW_DIR
from .discover import compute_singleton_scores, extract_unanimous_dmr_departures, run_anchor_discover
from .exp2_cord_blood import _eval_q
from .exp5_singleton_and_closedloop_fix import constrained_fit, fit

CFG = DiscoverConfig()
OUT = OUT_DIR / "exp7_independent_validation"
RETAINED = ["Gran", "Mono", "T", "B", "NK"]


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


def polarity_scores(anchor):
    y, headroom, ids, _ = extract_unanimous_dmr_departures(anchor, CFG)
    sc = compute_singleton_scores(y, headroom, ids, anchor.block_index)
    cls = anchor.block_index.block_class[ids]
    sc["unam_hi_mean_raw"] = y[cls == "unam_hi"].mean(axis=0)
    sc["unam_lo_mean_raw"] = y[cls == "unam_lo"].mean(axis=0)
    sc.index = anchor.samples
    return sc


def to_retained(w, types, samples):
    est = data.deconv_ds.collapse(pd.DataFrame(w, index=samples, columns=types), data.deconv_ds.TO_COARSE)
    est = est.reindex(columns=["Gran", "Mono", "B", "CD4T", "CD8T", "NK"], fill_value=0.0)
    est["T"] = est.pop("CD4T") + est.pop("CD8T")
    return est[RETAINED]


def u_metrics(u, t):
    row = dict(u_mean_pts=100 * u.mean(), u_p95_pts=100 * np.quantile(u, .95), mae_pts=100 * np.abs(u - t).mean())
    if np.ptp(u) > 0 and np.ptp(t) > 0:
        row.update(r=stats.pearsonr(u, t).statistic, rho=stats.spearmanr(u, t).statistic,
                   slope=np.polyfit(t, u, 1)[0])
    return row


def load_gse82084():
    lab = pd.read_csv(RAW_DIR / "GSE82084" / "labels.tsv", sep="\t")
    betas = data._filter_autosomal(data._read_noob_bin("GSE82084_noob"))
    lab["sample"] = lab["idat_prefix"]
    ct = {"granulocytes": "Gran", "T cells": "T", "monocytes": "Mono", "nucleated red blood cells": "nRBC"}
    lab["ct"] = lab["cell type"].map(ct)
    lab = lab.set_index("sample").loc[betas.columns]
    return betas, lab


def build_mixtures(betas, lab, n_per_donor=4, seed=CFG.seed):
    rng = np.random.default_rng(seed)
    donors = [d for d, g in lab.groupby("individual") if set(g.ct) >= {"Gran", "T", "Mono", "nRBC"}]
    cols, truth, ids = [], [], []
    X = betas.to_numpy(np.float32)
    pos = {s: i for i, s in enumerate(betas.columns)}
    for d in sorted(donors, key=str):
        g = lab[lab.individual == d]
        prof = {c: X[:, pos[g.index[g.ct == c][0]]] for c in ("Gran", "T", "Mono", "nRBC")}
        for k in range(n_per_donor):
            u = rng.uniform(0.01, 0.15)
            w = rng.dirichlet([8.0, 4.0, 1.5]) * (1 - u)
            for arm, uu, ww in (("nRBC", u, w), ("null", 0.0, w / w.sum())):
                cols.append(ww[0] * prof["Gran"] + ww[1] * prof["T"] + ww[2] * prof["Mono"] + uu * prof["nRBC"])
                truth.append(dict(Gran=ww[0], T=ww[1], Mono=ww[2], B=0.0, NK=0.0, nRBC=uu, donor=str(d), arm=arm))
                ids.append(f"mix_{d}_{k}_{arm}")
    tr = pd.DataFrame(truth, index=ids)
    mix = pd.DataFrame(np.column_stack(cols), index=betas.index, columns=ids)
    return mix, tr


def part_a(anno, adult):
    betas, lab = load_gse82084()
    mix, truth = build_mixtures(betas, lab)
    del betas
    truth.to_csv(OUT / "gse82084_mixture_truth.csv")
    gs = data.load_sorted_cord_gse68456()
    strict = gs.meta["facs strategy"].str.startswith("Stringent")
    nrbc_ids = gs.cell_type.index[(gs.cell_type == "nRBC") & strict.reindex(gs.cell_type.index).fillna(False)]
    q_truth = gs.betas[nrbc_ids].mean(axis=1)
    del gs
    atlas = data.load_wgbs_atlas_gse186458()
    rows, atlas_rows, per = [], [], []
    for arm in ("nRBC", "null"):
        ids = truth.index[truth.arm == arm]
        anchor = fit(adult, mix[ids], anno)
        tr = truth.loc[anchor.samples]
        t = tr.nRBC.to_numpy()
        sc = polarity_scores(anchor)
        gated = run_anchor_discover(anchor, CFG)
        init = run_anchor_discover(anchor, CFG, forced_r=1, use_closed_loop=False)
        free = run_anchor_discover(anchor, CFG, forced_r=1)
        hi = sc.unam_hi_q99.to_numpy()
        zero = np.zeros(len(t))
        variants = [("Stage1_RPC", anchor.W_stage1, zero, None),
                    ("Singleton_unam_hi_q99", anchor.W_stage1, hi, None),
                    ("Singleton_unam_lo_q99", anchor.W_stage1, sc.unam_lo_q99.to_numpy(), None),
                    ("AD_gated_default", gated.W_final,
                     gated.U_final.sum(axis=1) if gated.r_hat else zero,
                     gated.Q_final[:, 0] if gated.r_hat else None),
                    ("AD_init_r1", init.W_final, init.U_final[:, 0], init.Q_final[:, 0]),
                    ("AD_free_RPC_r1", free.W_final, free.U_final[:, 0], free.Q_final[:, 0]),
                    ("AD_CP_cap_U_init", *constrained_fit(anchor, init, init.U_init[:, 0], False)),
                    ("AD_CP_cap_hi_q99", *constrained_fit(anchor, init, hi, False))]
        for name, w, u, q in variants:
            est = to_retained(w, anchor.types, anchor.samples)
            err = est.to_numpy() - tr[RETAINED].to_numpy()
            row = dict(task=f"GSE82084_constructed_{arm}", method=name, n=len(t), r_hat_gate=gated.r_hat,
                       n_probes=len(anchor.probes), target_mean_pts=100 * t.mean(),
                       retained_rmse_pts=100 * np.sqrt(np.mean(err ** 2)),
                       **{f"bias_{c}_pts": 100 * e for c, e in zip(RETAINED, err.mean(axis=0))},
                       **u_metrics(np.asarray(u, float), t))
            if q is not None:
                row.update(_eval_q(q, anchor.ref_mean, anchor.probes, q_truth))
                m = match_to_atlas(q, anchor.ref_mean, anchor.probes, atlas, anchor.block_index.probe_class)
                atlas_rows.append(m.assign(task=row["task"], method=name, rank=np.arange(1, len(m) + 1)))
                row["atlas_top"], row["atlas_top_cosine"] = m.iloc[0].atlas_type, m.iloc[0].unam_cosine
                ery = np.flatnonzero(m.reset_index(drop=True).atlas_type.astype(str).str.contains("rythro").to_numpy())
                row["atlas_rank_erythroid"] = int(ery[0]) + 1 if len(ery) else np.nan
            rows.append(row)
            per.append(pd.DataFrame(dict(task=row["task"], method=name, sample=anchor.samples, u=u, nRBC=t)))
        print(pd.DataFrame(rows).tail(len(variants))[["task", "method", "r_hat_gate", "retained_rmse_pts", "u_mean_pts",
                                                       "mae_pts", "r", "rho"]].to_string(index=False), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "gse82084_results.csv", index=False)
    if atlas_rows:
        pd.concat(atlas_rows).to_csv(OUT / "gse82084_atlas_ranks.csv", index=False)
    pd.concat(per).to_csv(OUT / "gse82084_sample_outputs.csv", index=False)


def part_b(anno, adult):
    laml = data.load_tcga_laml()
    anchor = fit(adult, laml.betas, anno)
    laml.betas = None
    sc = polarity_scores(anchor)
    meta = laml.meta[~laml.meta.index.duplicated()]
    sc = sc.join(meta[["PB_BLAST_PERCENTAGE", "BM_BLAST_PERCENTAGE", "FAB", "RISK_CYTO"]], how="left")
    sc.to_csv(OUT / "laml_polarity_scores.csv")
    rows = []
    rng = np.random.default_rng(CFG.seed)
    for truth_col in ("PB_BLAST_PERCENTAGE", "BM_BLAST_PERCENTAGE"):
        tcol = pd.to_numeric(sc[truth_col], errors="coerce")
        for score in ("unam_hi_q99", "unam_lo_q99", "unam_dmr_q99", "unam_hi_mean_raw", "unam_lo_mean_raw"):
            ok = tcol.notna() & sc[score].notna()
            x, y = sc.loc[ok, score].to_numpy(), tcol[ok].to_numpy()
            rho = stats.spearmanr(x, y).statistic
            boots = [stats.spearmanr(x[i], y[i]).statistic for i in rng.integers(0, len(x), (1000, len(x)))]
            rows.append(dict(truth=truth_col, score=score, n=int(ok.sum()), spearman=rho,
                             ci_lo=np.nanquantile(boots, .025), ci_hi=np.nanquantile(boots, .975),
                             p=stats.spearmanr(x, y).pvalue, score_median=np.median(x)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "laml_polarity_vs_blast.csv", index=False)
    print(df.round(3).to_string(index=False), flush=True)


def main():
    low_priority()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    anno, adult = data.load_anno_autosomal(), data.load_reference_gse167998()
    print("Part A: GSE82084 constructed cord mixtures", flush=True)
    part_a(anno, adult)
    print("Part B: TCGA-LAML polarity vs blast %", flush=True)
    part_b(anno, adult)


if __name__ == "__main__":
    main()
