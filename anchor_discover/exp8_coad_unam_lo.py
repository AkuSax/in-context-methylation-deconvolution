"""Experiment 8: TCGA-COAD solid-tumor unam_lo validation (see results/exp8_coad_unam_lo/PREDECLARATION.md).

  python -m anchor_discover.exp8_coad_unam_lo [--prep-only]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import data
from .config import DATA_ROOT, DiscoverConfig, OUT_DIR, RAW_DIR
from .discover import run_anchor_discover
from .exp5_singleton_and_closedloop_fix import constrained_fit, fit
from .exp7_independent_validation import low_priority, polarity_scores

CFG = DiscoverConfig()
RAW = RAW_DIR / "TCGA-COAD"
WORK = DATA_ROOT / "coad_2026-11-24"
OUT = OUT_DIR / "exp8_coad_unam_lo"
SCORES = ["unam_lo_q99", "unam_hi_q99", "unam_dmr_q99", "unam_lo_mean_raw", "unam_hi_mean_raw"]


def prep(anno):
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "beta.npy").exists():
        return
    with gzip.open(RAW / "HumanMethylation450.gz", "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    keep = [i for i, c in enumerate(header) if i and c[13:15] in ("01", "11")]
    auto = set(anno["probe"])
    parts, n_cg, n_auto = [], 0, 0
    for ch in pd.read_csv(RAW / "HumanMethylation450.gz", sep="\t", index_col=0, usecols=[0] + keep,
                          chunksize=40000, dtype={header[i]: np.float32 for i in keep}):
        ch = ch[ch.index.str.startswith("cg")]
        n_cg += len(ch)
        ch = ch[ch.index.isin(auto)]
        n_auto += len(ch)
        parts.append(ch.dropna(axis=0, how="any"))
    d = pd.concat(parts)
    np.save(WORK / "beta.npy", d.to_numpy(np.float32))
    pd.Series(d.index).to_csv(WORK / "probes.txt", index=False, header=False)
    pd.Series(d.columns).to_csv(WORK / "arrays.txt", index=False, header=False)
    info = dict(n_arrays=int(d.shape[1]), n_tumor=int((d.columns.str[13:15] == "01").sum()),
                n_normal=int((d.columns.str[13:15] == "11").sum()), n_cg=n_cg, n_autosomal=n_auto,
                n_complete_autosomal=int(d.shape[0]))
    (WORK / "prep_info.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)


def load():
    b = np.load(WORK / "beta.npy")
    probes = pd.Index(pd.read_csv(WORK / "probes.txt", header=None)[0].astype(str), name="probe")
    arrays = list(pd.read_csv(WORK / "arrays.txt", header=None)[0].astype(str))
    return pd.DataFrame(b, index=probes, columns=arrays)


def purity():
    p = pd.read_csv(RAW / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt", sep="\t")
    p = p[p["call status"] == "called"].copy()
    p["key"] = p["sample"].str[:15]
    return p.drop_duplicates("key").set_index("key")["purity"].astype(float)


def boot_spearman(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.array([stats.spearmanr(x[i], y[i]).statistic for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    args = ap.parse_args()
    low_priority()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    anno = data.load_anno_autosomal()
    prep(anno)
    if args.prep_only:
        return
    adult = data.load_reference_gse167998()
    betas = load()
    anchor = fit(adult, betas, anno)
    sc = polarity_scores(anchor)
    sc["type"] = np.where(sc.index.str[13:15] == "01", "tumor", "normal")
    sc["purity"] = purity().reindex(sc.index).to_numpy()
    sc.to_csv(OUT / "sample_scores.csv")
    tum = sc[(sc.type == "tumor") & sc.purity.notna()]
    rows = []
    x_pur = tum.purity.to_numpy()
    boots = {}
    for s in SCORES:
        rho = stats.spearmanr(tum[s], x_pur).statistic
        boots[s] = boot_spearman(tum[s].to_numpy(), x_pur)
        y = (sc.type == "tumor").astype(int).to_numpy()
        rows.append(dict(score=s, n_tumor_with_purity=len(tum), spearman_purity=rho,
                         ci_lo=np.quantile(boots[s], .025), ci_hi=np.quantile(boots[s], .975),
                         p=stats.spearmanr(tum[s], x_pur).pvalue,
                         n_tumor=int(y.sum()), n_normal=int((1 - y).sum()),
                         auroc_tumor_vs_normal=roc_auc_score(y, sc[s]),
                         median_tumor=sc.loc[sc.type == "tumor", s].median(),
                         median_normal=sc.loc[sc.type == "normal", s].median()))
    res = pd.DataFrame(rows)
    d = boots["unam_lo_q99"] - boots["unam_hi_q99"]
    h = dict(H1_rho=float(res.set_index("score").loc["unam_lo_q99", "spearman_purity"]),
             H1_ci=[float(res.set_index("score").loc["unam_lo_q99", "ci_lo"]),
                    float(res.set_index("score").loc["unam_lo_q99", "ci_hi"])],
             H2_diff=float(res.set_index("score").loc["unam_lo_q99", "spearman_purity"]
                           - res.set_index("score").loc["unam_hi_q99", "spearman_purity"]),
             H2_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
             H3_auroc_lo=float(res.set_index("score").loc["unam_lo_q99", "auroc_tumor_vs_normal"]),
             H3_auroc_hi=float(res.set_index("score").loc["unam_hi_q99", "auroc_tumor_vs_normal"]))
    h["H1_pass"] = h["H1_ci"][0] > 0
    h["H2_pass"] = h["H2_ci"][0] > 0
    h["H3_pass"] = h["H3_auroc_lo"] >= 0.80 and h["H3_auroc_lo"] > h["H3_auroc_hi"]
    res.to_csv(OUT / "polarity_vs_purity.csv", index=False)
    print(res.round(3).to_string(index=False), flush=True)
    print(json.dumps(h, indent=1), flush=True)
    del anchor

    # Secondary: unam_lo-capped closed loop on primary tumors with called purity.
    ids = list(tum.index)
    anchor_t = fit(adult, betas[ids], anno)
    del betas
    s_t = polarity_scores(anchor_t)
    init = run_anchor_discover(anchor_t, CFG, forced_r=1, use_closed_loop=False)
    free = run_anchor_discover(anchor_t, CFG, forced_r=1)
    pur = tum.purity.reindex(anchor_t.samples).to_numpy()
    loop = []
    for name, u in [("AD_init_r1", init.U_final[:, 0]), ("AD_free_RPC_r1", free.U_final[:, 0]),
                    ("AD_CP_cap_lo_q99", constrained_fit(anchor_t, init, s_t.unam_lo_q99.to_numpy(), False)[1]),
                    ("AD_CP_cap_hi_q99", constrained_fit(anchor_t, init, s_t.unam_hi_q99.to_numpy(), False)[1])]:
        b = boot_spearman(u, pur)
        loop.append(dict(method=name, n=len(u), u_mean_pts=100 * u.mean(), spearman_purity=stats.spearmanr(u, pur).statistic,
                         ci_lo=np.quantile(b, .025), ci_hi=np.quantile(b, .975)))
    lp = pd.DataFrame(loop)
    lp.to_csv(OUT / "closed_loop_vs_purity.csv", index=False)
    print(lp.round(3).to_string(index=False), flush=True)
    h["closed_loop"] = lp.to_dict("records")
    (OUT / "hypotheses.json").write_text(json.dumps(h, indent=1, default=float))


if __name__ == "__main__":
    main()
