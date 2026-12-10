"""CPU-only frozen singleton replication and cord closed-loop sensitivity."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.optimize import minimize

from . import data
from .anchor import fit_stage1_anchor
from .annotate import match_to_atlas
from .config import DiscoverConfig, OUT_DIR
from .discover import (
    _build_closed_loop_disc_rows, _select_discovered_dmr_blocks,
    compute_singleton_scores, extract_unanimous_dmr_departures,
    reconstruct_methylomes, run_anchor_discover,
)
from .exp2_cord_blood import _eval_q

CFG = DiscoverConfig()
SINGLETON = "Singleton_unam_hi_q99"


def singleton(anchor):
    y, headroom, ids, _ = extract_unanimous_dmr_departures(anchor, CFG)
    if not len(ids):
        raise ValueError("No unanimous blocks")
    return compute_singleton_scores(y, headroom, ids, anchor.block_index)["unam_hi_q99"].to_numpy()


def metrics(u, truth):
    row = {"mean_pts": 100 * u.mean()}
    if truth is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", stats.ConstantInputWarning)
            r = stats.pearsonr(u, truth).statistic if np.ptp(u) and np.ptp(truth) else np.nan
            rho = stats.spearmanr(u, truth).statistic if np.ptp(u) and np.ptp(truth) else np.nan
        row.update(r=r, rho=rho, mae_pts=100 * np.abs(u - truth).mean())
    return row


def bootstrap(u, truth, n_boot, seed=CFG.seed):
    """Percentile intervals conditional on the fixed sample predictions."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(u), size=(n_boot, len(u)))
    x, y = u[draws], truth[draws]
    result = {}
    for key, values in (
        ("mean_pts", 100 * x.mean(axis=1)),
        ("mae_pts", 100 * np.abs(x - y).mean(axis=1)),
        ("r", stats.pearsonr(x, y, axis=1).statistic if np.ptp(u) and np.ptp(truth) else None),
        ("rho", stats.pearsonr(stats.rankdata(x, axis=1), stats.rankdata(y, axis=1), axis=1).statistic
         if np.ptp(u) and np.ptp(truth) else None),
    ):
        if values is not None and np.isfinite(values).any():
            result[key + "_lo"], result[key + "_hi"] = np.nanquantile(values, [.025, .975])
    return result


def paired_mean_ci(delta, n_boot):
    draws = np.random.default_rng(CFG.seed).integers(0, len(delta), (n_boot, len(delta)))
    lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    return {"difference_pts": delta.mean(), "difference_lo": lo, "difference_hi": hi}

def fit(ref, bulk, anno, excluded=()):
    labels = ref.cell_type.reindex(ref.betas.columns)
    labels = labels[~labels.isin(excluded)]
    return fit_stage1_anchor(ref.betas[labels.index], labels, bulk, anno, CFG)


def constrained_fit(anchor, initial, limit, fixed):
    """One augmented-panel CP solve followed by genome-wide profile refitting."""
    q = initial.Q_final
    u = initial.U_final[:, 0]
    k = len(anchor.types)
    units, background = _select_discovered_dmr_blocks(q, anchor.ref_mean, anchor.block_index, CFG, use_dmr=True)
    rd, qd, bd = _build_closed_loop_disc_rows(anchor, q, units, background, use_dmr=True)
    marker = anchor.marker_idx
    rep = max(1, min(6, round((len(marker) // k) / max(len(units), 1))))
    design = np.vstack([np.c_[anchor.ref_mean[marker], q[marker]]] + [np.c_[rd, qd]] * rep).astype(float)
    bulk = np.vstack([anchor.B_auto[marker]] + [bd] * rep).astype(float)
    # Centering around a known reference column removes the large common methylation
    # offset from the quadratic objective on the unit simplex.
    center = design[:, [-2]]
    design, bulk = design - center, bulk - center
    gram = design.T @ design / len(design)
    cross = design.T @ bulk / len(design)
    result = []
    for i, cap in enumerate(limit):
        start_u = cap if fixed else min(cap, u[i])
        start = np.r_[anchor.W_stage1[i] * (1 - start_u), start_u]
        linear = cross[:, i]
        sol = minimize(
            lambda w: .5 * w @ gram @ w - linear @ w,
            start, jac=lambda w: gram @ w - linear, method="SLSQP",
            bounds=[(0., 1.)] * k + [(cap if fixed else 0., cap)],
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1., "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 300},
        )
        if not sol.success or abs(sol.x.sum() - 1) > 1e-7 or sol.x[-1] > cap + 1e-7:
            raise RuntimeError(f"Constrained solve failed for {anchor.samples[i]}: {sol.message}")
        result.append(sol.x)
    weights = np.asarray(result)
    w, u = weights[:, :k], weights[:, k:]
    q_final, _ = reconstruct_methylomes(anchor.B_auto, anchor.ref_mean, w, u,
                                       ridge_delta=CFG.ridge_delta, ridge_q=CFG.ridge_q)
    return w, u[:, 0], q_final[:, 0]


def record(anchor, task, role, name, u, w, truth, target, cols, coarse=True, q=None, q_truth=None):
    est = pd.DataFrame(w, index=anchor.samples, columns=anchor.types)
    if coarse:
        est = data.deconv_ds.collapse(est, data.deconv_ds.TO_COARSE)
    row = dict(task=task, role=role, method=name, n=len(u), n_probes=len(anchor.probes),
               **metrics(u, target), u_p95_pts=100 * np.quantile(u, .95))
    if target is not None:
        row["target_mean_pts"] = 100 * np.mean(target)
    if cols:
        err = est.reindex(columns=cols, fill_value=0) - truth.loc[anchor.samples, cols]
        row["retained_rmse_pts"] = 100 * np.sqrt(np.nanmean(err.to_numpy() ** 2))
    if q is not None and q_truth is not None:
        row.update(_eval_q(q, anchor.ref_mean, anchor.probes, q_truth))
    samples = est.add_prefix("w_").assign(u=u, target=target, task=task, method=name)
    return row, samples.rename_axis("sample").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--out", default=OUT_DIR / "exp5_singleton_and_closedloop_fix", type=Path)
    parser.add_argument("--section", choices=["cord", "replication", "all"], default="all")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    anno, adult = data.load_anno_autosomal(), data.load_reference_gse167998()
    if args.section in ("all", "cord"):
        cord, sorted_cord = data.load_cord_blood_gse127824(), data.load_sorted_cord_gse68456()
        strict = sorted_cord.meta["facs strategy"].str.startswith("Stringent")
        sorted_meta = sorted_cord.meta.loc[strict]
        strict_cord = data.CohortData("stringent_cord", sorted_cord.betas[sorted_meta.index],
                                     sorted_meta, cell_type=sorted_cord.cell_type.loc[sorted_meta.index])
        q_truth = sorted_cord.betas[sorted_cord.cell_type.index[sorted_cord.cell_type == "nRBC"]].mean(axis=1)
        cord_rows, loop_rows, samples, atlas_rows = [], [], [], []
        paired_rows, score_by_panel = [], {}
        coarse = ["Gran", "Mono", "B", "CD4T", "CD8T", "NK"]
        atlas = data.load_wgbs_atlas_gse186458()
        for label, ref, excluded in [("adult", adult, ()), ("cord_omitted", strict_cord, ("nRBC",)),
                                     ("cord_restored", strict_cord, ())]:
            anchor = fit(ref, cord.betas, anno, excluded)
            target = cord.truth.loc[anchor.samples, "nRBC"].to_numpy()
            score = singleton(anchor)
            # Correlation with measured nRBC is descriptive in the restored arm.
            # Its deliberately omitted nRBC mass is zero.
            loo = np.array([np.median(np.delete(target, i)) for i in range(len(target))])
            score_by_panel[label] = score
            if label != "cord_restored":
                delta = 100 * (np.abs(score - target) - np.abs(loo - target))
                paired_rows.append(dict(contrast=f"{label}: score minus LOO MAE",
                                        **paired_mean_ci(delta, args.bootstrap)))
            for method, u in [(SINGLETON, score), ("LOO_median_nRBC", loo)]:
                cord_rows.append(dict(panel=label, method=method, n=len(target), **metrics(u, target),
                                      **bootstrap(u, target, args.bootstrap),
                                      omitted_mass_mae_pts=100 * u.mean() if label == "cord_restored"
                                      else 100 * np.abs(u - target).mean()))
                samples.append(pd.DataFrame(dict(task="GSE127824_" + label + "_protocol", method=method,
                                                 sample=anchor.samples, u=u, target=target)))
            print(f"GSE127824 {label}: constrained closed loop and atlas ranking", flush=True)
            initial = run_anchor_discover(anchor, CFG, forced_r=1, use_closed_loop=False)
            free = run_anchor_discover(anchor, CFG, forced_r=1)
            zero = np.zeros_like(score)
            variants = [
                ("Stage1_RPC", anchor.W_stage1, zero, None),
                (SINGLETON, anchor.W_stage1, score, None),
                ("AD_init", initial.W_final, initial.U_final[:, 0], initial.Q_final[:, 0]),
                ("AD_free_RPC", free.W_final, free.U_final[:, 0], free.Q_final[:, 0]),
                ("AD_free_CP", *constrained_fit(anchor, initial, np.ones_like(score), False)),
            ]
            for cap_name, cap in [("U_init", initial.U_init[:, 0]), ("hi_q99", score)]:
                for fixed in (False, True):
                    variants.append((f"AD_CP_{'fixed' if fixed else 'cap'}_{cap_name}",
                                     *constrained_fit(anchor, initial, cap, fixed)))
            task = "GSE127824_" + label
            restored = label == "cord_restored"
            for name, w, u, q in variants:
                row, per_sample = record(anchor, task, "nRBC_restored" if restored else "missing_nRBC", name, u, w,
                                         cord.truth, zero if restored else target, coarse,
                                         q=q, q_truth=None if restored else q_truth)
                if q is not None:
                    match = match_to_atlas(q, anchor.ref_mean, anchor.probes, atlas, anchor.block_index.probe_class)
                    atlas_rows.append(match.assign(task=task, method=name, rank=np.arange(1, len(match) + 1)))
                    row["atlas_top"] = match.iloc[0].atlas_type
                    row["atlas_top_cosine"] = match.iloc[0].unam_cosine
                loop_rows.append(row)
                samples.append(per_sample)
            pd.DataFrame(loop_rows).to_csv(args.out / "closed_loop.csv", index=False)
            pd.concat(atlas_rows).to_csv(args.out / "atlas_ranks.csv", index=False)
        delta = 100 * (score_by_panel["cord_restored"] - score_by_panel["cord_omitted"])
        paired_rows.append(dict(contrast="restored minus omitted score",
                                **paired_mean_ci(delta, args.bootstrap)))
        pd.DataFrame(paired_rows).to_csv(args.out / "cord_paired_intervals.csv", index=False)
        pd.DataFrame(cord_rows).to_csv(args.out / "cord_omission_restoration.csv", index=False)
        pd.concat(samples, ignore_index=True).to_csv(args.out / "cord_sample_outputs.csv", index=False)
    if args.section == "cord":
        return
    cohorts, samples = [], []
    coarse = ["Gran", "Mono", "B", "CD4T", "CD8T", "NK"]

    def bench(name, role, ref, bulk, truth=None, drop=(), target_col=None, cols=(), coarse=True):
        print(name, flush=True)
        anch = fit(ref, bulk, anno, drop)
        target = (truth.loc[anch.samples, target_col].to_numpy() if target_col else
                  np.zeros(len(anch.samples)) if role == "verified_clean" else None)
        score = singleton(anch)
        for method, u in [(SINGLETON, score), ("Stage1_RPC", np.zeros_like(score)),
                          ("CETYGO_diagnostic", anch.diagnostics["cetygo"].to_numpy())]:
            row, raw = record(anch, name, role, method, u, anch.W_stage1, truth, target, cols, coarse)
            if method == "CETYGO_diagnostic":
                # CETYGO is beta-residual RMS. Its scale has no fraction interpretation.
                row["cetygo_beta_rms_mean"] = u.mean()
                row.pop("mean_pts")
                row.pop("u_p95_pts")
                row.pop("mae_pts", None)
                row.pop("retained_rmse_pts", None)
                raw = raw.loc[:, ~raw.columns.str.startswith("w_")].rename(columns={"u": "cetygo_beta_rms"})
            cohorts.append(row)
            samples.append(raw)
        pd.DataFrame(cohorts).to_csv(args.out / "replication.csv", index=False)
        pd.concat(samples, ignore_index=True).to_csv(args.out / "sample_outputs.csv", index=False)
        return pd.Series(score, index=anch.samples)

    s110, m110 = data.load_gse110554()
    known = list(m110.truth.columns)
    for omit in [None, *known]:
        bench("GSE110554_" + (f"drop_{omit}" if omit else "clean"),
              "omission" if omit else "verified_clean", s110, m110.betas, m110.truth,
              [omit] if omit else [], omit, [c for c in known if c != omit], False)
    cord180 = data.load_cord_mixtures_gse180970()
    bench("GSE180970_clean_cord", "verified_clean", adult, cord180.betas, cord180.truth, cols=coarse)
    dm = data.load_deconvme()
    glioma = data.load_glioma_gse180683()
    for name, cohort, cols, omissions in [
        ("deconvMe", dm, ["Mono", "B", "NK", "CD4T", "CD8T"], ["Mono", "B", "NK", "CD4T", "CD8T"]),
        ("GSE180683", glioma, ["CD4T", "CD8T"], ["CD4T"]),
    ]:
        truth = cohort.truth.rename(columns={"cd4t": "CD4T", "cd8t": "CD8T"})
        eligible = truth[cols].notna().all(axis=1)
        for omit in [None, *omissions]:
            drop = [t for t in adult.cell_type.unique() if data.deconv_ds.TO_COARSE.get(t, t) == omit]
            bench(name + (f"_drop_{omit}" if omit else "_intact"), "omission" if omit else "intact_unverified",
                  adult, cohort.betas.loc[:, eligible], truth, drop, omit, [c for c in cols if c != omit])
    v1, v2, pairs = data.load_paired_epic_gse286313()
    pairs = pairs.head(12).copy()
    common = v1.betas.index.intersection(v2.betas.index)
    for side, cohort in [("v1", v1), ("v2", v2)]:
        ids = pairs["gsm_" + side]
        score = bench("GSE286313_" + side, "platform_unlabelled", adult, cohort.betas.loc[common, ids])
        pairs["score_" + side] = ids.map(score)
    delta = 100 * (pairs.score_v2 - pairs.score_v1).to_numpy()
    pairs.assign(v2_minus_v1_pts=delta).to_csv(args.out / "epic_pairs.csv", index=False)
    pd.DataFrame([paired_mean_ci(delta, args.bootstrap)]).to_csv(args.out / "epic_pair_interval.csv", index=False)
    for accession in ["GSE77797", "GSE112618"]:
        # Explicit allowlist, using existing local Noob matrices and truth loaders.
        if not (data.RAW_DIR / accession).is_dir() or not (data.CACHE_DIR / f"{accession}_noob.f32.bin").exists():
            continue
        data.assert_not_locked(accession)
        ds = data.deconv_ds.load(accession)
        for kind in ds.truth_kind.unique():
            ids = ds.truth_kind.index[ds.truth_kind == kind]
            bench(f"{accession}_{kind}", "verified_clean" if kind == "constructed" else "intact_unverified",
                  adult, ds.betas[ids], ds.truth, cols=coarse)


if __name__ == "__main__":
    main()
