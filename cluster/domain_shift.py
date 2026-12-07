#!/usr/bin/env python3
"""
Domain-shift diagnostics (methodology checklist section 7).

Part "psd"  (raw EEG, harmonised 16 channels, average reference, 128 Hz, 1-45 Hz):
  per subject: Welch PSD (2 s windows, 50% overlap), averaged over channels and over that subject's files;
  per subject x channel: relative band power (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz).
  -> psd_subjects.csv (one row per subject, columns f_1.0 ... f_45.0, log10 power)
  -> bandpower_subjects.csv (subject x channel x band)

Part "shift" (features + cross-dataset metrics):
  subject-level mean feature vectors; for each ordered dataset pair (A, B):
    MMD^2 (RBF kernel, median-heuristic bandwidth) on standardised features, all subjects and controls only,
    with a permutation p-value; fraction of features whose distributions differ (KS test, BH 5%).
  Then Spearman correlation between MMD and the AUC drop (within-A AUC - AUC of A->B) over the 20 pairs,
  per feature set and model.
  -> mmd_pairs.csv, shift_vs_drop.csv

Usage:
  python domain_shift.py --part psd --datasets lmsu=data/lmsu budapest=data/budapest aszed-c=data/aszed-c \
      aszed-d=data/aszed-d warsaw=../raw/warsaw --subject-map-dir ../meta --out results/domain_shift --workers 16
  python domain_shift.py --part shift --features-glob "features/{ds}_{kind}_c16.npz" \
      --metrics results/{kind}_c16_crossdataset/metrics_long.csv results/residual_{kind}_c16/*_rows.csv \
      --out results/domain_shift
"""
import argparse, csv, glob, itertools, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
DATASETS = ["lmsu", "budapest", "aszed-c", "aszed-d", "warsaw"]
KINDS = ["tf", "koopman", "wavelet", "all"]


# ---------------------------------------------------------------- PSD part
def psd_one(args):
    f, sfreq = args
    import mne
    from scipy.signal import welch
    from extract_with_subjects import apply_montage, CANONICAL16
    try:
        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        raw = apply_montage(raw, "canonical16", 19)
        raw.resample(sfreq, verbose=False)
        raw.notch_filter(50.0, verbose=False)
        raw.filter(1.0, 45.0, verbose=False)
        d = raw.get_data()
    except Exception as e:
        return f, None, None, repr(e)
    nper = int(min(2 * sfreq, d.shape[1]))
    fr, P = welch(d, fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=1)   # channels x freqs
    keep = (fr >= 1) & (fr <= 45)
    return f, fr[keep], P[:, keep], d.shape[1] / sfreq


def part_psd(a):
    smaps = {}
    for p in glob.glob(os.path.join(a.subject_map_dir or "", "*_subject_map.csv")):
        ds = Path(p).name.replace("_subject_map.csv", "")
        smaps[ds] = {r["file"]: r["subject"] for r in csv.DictReader(open(p))}
    jobs, meta = [], []
    for spec in a.datasets:
        ds, d = spec.split("=", 1)
        for f in sorted(glob.glob(os.path.join(d, "*.edf"))):
            name = Path(f).name
            jobs.append((f, a.sfreq))
            meta.append(dict(dataset=ds, file=name, subject=f"{ds}:{smaps.get(ds, {}).get(name, Path(f).stem)}",
                             label=int(name.lower().startswith("s"))))
    print(f"{len(jobs)} files", flush=True)
    rows_psd, rows_bp, failed, fgrid = [], [], 0, None
    from extract_with_subjects import CANONICAL16
    acc = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for m, (f, fr, P, dur) in zip(meta, ex.map(psd_one, jobs, chunksize=4)):
            if P is None:
                failed += 1; print("  failed:", f, dur); continue
            # interpolate onto a common 0.5 Hz grid (short files give a coarser Welch grid)
            grid = np.arange(1.0, 45.01, 0.5)
            Pg = np.array([np.interp(grid, fr, p) for p in P])
            key = (m["dataset"], m["subject"], m["label"])
            s = acc.setdefault(key, [np.zeros_like(Pg), 0.0])
            s[0] += Pg * dur; s[1] += dur                       # duration-weighted mean over a subject's files
            fgrid = grid
    for (ds, subj, lab), (Psum, dur) in acc.items():
        P = Psum / dur
        rows_psd.append(dict(dataset=ds, subject=subj, label=lab, seconds=round(dur, 1),
                             **{f"f_{f:.1f}": v for f, v in zip(fgrid, np.log10(P.mean(0)))}))
        tot = P.sum(1)
        for ci, ch in enumerate(CANONICAL16):
            for b, (lo, hi) in BANDS.items():
                m = (fgrid >= lo) & (fgrid < hi)
                rows_bp.append(dict(dataset=ds, subject=subj, label=lab, channel=ch, band=b, rel_power=P[ci, m].sum() / tot[ci]))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_psd).to_csv(out / "psd_subjects.csv", index=False)
    pd.DataFrame(rows_bp).to_csv(out / "bandpower_subjects.csv", index=False)
    S = pd.DataFrame(rows_psd)
    print(f"failed files: {failed}")
    print("subjects per dataset x label:\n", pd.crosstab(S.dataset, S.label))
    print("median recorded seconds per subject:", S.groupby("dataset").seconds.median().to_dict())
    B = pd.DataFrame(rows_bp).groupby(["dataset", "label", "band"]).rel_power.mean().unstack("band").round(3)
    print("\nmean relative band power (all channels):\n", B.to_string())
    print(f"wrote {out}/psd_subjects.csv, bandpower_subjects.csv")


# ---------------------------------------------------------------- shift part
def subject_means(path):
    d = np.load(path, allow_pickle=True)
    X, y, g = d["X"].astype(float), d["y"].astype(int), np.array([str(s) for s in d["groups"]])
    ok = np.isfinite(X).all(1); X, y, g = X[ok], y[ok], g[ok]
    subs = np.unique(g)
    return np.array([X[g == s].mean(0) for s in subs]), np.array([y[g == s][0] for s in subs])


def mmd2(X, Y, gamma):
    from sklearn.metrics.pairwise import rbf_kernel
    Kxx, Kyy, Kxy = rbf_kernel(X, X, gamma=gamma), rbf_kernel(Y, Y, gamma=gamma), rbf_kernel(X, Y, gamma=gamma)
    n, m = len(X), len(Y)
    return (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1)) + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1)) - 2 * Kxy.mean()


def mmd_test(X, Y, n_perm, seed):
    from scipy.spatial.distance import pdist
    Z = np.vstack([X, Y]); med = np.median(pdist(Z)) or 1.0; gamma = 1.0 / (2 * med ** 2)
    obs = mmd2(X, Y, gamma); rng = np.random.default_rng(seed); n = len(X); null = []
    for _ in range(n_perm):
        p = rng.permutation(len(Z)); null.append(mmd2(Z[p[:n]], Z[p[n:]], gamma))
    return obs, (1 + np.sum(np.array(null) >= obs)) / (n_perm + 1)


def part_shift(a):
    from scipy.stats import ks_2samp, spearmanr
    from sklearn.preprocessing import StandardScaler
    from statsmodels.stats.multitest import multipletests
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in KINDS:
        S = {ds: subject_means(a.features_glob.format(ds=ds, kind=kind)) for ds in DATASETS
             if os.path.exists(a.features_glob.format(ds=ds, kind=kind))}
        allX = np.vstack([v[0] for v in S.values()])
        sc = StandardScaler().fit(allX); keep = sc.scale_ > 0
        for A, B in itertools.combinations(S, 2):
            XA, yA = S[A]; XB, yB = S[B]
            XA, XB = sc.transform(XA)[:, keep], sc.transform(XB)[:, keep]
            m_all, p_all = mmd_test(XA, XB, a.n_perm, 0)
            m_hc, p_hc = mmd_test(XA[yA == 0], XB[yB == 0], a.n_perm, 1)
            ksp = np.array([ks_2samp(XA[:, j], XB[:, j]).pvalue for j in range(XA.shape[1])])
            frac = multipletests(ksp, method="fdr_bh")[0].mean()
            for x, y in [(A, B), (B, A)]:
                rows.append(dict(features=kind, train=x, test=y, mmd2_all=m_all, p_all=p_all,
                                 mmd2_controls=m_hc, p_controls=p_hc, ks_frac_features_differ=frac))
            print(f"[{kind}] {A} vs {B}: MMD2 {m_all:.3f} (p={p_all:.3f}), controls {m_hc:.3f}, KS differ {frac:.2f}", flush=True)
    MM = pd.DataFrame(rows); MM.to_csv(out / "mmd_pairs.csv", index=False)

    # shift vs performance drop
    met = []
    for pattern in a.metrics:
        for kind in KINDS:
            for p in glob.glob(pattern.format(kind=kind)):
                d = pd.read_csv(p); d["features"] = kind; met.append(d)
    met = pd.concat(met, ignore_index=True)
    met = met[met.norm == "train"] if "norm" in met else met
    res = []
    for (kind, model), g in met.groupby(["features", "model"]):
        within = g[g["eval"].str.startswith("within")].set_index("train").subj_AUC
        ext = g[g["eval"] == "external"].copy()
        ext["drop"] = ext.train.map(within) - ext.subj_AUC
        j = ext.merge(MM[MM.features == kind], on=["train", "test"])
        if len(j) >= 5:
            for col in ["mmd2_all", "mmd2_controls", "ks_frac_features_differ"]:
                r, p = spearmanr(j[col], j["drop"])
                r2, p2 = spearmanr(j[col], j["subj_AUC"])
                res.append(dict(features=kind, model=model, shift_measure=col, n_pairs=len(j),
                                spearman_vs_drop=r, p_drop=p, spearman_vs_external_auc=r2, p_auc=p2))
        j.assign(model=model).to_csv(out / f"shift_vs_drop_pairs_{kind}_{model}.csv", index=False)
    R = pd.DataFrame(res); R.to_csv(out / "shift_vs_drop.csv", index=False)
    print("\n", R.round(3).to_string(index=False))
    print(f"\nwrote {out}/mmd_pairs.csv, shift_vs_drop.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["psd", "shift"])
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--subject-map-dir", default=None)
    ap.add_argument("--features-glob", default="features/{ds}_{kind}_c16.npz")
    ap.add_argument("--metrics", nargs="*", default=["results/{kind}_c16_crossdataset/metrics_long.csv",
                                                     "results/residual_{kind}_c16/*_rows.csv"])
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--sfreq", type=float, default=128)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    part_psd(a) if a.part == "psd" else part_shift(a)


if __name__ == "__main__":
    main()
