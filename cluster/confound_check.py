#!/usr/bin/env python3
"""
Confound check for ASZED: is the within-dataset diagnosis signal about diagnosis,
or about sex / age / recording count?

For each feature file (one ASZED device subset, one feature set):
  0. counts: subjects by diagnosis x sex, age by diagnosis, files per subject by diagnosis
  1. demographics only -> diagnosis       (sex, age; how far demographics alone get)
  2. features -> diagnosis                (baseline, as in the cross-dataset matrix)
  3. features -> sex, within controls and within patients separately
                                          (can the features read sex at all?)
  4. features -> diagnosis, within women only and within men only
  5. features -> diagnosis, after regressing sex and age out of every feature
                                          (residualisation fitted on training folds only)
  6. features -> diagnosis on sex-balanced subsamples (equal women/men per class),
     repeated draws
All evaluation is subject-wise (StratifiedGroupKFold), repeated with several seeds;
segment probabilities are averaged per subject; AUC with 95% bootstrap CI over subjects.

Usage:
  python confound_check.py --meta ../meta/aszed_inventory.csv \
      --features features/aszed-d_tf_v15.npz features/aszed-d_koopman_v15.npz ... \
      --out results/confounds_aszed
"""
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def model():
    return make_pipeline(VarianceThreshold(0.0), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def subject_cv_auc(X, y, g, covars=None, residualise=False, seeds=(0, 1, 2, 3, 4), n_splits=5):
    """Repeated subject-wise CV. Returns per-subject mean OOF probability (averaged over seeds),
    subject labels, and per-seed AUCs."""
    subs = np.unique(g)
    ys = np.array([y[g == s][0] for s in subs])
    k = int(min(n_splits, np.bincount(ys).min()))
    if k < 2:
        return None
    P = np.zeros((len(seeds), len(subs)))
    for si, seed in enumerate(seeds):
        p = np.full(len(y), np.nan)
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g):
            Xtr, Xte = X[tr], X[te]
            if residualise:
                sc = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
                lr = LinearRegression().fit(covars[tr], Xtr_s)
                Xtr, Xte = Xtr_s - lr.predict(covars[tr]), Xte_s - lr.predict(covars[te])
            m = model().fit(Xtr, y[tr])
            p[te] = m.predict_proba(Xte)[:, 1]
        P[si] = [np.nanmean(p[g == s]) for s in subs]
    return P.mean(0), ys, [roc_auc_score(ys, P[i]) for i in range(len(seeds))]


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


def row(test, res, extra=""):
    if res is None:
        return dict(test=test, n_subjects=np.nan, AUC=np.nan, lo=np.nan, hi=np.nan, seed_sd=np.nan, note="too few subjects")
    p, ys, aucs = res
    lo, hi = boot_ci(ys, p)
    return dict(test=test, n_subjects=len(ys), n_pos=int(ys.sum()), AUC=roc_auc_score(ys, p),
                lo=lo, hi=hi, seed_sd=np.std(aucs), note=extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="aszed_inventory.csv (has subject, gender, age, category)")
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-balanced-draws", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    inv = pd.read_csv(a.meta)
    subj_meta = inv.drop_duplicates("subject").set_index("subject")[["gender", "age", "category"]]
    rows = []
    for f in a.features:
        d = np.load(f, allow_pickle=True)
        name = Path(f).stem
        X = d["X"].astype(float); y = d["y"].astype(int); g = np.array([str(s) for s in d["groups"]])
        ok = np.isfinite(X).all(1); X, y, g = X[ok], y[ok], g[ok]
        missing = sorted(set(g) - set(subj_meta.index))
        if missing:
            print(f"[{name}] {len(missing)} subjects not in metadata, e.g. {missing[:3]} -> skipped")
            keep = np.isin(g, subj_meta.index); X, y, g = X[keep], y[keep], g[keep]
        sex = (subj_meta.loc[g, "gender"].values == "F").astype(int)   # 1 = female
        age = subj_meta.loc[g, "age"].values.astype(float)
        meta_lab = (subj_meta.loc[g, "category"].values == "Patient").astype(int)
        print(f"\n######## {name}: {X.shape}, subjects={len(np.unique(g))}, "
              f"labels agree with spreadsheet: {np.mean(meta_lab == y):.3f}")

        S = pd.DataFrame(dict(subject=g, y=y, sex=sex, age=age)).groupby("subject").agg(
            y=("y", "first"), sex=("sex", "first"), age=("age", "first"), n_segments=("y", "size"))
        files = inv[inv.subject.isin(S.index)]
        print("subjects by diagnosis x sex (1=patient; F=1):")
        print(pd.crosstab(S.y, S.sex.map({1: "F", 0: "M"})))
        print("age by diagnosis:", S.groupby("y").age.agg(["mean", "std"]).round(1).to_dict("index"))
        print("segments per subject by diagnosis:", S.groupby("y").n_segments.mean().round(2).to_dict())

        R = []
        # 1. demographics only
        D = np.c_[sex, age]
        R.append(row("1 demographics (sex+age) -> diagnosis", subject_cv_auc(D, y, g)))
        R.append(row("1b sex alone -> diagnosis", subject_cv_auc(sex[:, None].astype(float), y, g)))
        # 2. baseline
        R.append(row("2 features -> diagnosis", subject_cv_auc(X, y, g)))
        # 3. features -> sex within each class
        for cls, lab in [(0, "controls"), (1, "patients")]:
            m = y == cls
            R.append(row(f"3 features -> sex, {lab} only", subject_cv_auc(X[m], sex[m], g[m])))
        # 4. diagnosis within each sex
        for sx, lab in [(1, "women"), (0, "men")]:
            m = sex == sx
            R.append(row(f"4 features -> diagnosis, {lab} only", subject_cv_auc(X[m], y[m], g[m])))
        # 5. residualised on sex+age
        R.append(row("5 features -> diagnosis, sex+age regressed out",
                     subject_cv_auc(X, y, g, covars=np.c_[sex, (age - age.mean()) / age.std()], residualise=True)))
        # 6. sex-balanced subsamples
        rng = np.random.default_rng(0); aucs = []
        cell = {(c, s): S[(S.y == c) & (S.sex == s)].index.values for c in (0, 1) for s in (0, 1)}
        n_per = min(len(v) for v in cell.values())
        if n_per >= 3:
            for _ in range(a.n_balanced_draws):
                pick = np.concatenate([rng.choice(v, n_per, replace=False) for v in cell.values()])
                m = np.isin(g, pick)
                r = subject_cv_auc(X[m], y[m], g[m], seeds=(int(rng.integers(1e6)),))
                if r: aucs.append(r[2][0])
            R.append(dict(test=f"6 features -> diagnosis, sex-balanced ({n_per} per diagnosis x sex cell, {len(aucs)} draws)",
                          n_subjects=4 * n_per, n_pos=2 * n_per, AUC=np.mean(aucs),
                          lo=np.percentile(aucs, 2.5), hi=np.percentile(aucs, 97.5), seed_sd=np.std(aucs),
                          note="interval = 2.5-97.5 percentile over draws"))
        else:
            R.append(dict(test="6 sex-balanced", note=f"smallest diagnosis x sex cell has {n_per} subjects"))
        T = pd.DataFrame(R); T.insert(0, "file", name)
        print(T[["test", "n_subjects", "AUC", "lo", "hi"]].round(3).to_string(index=False))
        rows.append(T)

    allT = pd.concat(rows, ignore_index=True)
    allT.to_csv(out / "confound_checks.csv", index=False)
    print(f"\nwrote {out}/confound_checks.csv")


if __name__ == "__main__":
    main()
