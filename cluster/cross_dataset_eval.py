#!/usr/bin/env python3
"""
Cross-dataset evaluation matrix (checklist sections 3-6), subject-level.

For every (train A, test B) pair of feature files:
  A == B : subject-wise out-of-fold predictions (StratifiedGroupKFold, or LOSO)
  A != B : fit on all of A, predict all of B
Segment probabilities are averaged per subject; metrics are computed per subject
(and per segment for reference). 95% CIs: bootstrap over subjects of the test set.
Scaling is always fitted on training data only ("train" norm). A second,
transductive variant ("per-dataset") z-scores each dataset with its own
statistics (no labels used) to show how much is plain scale shift.

Usage:
  python cross_dataset_eval.py --features features/*_koopman_v15.npz \
      --out results/koopman_v15 --models logreg svm --n-boot 2000 --jobs 16
"""
import argparse, itertools, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = {
    "logreg": lambda: make_pipeline(VarianceThreshold(0.0), StandardScaler(),
                                    LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
    "svm": lambda: make_pipeline(VarianceThreshold(0.0), StandardScaler(),
                                 SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                     probability=True, random_state=0)),
}


def load(path):
    d = np.load(path, allow_pickle=True)
    name = str(d["dataset"]) if "dataset" in d.files else Path(path).stem
    X = d["X"].astype(np.float64)
    keep = np.isfinite(X).all(1)
    return dict(name=name, X=X[keep], y=d["y"][keep].astype(int),
                g=np.array([f"{name}:{s}" for s in d["groups"][keep]]))


def zscore_within(X):
    mu, sd = X.mean(0), X.std(0)
    return (X - mu) / np.where(sd > 0, sd, 1)


def predict_pair(A, B, model_name, norm, cv, seed):
    XA, XB = A["X"], B["X"]
    if norm == "per-dataset":
        XA, XB = zscore_within(XA), zscore_within(XB) if A is not B else zscore_within(XA)
    est = MODELS[model_name]()
    if A is B:
        splitter = LeaveOneGroupOut() if cv == "loso" else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        p = np.full(len(A["y"]), np.nan)
        for tr, te in splitter.split(XA, A["y"], A["g"]):
            m = clone(est).fit(XA[tr], A["y"][tr])
            p[te] = m.predict_proba(XA[te])[:, 1]
        return p
    m = clone(est).fit(XA, A["y"])
    return m.predict_proba(XB)[:, 1]


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum(); tn = ((yhat == 0) & (y == 0)).sum()
    fp = ((yhat == 1) & (y == 0)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    both = len(np.unique(y)) == 2
    return dict(AUC=roc_auc_score(y, p) if both else np.nan,
                AUPRC=average_precision_score(y, p) if both else np.nan,
                accuracy=(tp + tn) / len(y), balanced_accuracy=(sens + spec) / 2,
                precision=tp / max(tp + fp, 1), sensitivity=sens, specificity=spec,
                F1=f1_score(y, yhat, zero_division=0), Brier=brier_score_loss(y, p),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn))


def bootstrap_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y); keys = None; draws = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        m = metrics(y[i], p[i]); keys = keys or [k for k in m if k not in ("TP", "TN", "FP", "FN")]
        draws.append([m[k] for k in keys])
    draws = np.array(draws)
    return {f"{k}_lo": np.nanpercentile(draws[:, j], 2.5) for j, k in enumerate(keys)} | \
           {f"{k}_hi": np.nanpercentile(draws[:, j], 97.5) for j, k in enumerate(keys)}, draws[:, keys.index("AUC")]


def run_one(A, B, model_name, norm, cv, n_boot, seed):
    t0 = time.time()
    p = predict_pair(A, B, model_name, norm, cv, seed)
    T = A if A is B else B
    subs = np.unique(T["g"])
    ps = np.array([p[T["g"] == s].mean() for s in subs])
    ys = np.array([T["y"][T["g"] == s][0] for s in subs])
    row = dict(train=A["name"], test=T["name"], model=model_name, norm=norm,
               eval="within (subject-wise CV)" if A is B else "external",
               n_test_subjects=len(subs), n_test_segments=len(p))
    row |= {f"subj_{k}": v for k, v in metrics(ys, ps).items()}
    ci, auc_draws = bootstrap_ci(ys, ps, n_boot, seed)
    row |= {f"subj_{k}": v for k, v in ci.items()}
    row |= {f"seg_{k}": v for k, v in metrics(T["y"], p).items() if k in ("AUC", "accuracy", "balanced_accuracy")}
    row["seconds"] = round(time.time() - t0, 1)
    preds = pd.DataFrame(dict(train=A["name"], test=T["name"], model=model_name, norm=norm,
                              subject=subs, y=ys, prob=ps))
    return row, preds, auc_draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["logreg", "svm"], choices=list(MODELS))
    ap.add_argument("--norms", nargs="+", default=["train", "per-dataset"], choices=["train", "per-dataset"])
    ap.add_argument("--cv", default="group5", choices=["group5", "loso"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    D = [load(f) for f in a.features]
    for d in D:
        print(f"{d['name']}: {d['X'].shape}, subjects={len(np.unique(d['g']))}, classes={np.bincount(d['y'])}", flush=True)
    tasks = [(A, B, m, n) for A, B in itertools.product(D, D) for m in a.models for n in a.norms]
    print(f"{len(tasks)} train/test/model/norm combinations, {a.jobs} jobs, {a.n_boot} bootstraps", flush=True)

    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_one)(A, B, m, n, a.cv, a.n_boot, a.seed) for A, B, m, n in tasks)
    rows = pd.DataFrame([r for r, _, _ in res])
    preds = pd.concat([p for _, p, _ in res], ignore_index=True)
    draws = {(r["train"], r["test"], r["model"], r["norm"]): d for r, _, d in res}

    # Section 6: external vs within (same training set), bootstrap difference on AUC
    comp = []
    for (tr, te, m, n), d_ext in draws.items():
        if tr == te:
            continue
        d_in = draws[(tr, tr, m, n)]
        k = min(len(d_ext), len(d_in))
        diff = d_ext[:k] - d_in[:k]
        comp.append(dict(train=tr, test=te, model=m, norm=n, dAUC=np.mean(diff),
                         dAUC_lo=np.percentile(diff, 2.5), dAUC_hi=np.percentile(diff, 97.5),
                         p_two_sided=min(1.0, 2 * min((diff >= 0).mean(), (diff <= 0).mean()))))
    comp = pd.DataFrame(comp)
    if len(comp):
        from statsmodels.stats.multitest import multipletests
        comp["p_BH"] = multipletests(comp.p_two_sided, method="fdr_bh")[1]

    rows.to_csv(out / "metrics_long.csv", index=False)
    preds.to_csv(out / "subject_predictions.csv", index=False)
    comp.to_csv(out / "external_vs_within_dAUC.csv", index=False)
    for m in a.models:
        for n in a.norms:
            s = rows[(rows.model == m) & (rows.norm == n)]
            mat = s.pivot(index="train", columns="test", values="subj_AUC").round(3)
            mat.to_csv(out / f"auc_matrix_{m}_{n}.csv")
            print(f"\n== subject-level AUC, model={m}, norm={n} (rows=train, cols=test; diagonal=subject-wise CV)")
            print(mat.to_string())
    json.dump(vars(a), open(out / "run_config.json", "w"), indent=1)
    print(f"\nwrote {out}/metrics_long.csv, auc_matrix_*.csv, external_vs_within_dAUC.csv, subject_predictions.csv")


if __name__ == "__main__":
    main()
