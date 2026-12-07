#!/usr/bin/env python3
"""
Is the ASZED diagnosis signal a recording-period / amplitude artifact?

For each ASZED feature file (one device, one feature set):
  * per file: recording year (EDF header) and signal amplitude (median channel SD, uV) from the
    repo EDF it was extracted from; per subject: majority year, mean log amplitude
  * counts: subjects by year x diagnosis
  * subject-wise CV AUC (logistic regression, 5 seeds; same code as confound_check.py) for:
      0 features -> diagnosis (all subjects)
      1 amplitude alone -> diagnosis
      2 recording year alone -> diagnosis
      3 features -> diagnosis, within each single year
      4 features -> recording year, controls only and patients only (can the features read the year?)
Usage:
  python aszed_year_check.py --features features/aszed-d_{tf,koopman,wavelet,all}_c16.npz \
      --edf-dir data/aszed-d --out results/aszed_year_check
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from confound_check import subject_cv_auc, row


def file_info(edf_dir, names):
    import mne
    out = {}
    for n in sorted(set(names)):
        r = mne.io.read_raw_edf(str(Path(edf_dir) / n), preload=True, verbose=False)
        x = r.get_data(picks=list(range(16)))
        out[n] = dict(year=r.info["meas_date"].year if r.info["meas_date"] else -1,
                      log_sd_uV=np.log10(np.median(x.std(1)) * 1e6))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--edf-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    allrows, info = [], None
    for f in a.features:
        d = np.load(f, allow_pickle=True); name = Path(f).stem
        X, y = d["X"].astype(float), d["y"].astype(int)
        g = np.array([str(s) for s in d["groups"]]); files = np.array([str(s) for s in d["files"]])
        ok = np.isfinite(X).all(1); X, y, g, files = X[ok], y[ok], g[ok], files[ok]
        if info is None:
            info = file_info(a.edf_dir, files)
        year = np.array([info[n]["year"] for n in files]); amp = np.array([info[n]["log_sd_uV"] for n in files])
        S = pd.DataFrame(dict(subject=g, y=y, year=year, amp=amp))
        subj_year = S.groupby("subject").year.agg(lambda s: s.mode().iloc[0])
        mixed = int((S.groupby("subject").year.nunique() > 1).sum())
        segyear = subj_year.loc[g].values                                    # one year per subject
        print(f"\n######## {name}: {X.shape}, subjects={len(np.unique(g))}, subjects recorded in >1 year: {mixed}")
        print("subjects by year x diagnosis (1 = SZ):")
        print(pd.crosstab(subj_year, S.groupby('subject').y.first()))
        print("median amplitude (uV) by year x diagnosis:")
        print(S.groupby(["year", "y"]).amp.median().pipe(lambda s: 10 ** s).round(0).unstack().to_string())
        R = []
        R.append(row("0 features -> diagnosis", subject_cv_auc(X, y, g)))
        R.append(row("1 amplitude alone -> diagnosis", subject_cv_auc(amp[:, None], y, g)))
        R.append(row("2 recording year alone -> diagnosis", subject_cv_auc(segyear[:, None].astype(float), y, g)))
        for yr in sorted(np.unique(segyear)):
            m = segyear == yr
            R.append(row(f"3 features -> diagnosis, {yr} only", subject_cv_auc(X[m], y[m], g[m])))
        if len(np.unique(segyear)) == 2:
            ybin = (segyear == segyear.max()).astype(int)
            for cls, lab in [(0, "controls"), (1, "patients")]:
                m = y == cls
                R.append(row(f"4 features -> recording year, {lab} only", subject_cv_auc(X[m], ybin[m], g[m])))
        T = pd.DataFrame(R); T.insert(0, "file", name)
        print(T[["test", "n_subjects", "AUC", "lo", "hi"]].round(3).to_string(index=False))
        allrows.append(T)
    pd.concat(allrows).to_csv(out / "year_checks.csv", index=False)
    print(f"\nwrote {out}/year_checks.csv")


if __name__ == "__main__":
    main()
