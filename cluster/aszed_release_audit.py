#!/usr/bin/env python3
"""
Audit of the official ASZED-153 release (all phases, all subsets): duplicated signal content,
implausible amplitude and clipping, per subset x phase x year x diagnosis.

A file's signal fingerprint = md5 of its first 16 channels rounded to 0.1 uV, so files that hold the
same samples under different names are caught even when their EDF headers differ.

Usage: python aszed_release_audit.py --inventory ../meta/aszed_inventory.csv --out ../meta/aszed_release_audit.csv --workers 16
"""
import argparse, hashlib, os, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def audit(path):
    import mne
    try:
        r = mne.io.read_raw_edf(path, preload=True, verbose=False)
        x = r.get_data(picks=list(range(min(16, len(r.ch_names))))) * 1e6
        lo, hi = x.min(), x.max()
        return dict(path=path, fingerprint=hashlib.md5(np.round(x, 1).tobytes()).hexdigest()[:12],
                    year=r.info["meas_date"].year if r.info["meas_date"] else -1,
                    sd_uV=float(np.median(x.std(1))), range_uV=float(hi - lo),
                    frac_at_extremes=float(np.mean((x <= lo + 0.05) | (x >= hi - 0.05))))
    except Exception as e:
        return dict(path=path, error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    inv = pd.read_csv(a.inventory)
    with ProcessPoolExecutor(a.workers) as ex:
        res = pd.DataFrame(list(ex.map(audit, inv.path, chunksize=8)))
    D = inv[["path", "subset", "device", "subject", "session", "phase", "category"]].merge(res, on="path")
    D["copies"] = D.groupby("fingerprint").path.transform("size")
    D["subjects_sharing"] = D.groupby("fingerprint").subject.transform("nunique")
    D["implausible_amp"] = D.sd_uV > 500
    D["clipped"] = D.frac_at_extremes > 0.05
    D.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(f"{len(D)} files audited, {D.get('error', pd.Series(dtype=str)).notna().sum()} unreadable")
    print("\n== files whose signal is identical to at least one OTHER SUBJECT's file, by device x year x diagnosis x phase")
    t = D.assign(shared=D.subjects_sharing > 1).groupby(["device", "year", "category", "phase"]).agg(
        files=("path", "size"), shared_with_other_subject=("shared", "sum"), implausible_amp=("implausible_amp", "sum"),
        clipped=("clipped", "sum"), distinct_signals=("fingerprint", "nunique"))
    print(t.to_string())
    big = D[D.subjects_sharing > 1].groupby("fingerprint").agg(
        files=("path", "size"), subjects=("subject", "nunique"), patients=("category", lambda s: (s == "Patient").sum()),
        controls=("category", lambda s: (s == "Control").sum()), phases=("phase", lambda s: sorted(set(s))),
        years=("year", lambda s: sorted(set(s))), sd_uV=("sd_uV", "median")).sort_values("files", ascending=False)
    print("\n== largest groups of identical signals shared across subjects\n", big.head(10).to_string())
    S = D.groupby(["device", "subject", "category"]).agg(
        usable=("path", lambda p: int(((D.loc[p.index, "subjects_sharing"] == 1) & ~D.loc[p.index, "implausible_amp"]).sum()))).reset_index()
    print("\n== subjects with at least one file that is unique and of plausible amplitude, by device x diagnosis")
    print(pd.crosstab(S.device, [S.category, S.usable > 0]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
