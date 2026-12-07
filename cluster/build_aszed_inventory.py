#!/usr/bin/env python3
"""
Inventory of the official ASZED-153 release (Zenodo 10.5281/zenodo.14178398).

Walks  <root>/ASZED/version_1.1/node_1/subset_K/subject_N/<session>/Phase P.edf
reads each EDF header (no signal loaded), joins ASZED_SpreadSheet.csv, and writes
one row per EDF to aszed_inventory.csv. Prints the cross-tables needed to choose
the resting-state phase and to check device x diagnosis confounding.

Usage:  python build_aszed_inventory.py --root .../raw/ASZED-153 --out aszed_inventory.csv
"""
import argparse, re, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
DEVICE = {"subset_1": "Contec KT-2400", "subset_2": "Discovery-24E", "subset_3": "Discovery-24E"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="aszed_inventory.csv")
    a = ap.parse_args()
    root = Path(a.root)
    import mne

    rows = []
    edfs = sorted((root / "ASZED/version_1.1/node_1").glob("subset_*/subject_*/*/*.edf"))
    print(f"{len(edfs)} EDF files found")
    for p in edfs:
        subset, subject, session = p.parts[-4], p.parts[-3], p.parts[-2]
        m = re.search(r"Phase\s*(\d+)", p.stem)
        r = dict(path=str(p), subset=subset, device=DEVICE.get(subset, subset), subject=subject,
                 session=session, phase=int(m.group(1)) if m else None)
        try:
            raw = mne.io.read_raw_edf(str(p), preload=False, verbose=False)
            r.update(sfreq=raw.info["sfreq"], n_channels=len(raw.ch_names),
                     duration_s=round(raw.n_times / raw.info["sfreq"], 1),
                     channels="|".join(raw.ch_names))
        except Exception as e:
            r.update(error=f"{type(e).__name__}: {e}")
        rows.append(r)

    inv = pd.DataFrame(rows)
    meta = pd.read_csv(root / "ASZED_SpreadSheet.csv").rename(columns={"sn": "subject"})
    inv = inv.merge(meta, on="subject", how="left")
    inv["label"] = (inv["category"] == "Patient").astype(int)
    inv.to_csv(a.out, index=False)
    print(f"wrote {a.out}  ({len(inv)} rows)")

    pd.set_option("display.width", 200)
    print("\n== unreadable files:", int(inv.get("error", pd.Series(dtype=str)).notna().sum()))
    print("== subjects missing from spreadsheet:", sorted(set(inv.subject) - set(meta.subject))[:10])
    print("== spreadsheet subjects with no EDF:", sorted(set(meta.subject) - set(inv.subject))[:10])

    subj = inv.drop_duplicates("subject")
    print("\n== SUBJECTS by device x diagnosis")
    print(pd.crosstab(subj.device, subj.category, margins=True))
    print("\n== subjects appearing in more than one subset:",
          int((inv.groupby("subject").subset.nunique() > 1).sum()))
    print("\n== sessions per subject:", inv.groupby("subject").session.nunique().value_counts().to_dict())
    print("\n== session folder names:", inv.session.value_counts().to_dict())

    print("\n== FILES by phase x device: count, median duration (s)")
    print(inv.groupby(["phase", "device"]).duration_s.agg(["count", "median", "min", "max"]))
    print("\n== sampling rate x device:", inv.groupby(["device", "sfreq"]).size().to_dict())
    print("== channel count x device:", inv.groupby(["device", "n_channels"]).size().to_dict())
    for dev in inv.device.unique():
        print(f"\n== channel names, first file of {dev}:\n  ",
              inv[inv.device == dev].channels.dropna().iloc[0].replace("|", ", "))
    print("\n== age by diagnosis:", subj.groupby("category").age.describe()[["mean", "std", "min", "max"]].round(1).to_dict("index"))
    print("== sex by diagnosis:", pd.crosstab(subj.category, subj.gender).to_dict("index"))


if __name__ == "__main__":
    main()
