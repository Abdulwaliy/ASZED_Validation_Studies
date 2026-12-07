#!/usr/bin/env python3
"""
Map the repo's renamed ASZED copies (data/aszed-c, data/aszed-d) back to the
official ASZED-153 files by content (md5), to recover the true participant,
session, phase and diagnosis for each repo file.

Writes  <meta>/aszed-c_subject_map.csv  and  <meta>/aszed-d_subject_map.csv
(columns: file, subject, session, phase, device, category, official_path),
which extract_with_subjects.py picks up via --subject-map-dir.

Usage: python map_repo_aszed.py --repo-data data --inventory ../meta/aszed_inventory.csv --meta ../meta
"""
import argparse, hashlib
from pathlib import Path
import pandas as pd


def md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-data", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()

    inv = pd.read_csv(a.inventory)
    inv["md5"] = [md5(p) for p in inv.path]
    dup = inv.md5.duplicated(keep=False).sum()
    print(f"official files: {len(inv)}, byte-identical duplicates among them: {dup}")
    by_md5 = inv.drop_duplicates("md5").set_index("md5")

    for ds in ["aszed-c", "aszed-d"]:
        rows, missing = [], []
        files = sorted(Path(a.repo_data, ds).glob("*.edf"))
        for f in files:
            h = md5(f)
            if h in by_md5.index:
                r = by_md5.loc[h]
                rows.append(dict(file=f.name, subject=r.subject, session=r.session, phase=r.phase,
                                 device=r.device, category=r.category, official_path=r.path))
            else:
                missing.append(f.name)
        m = pd.DataFrame(rows)
        out = Path(a.meta, f"{ds}_subject_map.csv")
        m.to_csv(out, index=False)
        print(f"\n== {ds}: {len(files)} repo files, {len(m)} matched, {len(missing)} unmatched -> {out}")
        if missing:
            print("   unmatched (first 10):", missing[:10])
        if len(m):
            print("   phases:", m.phase.value_counts().to_dict(), "| devices:", m.device.value_counts().to_dict())
            print("   distinct participants:", m.subject.nunique(),
                  "| files per participant:", m.groupby("subject").size().describe()[["mean", "max"]].round(1).to_dict())
            m["prefix_label"] = m.file.str.lower().str.startswith("s").map({True: "Patient", False: "Control"})
            bad = (m.prefix_label != m.category).sum()
            print("   participants by diagnosis:", m.drop_duplicates("subject").category.value_counts().to_dict(),
                  "| files whose h_/s_ prefix disagrees with the spreadsheet:", int(bad))


if __name__ == "__main__":
    main()
