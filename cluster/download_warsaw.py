#!/usr/bin/env python3
"""
Download the Warsaw schizophrenia EEG dataset (Olejarczyk & Jernajczyk 2017) from RepOD,
doi:10.18150/repod.0107441, via the Dataverse API, and verify each file's checksum.

Usage:  python download_warsaw.py --out /data/project/.../raw/warsaw
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

BASE = "https://repod.icm.edu.pl"
DOI = "doi:10.18150/repod.0107441"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "aszed-validation/1.0"})
    return urllib.request.urlopen(req, timeout=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    meta = json.load(get(f"{BASE}/api/datasets/:persistentId/?persistentId={DOI}"))
    files = meta["data"]["latestVersion"]["files"]
    json.dump(meta, open(out / "repod_metadata.json", "w"), indent=1)
    print(f"{len(files)} files listed in {DOI} (version {meta['data']['latestVersion'].get('versionNumber')})")

    bad = 0
    for f in files:
        df = f["dataFile"]
        name, fid = df.get("filename"), df["id"]
        chk = df.get("checksum", {}) or {}
        algo, expected = (chk.get("type") or "MD5").lower().replace("-", ""), chk.get("value") or df.get("md5")
        dest = out / name
        if not dest.exists():
            with get(f"{BASE}/api/access/datafile/{fid}?format=original") as r, open(dest, "wb") as w:
                w.write(r.read())
        h = hashlib.new(algo if algo in hashlib.algorithms_available else "md5", dest.read_bytes()).hexdigest()
        ok = expected is None or h == expected
        bad += not ok
        print(f"  {name:20s} {dest.stat().st_size/1e6:7.1f} MB  {algo}:{'ok' if ok else 'MISMATCH'}")
    print("all checksums ok" if not bad else f"{bad} checksum mismatches", file=sys.stderr if bad else sys.stdout)


if __name__ == "__main__":
    main()
