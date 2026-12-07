#!/usr/bin/env python3
"""
Parallel runner for the team's v15 extractors that also records WHICH SUBJECT
each segment came from, so that later CV can be subject-wise (LOSO / grouped).

It does not change the feature maths: it imports the existing extractor file
and calls its own functions with the same preprocessing as its __main__ block.

Output .npz keys (superset of the original, so the classifiers still load it):
    X, X_scaled, y            as before
    groups                    subject ID per segment  (NEW)
    files                     source file per segment (NEW)
    dataset                   dataset name            (NEW)

NOTE: X_scaled is kept only for backward compatibility. It is scaled on ALL
data, which leaks test statistics into training. New CV code should scale
inside each fold using X.

Subject IDs: by default the file stem. For ASZED, where one participant has
several files, pass --subject-map CSV with columns  file,subject  .
"""
import argparse, contextlib, csv, importlib.util, io, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

EXTRACTOR_FUNCS = {  # entry-point name inside each v15 extractor file
    "koopman": "extract_all_balanced_koopman_features",   # extractor_koopman_v15.py / v16.py
    "tf": "extract_all_balanced_timefreq_features",       # extractor_time_freq_v15.py
    "wavelet": "extract_all_balanced_wavelet_features",   # extractor_wavelet_v15.py
    "all": "extract_all_enhanced_features",               # extractor_all_v15.py (paper's multiview set)
}

_ext = None


def _load(ext_path):
    global _ext
    if _ext is None:
        spec = importlib.util.spec_from_file_location("ext", ext_path)
        _ext = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(_ext)
    return _ext


CANONICAL16 = ["F7", "F3", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4", "T6", "O1", "O2"]
ALIASES_1010 = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}   # 10-10 names -> 10-20 names


def canonical_name(ch):
    """'EEG F3-LE' -> 'F3', 'Fp1[1]' -> 'FP1', 'T7' -> 'T3', 'Cz' -> 'CZ'."""
    import re
    n = re.sub(r"\[\d+\]$", "", ch.strip())
    n = re.sub(r"^(EEG|EOG|ECG|EMG)\s+", "", n, flags=re.I)
    n = re.sub(r"[-_](LE|RE|A1|A2|M1|M2|REF|AVG|AR|CZ|LINKED)$", "", n, flags=re.I)
    n = n.strip().upper()
    return ALIASES_1010.get(n, n)


def apply_montage(raw, montage, n_ch):
    if montage == "first19":                       # v15 behaviour: first n channels in file order
        raw.pick(raw.ch_names[:n_ch])
        return raw
    # canonical16: same 16 channels, same order, average reference, in every dataset
    mapping, seen = {}, set()
    for ch in raw.ch_names:
        c = canonical_name(ch)
        if c in CANONICAL16 and c not in seen:
            mapping[ch] = c; seen.add(c)
    missing = [c for c in CANONICAL16 if c not in seen]
    if missing:
        raise ValueError(f"channels missing for canonical16: {missing}; file has {raw.ch_names}")
    raw.pick(list(mapping))
    raw.rename_channels(mapping)
    raw.reorder_channels(CANONICAL16)
    raw.set_channel_types({c: "eeg" for c in CANONICAL16})
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def process_file(args):
    ext_path, func_name, f, sfreq, seg_len, overlap, n_ch, montage = args
    import mne
    from sklearn.preprocessing import RobustScaler
    ext = _load(ext_path)
    fn = getattr(ext, func_name)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # silence PyDMD's ADMM prints
        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        try:
            raw = apply_montage(raw, montage, n_ch)
        except ValueError as e:
            return f, np.zeros((0, 0), dtype=np.float32), f"SKIPPED ({e})", time.time() - t0
        raw.resample(sfreq)
        d = raw.get_data()
        d = ext.notch_filter(d, sfreq, [50.0], verbose=False)
        d = ext.filter_data(d, sfreq, 1.0, 63.5, verbose=False)
        d = RobustScaler().fit_transform(d.T).T
        segs = ext.segment_recording(d, sfreq, seg_len, overlap) if d.shape[1] > sfreq * seg_len else [d]
        feats, bad = [], 0
        for s in segs:
            try:
                v = fn(s, sfreq)
                if v is not None and np.all(np.isfinite(v)):
                    feats.append(v)
                else:
                    bad += 1
            except Exception:
                bad += 1
    return f, np.array(feats, dtype=np.float32), bad, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--extractor", required=True)
    ap.add_argument("--kind", default="koopman", choices=list(EXTRACTOR_FUNCS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--sfreq", type=float, default=128)
    ap.add_argument("--segment-length", type=float, default=8.0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--n-channels", type=int, default=19,
                    help="same as original raw.pick(ch_names[:19]); see README on montage")
    ap.add_argument("--montage", default="first19", choices=["first19", "canonical16"],
                    help="first19 = v15 behaviour; canonical16 = same 16 10-20 channels, same order, average reference")
    ap.add_argument("--subject-map", default=None, help="CSV with columns file,subject")
    ap.add_argument("--subject-map-dir", default=None,
                    help="use <dir>/<dataset>_subject_map.csv if it exists (for batch jobs)")
    a = ap.parse_args()
    if a.subject_map is None and a.subject_map_dir:
        cand = Path(a.subject_map_dir) / f"{a.dataset}_subject_map.csv"
        if cand.exists():
            a.subject_map = str(cand)
    print(f"[{a.dataset}] subject map: {a.subject_map or 'none (file stem = subject)'}", flush=True)

    files = sorted(str(p) for p in Path(a.data_dir).glob("*.edf"))
    if not files:
        sys.exit(f"No .edf files in {a.data_dir}")
    smap = {}
    if a.subject_map:
        with open(a.subject_map) as fh:
            smap = {r["file"]: r["subject"] for r in csv.DictReader(fh)}

    print(f"[{a.dataset}] {len(files)} files, {a.workers} workers, montage={a.montage}", flush=True)
    jobs = [(a.extractor, EXTRACTOR_FUNCS[a.kind], f, a.sfreq, a.segment_length,
             a.overlap, a.n_channels, a.montage) for f in files]
    X, y, groups, srcs = [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (f, feats, bad, dt) in enumerate(ex.map(process_file, jobs), 1):
            name = Path(f).name
            label = 1 if name.lower().startswith("s") else 0
            subj = smap.get(name, Path(f).stem)
            if len(feats):
                X.append(feats)
                y += [label] * len(feats)
                groups += [subj] * len(feats)
                srcs += [name] * len(feats)
            if isinstance(bad, str):
                print(f"  {i}/{len(files)} {name}: {bad}", flush=True); continue
            print(f"  {i}/{len(files)} {name}: {len(feats)} segs, {bad} failed, {dt:.1f}s", flush=True)

    X = np.vstack(X); y = np.array(y); groups = np.array(groups); srcs = np.array(srcs)
    from sklearn.preprocessing import StandardScaler
    np.savez(a.out, X=X, X_scaled=StandardScaler().fit_transform(X), y=y,
             groups=groups, files=srcs, dataset=a.dataset, feature_names=None)
    print(f"[{a.dataset}] X={X.shape} classes={np.bincount(y)} subjects={len(set(groups))} "
          f"zero-share={np.mean(X == 0):.3f} total {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
