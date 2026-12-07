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
    "koopman": "extract_all_balanced_koopman_features",   # extractor_koopman_v15.py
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


def process_file(args):
    ext_path, func_name, f, sfreq, seg_len, overlap, n_ch = args
    import mne
    from sklearn.preprocessing import RobustScaler
    ext = _load(ext_path)
    fn = getattr(ext, func_name)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # silence PyDMD's ADMM prints
        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        raw.pick(raw.ch_names[:n_ch])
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

    print(f"[{a.dataset}] {len(files)} files, {a.workers} workers", flush=True)
    jobs = [(a.extractor, EXTRACTOR_FUNCS[a.kind], f, a.sfreq, a.segment_length,
             a.overlap, a.n_channels) for f in files]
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
            print(f"  {i}/{len(files)} {name}: {len(feats)} segs, {bad} failed, {dt:.1f}s", flush=True)

    X = np.vstack(X); y = np.array(y); groups = np.array(groups); srcs = np.array(srcs)
    from sklearn.preprocessing import StandardScaler
    np.savez(a.out, X=X, X_scaled=StandardScaler().fit_transform(X), y=y,
             groups=groups, files=srcs, dataset=a.dataset, feature_names=None)
    print(f"[{a.dataset}] X={X.shape} classes={np.bincount(y)} subjects={len(set(groups))} "
          f"zero-share={np.mean(X == 0):.3f} total {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
