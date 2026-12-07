#!/usr/bin/env python3
"""
Subject-wise evaluation of the team's enhanced residual network (classifier_All-ACC-opt.py).

The architecture, loss, class weights, optimiser, learning-rate schedule, early stopping and
best-epoch selection (accuracy, then AUC) are taken UNCHANGED from the team's file. Only the
evaluation protocol differs:
  * folds are split by subject (StratifiedGroupKFold), never by segment;
  * early stopping / best-epoch selection use 20% of the TRAINING subjects, held out,
    never the test fold (the original selects the best epoch on the test fold);
  * scaling is fitted on the inner training subjects only.

One run = one feature set x one training dataset A:
  within : 5-fold subject-wise CV on A
  external: train on all of A (minus the 20% validation subjects), test on every other dataset
Writes <out>/<train>_rows.csv (metrics, same columns as cross_dataset_eval.py) and
<out>/<train>_subject_predictions.csv.

Usage:
  python residual_subjectwise.py --classifier lmsu/classifier_All-ACC-opt.py \
     --train features/lmsu_all_c16.npz --tests features/{budapest,aszed-c,aszed-d,warsaw}_all_c16.npz \
     --out results/residual_all_c16 --threads 8
"""
import argparse, ast, os, sys, tempfile, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cross_dataset_eval import load, metrics, bootstrap_ci   # same metric code as the baseline runs


def load_team_model(path):
    """Execute only imports, UPPERCASE constants, classes and functions of the team's classifier
    (skips its stdout/log redirection, the mixed-precision switch and main())."""
    tree = ast.parse(Path(path).read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name != "main":
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
            keep.append(node)
    ns = {"__name__": "team_classifier"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def subject_split(y, g, frac_splits, seed):
    """Stratified split of subjects: returns (train_idx, val_idx), val ~ 1/frac_splits of subjects."""
    from sklearn.model_selection import StratifiedGroupKFold
    tr, va = next(StratifiedGroupKFold(frac_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))
    return tr, va


def fit_predict(T, Xtr, ytr, gtr, Xte_list, seed, epochs, verbose):
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.preprocessing import StandardScaler
    tf.keras.utils.set_random_seed(seed)
    itr, iva = subject_split(ytr, gtr, 5, seed)
    assert not set(gtr[itr]) & set(gtr[iva]), "subject leak between inner train and validation"
    sc = StandardScaler().fit(Xtr[itr])
    Xa, Xv = sc.transform(Xtr[itr]), sc.transform(Xtr[iva])
    model = T["create_enhanced_residual_network_v2"](Xtr.shape[1], 2)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=T["INITIAL_LR"]),
                  loss=keras.losses.BinaryCrossentropy(label_smoothing=T["LABEL_SMOOTHING"]),
                  metrics=[T["ThresholdedAccuracy"](threshold=T["DEFAULT_THRESHOLD"]), keras.metrics.AUC(name="auc")])
    with tempfile.TemporaryDirectory() as td:
        cbs = T["create_enhanced_callbacks"](patience=T["PATIENCE"], min_lr=T["MIN_LR"],
                                             model_path=os.path.join(td, "best.weights.h5"), initial_lr=T["INITIAL_LR"])
        for cb in cbs:
            if hasattr(cb, "verbose"): cb.verbose = 0
        hist = model.fit(Xa, ytr[itr], validation_data=(Xv, ytr[iva]), epochs=epochs, batch_size=T["BATCH_SIZE"],
                         sample_weight=T["compute_sample_weights"](ytr[itr]), callbacks=cbs, verbose=verbose)
    n_ep = len(hist.history["loss"])
    return [model.predict(sc.transform(X), verbose=0).ravel() for X in Xte_list], n_ep


def summarise(A, T_, p, n_boot, seed, extra):
    subs = np.unique(T_["g"])
    ps = np.array([p[T_["g"] == s].mean() for s in subs]); ys = np.array([T_["y"][T_["g"] == s][0] for s in subs])
    row = dict(train=A["name"], test=T_["name"], model="residual_net", norm="train",
               eval="within (subject-wise CV)" if A is T_ else "external",
               n_test_subjects=len(subs), n_test_segments=len(p))
    row |= {f"subj_{k}": v for k, v in metrics(ys, ps).items()}
    ci, _ = bootstrap_ci(ys, ps, n_boot, seed)
    row |= {f"subj_{k}": v for k, v in ci.items()}
    row |= {f"seg_{k}": v for k, v in metrics(T_["y"], p).items() if k in ("AUC", "accuracy", "balanced_accuracy")}
    row |= extra
    pred = pd.DataFrame(dict(train=A["name"], test=T_["name"], model="residual_net", subject=subs, y=ys, prob=ps))
    return row, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True, help="path to classifier_All-ACC-opt.py")
    ap.add_argument("--train", required=True)
    ap.add_argument("--tests", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: the team's EPOCHS (300)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--verbose", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from sklearn.model_selection import StratifiedGroupKFold

    T = load_team_model(a.classifier)
    epochs = a.epochs or T["EPOCHS"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import glob
    test_paths = []
    for t in a.tests:   # a pattern such as 'features/*_all_c16.npz' expands here; the training file is dropped
        test_paths += sorted(glob.glob(t)) if any(c in t for c in "*?[") else [t]
    test_paths = [t for t in test_paths if Path(t).resolve() != Path(a.train).resolve()]
    A = load(a.train); tests = [load(f) for f in test_paths]
    print(f"train={A['name']} {A['X'].shape}, subjects={len(np.unique(A['g']))}; tests={[t['name'] for t in tests]}; "
          f"epochs<={epochs}, patience={T['PATIENCE']}, batch={T['BATCH_SIZE']}, lr={T['INITIAL_LR']}", flush=True)
    rows, preds = [], []

    # within: outer subject-wise 5-fold
    t0 = time.time(); p = np.full(len(A["y"]), np.nan); eps = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=a.seed).split(A["X"], A["y"], A["g"])):
        assert not set(A["g"][tr]) & set(A["g"][te]), "subject leak between outer train and test"
        (pt,), n_ep = fit_predict(T, A["X"][tr], A["y"][tr], A["g"][tr], [A["X"][te]], a.seed + k, epochs, a.verbose)
        p[te] = pt; eps.append(n_ep)
        print(f"  within fold {k+1}/5: {n_ep} epochs, {time.time()-t0:.0f}s", flush=True)
    r, pr = summarise(A, A, p, a.n_boot, a.seed, dict(epochs_run=float(np.mean(eps)), seconds=round(time.time()-t0, 1)))
    rows.append(r); preds.append(pr)
    print(f"  WITHIN {A['name']}: subject AUC {r['subj_AUC']:.3f} ({r['subj_AUC_lo']:.3f}-{r['subj_AUC_hi']:.3f})", flush=True)

    # external: train on all of A, test on each other dataset
    if tests:
        t0 = time.time()
        ps, n_ep = fit_predict(T, A["X"], A["y"], A["g"], [B["X"] for B in tests], a.seed, epochs, a.verbose)
        for B, pb in zip(tests, ps):
            r, pr = summarise(A, B, pb, a.n_boot, a.seed, dict(epochs_run=float(n_ep), seconds=round(time.time()-t0, 1)))
            rows.append(r); preds.append(pr)
            print(f"  EXTERNAL {A['name']} -> {B['name']}: subject AUC {r['subj_AUC']:.3f} "
                  f"({r['subj_AUC_lo']:.3f}-{r['subj_AUC_hi']:.3f})", flush=True)

    pd.DataFrame(rows).to_csv(out / f"{A['name']}_rows.csv", index=False)
    pd.concat(preds).to_csv(out / f"{A['name']}_subject_predictions.csv", index=False)
    print(f"wrote {out}/{A['name']}_rows.csv")


if __name__ == "__main__":
    main()
