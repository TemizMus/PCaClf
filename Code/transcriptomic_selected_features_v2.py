"""
Analysis with a fixed, user-specified feature list (no feature selection).

Same pipeline as Approach 1 (all features): columns with missing values or negative raw values are
dropped, log2(x+1) is applied to raw intensities, then repeated stratified 5-fold CV (3 repeats) with
a 3-fold inner CV for hyperparameters (criterion = AUROC) and the same classifiers and metrics.
Only the listed features are used.

IMPORTANT: if the feature list was chosen after looking at results from the same dataset, the
performance is an optimistic (circular) estimate and must be reported as such.

Usage:
    python transcriptomic_selected_features.py --data GDS2545.txt --out results_GDS2545_selected --n_jobs 4
    python transcriptomic_selected_features.py --data GDS2545.txt --features "GSTP1,PTRF,DES"
Requires: numpy pandas scikit-learn joblib openpyxl (xgboost optional)
"""
import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_data(path, label_col="class", pos_label="pos", id_col=None, log_mode="auto", drop_invalid=True):
    """Read a samples x genes CSV. Label column may be anywhere; an optional ID column is dropped.
    log_mode: 'auto' (log2 only if values look like raw intensities), 'yes', 'no'."""
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    if label_col not in df.columns:
        raise SystemExit(f"Label column '{label_col}' not found. Columns start with: {list(df.columns[:5])}")
    if id_col is None and "rowID" in df.columns:
        id_col = "rowID"
    drop = [label_col] + ([id_col] if id_col and id_col in df.columns else [])
    labels = df[label_col].astype(str)
    if pos_label not in set(labels):
        raise SystemExit(f"pos_label '{pos_label}' not in label values {sorted(set(labels))}")
    if labels.nunique() != 2:
        raise SystemExit(f"Only binary problems are supported; found classes {sorted(set(labels))}")
    y = (labels == pos_label).astype(int).to_numpy()
    Xdf = df.drop(columns=drop).apply(pd.to_numeric, errors="coerce")
    vmax = float(np.nanmax(Xdf.to_numpy(dtype=float)))
    raw_scale = (vmax > 100) if log_mode == "auto" else (log_mode == "yes")

    # Columns that cannot be trusted: missing values ("null") or negative sentinel values (e.g. -1)
    # in raw-intensity data. Label-free rule; the dropped list is reported in every workbook.
    dropped = pd.DataFrame(columns=["column", "reason", "n_bad_cells"])
    if drop_invalid:
        has_nan = Xdf.isna().any(axis=0)
        has_neg = (Xdf < 0).any(axis=0) if raw_scale else pd.Series(False, index=Xdf.columns)
        bad = has_nan | has_neg
        if bad.any():
            dropped = pd.DataFrame({
                "column": Xdf.columns[bad],
                "reason": np.where(has_nan[bad], "missing value (NaN/null)", "negative value (e.g. -1 sentinel)"),
                "n_bad_cells": np.where(has_nan[bad], Xdf.loc[:, bad].isna().sum(axis=0),
                                        (Xdf.loc[:, bad] < 0).sum(axis=0)),
            })
            Xdf = Xdf.loc[:, ~bad]
    if Xdf.isna().any().any():
        raise SystemExit(f"{int(Xdf.isna().sum().sum())} missing/non-numeric values; use --drop_invalid yes or clean first")
    genes = Xdf.columns.to_numpy()
    X = Xdf.to_numpy(dtype=float)

    do_log = raw_scale
    if do_log:
        n_neg = int((X < 0).sum())
        X = np.log2(np.clip(X, 0, None) + 1.0)
        desc = "log2(max(x,0) + 1)" + (f"; {n_neg} negative values clipped to 0" if n_neg else "")
    else:
        desc = "no log transform (values already look log-scaled)" if log_mode == "auto" else "no log transform (user choice)"
    desc += f" [raw max {vmax:.2f}, mode={log_mode}]"
    if len(dropped):
        desc += f"; {len(dropped)} invalid columns dropped (see Dropped_Columns)"
    return X, y, genes, desc, dropped


# ----------------------------------------------------------------------------
# Classifiers
# ----------------------------------------------------------------------------
class SeedMLP(BaseEstimator, ClassifierMixin):
    """Small MLP, averaged over several seeds (small-n stability).
    early_stopping uses a validation split taken from the training data passed to fit()."""

    def __init__(self, hidden=32, alpha=0.1, n_seeds=3, random_state=0):
        self.hidden = hidden
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = [
            MLPClassifier(hidden_layer_sizes=(self.hidden,), alpha=self.alpha,
                          early_stopping=True, validation_fraction=0.15,
                          n_iter_no_change=20, max_iter=500,
                          random_state=self.random_state + i).fit(X, y)
            for i in range(self.n_seeds)
        ]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_clfs(seed):
    clfs = {
        "LR_L2": (lambda p: LogisticRegression(penalty="l2", C=p["C"], max_iter=2000),
                  list(ParameterGrid({"C": [0.01, 0.1, 1]}))),
        "LR_EN": (lambda p: LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                                               C=p["C"], max_iter=3000, tol=1e-3),
                  list(ParameterGrid({"C": [0.1, 1]}))),
        "SVM_lin": (lambda p: SVC(kernel="linear", C=p["C"]),
                    list(ParameterGrid({"C": [0.01, 0.1, 1]}))),
        "SVM_rbf": (lambda p: SVC(kernel="rbf", C=p["C"], gamma="scale"),
                    list(ParameterGrid({"C": [1, 10]}))),
        "RF": (lambda p: RandomForestClassifier(n_estimators=200, min_samples_leaf=p["msl"],
                                                random_state=seed, n_jobs=1),
               list(ParameterGrid({"msl": [1, 3]}))),
        "kNN": (lambda p: KNeighborsClassifier(n_neighbors=p["k"]),
                list(ParameterGrid({"k": [3, 5, 7, 9]}))),
        "MLP": (lambda p: SeedMLP(hidden=p["hidden"], alpha=p["alpha"], random_state=seed),
                list(ParameterGrid({"hidden": [16, 64], "alpha": [0.1, 1.0]}))),
    }
    if HAS_XGB:
        clfs["XGB"] = (lambda p: XGBClassifier(n_estimators=200, max_depth=p["md"], learning_rate=0.1,
                                               subsample=0.8, colsample_bytree=0.5, n_jobs=1,
                                               random_state=seed, verbosity=0),
                       list(ParameterGrid({"md": [2, 3]})))
    return clfs


def make_model(factory, params):
    return Pipeline([("sc", StandardScaler()), ("clf", factory(params))])


def sens_spec(y_true, y_pred):
    """Sensitivity = recall of the positive (patient) class, specificity = recall of the negative class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return sens, spec


def score_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
DEFAULT_FEATURES = ["GSTP1", "HOXC6(1)", "PTRF", "DES", "FKBP4", "ACTC1", "MYH11(3)", "RRAS(1)"]
CFG = dict(outer_splits=5, outer_repeats=3, inner_splits=3, seed=42)
METRICS = ["acc", "bal_acc", "sens", "spec", "mcc", "auroc", "auprc", "f1"]


# ----------------------------------------------------------------------------
# One outer fold
# ----------------------------------------------------------------------------
def run_outer_fold(fold_id, tr, te, X, y, cfg):
    seed = cfg["seed"] + fold_id
    clfs = build_clfs(seed)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    inner = StratifiedKFold(cfg["inner_splits"], shuffle=True, random_state=seed)
    inner_splits = list(inner.split(Xtr, ytr))
    rows = []
    for clf_name, (factory, grid) in clfs.items():
        best = (-np.inf, None)
        for params in grid:
            aucs = []
            for itr, iva in inner_splits:
                mdl = make_model(factory, params).fit(Xtr[itr], ytr[itr])
                aucs.append(roc_auc_score(ytr[iva], score_of(mdl, Xtr[iva])))
            m = float(np.mean(aucs))
            if m > best[0]:
                best = (m, params)
        inner_auc, params = best
        mdl = make_model(factory, params).fit(Xtr, ytr)
        s = score_of(mdl, Xte)
        pred = mdl.predict(Xte)
        rows.append(dict(
            fold=fold_id, classifier=clf_name, n_features=X.shape[1],
            inner_auc=inner_auc, params=str(params),
            acc=accuracy_score(yte, pred), bal_acc=balanced_accuracy_score(yte, pred),
            sens=sens_spec(yte, pred)[0],
            spec=sens_spec(yte, pred)[1], mcc=matthews_corrcoef(yte, pred),
            auroc=roc_auc_score(yte, s), auprc=average_precision_score(yte, s),
            f1=f1_score(yte, pred)))
    return rows


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def summarize(df):
    g = df.groupby("classifier")
    out = g[METRICS].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_features"] = g["n_features"].first()
    out["n_folds"] = g.size()
    return out.reset_index().sort_values("auroc_mean", ascending=False).round(4)


def feature_tables(X, y, names):
    """Descriptive statistics on ALL samples (not used for performance estimates)."""
    rows = []
    for j, n in enumerate(names):
        v = X[:, j]
        rows.append(dict(feature=n, mean_log2_pos=v[y == 1].mean(), mean_log2_neg=v[y == 0].mean(),
                         log2FC_pos_vs_neg=v[y == 1].mean() - v[y == 0].mean(),
                         univariate_auroc=roc_auc_score(y, v)))
    summ = pd.DataFrame(rows).round(4)
    corr = pd.DataFrame(np.corrcoef(X, rowvar=False), index=names, columns=names).round(3)
    corr.insert(0, "feature", names)
    return summ, corr


def write_xlsx(path, sheets):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="305496")
                c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for i, col in enumerate(df.columns, 1):
                vals = df[col].astype(str).head(200)
                width = min(max([len(str(col))] + [len(v) for v in vals]) + 2, 45)
                ws.column_dimensions[get_column_letter(i)].width = width
            ws.auto_filter.ref = ws.dimensions



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_selected")
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--features", default=",".join(DEFAULT_FEATURES),
                    help="comma-separated column names (exact match)")
    ap.add_argument("--allow_missing", action="store_true",
                    help="continue with the features that exist if some are missing")
    ap.add_argument("--label_col", default="class")
    ap.add_argument("--pos_label", default="pos")
    ap.add_argument("--id_col", default=None)
    ap.add_argument("--log", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--drop_invalid", default="yes", choices=["yes", "no"])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    ds = args.name or Path(args.data).stem
    cfg = dict(CFG)

    X, y, genes, transform_desc, dropped = load_data(args.data, args.label_col, args.pos_label,
                                                     args.id_col, args.log, args.drop_invalid == "yes")
    wanted = [f.strip() for f in args.features.split(",") if f.strip()]
    wanted = list(dict.fromkeys(wanted))
    index = {g: i for i, g in enumerate(genes)}
    found = [f for f in wanted if f in index]
    missing = [f for f in wanted if f not in index]
    if missing:
        hints = {m: [g for g in genes if g.split("(")[0].strip() == m.split("(")[0].strip()][:6] for m in missing}
        msg = f"{len(missing)} of {len(wanted)} requested features not found in {args.data}: {missing}"
        if not args.allow_missing:
            raise SystemExit(msg + f"\nSimilar columns: {hints}\nUse --allow_missing to continue with the {len(found)} found.")
        print("WARNING:", msg, flush=True)
    if len(found) < 2:
        raise SystemExit("At least 2 features are needed.")
    Xs = X[:, [index[f] for f in found]]
    print(f"X={Xs.shape}, pos={y.sum()}, neg={(1 - y).sum()}, features={found}, xgb={HAS_XGB}", flush=True)
    print("Transform:", transform_desc, flush=True)

    rskf = RepeatedStratifiedKFold(n_splits=cfg["outer_splits"], n_repeats=cfg["outer_repeats"],
                                   random_state=cfg["seed"])
    splits = list(rskf.split(Xs, y))
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_outer_fold)(i, tr, te, Xs, y, cfg) for i, (tr, te) in enumerate(splits))
    res = pd.DataFrame([r for rows in results for r in rows])

    feat_summ, feat_corr = feature_tables(Xs, y, found)
    settings = pd.DataFrame([
        ("Analysis", "Fixed feature list, no feature selection (same pipeline as Approach 1)"),
        ("Features used", ", ".join(found)),
        ("Features requested but not found", ", ".join(missing) if missing else "none"),
        ("Samples", Xs.shape[0]), ("Class counts", f"pos={int(y.sum())}, neg={int((1 - y).sum())}"),
        ("Preprocessing", f"{transform_desc}; StandardScaler fitted inside each training fold"),
        ("Outer CV", f"RepeatedStratifiedKFold {cfg['outer_splits']}-fold x {cfg['outer_repeats']} repeats"),
        ("Inner CV (tuning)", f"StratifiedKFold {cfg['inner_splits']}-fold, criterion = AUROC"),
        ("Classifiers", ", ".join(build_clfs(0).keys())),
        ("CAUTION", "The feature list was chosen after inspecting results from the same dataset. "
                    "Performance is an optimistic (circular) estimate, not an unbiased one."),
        ("Seed", cfg["seed"]),
    ], columns=["item", "value"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{ds}_SelectedFeatures_{len(found)}genes.xlsx"
    write_xlsx(path, {
        "Summary": summarize(res),
        "Fold_Results": res,
        "Feature_Summary": feat_summ,
        "Feature_Correlation": feat_corr,
        "Settings": settings,
        "Dropped_Columns": dropped,
    })
    print("Wrote", path.resolve())
    print(summarize(res)[["classifier", "auroc_mean", "acc_mean", "bal_acc_mean", "sens_mean", "spec_mean", "mcc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
