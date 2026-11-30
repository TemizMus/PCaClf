"""
Nested CV pipeline: (A1) all features, (A2) single feature-selection methods,
(A3) intersection / consensus of selected features.

Leakage control: every ranking, selection, scaling and hyperparameter choice is
computed on training data only (outer train, or inner train during tuning).
The only global operation is log2(x+1), which is sample-wise fixed and label-free.

Outputs (3 Excel workbooks, several sheets each):
    1_Approach1_AllFeatures.xlsx
    2_Approach2_FeatureSelection.xlsx
    3_Approach3_Intersection.xlsx

Usage:
    python transcriptomic_pipeline.py --data GDS2519.txt --out results --n_jobs 4
    python transcriptomic_pipeline.py --data GDS2519.txt --out results_quick --quick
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
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_auc_score)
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
# Config
# ----------------------------------------------------------------------------
CFG = dict(
    outer_splits=5, outer_repeats=3, inner_splits=3,
    k_grid=[10, 25, 50, 100, 200],   # Approach 2: k tuned in inner CV
    a3_k=[10],                       # Approach 3: top-k of each method that is intersected
    report_k=[10, 50],               # top-k sets recorded per fold for frequency/stability sheets
    report_top_n=100,                # rows in the feature-ranking sheets
    pre_top=3000,          # expensive rankers (MI, L1, RF) run on top-N by F-score (in-fold)
    rf_trees_rank=300,
    min_votes=2,           # consensus rule: gene kept if chosen by >= min_votes methods
    seed=42,
)
QUICK = dict(outer_splits=3, outer_repeats=1, inner_splits=2,
             k_grid=[10, 50], pre_top=1000, rf_trees_rank=100)

METHODS = ["ttest", "mi", "l1", "rf"]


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


def score_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ----------------------------------------------------------------------------
# Feature ranking / selection (all computed on the data passed in = training only)
# ----------------------------------------------------------------------------
def compute_ranks(X, y, cfg, seed):
    """Return {method: gene indices ordered best -> worst} using only (X, y)."""
    n_feat = X.shape[1]
    f, _ = f_classif(X, y)
    f = np.nan_to_num(f)
    pre = np.argsort(-f)[: cfg["pre_top"]]
    Xp = X[:, pre]
    Xps = StandardScaler().fit_transform(Xp)

    def to_full(sub_scores, tie):
        full = np.full(n_feat, -np.inf)
        full[pre] = sub_scores
        tiefull = np.full(n_feat, -np.inf)
        tiefull[pre] = tie
        return np.lexsort((tiefull, full))[::-1]

    def to_scores(sub):
        full = np.full(n_feat, np.nan)
        full[pre] = sub
        return full

    ranks = {"ttest": np.argsort(-f)}
    scores = {"ttest": f}

    mi = mutual_info_classif(Xp, y, n_neighbors=3, random_state=seed)
    ranks["mi"] = to_full(mi, f[pre])
    scores["mi"] = to_scores(mi)

    l1 = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=500).fit(Xps, y)
    ranks["l1"] = to_full(np.abs(l1.coef_[0]), f[pre])   # zero coefs tie-broken by F-score
    scores["l1"] = to_scores(np.abs(l1.coef_[0]))

    rf = RandomForestClassifier(n_estimators=cfg["rf_trees_rank"], random_state=seed, n_jobs=1).fit(Xp, y)
    ranks["rf"] = to_full(rf.feature_importances_, f[pre])
    scores["rf"] = to_scores(rf.feature_importances_)
    return ranks, scores


def get_idx(view, ranks, n_feat, min_votes):
    kind = view[0]
    if kind == "all":
        return np.arange(n_feat), False
    if kind == "single":
        _, m, k = view
        return np.sort(ranks[m][:k]), False
    if kind == "combo":
        _, rule, k = view
        votes = np.zeros(n_feat, dtype=int)
        for m in METHODS:
            votes[ranks[m][:k]] += 1
        need = len(METHODS) if rule == "intersection" else min_votes
        sel = np.where(votes >= need)[0]
        fallback = False
        if len(sel) == 0:                       # fallback: genes with the max vote count
            sel = np.where(votes == votes.max())[0]
            fallback = True
        return sel, fallback
    raise ValueError(view)


def view_groups(k_grid, a3_k):
    groups = [("A1_all", "none", [("all",)])]
    for m in METHODS:
        groups.append(("A2_select", m, [("single", m, k) for k in k_grid]))
    groups.append(("A3_combo", "intersection", [("combo", "intersection", k) for k in a3_k]))
    groups.append(("A3_combo", "consensus", [("combo", "consensus", k) for k in a3_k]))
    return groups


# ----------------------------------------------------------------------------
# One outer fold
# ----------------------------------------------------------------------------
def run_outer_fold(fold_id, tr, te, X, y, genes, cfg):
    t0 = time.time()
    seed = cfg["seed"] + fold_id
    n_feat = X.shape[1]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    clfs = build_clfs(seed)
    groups = view_groups(cfg["k_grid"], cfg["a3_k"])

    ranks_outer, _ = compute_ranks(Xtr, ytr, cfg, seed)
    inner = StratifiedKFold(cfg["inner_splits"], shuffle=True, random_state=seed)
    inner_data = []
    for itr, iva in inner.split(Xtr, ytr):
        inner_data.append((itr, iva, compute_ranks(Xtr[itr], ytr[itr], cfg, seed)[0]))

    idx_cache = {}

    def inner_idx(view, j):
        key = (view, j)
        if key not in idx_cache:
            idx_cache[key] = get_idx(view, inner_data[j][2], n_feat, cfg["min_votes"])[0]
        return idx_cache[key]

    rows = []
    for approach, sel_name, views in groups:
        for clf_name, (factory, grid) in clfs.items():
            best = (-np.inf, None, None)
            for view in views:
                for params in grid:
                    aucs = []
                    for j, (itr, iva, _) in enumerate(inner_data):
                        idx = inner_idx(view, j)
                        mdl = make_model(factory, params).fit(Xtr[itr][:, idx], ytr[itr])
                        aucs.append(roc_auc_score(ytr[iva], score_of(mdl, Xtr[iva][:, idx])))
                    m = float(np.mean(aucs))
                    if m > best[0]:
                        best = (m, view, params)
            inner_auc, view, params = best
            idx, fallback = get_idx(view, ranks_outer, n_feat, cfg["min_votes"])
            mdl = make_model(factory, params).fit(Xtr[:, idx], ytr)
            s = score_of(mdl, Xte[:, idx])
            pred = mdl.predict(Xte[:, idx])
            tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            rows.append(dict(
                fold=fold_id, approach=approach, selector=sel_name, classifier=clf_name,
                n_features=len(idx), best_k=(view[2] if len(view) > 2 else n_feat),
                inner_auc=inner_auc, params=str(params), fallback_used=fallback,
                accuracy=accuracy_score(yte, pred),
                sensitivity=sensitivity, specificity=specificity,
                bal_acc=balanced_accuracy_score(yte, pred), mcc=matthews_corrcoef(yte, pred),
                auroc=roc_auc_score(yte, s), auprc=average_precision_score(yte, s),
                f1=f1_score(yte, pred),
                selected_genes=(";".join(genes[idx]) if approach != "A1_all" else ""),
            ))

    # top-k sets per method (descriptive, for frequency / stability sheets)
    top_sets = []
    for k in cfg["report_k"]:
        for m in METHODS:
            top_sets.append(dict(fold=fold_id, method=m, k=k, genes=";".join(genes[ranks_outer[m][:k]])))

    # overlap statistics for Approach 3
    overlap = []
    for k in cfg["a3_k"]:
        votes = np.zeros(n_feat, dtype=int)
        for m in METHODS:
            votes[ranks_outer[m][:k]] += 1
        inter = np.where(votes == len(METHODS))[0]
        cons = np.where(votes >= cfg["min_votes"])[0]
        rec = dict(fold=fold_id, k=k, n_intersection=len(inter), n_consensus=len(cons),
                   intersection_genes=";".join(genes[inter]), consensus_genes=";".join(genes[cons]))
        for a, b in itertools.combinations(METHODS, 2):
            rec[f"overlap_{a}_{b}"] = len(set(ranks_outer[a][:k]) & set(ranks_outer[b][:k]))
        overlap.append(rec)

    print(f"outer fold {fold_id} done in {time.time() - t0:.0f}s", flush=True)
    return dict(rows=rows, top_sets=top_sets, overlap=overlap)


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
METRICS = ["accuracy", "sensitivity", "specificity", "bal_acc", "mcc", "auroc", "auprc", "f1"]


def jaccard_pairs(sets):
    js = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if (a | b)]
    return float(np.mean(js)) if js else np.nan


def summarize(df, keys, with_stability=False):
    g = df.groupby(keys)
    out = g[METRICS + ["n_features"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["fallback_rate"] = g["fallback_used"].mean()
    out["n_folds"] = g.size()
    if with_stability:
        out["jaccard_selected_sets"] = g["selected_genes"].apply(
            lambda col: jaccard_pairs([set(x.split(";")) for x in col if x]))
    return out.reset_index().sort_values("auroc_mean", ascending=False).round(4)


def pivot(df, metric):
    return (df.groupby(["selector", "classifier"])[metric].mean().unstack().round(4)
            .reset_index())


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        r = n - rank
        prev = min(prev, p[i] * n / r)
        adj[i] = prev
    return adj


def full_data_tables(X, y, genes, cfg):
    """Descriptive ranking on ALL samples (for biological interpretation only,
    never used to estimate performance)."""
    ranks, scores = compute_ranks(X, y, cfg, cfg["seed"])
    n_feat = X.shape[1]
    f, p = f_classif(X, y)
    p = np.nan_to_num(p, nan=1.0)
    fdr = benjamini_hochberg(p)
    lfc = X[y == 1].mean(0) - X[y == 0].mean(0)       # log2 scale: pos - neg
    pos = {}
    for m in METHODS:
        arr = np.empty(n_feat, dtype=int)
        arr[ranks[m]] = np.arange(1, n_feat + 1)
        pos[m] = arr

    n = cfg["report_top_n"]
    long_rows = []
    for m in METHODS:
        for r, gi in enumerate(ranks[m][:n], 1):
            long_rows.append(dict(method=m, rank=r, gene=genes[gi], score=scores[m][gi],
                                  log2FC_pos_vs_neg=lfc[gi], ttest_p=p[gi], ttest_fdr=fdr[gi]))
    long_df = pd.DataFrame(long_rows)

    union = sorted({gi for m in METHODS for gi in ranks[m][:50]}, key=lambda g: np.mean([pos[m][g] for m in METHODS]))
    wide = pd.DataFrame({"gene": genes[union]})
    for m in METHODS:
        wide[f"rank_{m}"] = [pos[m][g] for g in union]
    wide["mean_rank"] = wide[[f"rank_{m}" for m in METHODS]].mean(axis=1).round(1)
    wide["n_methods_top50"] = (wide[[f"rank_{m}" for m in METHODS]] <= 50).sum(axis=1)
    wide["log2FC_pos_vs_neg"] = lfc[union]

    # genes in the top-k of each method (Approach 3 definition, full data)
    k = cfg["a3_k"][0]
    a3_union = sorted({gi for m in METHODS for gi in ranks[m][:k]})
    a3 = pd.DataFrame({"gene": genes[a3_union]})
    for m in METHODS:
        a3[f"in_top{k}_{m}"] = [pos[m][g] <= k for g in a3_union]
    a3["votes"] = a3[[f"in_top{k}_{m}" for m in METHODS]].sum(axis=1)
    a3["selected_by"] = a3[[f"in_top{k}_{m}" for m in METHODS]].apply(
        lambda r: ", ".join(m for m in METHODS if r[f"in_top{k}_{m}"]), axis=1)
    a3["in_intersection"] = a3["votes"] == len(METHODS)
    a3["in_consensus"] = a3["votes"] >= cfg["min_votes"]
    for m in METHODS:
        a3[f"rank_{m}"] = [pos[m][g] for g in a3_union]
    a3["log2FC_pos_vs_neg"] = lfc[a3_union]
    a3 = a3.sort_values(["votes", "gene"], ascending=[False, True]).reset_index(drop=True)
    return long_df.round(5), wide.round(4), a3.round(4)


def freq_table(top_sets, n_folds, top_n):
    rows = []
    for (m, k), g in pd.DataFrame(top_sets).groupby(["method", "k"]):
        cnt = pd.Series([x for s in g["genes"] for x in s.split(";")]).value_counts()
        for gene, c in cnt.head(top_n).items():
            rows.append(dict(method=m, k=k, gene=gene, n_folds_selected=int(c),
                             frequency=round(c / n_folds, 3)))
    return pd.DataFrame(rows)


def stability_table(top_sets):
    rows = []
    for (m, k), g in pd.DataFrame(top_sets).groupby(["method", "k"]):
        sets = [set(s.split(";")) for s in g["genes"]]
        rows.append(dict(method=m, k=k, mean_pairwise_jaccard=round(jaccard_pairs(sets), 4)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Excel writing
# ----------------------------------------------------------------------------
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


def settings_table(cfg, df_shape, class_counts, clfs):
    rows = [("Samples", df_shape[0]), ("Genes (features)", df_shape[1]),
            ("Class counts", class_counts),
            ("Preprocessing", "log2(x + 1); StandardScaler fitted inside each training fold"),
            ("Outer CV", f"RepeatedStratifiedKFold {cfg['outer_splits']}-fold x {cfg['outer_repeats']} repeats"),
            ("Inner CV (tuning)", f"StratifiedKFold {cfg['inner_splits']}-fold, criterion = AUROC"),
            ("Selection methods", "ttest (F-score), mi (mutual information), l1 (|L1-logistic coef|), rf (RF importance)"),
            ("Pre-filter for mi/l1/rf", f"top {cfg['pre_top']} genes by F-score, computed in-fold"),
            ("Approach 2 k grid", str(cfg["k_grid"])),
            ("Approach 3 top-k per method", str(cfg["a3_k"])),
            ("Consensus rule", f">= {cfg['min_votes']} of {len(METHODS)} methods"),
            ("Intersection rule", f"gene in top-k of all {len(METHODS)} methods; if empty the genes with the max vote count are used (fallback_used = True)"),
            ("Classifiers", ", ".join(clfs)),
            ("Leakage control", "ranking, selection, scaling and tuning use training data only"),
            ("Full-data rankings", "descriptive (interpretation) only; not used for performance estimates"),
            ("Seed", cfg["seed"])]
    return pd.DataFrame(rows, columns=["item", "value"])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.quick:
        cfg.update(QUICK)

    try:
        df = pd.read_csv(args.data)
    except UnicodeDecodeError:
        df = pd.read_csv(args.data, encoding="latin-1")
        print("Warning: file read with latin-1 encoding (not UTF-8)", flush=True)
    genes = df.columns[2:].to_numpy()
    X_raw = df.iloc[:, 2:].to_numpy(dtype=float)
    n_nan = int(np.isnan(X_raw).sum())
    if n_nan:
        from numpy import nanmedian
        col_median = nanmedian(X_raw, axis=0)
        inds = np.where(np.isnan(X_raw))
        X_raw[inds] = np.take(col_median, inds[1])
        print(f"Warning: {n_nan} NaN value(s) imputed with column median", flush=True)
    n_neg = int((X_raw < 0).sum())
    if n_neg:
        print(f"Warning: {n_neg} negative value(s) clamped to 0 before log2(x+1)", flush=True)
        X_raw = np.clip(X_raw, 0, None)
    X = np.log2(X_raw + 1.0)
    y = (df["class"] == "pos").astype(int).to_numpy()
    print(f"X={X.shape}, pos={y.sum()}, neg={(1 - y).sum()}, xgb={HAS_XGB}", flush=True)

    rskf = RepeatedStratifiedKFold(n_splits=cfg["outer_splits"], n_repeats=cfg["outer_repeats"],
                                   random_state=cfg["seed"])
    splits = list(rskf.split(X, y))
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_outer_fold)(i, tr, te, X, y, genes, cfg) for i, (tr, te) in enumerate(splits))
    res = pd.DataFrame([r for out in results for r in out["rows"]])
    top_sets = [r for out in results for r in out["top_sets"]]
    overlap = pd.DataFrame([r for out in results for r in out["overlap"]])
    n_folds = len(splits)

    long_rank, wide_rank, a3_full = full_data_tables(X, y, genes, cfg)
    settings = settings_table(cfg, X.shape, f"pos={int(y.sum())}, neg={int((1 - y).sum())}",
                              build_clfs(0).keys())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols_drop = ["selected_genes"]

    # ---- File 1: all features
    a1 = res[res.approach == "A1_all"]
    write_xlsx(out / "1_Approach1_AllFeatures.xlsx", {
        "Summary": summarize(a1, ["classifier"]).drop(columns=["fallback_rate"]),
        "Fold_Results": a1.drop(columns=cols_drop + ["fallback_used", "selector"]),
        "Settings": settings,
    })

    # ---- File 2: feature selection
    a2 = res[res.approach == "A2_select"]
    write_xlsx(out / "2_Approach2_FeatureSelection.xlsx", {
        "Summary": summarize(a2, ["selector", "classifier"], with_stability=True).drop(columns=["fallback_rate"]),
        "AUROC_matrix": pivot(a2, "auroc"),
        "BalAcc_matrix": pivot(a2, "bal_acc"),
        "MCC_matrix": pivot(a2, "mcc"),
        "Feature_Ranking": long_rank,
        "Rank_Comparison": wide_rank,
        "Selection_Frequency": freq_table(top_sets, n_folds, 50),
        "Stability": stability_table(top_sets),
        "Fold_Results": a2.drop(columns=["fallback_used"]),
        "Settings": settings,
    })

    # ---- File 3: intersection / consensus of top-k
    a3 = res[res.approach == "A3_combo"]
    inter_freq = []
    for col, label in [("intersection_genes", "intersection"), ("consensus_genes", "consensus")]:
        cnt = pd.Series([g for s in overlap[col] for g in s.split(";") if g]).value_counts()
        for gene, c in cnt.items():
            inter_freq.append(dict(rule=label, gene=gene, n_folds_selected=int(c),
                                   frequency=round(c / n_folds, 3)))
    inter_freq = pd.DataFrame(inter_freq)
    write_xlsx(out / "3_Approach3_Intersection.xlsx", {
        "Summary": summarize(a3, ["selector", "classifier"], with_stability=True),
        "AUROC_matrix": pivot(a3, "auroc"),
        "BalAcc_matrix": pivot(a3, "bal_acc"),
        "MCC_matrix": pivot(a3, "mcc"),
        "Genes_and_Methods": a3_full,
        "Gene_Frequency_Folds": inter_freq,
        "Overlap_Per_Fold": overlap,
        "Fold_Results": a3,
        "Settings": settings,
    })

    print("Wrote 3 workbooks to", out.resolve())
    print(summarize(res, ["approach", "selector", "classifier"]).head(15)
          [["approach", "selector", "classifier", "auroc_mean", "bal_acc_mean", "n_features_mean"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
