"""GradPredict: training and evaluation pipeline.

Compares Decision Tree and Random Forest for classifying graduate employment
competitiveness (Low / Medium / High) on the Kaggle dataset
"College Graduates Employment Competitiveness" (colabsss, CC0).

Usage:
    python train.py --data data/graduate_employment_dataset.csv --out outputs
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ID_COL = "Student_No"
SCORE_COL = "Employment_Competitiveness"
TARGET = "Employment_Class"
FEATURES = ["Age", "Gender", "Degree_Level", "GPA", "Programming_Skill",
            "Communication_Skill", "Teamwork", "Internship_Count",
            "Industry_Exposure", "Family_Income", "Career_Motivation"]
CLASSES = ["Low", "Medium", "High"]

# Malay display names, used in figures and the app
LABEL_MS = {
    "Age": "Umur", "Gender": "Jantina", "Degree_Level": "Tahap Ijazah",
    "GPA": "GPA", "Programming_Skill": "Kemahiran Pengaturcaraan",
    "Communication_Skill": "Kemahiran Komunikasi", "Teamwork": "Kerja Berpasukan",
    "Internship_Count": "Bilangan Latihan Industri",
    "Industry_Exposure": "Pendedahan Industri",
    "Family_Income": "Pendapatan Keluarga (lakh INR)",
    "Career_Motivation": "Motivasi Kerjaya",
}
INK = "#2f4a43"
GREEN = "#357566"
LIGHT = "#679a8d"


def load_and_check(path):
    df = pd.read_csv(path)
    expected = [ID_COL] + FEATURES + [SCORE_COL, TARGET]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    checks = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df[expected].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df[ID_COL].duplicated().sum()),
        "class_counts": {c: int((df[TARGET] == c).sum()) for c in CLASSES},
    }
    # Does the score determine the label? (leakage check)
    s = df[SCORE_COL]
    rule = np.where(s < 40, "Low", np.where(s < 70, "Medium", "High"))
    checks["label_matches_score_thresholds_40_70"] = float((rule == df[TARGET]).mean())
    checks["score_range_by_class"] = {
        c: [float(s[df[TARGET] == c].min()), float(s[df[TARGET] == c].max())]
        for c in CLASSES if (df[TARGET] == c).any()}
    checks["feature_ranges"] = {
        f: [float(df[f].min()), float(df[f].max())] for f in FEATURES}
    return df, checks


def eda_figures(df, out):
    # Class distribution
    counts = [int((df[TARGET] == c).sum()) for c in CLASSES]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=220)
    ax.barh(CLASSES[::-1], counts[::-1], color=[LIGHT, GREEN, LIGHT][::-1], height=0.52)
    n = len(df)
    for i, v in enumerate(counts[::-1]):
        ax.text(v + n * 0.012, i, f"{v:,}  ({v / n * 100:.2f}%)", va="center", fontsize=11, weight="bold")
    ax.set_xlim(0, max(counts) * 1.37)
    ax.set_xlabel("Bilangan rekod", fontsize=11)
    ax.set_ylabel("Kelas Employment Class", fontsize=11)
    ax.grid(axis="x", color="#dfe5e3"); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout(); plt.savefig(out / "fig_class_distribution.png", facecolor="white"); plt.close()

    # Histograms of the 11 features
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5), dpi=200)
    for ax, f in zip(axes.flat, FEATURES):
        vals = df[f]
        bins = np.arange(vals.min() - 0.5, vals.max() + 1.5) if vals.nunique() <= 12 else 20
        ax.hist(vals, bins=bins, color=GREEN, edgecolor="white")
        ax.set_title(LABEL_MS[f], fontsize=10)
        ax.tick_params(labelsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes.flat[-1].axis("off")
    plt.tight_layout(); plt.savefig(out / "fig_feature_histograms.png", facecolor="white"); plt.close()

    # Correlation matrix (features + score)
    cols = FEATURES + [SCORE_COL]
    corr = df[cols].corr()
    names = [LABEL_MS.get(c, "Skor Daya Saing") for c in cols]
    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=200)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(names, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    plt.tight_layout(); plt.savefig(out / "fig_correlation.png", facecolor="white"); plt.close()
    return {"corr_with_score": {f: round(float(corr.loc[f, SCORE_COL]), 3) for f in FEATURES}}


def confusion_figure(cm, out, fname, title_model):
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=220)
    ax.set_xlim(-1.9, 3.05); ax.set_ylim(-1.35, 3.75); ax.axis("off")
    tot = cm.sum(axis=1)
    from matplotlib.patches import Rectangle
    for r in range(3):
        for c in range(3):
            v = int(cm[r, c]); y = 2 - r
            fc = "#a8d3c4" if r == c else ("#f6e2cf" if v else "#f3f5f4")
            ax.add_patch(Rectangle((c + 0.03, y + 0.03), 0.94, 0.94, fc=fc, ec="none"))
            ax.text(c + 0.5, y + 0.5, str(v), ha="center", va="center", fontsize=20,
                    weight="bold" if v else "normal")
        ax.text(-0.08, 2 - r + 0.5, f"{CLASSES[r]}  (n={tot[r]})", ha="right", va="center", fontsize=11)
    for c in range(3):
        ax.text(c + 0.5, 3.12, CLASSES[c], ha="center", va="center", fontsize=11)
    ax.text(1.5, 3.5, "Kelas ramalan", ha="center", va="center", fontsize=12, weight="bold")
    ax.text(-1.75, 1.5, "Kelas sebenar", ha="center", va="center", fontsize=12, weight="bold", rotation=90)
    rec = [cm[i, i] / tot[i] * 100 if tot[i] else 0 for i in range(3)]
    ax.text(1.5, -0.45, "Hijau = kelas betul     Jingga = kelas tersilap", ha="center", fontsize=10)
    ax.text(1.5, -0.95, f"Recall: Low {rec[0]:.1f}%  |  Medium {rec[1]:.1f}%  |  High {rec[2]:.1f}%",
            ha="center", fontsize=10.5, weight="bold")
    plt.savefig(out / fname, facecolor="white", bbox_inches="tight", pad_inches=0.1); plt.close()


def importance_figure(imp, out, fname, xlabel):
    s = pd.Series(imp).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=220)
    ax.barh([LABEL_MS[i] for i in s.index], s.values, color=GREEN, height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v + s.values.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_xlim(0, s.values.max() * 1.15)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout(); plt.savefig(out / fname, facecolor="white"); plt.close()


def main(data, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df, checks = load_and_check(data)
    eda = eda_figures(df, out)

    X = df[FEATURES]; y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    split = {"train": {c: int((y_tr == c).sum()) for c in CLASSES},
             "test": {c: int((y_te == c).sum()) for c in CLASSES}}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Baselines: majority class, and untuned models without class weighting
    base = {}
    base["majority_cv_f1"] = float(cross_val_score(DummyClassifier(strategy="most_frequent"),
                                                   X_tr, y_tr, cv=cv, scoring="f1_macro").mean())
    for name, est in {"DT": DecisionTreeClassifier(random_state=SEED),
                      "RF": RandomForestClassifier(random_state=SEED, n_jobs=-1)}.items():
        sc = cross_val_score(est, X_tr, y_tr, cv=cv, scoring="f1_macro")
        base[f"{name}_default_unweighted_cv_f1"] = [float(sc.mean()), float(sc.std())]

    grids = {
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {
            "class_weight": [None, "balanced"],
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 5, 8, 12, None],
            "min_samples_leaf": [1, 2, 5, 10],
        }),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1), {
            "class_weight": [None, "balanced", "balanced_subsample"],
            "n_estimators": [200, 500],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", 0.5],
        }),
    }
    results = {}
    for name, (est, grid) in grids.items():
        gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        i = gs.best_index_
        folds = [float(gs.cv_results_[f"split{k}_test_score"][i]) for k in range(5)]
        results[name] = {"best_params": gs.best_params_,
                         "cv_f1_mean": float(np.mean(folds)), "cv_f1_sd": float(np.std(folds)),
                         "cv_f1_folds": folds, "n_candidates": len(gs.cv_results_["params"]),
                         "estimator": gs.best_estimator_}
        print(f"{name}: CV macro-F1 {np.mean(folds):.3f} ± {np.std(folds):.3f}  {gs.best_params_}")

    best_name = max(results, key=lambda k: results[k]["cv_f1_mean"])
    report = {}
    for name, r in results.items():
        m = r["estimator"]; pred = m.predict(X_te)
        cm = confusion_matrix(y_te, pred, labels=CLASSES)
        rep = classification_report(y_te, pred, labels=CLASSES, output_dict=True, zero_division=0)
        report[name] = {
            "test_accuracy": float(accuracy_score(y_te, pred)),
            "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
            "confusion_matrix": cm.tolist(),
            "per_class": {c: {k: round(float(rep[c][k]), 3) for k in ["precision", "recall", "f1-score", "support"]} for c in CLASSES},
        }
        tag = "dt" if name == "Decision Tree" else "rf"
        confusion_figure(cm, out, f"fig_confusion_{tag}.png", name)
        imp = dict(zip(FEATURES, m.feature_importances_))
        report[name]["impurity_importance"] = {k: round(float(v), 4) for k, v in imp.items()}
        importance_figure(imp, out, f"fig_importance_{tag}.png", "Kepentingan ciri (pengurangan ketulenan purata)")
        pi = permutation_importance(m, X_te, y_te, scoring="f1_macro", n_repeats=20, random_state=SEED, n_jobs=-1)
        report[name]["permutation_importance_test"] = {f: [round(float(a), 4), round(float(b), 4)]
                                                      for f, a, b in zip(FEATURES, pi.importances_mean, pi.importances_std)}

    final = results[best_name]["estimator"]
    joblib.dump({"model": final, "model_name": best_name, "features": FEATURES, "classes": list(final.classes_),
                 "feature_ranges": checks["feature_ranges"],
                 "importance": report[best_name]["impurity_importance"],
                 "test_macro_f1": report[best_name]["test_macro_f1"],
                 "test_accuracy": report[best_name]["test_accuracy"]},
                out / "gradpredict_model.joblib")

    summary = {"checks": checks, "eda": eda, "split": split, "baselines": base,
               "cv": {k: {kk: vv for kk, vv in v.items() if kk != "estimator"} for k, v in results.items()},
               "selected_model": best_name, "test": report}
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ["selected_model", "baselines"]}, indent=2, default=str))
    for k, v in report.items():
        print(k, "test acc", round(v["test_accuracy"], 4), "macro-F1", round(v["test_macro_f1"], 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)
