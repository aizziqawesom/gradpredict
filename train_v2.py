"""GradPredict 2.0: train the final 6-feature Random Forest used by the app.

The feature ablation in experiments_v2.py showed that the six features that form the
competitiveness score give the best cross-validated macro-F1. This script repeats that
grid search on the same split and folds, refits the best Random Forest on the full
training set and saves it, with the Decision Tree result for comparison.

Usage:
    python train_v2.py --data data/graduate_employment_dataset.csv --out outputs
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from train import CLASSES, SEED, TARGET

FEATURES_V2 = ["GPA", "Programming_Skill", "Communication_Skill", "Teamwork",
               "Internship_Count", "Industry_Exposure"]

GRIDS = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {
        "class_weight": [None, "balanced"], "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 2, 5, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1), {
        "class_weight": [None, "balanced", "balanced_subsample"], "n_estimators": [200, 500],
        "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5]}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    df = pd.read_csv(a.data)
    X, y = df[FEATURES_V2], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, (est, grid) in GRIDS.items():
        gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=-1).fit(Xtr, ytr)
        i = gs.best_index_
        folds = [gs.cv_results_[f"split{k}_test_score"][i] for k in range(5)]
        p = gs.best_estimator_.predict(Xte)
        results[name] = {
            "cv_mean": float(np.mean(folds)), "cv_sd": float(np.std(folds)),
            "test_f1": float(f1_score(yte, p, average="macro")),
            "test_acc": float(accuracy_score(yte, p)),
            "confusion": confusion_matrix(yte, p, labels=CLASSES).tolist(),
            "best_params": {k: (int(v) if isinstance(v, np.integer) else v) for k, v in gs.best_params_.items()},
        }
        fitted[name] = gs.best_estimator_
        print(name, {k: v for k, v in results[name].items() if k != "confusion"})

    best = max(results, key=lambda n: results[n]["cv_mean"])
    model = fitted[best]
    bundle = {
        "model": model, "model_name": best, "version": "2.0",
        "features": FEATURES_V2, "classes": list(model.classes_),
        "feature_ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES_V2},
        "train_means": {f: float(Xtr[f].mean()) for f in FEATURES_V2},
        "test_macro_f1": results[best]["test_f1"], "test_accuracy": results[best]["test_acc"],
        "cv_macro_f1": results[best]["cv_mean"], "cv_sd": results[best]["cv_sd"],
        "comparison": {n: {k: v for k, v in r.items() if k != "confusion"} for n, r in results.items()},
        "importance": dict(zip(FEATURES_V2, map(float, model.feature_importances_))),
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
    }
    joblib.dump(bundle, out / "gradpredict_model_v2.joblib", compress=3)
    (out / "results_train_v2.json").write_text(json.dumps({"final_model": best, "results": results}, indent=1))
    print("Saved", out / "gradpredict_model_v2.joblib", "| final:", best)


if __name__ == "__main__":
    main()
