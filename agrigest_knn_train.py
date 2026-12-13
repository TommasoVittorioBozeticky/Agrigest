"""Reproduce the two paper searches; retain the restricted-search K=3."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from agrigest_config import DATA, FEATURES, SEED, TARGET, ensure_output

def metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "class1_f1": f1_score(y, pred, zero_division=0),
            "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}

def main():
    out = ensure_output()
    d = pd.read_csv(DATA / "agrigest_benin_1998_smote.csv")
    X, y = d[FEATURES], d[TARGET]
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("The supplied augmented predictors must be finite and complete.")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier(
        metric="minkowski", p=2, weights="uniform"))
    searches = {}
    for name, values in [("full_1_49", range(1, 50, 2)),
                         ("restricted_3_33", range(3, 34, 2))]:
        search = GridSearchCV(pipeline,
            {"kneighborsclassifier__n_neighbors": list(values)}, cv=folds,
            scoring="f1", return_train_score=True, n_jobs=1)
        search.fit(Xtr, ytr)
        searches[name] = search
        pd.DataFrame(search.cv_results_).to_csv(
            out / f"agrigest_cv_{name}.csv", index=False)
    comparison = []
    for name, search in searches.items():
        i = search.best_index_
        train = search.cv_results_["mean_train_score"][i]
        valid = search.cv_results_["mean_test_score"][i]
        comparison.append({"search_range": name,
            "best_k": search.best_params_["kneighborsclassifier__n_neighbors"],
            "training_f1_mean": train, "cv_f1_mean": valid,
            "cv_f1_fold_sd": search.cv_results_["std_test_score"][i],
            "train_cv_gap": train-valid})
    pd.DataFrame(comparison).to_csv(out / "agrigest_k_search_comparison.csv", index=False)
    final = searches["restricted_3_33"].best_estimator_
    pred = final.predict(Xte)
    full_pred = searches["full_1_49"].predict(Xte)
    baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    baseline_pred = baseline.predict(Xte)
    rows = [{"model": label, **metrics(yte, yp)} for label, yp in [
        ("Majority-class baseline", baseline_pred),
        ("Full-search K=1 comparator", full_pred), ("Retained K=3", pred)]]
    pd.DataFrame(rows).to_csv(out / "agrigest_test_model_comparison.csv", index=False)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["Actual 0", "Actual 1"],
                 columns=["Predicted 0", "Predicted 1"]).to_csv(
                     out / "agrigest_confusion_matrix_k3.csv")
    report = classification_report(yte, pred, labels=[0,1], output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "agrigest_classification_report_k3.csv")
    predictions = pd.DataFrame({"Dataset_Row_Index": Xte.index,
        "Actual": yte.to_numpy(), "Predicted": pred,
        "Correct_Classification": pred == yte.to_numpy(),
        "Neighbour_vote_share_class1": final.predict_proba(Xte)[:, 1]})
    predictions.to_csv(out / "agrigest_test_predictions_k3.csv", index=False)
    pd.DataFrame({"Dataset_Row_Index": Xte.index, "Actual": yte.to_numpy(),
                  "Predicted": full_pred}).to_csv(
                      out / "agrigest_test_predictions_k1.csv", index=False)
    pd.DataFrame({"Dataset_Row_Index": d.index,
        "partition": np.where(d.index.isin(Xtr.index), "TRAIN", "TEST")}).to_csv(
            out / "agrigest_train_test_assignment.csv", index=False)
    retained = comparison[1]
    summary = {"total_records": len(d), "predictors": len(FEATURES),
        "training_records": len(Xtr), "test_records": len(Xte),
        "selected_k": int(final.steps[-1][1].n_neighbors),
        "full_search_best_k": int(searches["full_1_49"].best_params_["kneighborsclassifier__n_neighbors"]),
        **retained, **metrics(yte, pred),
        "final_training_f1": f1_score(ytr, final.predict(Xtr)),
        "correct_predictions": int((pred == yte).sum()),
        "incorrect_predictions": int((pred != yte).sum()),
        "confusion_matrix": cm.tolist(), "seed": SEED,
        "test_scope": "Hold-out from pre-existing SMOTE-augmented data; not independent farmers"}
    (out / "agrigest_performance_summary_k3.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"Metric": [k for k,v in summary.items() if not isinstance(v,list)],
        "Value": [v for v in summary.values() if not isinstance(v,list)]}).to_csv(
            out / "agrigest_performance_summary_k3.csv", index=False)
    joblib.dump(final, out / "agrigest_knn_model_k3.joblib")
    joblib.dump(searches["full_1_49"].best_estimator_, out / "agrigest_knn_model_k1.joblib")
    joblib.dump(baseline, out / "agrigest_majority_baseline.joblib")
    full = searches["full_1_49"].cv_results_
    ks = full["param_kneighborsclassifier__n_neighbors"].astype(int)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ks, full["mean_train_score"], "--", label="Training F1")
    ax.plot(ks, full["mean_test_score"], "o-", label="Five-fold validation F1")
    ax.axvline(1, color="grey", linestyle=":", label="Full-range best: K=1")
    ax.axvline(3, color="red", linestyle=":", label="Retained restricted-range best: K=3")
    ax.set(xlabel="Number of neighbours (K)", ylabel="Class-1 F1",
           title="K=1 has higher CV F1; retained K=3 uses three neighbours")
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out / "agrigest_validation_curve.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Non-receipt (0)", "Receipt (1)"]).plot(
        ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title("K=3 classifies 151/171 records and misses 20 recipients")
    fig.tight_layout(); fig.savefig(out / "agrigest_confusion_matrix_k3.png", dpi=200)
    plt.close(fig)
    print("Retained K:", summary["selected_k"], "Confusion matrix:", cm.tolist())
    print("Balanced accuracy:", summary["balanced_accuracy"], "versus baseline 0.50")
    print("These are augmented-data scores, not independent predictive validity.")

if __name__ == "__main__":
    main()
