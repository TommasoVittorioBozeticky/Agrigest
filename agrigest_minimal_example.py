from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

root = Path(__file__).resolve().parent
d = pd.read_csv(root / "data" / "agrigest_benin_1998_smote.csv")
features = [
    "household_size", "head_age_years", "head_education_years",
    "num_crop_workers_adult", "member_agricultural_cooperative",
    "member_rotating_savings_credit_group", "any_owned_land",
    "grows_cotton_any_season", "n_distinct_crop_types_main_season",
    "log1p_reported_asset_value_fcfa", "log1p_reported_household_income_fcfa",
    "log1p_distance_to_passable_road_km",
]
Xtr, Xte, ytr, yte = train_test_split(
    d[features], d["target_credit_received"], test_size=.30,
    random_state=7, stratify=d["target_credit_received"])
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(p=2, weights="uniform"))
folds = StratifiedKFold(5, shuffle=True, random_state=7)
search = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors":
    list(range(3, 34, 2))}, cv=folds, scoring="f1", return_train_score=True)
search.fit(Xtr, ytr)
pred = search.predict(Xte)
print("Restricted-search K:", search.best_params_["kneighborsclassifier__n_neighbors"])
print("CV F1:", search.best_score_)
print("Balanced accuracy:", balanced_accuracy_score(yte, pred), "baseline:", .50)
print("Class-1 F1:", f1_score(yte, pred))
print("Confusion matrix [0,1]:\n", confusion_matrix(yte, pred, labels=[0,1]))
print("Pre-split SMOTE: illustrative classification, not independent validation.")
