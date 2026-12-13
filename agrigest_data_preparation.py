"""Audit the supplied caches; do not regenerate undocumented SMOTE records."""
import hashlib
import json
import numpy as np
import pandas as pd
from agrigest_config import ROOT, DATA, TARGET, FEATURES, ensure_output

def main():
    out = ensure_output()
    provenance = json.loads((ROOT / "agrigest_provenance.json").read_text())
    for item in provenance["cached_files"]:
        path = ROOT / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path
    merged = pd.read_csv(DATA / "agrigest_benin_1998_merged.csv")
    known = merged["credit_received_h05"].isin([0, 1])
    historical = merged.loc[known].copy()
    historical[TARGET] = historical["credit_received_h05"].astype(int)
    for original, transformed in [
        ("asset_value_fcfa_known", "log1p_reported_asset_value_fcfa"),
        ("annual_household_income_fcfa_reported", "log1p_reported_household_income_fcfa"),
        ("distance_to_passable_road_km_b10", "log1p_distance_to_passable_road_km")]:
        values = pd.to_numeric(historical[original], errors="coerce")
        historical[transformed] = np.log1p(values.clip(lower=0))
    augmented = pd.read_csv(DATA / "agrigest_benin_1998_smote.csv")
    assert len(historical) == 297 and historical["household_id"].is_unique
    assert len(augmented) == 570
    assert augmented[TARGET].value_counts().to_dict() == {0: 285, 1: 285}
    assert np.isfinite(augmented[FEATURES].to_numpy(dtype=float)).all()
    summary = historical[FEATURES].describe().T
    summary["missing_count"] = historical[FEATURES].isna().sum()
    summary["median"] = historical[FEATURES].median()
    summary.to_csv(out / "agrigest_historical_descriptive_statistics.csv", index_label="predictor")
    missing = historical[FEATURES].isna().sum().rename("missing_count")
    missing.to_csv(out / "agrigest_historical_missingness.csv", index_label="predictor")
    flow = pd.DataFrame([
        ["Supplied merged households", len(merged)],
        ["Excluded: unknown receipt", int((~known).sum())],
        ["Historical receipt observed", len(historical)],
        ["Historical non-recipients", int(historical[TARGET].eq(0).sum())],
        ["Historical recipients", int(historical[TARGET].eq(1).sum())],
        ["Recipient with unknown application response", int(historical["credit_applied_h01"].isna().sum())],
        ["At least one missing predictor", int(historical[FEATURES].isna().any(axis=1).sum())],
        ["Additional records in augmented file", len(augmented)-len(historical)],
        ["Augmented file", len(augmented)],
    ], columns=["stage", "records"])
    flow.to_csv(out / "agrigest_sample_flow.csv", index=False)
    historical[["household_id", "survey_village_code", "survey_village_weight_wgt1",
                "credit_applied_h01"] + FEATURES + [TARGET]].to_csv(
        out / "agrigest_historical_extract.csv", index=False)
    print("Data audit passed: 297 historical / 570 augmented records; caches verified.")
    print("No median imputation or SMOTE generation is performed by this audit.")

if __name__ == "__main__":
    main()
