"""Load the evaluated K=3 pipeline; do not refit it on the test set."""
import joblib
import pandas as pd
from agrigest_config import FEATURES, ensure_output

def main():
    out = ensure_output()
    model = joblib.load(out / "agrigest_knn_model_k3.joblib")
    # An existing held-out row illustrates loading; it is not a new real farmer.
    data = pd.read_csv(out / "agrigest_test_predictions_k3.csv")
    from agrigest_config import DATA
    original = pd.read_csv(DATA / "agrigest_benin_1998_smote.csv")
    row = original.loc[[int(data.iloc[0]["Dataset_Row_Index"])], FEATURES]
    print("Saved-model loading example; existing held-out record:", int(model.predict(row)[0]))
    print("Neighbour vote shares (not calibrated approval probabilities):", model.predict_proba(row)[0])

if __name__ == "__main__":
    main()
