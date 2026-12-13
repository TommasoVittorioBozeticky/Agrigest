"""Compare computed outputs with archived outputs and paper values; never replace them."""
import json
import numpy as np
import pandas as pd
from agrigest_config import ROOT, OUTPUT, ensure_output

def main():
    out = ensure_output()
    expected = pd.read_csv(ROOT / "reference_results" / "agrigest_original_cross_validation_k1_49.csv")
    actual = pd.read_csv(out / "agrigest_cv_full_1_49.csv")
    for key in ["mean_train_score", "std_train_score", "mean_test_score", "std_test_score"]:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-12)
    old = pd.read_csv(ROOT / "reference_results" / "agrigest_original_predictions_k1.csv")
    new = pd.read_csv(out / "agrigest_test_predictions_k1.csv")
    assert old[["Dataset_Row_Index", "Actual", "Predicted"]].equals(new)
    summary = json.loads((out / "agrigest_performance_summary_k3.json").read_text())
    assert summary["selected_k"] == 3 and summary["full_search_best_k"] == 1
    assert summary["confusion_matrix"] == [[85,0],[20,66]]
    np.testing.assert_allclose(summary["balanced_accuracy"], .8837209302325582)
    np.testing.assert_allclose(summary["cv_f1_mean"], .8815615615615616)
    np.testing.assert_allclose(summary["cv_f1_fold_sd"], .023061020113394094)
    assert summary["correct_predictions"] == 151
    checks = {"full_cv_matches_supplied_csv": True,
        "k1_predictions_match_supplied_rows": True,
        "k3_metrics_match_paper": True,
        "scope": "Reproduces fitting from supplied augmented cache, not its upstream generation"}
    (out / "agrigest_verification.json").write_text(json.dumps(checks, indent=2))
    print("Verification passed: full CV, original K=1 rows, and retained K=3 paper results.")

if __name__ == "__main__":
    main()
