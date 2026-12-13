# AgriGest — team project

## Files

| File | Purpose |
| --- | --- |
| `agrigest_data_preparation.py` | Checks input hashes and data quality; exports historical sample flow, descriptives and missingness. |
| `agrigest_eda.py` | Generates class-balance, predictor-distribution and correlation figures before/after augmentation. |
| `agrigest_knn_train.py` | Runs both KNN searches and the majority baseline; saves metrics, predictions, figures and all three fitted estimators. |
| `agrigest_knn_predict.py` | Loads K = 3 and predicts one existing held-out row to demonstrate loading. Run training first. |
| `agrigest_minimal_example.py` | Standalone 33-line example from Section 7; reproduces the restricted K = 3 search. |
| `agrigest_config.py` | Shared predictors, target, relative paths and seed. |
| `agrigest_verify_results.py` | Checks calculated results against the paper and supplied reference CSVs; never substitutes archived outputs. |
| `agrigest_run_all.py` | Runs everything in order and records packages, seed, checksum, runtime and RAM. |
| `data/agrigest_benin_1998_smote.csv` | Exact model input: 570 augmented records, 285 per class; 16 columns, of which 12 are predictors. |
| `data/agrigest_benin_1998_merged.csv` | Historical cache, 899 households; used for historical descriptives/EDA, not model training. |
| `agrigest_requirements.txt` | Reference dependencies for Python 3.12. |
| `agrigest_provenance.json` | Dataset source, date, checksums, settings and reconstruction limits. |
| `reference_results/` | Two supplied CSVs for checking full-range CV and K = 1 predictions; not training inputs. |

## Run

Extract the ZIP and open its folder in VS Code. Create and activate a Python 3.12 virtual environment, then run:

```bash
python -m pip install -r agrigest_requirements.txt
python agrigest_run_all.py
```

To create the environment on macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Results are generated in `outputs/`; no precomputed outputs are required. No live data download is used. Do not submit `.venv` or `__pycache__`. To run only the short example: `python agrigest_minimal_example.py`.

## Sample and models

Research question: **To what extent can financial, productive and socioeconomic characteristics distinguish between smallholder households in Benin that received credit and those that did not?**

The historical observed-outcome sample has 297 households: 285 recipients and 12 non-recipients. Four recipients lack an application response; unknown receipt outcomes are excluded. The supplied augmented cache has 570 records, not 570 independent farmers. The survey and monetary price basis remain 1998.

Target: `target_credit_received`, 1 = receipt, 0 = non-receipt. This includes formal or informal financing; non-receipt is not automatically rejection or poor creditworthiness.

Predictors: household size; head age/education; adult crop workers; cooperative and savings-group membership; owned land; cotton production; crop diversity; log assets, income and road distance. The last three use log(1 + x). Identifiers, village codes and weights are excluded from X.

The stratified 70/30 split gives **399 training / 171 test records**, seed **7**. Five-fold shuffled stratified CV also uses seed 7. `StandardScaler` scales all 12 predictors within training folds. KNN uses Euclidean distance and uniform voting; `GridSearchCV` selects by class-1 F1.

Two separate odd-K searches match the paper: **1–49 selects K = 1**; **3–33 selects K = 3**, retained as the final model. A training-fitted majority baseline uses the same test rows. These are two KNN configurations and a baseline; no Logit/OLS analysis is added. Saved estimators remain fitted on training records only.

## Outputs and expected results

- Data: `agrigest_sample_flow.csv`, `agrigest_historical_descriptive_statistics.csv`, `agrigest_historical_missingness.csv`.
- Search: `agrigest_cv_full_1_49.csv`, `agrigest_cv_restricted_3_33.csv`, `agrigest_k_search_comparison.csv`, `agrigest_validation_curve.png`.
- Final evaluation: `agrigest_classification_report_k3.csv`, `agrigest_performance_summary_k3.csv`/`.json`, `agrigest_confusion_matrix_k3.csv`/`.png`.
- Comparison/predictions: `agrigest_test_model_comparison.csv`, `agrigest_test_predictions_k1.csv`, `agrigest_test_predictions_k3.csv`, `agrigest_train_test_assignment.csv`.
- Saved models: `agrigest_knn_model_k1.joblib`, `agrigest_knn_model_k3.joblib`, `agrigest_majority_baseline.joblib`.
- EDA figures, environment and verification files are also generated in `outputs/`.

| Metric | K = 1 | Retained K = 3 |
| --- | ---: | ---: |
| CV F1 mean | 0.9261 | 0.8816 |
| CV fold SD | 0.0333 | 0.0231 |
| Train–CV gap | 0.0739 | 0.0585 |
| Test accuracy | 95.32% | 88.30% |
| Balanced accuracy | 95.35% | 88.37% |
| Class-1 test F1 | 0.9512 | 0.8684 |
| Confusion matrix | `[[85,0],[8,78]]` | `[[85,0],[20,66]]` |

K = 3 correctly classifies **151/171** records. The majority baseline has **50% balanced accuracy**. K = 3 has lower fold variation but lower CV F1 than K = 1; fold SD is not a confidence interval.

SMOTE preceded splitting, so these are illustrative augmented-data scores, not independent validation. The training code reads complete data; the original imputation/SMOTE-generation and upstream merge scripts were not supplied. Survey weights, strata and village clustering are not incorporated. Future bank-informed variables require new data and validation.

The workflow and short example were executed with installed reference dependencies; a fresh package installation was not tested. Expect roughly 15 seconds and 200 MiB RAM on the preparation machine, not a hardware guarantee. Cached inputs total approximately 458 KB; package installation requires additional downloads. No GPU is needed. Load saved models with matching package versions.

Source: IFPRI and LARES (2004), *Benin: Small Farmer Survey, 1998*, https://doi.org/10.7910/DVN/8HBVFZ . Author-reported download: **17 November 2026**. AGRODEP (https://agrodep.org/node/1229) permits use/modification/distribution with credit; the exact Harvard V3 licence label was not independently retrieved. Checksums identify supplied derived caches.
