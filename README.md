# AgriGest — Agricultural Credit Classification in Benin

## Files

| File | Purpose |
| --- | --- |
| `agrigest_data_preparation.py` | Checks input integrity and exports historical sample flow, descriptive statistics and missingness. |
| `agrigest_eda.py` | Generates class-balance, predictor-distribution and correlation figures before and after augmentation. |
| `agrigest_knn_train.py` | Runs both KNN searches, compares them with a majority-class baseline, and saves metrics, predictions, figures and fitted models. |
| `agrigest_knn_predict.py` | Loads the final K = 3 model and predicts an existing held-out observation to demonstrate loading. Run training first. |
| `agrigest_minimal_example.py` | Standalone 33-line example reproducing the restricted KNN search presented in the paper. |
| `agrigest_config.py` | Defines predictors, target, relative paths and random seed. |
| `agrigest_verify_results.py` | Checks computed results against the supplied reference outputs and the paper. |
| `agrigest_run_all.py` | Runs the complete workflow and records software versions, seed, checksum, runtime and memory usage. |
| `data/agrigest_benin_1998_smote.csv` | Model input: 570 historical and synthetic records, balanced between receipt and non-receipt. |
| `data/agrigest_benin_1998_merged.csv` | Historical household data used for descriptive statistics and exploratory analysis. |
| `agrigest_requirements.txt` | Reference dependency versions for Python 3.12. |
| `agrigest_provenance.json` | Dataset source, download date, checksums, analytical settings and reconstruction limits. |
| `reference_results/` | Original cross-validation results and K = 1 predictions used for verification. |

## Run

Create and activate a Python 3.12 virtual environment, then run from the repository folder:

```bash
python -m pip install -r agrigest_requirements.txt
python agrigest_run_all.py
```

To run only the minimal example:

```bash
python agrigest_minimal_example.py
```

Results are generated in `outputs/`; no precomputed results are required. The workflow uses cached datasets and does not download data during execution. Python and the required packages must be installed in the selected environment. The virtual environment is not included.

## Sample and models

**Research question:** To what extent can financial, productive and socioeconomic characteristics distinguish between smallholder households in Benin that received credit and those that did not?

The historical observed-outcome sample contains **297 households**: 285 credit recipients and 12 non-recipients. Four recipients have an unavailable application response, so these are not 297 confirmed applicants. Unknown receipt outcomes are excluded rather than classified as non-receipt.

The supplied SMOTE-augmented dataset contains **570 records**, with 285 records in each class. These are not 570 independently observed households. The survey and monetary price basis remain **1998**.

Target: `target_credit_received`:

- **1:** recorded credit receipt.
- **0:** recorded non-receipt.

The outcome includes formal and informal financing. Non-receipt does not automatically indicate rejection, default or insufficient repayment capacity.

### Predictors

The classifier uses 12 predictors:

- Household size.
- Household-head age.
- Household-head education.
- Number of adult crop workers.
- Agricultural-cooperative membership.
- Rotating savings and credit-group membership.
- Land ownership.
- Cotton production.
- Crop diversification.
- Log-transformed reported asset value.
- Log-transformed reported household income.
- Log-transformed distance to a passable road.

The three logarithmic predictors use `log(1 + x)`. Household identifiers, village codes and survey weights are excluded from the predictor matrix.

### Model selection

A stratified **70/30 split** produces **399 training records** and **171 test records**. The split and shuffled five-fold stratified cross-validation both use **random seed 7**.

The pipeline combines `StandardScaler` and `KNeighborsClassifier`. All 12 predictors are standardised within each training fold. KNN uses **Euclidean distance** and **uniform neighbour voting**. Selection maximises the mean validation **F1-score for credit recipients, class 1**.

Two separate searches are performed:

- Odd K values from **1 to 49** select **K = 1**.
- Odd K values from **3 to 33** select **K = 3**, retained as the final illustrative model.

Both configurations are compared with a training-fitted **majority-class baseline** on the same test observations. Saved models remain fitted on the training subset; test observations are not subsequently added to training.

## Outputs used in the paper

All generated files are written to `outputs/`.

| Output | File |
| --- | --- |
| Historical sample flow | `agrigest_sample_flow.csv` |
| Historical descriptive statistics | `agrigest_historical_descriptive_statistics.csv` |
| Historical missingness | `agrigest_historical_missingness.csv` |
| Class balance before and after augmentation | `agrigest_class_balance_pre_post.png` |
| Full-range cross-validation | `agrigest_cv_full_1_49.csv` |
| Restricted-range cross-validation | `agrigest_cv_restricted_3_33.csv` |
| Comparison of K search ranges | `agrigest_k_search_comparison.csv` |
| Validation curve | `agrigest_validation_curve.png` |
| Final classification report | `agrigest_classification_report_k3.csv` |
| Final performance summary | `agrigest_performance_summary_k3.csv` and `.json` |
| Final confusion matrix | `agrigest_confusion_matrix_k3.csv` and `.png` |
| Test comparison with baseline | `agrigest_test_model_comparison.csv` |
| Test predictions | `agrigest_test_predictions_k1.csv`, `agrigest_test_predictions_k3.csv` |
| Training/test assignment | `agrigest_train_test_assignment.csv` |
| Saved KNN pipelines | `agrigest_knn_model_k1.joblib`, `agrigest_knn_model_k3.joblib` |
| Saved majority baseline | `agrigest_majority_baseline.joblib` |
| Verification and environment | `agrigest_verification.json`, `agrigest_environment.json` |

Predictor-distribution figures and correlation matrices are also generated.

## Expected results

| Metric | Full-range K = 1 | Retained K = 3 |
| --- | ---: | ---: |
| Mean validation class-1 F1 | 0.9261 | 0.8816 |
| Validation fold standard deviation | 0.0333 | 0.0231 |
| Train–CV gap | 0.0739 | 0.0585 |
| Test accuracy | 95.32% | 88.30% |
| Test balanced accuracy | 95.35% | 88.37% |
| Test class-1 F1 | 0.9512 | 0.8684 |
| Test confusion matrix | `[[85, 0], [8, 78]]` | `[[85, 0], [20, 66]]` |

The retained K = 3 model correctly classifies **151 of 171 records**. The 20 errors are false negatives: recorded recipients predicted as non-recipients.

The majority-class baseline has **50% balanced accuracy**. K = 3 has lower fold variation and a smaller training–validation gap than K = 1, but also lower validation F1. It is not the unrestricted optimum. Fold standard deviation is not a confidence interval.

## Interpretation and limitations

SMOTE was applied **before splitting** the supplied dataset. Related original and generated records may therefore appear across training, validation and test subsets. These results illustrate classification within the augmented dataset; they do not establish predictive performance on independent contemporary farmers.

The training scripts read an already complete augmented dataset. The original upstream merge, median-imputation and SMOTE-generation scripts were not supplied. Reproduction starts from the cached CSV files and does not reconstruct those earlier operations.

Models and evaluation are unweighted and do not account for village clustering or department stratification. Results are not national population estimates, causal effects or validated probabilities of loan approval.

The bank-informed variables proposed in the paper concern future data collection. They are distinct from the 12 predictors used here. AgriGest would need contemporary application records and independent validation before operational use.

## Verification

The complete workflow and minimal example were executed with the reference dependencies, including execution from a newly extracted folder without existing outputs. A fresh dependency installation was not independently tested.

Verification compares calculated outputs with the supplied reference files and paper values. It stops on a mismatch rather than substituting archived results. Execution metadata are saved to help assess differences across environments.

## Source

IFPRI and LARES (2004), *Benin: Small Farmer Survey, 1998*, Harvard Dataverse, Version 3.

https://doi.org/10.7910/DVN/8HBVFZ

Author-reported download date: **17 November 2026**.

The [AGRODEP catalogue](https://agrodep.org/node/1229) permits use, modification and distribution with appropriate credit and citation. The exact Harvard Version 3 licence label was not independently retrieved. Checksums identify the supplied derived CSV files, not the original survey archive.
