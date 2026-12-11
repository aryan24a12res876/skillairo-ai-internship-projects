# Health Risk Prediction System

**Major Internship Project | Artificial Intelligence and Machine Learning | Aryan Rathour**

An educational machine-learning classification prototype using the UCI Cleveland Heart Disease dataset. It demonstrates data inspection, preprocessing, exploratory analysis, model comparison, hyperparameter tuning, evaluation, feature interpretation, and a sample prediction pipeline.

## Recorded experiment summary

- Dataset: 303 records, 13 input attributes.
- Target mapping: original target 0 -> class 0; original targets 1-4 -> class 1.
- Missing values: 4 in `ca`, 2 in `thal`; no duplicate rows recorded.
- Stratified split: 242 training records / 61 holdout records.
- Baseline best model: Logistic Regression, 88.52% holdout accuracy and 88.14% positive-class F1.
- Extended comparison: six models using repeated stratified cross-validation.
- Tuned final model: Logistic Regression (`class_weight=balanced`, `C=1`), selected by training-only CV F1.

## Final tuned holdout metrics

| Metric | Result |
|---|---:|
| Accuracy | **86.89%** (53/61) |
| Positive-class precision | 81.25% |
| Positive-class recall | 92.86% |
| Positive-class F1 | 86.67% |
| Specificity | 81.82% |
| ROC-AUC | 0.9665 |

Confusion matrix: TN=27, FP=6, FN=2, TP=26. The baseline and tuned holdout results are both retained in the report; tuning improved cross-validation selection score but did not improve every holdout metric. The 61-record holdout is small, and it was reused in the recorded development sequence; these metrics should not be treated as independent external validation.

## Repository contents

- `notebooks/Health_Risk_Prediction_System.ipynb` - Colab/Jupyter notebook. Outputs were cleared in the public-release copy; execute the notebook from top to bottom.
- `reports/Health_Risk_Prediction_Report.pdf` - Project report.
- `results/` - baseline, repeated-CV, tuning and final holdout CSVs.
- `assets/figures/` - EDA and final evaluation plots.
- `models/README.md` - explains the missing final model export.

## Run

1. Open the notebook in Google Colab or Jupyter.
2. Run cells from top to bottom.
3. The notebook loads the UCI Cleveland dataset from the UCI repository URL.
4. Run the final save cell to generate `final_heart_pipeline.joblib`.

## Responsible use

This is an educational prototype, not a medical diagnostic or screening tool. Its outputs must not be used for diagnosis, treatment, triage, or reassurance. The dataset is small and historical; no prospective or external clinical validation was conducted.
