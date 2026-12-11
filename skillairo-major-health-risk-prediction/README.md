# Health Risk Prediction System

**Major Internship Project | Artificial Intelligence and Machine Learning | Aryan Rathour**

An educational machine-learning classification prototype using the UCI Cleveland Heart Disease dataset. The notebook demonstrates data inspection, preprocessing, exploratory analysis, model comparison, hyperparameter tuning, evaluation, feature interpretation, and sample prediction.

## Recorded experiment summary

- Dataset: 303 records, 13 input attributes.
- Target mapping: original target 0 -> class 0; original targets 1–4 -> class 1.
- Missing values: 4 in `ca`, 2 in `thal`; no duplicate rows were recorded.
- Stratified split: 242 training records / 61 holdout records.
- Baseline best model: Logistic Regression, 88.52% holdout accuracy and 88.14% positive-class F1.
- Extended comparison: six models using repeated stratified cross-validation.
- Final tuned model: Logistic Regression (`class_weight=balanced`, `C=1`), selected by training-only CV F1.

## Final tuned holdout metrics

| Metric | Result |
|---|---:|
| Accuracy | **86.89%** (53/61) |
| Positive-class precision | 81.25% |
| Positive-class recall | 92.86% |
| Positive-class F1 | 86.67% |
| Specificity | 81.82% |
| ROC-AUC | 0.9665 |

Confusion matrix: TN=27, FP=6, FN=2, TP=26. The same small holdout was reused in the recorded baseline comparison and final evaluation sequence; these metrics are not independent external validation. Tuning improved the selected cross-validation F1 but did not improve every holdout metric.

## Files in this repository

- `notebooks/Health_Risk_Prediction_System.ipynb` — public-release notebook copy; outputs and runtime metadata are cleared.
- `reports/Health_Risk_Prediction_Report.md` — text-accessible report companion.
- `results/` — baseline, repeated-CV, tuning, feature-importance and final metric CSVs.
- `models/README.md` — status of the final binary model export.
- `requirements.txt` — Python dependencies.

The designed PDF report, chart image files, and binary Joblib model are not currently included in this GitHub repository. Run the notebook's final save cell in Colab to generate `final_heart_pipeline.joblib`.

## Run

1. Open the notebook in Google Colab or Jupyter.
2. Run cells from top to bottom.
3. The notebook loads the processed Cleveland dataset from the UCI repository.
4. Run the final save cell to export the tuned pipeline and evaluation CSVs.

## Responsible use

This is a small-sample educational classification prototype, not a clinical risk assessment or medical diagnostic tool. Do not use its output for screening, diagnosis, treatment, triage, or reassurance. The dataset is historical, the holdout contains only 61 records, and no external clinical validation was conducted.
