# Health Risk Prediction System

**Major Internship Project | Artificial Intelligence and Machine Learning | Aryan Rathour**

An educational machine-learning classification prototype using the UCI Cleveland Heart Disease dataset. The notebook demonstrates data inspection, preprocessing, exploratory analysis, model comparison, hyperparameter tuning, evaluation, feature interpretation, and sample prediction.

## Recorded experiment summary

- Dataset: 303 records and 13 input attributes.
- Target mapping: original target 0 → class 0; original targets 1–4 → class 1.
- Missing values: 4 in `ca` and 2 in `thal`; no duplicate rows were recorded.
- Stratified split: 242 training records and 61 holdout records.
- Baseline best model: Logistic Regression, 88.52% holdout accuracy and 88.14% positive-class F1.
- Extended comparison: six models evaluated using repeated stratified five-fold cross-validation (three repeats).
- Final tuned model: Logistic Regression (`class_weight=balanced`, `C=1`), selected using training-only cross-validation F1.

## Final tuned holdout metrics

| Metric | Result |
|---|---:|
| Accuracy | **86.89%** (53/61) |
| Positive-class precision | 81.25% |
| Positive-class recall | 92.86% |
| Positive-class F1 | 86.67% |
| Specificity | 81.82% |
| ROC-AUC | 0.9665 |

Confusion matrix: TN=27, FP=6, FN=2, TP=26.

The same small holdout was reused in the recorded baseline comparison and final evaluation sequence; these metrics are not independent external validation. Tuning improved the selected cross-validation F1 but did not improve every holdout metric.

## Files in this repository

- `notebooks/Health_Risk_Prediction_System.ipynb` — notebook source; outputs and runtime metadata are cleared.
- `reports/Health_Risk_Prediction_Report.md` — text-accessible project report.
- `results/` — baseline, repeated-CV, tuning, feature-importance, and final metric CSV files.
- `models/final_heart_pipeline.joblib` — uploaded final preprocessing-and-classification pipeline.
- `models/README.md` — model artifact details and compatibility notes.
- `requirements.txt` — Python dependencies, including scikit-learn pinned to 1.6.1.

## Model artifact

The final Joblib pipeline is published at:

[`models/final_heart_pipeline.joblib`](models/final_heart_pipeline.joblib)

The artifact metadata identifies scikit-learn 1.6.1 and a Logistic Regression classifier with balanced class weights, consistent with the selected final model described in this report. The available verification runtime used scikit-learn 1.8.0, so loading the serialized file was not successfully verified in that different runtime. Use the pinned dependency version in `requirements.txt` and load only trusted Joblib files. A successful upload does not by itself prove that an artifact will load in every environment.

## Run the notebook

1. Open `notebooks/Health_Risk_Prediction_System.ipynb` in Google Colab or Jupyter.
2. Install dependencies from `requirements.txt`.
3. Run the notebook cells from top to bottom.
4. The notebook downloads the processed Cleveland dataset from the UCI repository.
5. Run the final model-save cell to regenerate the pipeline and final evaluation outputs.

## Responsible use and limitations

This is a small-sample educational classification prototype, not a clinical risk assessment or medical diagnostic tool. Do not use its output for screening, diagnosis, treatment, triage, or reassurance. The dataset is historical, the holdout contains only 61 records, and no independent external clinical validation was conducted.

The designed PDF report and chart image files are not included in this repository; the Markdown report is the published text edition.
