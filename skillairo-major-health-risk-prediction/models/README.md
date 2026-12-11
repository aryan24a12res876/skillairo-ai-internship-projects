# Major Project — Model Artifact

## Published final model

The final preprocessing-and-classification pipeline is included in this folder:

`final_heart_pipeline.joblib`

The serialized artifact is 4,954 bytes. Its metadata identifies:

- Estimator: Logistic Regression
- Class weighting: `balanced`
- Regularization parameter: `C=1` (default Logistic Regression value)
- Recorded scikit-learn version: `1.6.1`

These settings are consistent with the selected final tuned model described in the project README, notebook, report, and `results/final_tuned_metrics.csv`.

## Loading and compatibility

Install the project dependencies from the Major project's `requirements.txt`, which pins scikit-learn to 1.6.1. Then load the artifact with Joblib:

```python
import joblib

model = joblib.load("models/final_heart_pipeline.joblib")
```

The available inspection runtime used scikit-learn 1.8.0, whereas the artifact metadata identifies version 1.6.1. Loading was not successfully verified in that different runtime. Re-test in the pinned environment before relying on the artifact. Joblib uses Python pickle serialization; only load model files from trusted sources.

## Regenerating the artifact

The Major project notebook contains the final training and export workflow. Run the notebook from top to bottom, then run its final save cell to generate:

`Major_Project_Heart/final_models/final_heart_pipeline.joblib`

The generated file can be copied into this repository folder when a new model version is intentionally released.

## Related files

- [Major project notebook](../notebooks/Health_Risk_Prediction_System.ipynb)
- [Major project README](../README.md)
- [Final tuned metrics](../results/final_tuned_metrics.csv)
- [Major project report](../reports/Health_Risk_Prediction_Report.md)

## Intended use

This model is provided for educational and reproducibility purposes only. It is not a clinically validated medical device and must not be used for diagnosis, screening, triage, treatment, or medical decision-making.
