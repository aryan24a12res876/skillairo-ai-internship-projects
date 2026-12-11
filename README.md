# SkillAiro AI Internship Projects

**Author:** Aryan Rathour  
**Domain:** Artificial Intelligence and Machine Learning  
**Programme:** SkillAiro Training & Internship — October 2026 Batch  
**Academic affiliation:** Indian Institute of Technology Patna

This public repository contains two educational machine-learning projects developed using Python and Google Colab.

## Projects

### 1. SMS Spam Message Classification — Minor Project

- [Project README](skillairo-minor-spam-classification/README.md)
- [Jupyter notebook](skillairo-minor-spam-classification/notebooks/Spam_Message_Classification.ipynb)
- [Project report (Markdown)](skillairo-minor-spam-classification/reports/SMS_Spam_Classification_Report.md)
- [Model comparison results](skillairo-minor-spam-classification/results/model_comparison.csv)
- [Confusion matrix](skillairo-minor-spam-classification/results/confusion_matrix.csv)

**Selected model:** Linear SVM  
**Recorded test results:** 98.55% accuracy, 98.29% spam precision, 89.84% spam recall, and 93.88% spam F1-score.

### 2. Health Risk Prediction System — Major Project

- [Project README](skillairo-major-health-risk-prediction/README.md)
- [Jupyter notebook](skillairo-major-health-risk-prediction/notebooks/Health_Risk_Prediction_System.ipynb)
- [Project report (Markdown)](skillairo-major-health-risk-prediction/reports/Health_Risk_Prediction_Report.md)
- [Baseline model comparison](skillairo-major-health-risk-prediction/results/baseline_model_comparison.csv)
- [Repeated cross-validation comparison](skillairo-major-health-risk-prediction/results/advanced_model_comparison.csv)
- [Final tuned metrics](skillairo-major-health-risk-prediction/results/final_tuned_metrics.csv)
- [Final model artifact](skillairo-major-health-risk-prediction/models/final_heart_pipeline.joblib)

**Selected model:** Logistic Regression (`class_weight=balanced`, `C=1`)  
**Recorded holdout results:** 86.89% accuracy, 81.25% precision, 92.86% recall, 86.67% F1-score, and 0.9665 ROC-AUC.

## Repository contents and availability

- Both notebooks are published with code and Markdown explanations. Notebook execution outputs and runtime metadata were cleared from the public copies; run cells from top to bottom to reproduce the workflows.
- Both reports are available as Markdown files in their respective `reports/` folders.
- The Major project's final Joblib pipeline is included in `skillairo-major-health-risk-prediction/models/`.
- The Minor project's binary Joblib model is not included in this repository. The Minor notebook contains the model training, saving, and reload-verification workflow.
- Designed PDF reports, chart image files (PNG), and original dataset files are not included in this repository. Submit the designed PDF reports separately wherever a PDF is requested.
- The Minor notebook requires the SMS Spam Collection CSV to be uploaded in Colab. The Major notebook downloads the processed Cleveland dataset from the UCI repository.

## Reproducibility and interpretation

Recorded metrics apply to the documented datasets and evaluation splits; they do not guarantee performance on new data. See each project report for methodology, limitations, and detailed results.

The Major Project is a small-sample educational classification prototype, not a medical diagnostic, screening, triage, or treatment tool. Do not use its output for clinical decisions.

## Attribution

These are student projects prepared in the context of the SkillAiro Training & Internship programme. Institutional names identify academic affiliation or programme context only. Neither project is represented as endorsed by SkillAiro, IIT Ranchi, IIM Ranchi, IIT Patna, or any other institution.
