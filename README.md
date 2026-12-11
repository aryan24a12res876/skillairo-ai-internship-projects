# SkillAiro AI Internship Projects

**Author:** Aryan Rathour  
**Domain:** Artificial Intelligence and Machine Learning  
**Programme:** SkillAiro Training & Internship — October 2026 Batch  
**Institution:** Indian Institute of Technology Patna

This public repository contains two educational machine-learning projects developed using Google Colab and Python.

## Projects

### 1. SMS Spam Message Classification
- Notebook: [Spam_Message_Classification.ipynb](skillairo-minor-spam-classification/notebooks/Spam_Message_Classification.ipynb)
- Report (Markdown companion): [SMS_Spam_Classification_Report.md](skillairo-minor-spam-classification/reports/SMS_Spam_Classification_Report.md)
- Results: [model comparison](skillairo-minor-spam-classification/results/model_comparison.csv) · [confusion matrix](skillairo-minor-spam-classification/results/confusion_matrix.csv)
- Best recorded model: Linear SVM
- Test accuracy: 98.55%; spam precision: 98.29%; recall: 89.84%; F1: 93.88%.

### 2. Health Risk Prediction System
- Notebook: [Health_Risk_Prediction_System.ipynb](skillairo-major-health-risk-prediction/notebooks/Health_Risk_Prediction_System.ipynb)
- Report (Markdown companion): [Health_Risk_Prediction_Report.md](skillairo-major-health-risk-prediction/reports/Health_Risk_Prediction_Report.md)
- Results: [baseline comparison](skillairo-major-health-risk-prediction/results/baseline_model_comparison.csv) · [repeated CV comparison](skillairo-major-health-risk-prediction/results/advanced_model_comparison.csv) · [final metrics](skillairo-major-health-risk-prediction/results/final_tuned_metrics.csv)
- Final tuned model: Logistic Regression
- Test accuracy: 86.89%; precision: 81.25%; recall: 92.86%; F1: 86.67%; ROC-AUC: 0.9665.

## Public release notes

- Notebook outputs and runtime metadata were cleared from the public copies. Run notebooks from top to bottom to reproduce the workflow.
- Report text is provided as Markdown companions. Designed PDF files, figure image files, and binary Joblib model exports are **not included in this repository at present**.
- The Minor notebook requires the SMS Spam Collection CSV to be uploaded in Colab. The Major notebook downloads the UCI Cleveland processed dataset from the UCI repository.
- The recorded results are specific to the documented dataset and split. They do not guarantee future performance.

## Responsible use

The Major Project is an educational classification prototype only. It is not a medical diagnostic, screening, triage, or treatment tool. Neither project is endorsed by SkillAiro, IIT Ranchi, IIM Ranchi, IIT Patna, or any other institution; institutional names identify the student's academic affiliation or the programme context only.
