# SMS Spam Message Classification System

**Minor Internship Project | Artificial Intelligence | Aryan Rathour**

An educational NLP and supervised machine-learning workflow for classifying SMS messages as **spam** or **legitimate (ham)**.

## Recorded results

| Metric | Linear SVM result |
|---|---:|
| Test accuracy | **98.55%** |
| Spam precision | 98.29% |
| Spam recall | 89.84% |
| Spam F1-score | 93.88% |
| Five-fold CV F1 mean | 93.35% |

Test confusion matrix (rows = actual class; columns = predicted class):

| Actual | Predicted ham | Predicted spam |
|---|---:|---:|
| Ham | 902 | 2 |
| Spam | 13 | 115 |

These results apply to the recorded stratified split of the supplied dataset. They are not a guarantee of performance on future SMS traffic.

## Repository contents

- `notebooks/Spam_Message_Classification.ipynb` - Colab/Jupyter notebook. Public-release copy has outputs cleared to avoid publishing raw SMS examples; run cells from top to bottom.
- `reports/Minor_Project_Report.pdf` - Updated project report with expanded conclusion.
- `models/final_spam_svm_pipeline.joblib` - Saved TF-IDF + Linear SVM pipeline.
- `results/` - Recorded model comparison and confusion matrix.
- `assets/figures/` - Report figures and model evaluation plots.

## Run in Google Colab

1. Open the notebook in Google Colab.
2. Run cells from top to bottom.
3. When Step 2 asks for a file, upload the `spam.csv` file obtained from the [SMS Spam Collection Kaggle dataset page](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). The dataset is not redistributed here.
4. The final cells save the model before performing the reload verification.

## Environment

Python 3, pandas, NumPy, matplotlib, seaborn, NLTK, scikit-learn, and joblib. The recorded notebook environment used scikit-learn 1.6.1; use a compatible version when loading the `.joblib` artifact.

## Important notes

- The text-cleaning helper `clean_sms()` must be applied before calling the saved pipeline at inference time.
- The dataset is English-language and class-imbalanced (ham is the majority class).
- The prototype is for educational use; it should not automatically delete or permanently block messages without user review.
