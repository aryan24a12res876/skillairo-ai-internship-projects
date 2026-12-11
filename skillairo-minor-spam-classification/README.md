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

The metrics apply only to the recorded stratified split of the selected corpus.

## Files in this repository

- `notebooks/Spam_Message_Classification.ipynb` — public-release notebook copy; code and markdown are preserved, execution outputs are cleared.
- `reports/SMS_Spam_Classification_Report.md` — text-accessible report companion, including the expanded conclusion.
- `results/model_comparison.csv` and `results/confusion_matrix.csv` — recorded metrics.
- `requirements.txt` — Python dependencies.

The designed PDF report, PNG figures, original dataset CSV, and binary `.joblib` model are not currently included in this GitHub repository. The notebook's final cells demonstrate saving and reloading the model in Colab.

## Run in Google Colab

1. Open the notebook in Google Colab.
2. Run the cells from top to bottom.
3. When Step 2 prompts for a file, upload the SMS Spam Collection CSV from the [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).
4. The notebook cleans the selected fields, removes exact duplicate label-message pairs, trains and compares three classifiers, and saves the final pipeline.

## Environment

The recorded notebook environment used Python with pandas 2.2.3, NumPy 2.4.6, and scikit-learn 1.6.1. See `requirements.txt`.

## Limitations

The corpus is relatively small, English-language, and imbalanced (ham is the majority class). There is no independent external or time-based validation. False negatives remain in the holdout. The text-cleaning helper `clean_sms()` must be applied consistently before passing new messages to the saved TF-IDF + Linear SVM pipeline.

This project is an educational prototype, not a guarantee of real-world spam detection performance.
