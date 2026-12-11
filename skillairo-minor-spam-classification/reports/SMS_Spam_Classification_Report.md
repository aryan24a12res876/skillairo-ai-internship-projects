# SMS Spam Message Classification System — Minor Internship Project Report

**Author:** Aryan Rathour  
**Programme:** Skillairo Training & Internship — October 2026 Batch  
**Domain:** Artificial Intelligence  
**Institution:** Indian Institute of Technology Patna  
**Submitted to:** Skillairo Edutech Pvt. Ltd.

**This Markdown edition is a text-accessible companion to the designed report.** Figure captions and report text are retained; original chart images are not embedded in this text edition. Section 7 below uses the expanded conclusion prepared for the final report.

---

MINOR INTERNSHIP
PROJECT REPORT


SMS SPAM MESSAGE
CLASSIFICATION SYSTEM
Natural Language Processing and Supervised Machine Learning


SUBMITTED BY

ARYAN RATHOUR
B.Sc. (Hons.) - Computer Science and Data Analytics
Indian Institute of Technology Patna
Domain: Artificial Intelligence
Programme: Skillairo Training & Internship - October 2026
Batch

SUBMITTED TO
Skillairo Edutech Pvt. Ltd.
Report date: 10 December 2026

PROJECT SNAPSHOT
A reproducible SMS text-classification workflow using a cleaned SMS corpus,
TF-IDF unigram/bigram features, three supervised classifiers, five-fold stratified
cross-validation, and a final Linear SVM prediction pipeline.


                                                                             Page 1


Abstract
This project develops a machine-learning system to classify short text messages as spam
or legitimate (ham). The work uses the SMS Spam Collection CSV supplied through the
Kaggle dataset page. After retaining the two relevant fields, checking data quality, and
removing exact duplicate label-message pairs, 5,158 unique records remained. Text was
normalised and represented using TF-IDF features with unigrams and bigrams.
Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Classification
were trained and compared. A stratified 80:20 train-test split produced 4,126 training
records and 1,032 test records. Five-fold stratified cross-validation was performed on the
training set. Linear SVM achieved the highest cross-validation F1-score and the strongest
test results: 98.55% accuracy and 93.88% spam-class F1-score. A prediction function and
saved model artifact were also tested. The results are promising for this dataset, while the
small, imbalanced, English-language corpus and remaining false negatives limit
generalisation to new messaging environments.

Executive Summary
The task is a binary text-classification problem. The positive class is spam (label 1); the
negative class is legitimate SMS (label 0). The final classifier is a scikit-learn Pipeline
containing TF-IDF vectorisation followed by LinearSVC.

          98.55%                98.29%                  89.84%                  93.88%
          Test accuracy          Spam precision             Spam recall          Spam F1-score


Project at a Glance
   Item                    Recorded project detail

   Problem                 Classify SMS content as spam or legitimate.

   Dataset after
                           5,158 records: 4,516 ham and 642 spam.
   cleaning

   Features                9,766 TF-IDF features from unigrams and bigrams.

   Training / test split   4,126 training messages / 1,032 test messages; stratified.

   Models compared         Multinomial Naive Bayes, Logistic Regression, Linear SVM.

   Selected classifier     Linear SVM, selected by the highest five-fold CV F1-score.

   Final artifact          final_spam_svm_pipeline.joblib


 MAIN FINDING
 Linear SVM achieved a test accuracy of 98.55%. Its spam recall was 89.84%, meaning
 115 of the 128 spam messages in the test set were detected; 13 spam messages were
 missed.


Keywords: SMS spam detection; NLP; TF-IDF; text classification; Linear SVM; scikit-learn.


                                                                                                 Page 2


1. Introduction
SMS remains a convenient communication channel, but unwanted messages
can include unsolicited promotions, prize claims, subscription offers, and
suspicious links. Manual review is difficult when message volume is high.
Automated text classification can help prioritise messages by identifying
language patterns associated with spam.
This project frames SMS filtering as supervised binary classification. Each
message in the dataset is associated with a known label: ham (legitimate) or
spam. A model is trained on labelled examples and evaluated on messages
held out from model fitting.

1.1 Problem Statement
Given the text content of an SMS, predict whether it belongs to the spam
class or the legitimate ham class. The system should learn from labelled
examples, provide measurable test-set results, and support prediction on a
new message.

1.2 Objectives
  Inspect the supplied SMS dataset and document class distribution and
   data-quality findings.
  Clean and tokenise text, explore stop-word removal, and convert
   messages into numerical features.
  Train and compare Multinomial Naive Bayes, Logistic Regression, and
   Linear SVM.
  Evaluate performance using accuracy, spam precision, spam recall, F1-
   score, and a confusion matrix.
  Build a reusable prediction function and save the selected model pipeline.

1.3 End-to-End Workflow


               Figure 1. Project workflow from dataset inspection to SMS prediction.

1.4 Scope
The delivered prototype performs text-only classification on English SMS messages. It is a
research and educational prototype; it is not connected to a live SMS gateway and does
not automatically block or delete messages.


                                                                                       Page 3


2. Dataset Description and Exploratory Analysis
The uploaded CSV contained 5,572 rows and five columns. The analysis retained only v1
(label) and v2 (message); three additional unnamed columns were not used. Labels were
normalised to lowercase and surrounding whitespace was trimmed.
2.1 Data Quality and Duplicate Handling
   Check                                                Observed result

   Rows in uploaded CSV                                 5,572

   Missing values in required fields                    0

   Empty messages                                       0

   Unexpected labels                                    None; only ham and spam

   Exact duplicate label-message copies removed         414

   Rows remaining after deduplication                   5,158

   Conflicting labels for the same message text         0


The duplicate inspection identified 703 rows that belonged to duplicate groups when all
occurrences were marked. Removing all but one copy of each exact label-message pair
removed 414 additional rows. These are two different counts: 703 group-member rows
versus 414 repeated copies removed.
2.2 Class Distribution
        Class before deduplication                     Count                      Share

        Ham                                            4,825                      86.59%

        Spam                                           747                        13.41%

        Total                                          5,572                      100.00%


After duplicate removal, the working dataset contained 4,516 ham messages (87.55%) and 642 spam messages
(12.45%). The working data is therefore imbalanced, with ham as the majority class.


                                                                                                           Page 4


                  Figure 2. Initial ham and spam counts before duplicate removal (5,572 uploaded rows).

2.3 Message Length
       Class              Count               Mean characters              Median                Maximum

       Ham                4,516               70.42                        52                    910

       Spam               642                 137.59                       148                   224


   Figure 3. Message-length distribution after duplicate removal. The two classes show different
                                   length profiles in this corpus.

2.4 Frequent Term Analysis
The cleaned-text frequency analysis found recurring promotional terms in the spam subset,
including “free” (190), “txt” (131), “ur” (119), “stop” (109), and “text” (107). In the ham
subset, frequent terms included “not” (389), “just” (278), “no” (273), and “ok” (255). Token
counts are descriptive patterns in this dataset, not deterministic rules for classifying every
message.


                Figure 4. Most frequent terms in cleaned ham and spam messages.

                                                                                                           Page 5


3. Text Preprocessing and Feature Extraction
3.1 Text Normalisation
A clean_sms function was applied to each message. The recorded steps were:
  Decode HTML entities using html.unescape.
  Convert text to lowercase.
  Replace detected URLs with a common URL token.
  Remove punctuation and non-alphanumeric symbols while retaining letters, digits, and
   spaces.
  Collapse repeated whitespace and trim leading/trailing spaces.

3.2 Tokenisation and Stop-word Exploration
TreebankWordTokenizer was used to inspect tokenised messages. Stop-word removal
was also explored using scikit-learn English stop words, while the negation terms “no”,
“not”, “nor”, and “never” were preserved. The recorded training pipeline used the
clean_message text directly with TfidfVectorizer; the separate filtered_tokens column was
an exploratory analysis and was not the input to the final model.

3.3 Numerical Feature Representation
Machine-learning classifiers require numeric feature vectors rather than raw strings. Two
vectorisation approaches were implemented and inspected:
   Vectoriser        Configuration                   Train matrix          Test matrix
   CountVectori      Unigrams + bigrams;
                                                     4,126 x 9,766         1,032 x 9,766
   zer               min_df=2
                     Unigrams + bigrams;
   TF-IDF                                            4,126 x 9,766         1,032 x 9,766
                     min_df=2; sublinear_tf=True

The final model pipeline uses TF-IDF vectorisation with the same recorded configuration,
followed by the classifier. The vectoriser is fit on training text and then applied to test text,
avoiding vocabulary fitting on the test set. CountVectorizer represents token counts, while
TF-IDF downweights terms that are common across many documents. The
unigram/bigram setting captures single words and adjacent two-word phrases; min_df=2
excludes terms that occur in fewer than two documents, and sublinear_tf=True applies a
sublinear term-frequency scaling.

3.4 Train-Test Partition
             Subset                Total           Ham               Spam
             Training              4,126           3,612             514
             Testing               1,032           904               128


An 80:20 split was performed with stratify=y and random_state=42. Stratification preserved
the approximate class proportions in the two subsets. Model cross-validation was carried
out on the training subset only.

                                                                                           Page 6


4. Model Development and Evaluation Method
Three supervised classifiers were implemented. Each model was wrapped in a scikit-learn Pipeline
containing TF-IDF vectorisation and the classifier. Five-fold StratifiedKFold cross-validation used shuffling
and random_state=42. After cross-validation, the pipeline was fit on the complete training subset and
evaluated on the held-out test subset.

    Classifier                     Role in experiment                                Recorded configuration

                                   Probabilistic baseline for non-negative
    Multinomial Naive Bayes                                                          MultinomialNB()
                                   text features

    Logistic Regression            Linear discriminative baseline                    max_iter=2000; random_state=42

    Linear SVM                     Margin-based linear text classifier               LinearSVC(random_state=42)


4.1 Evaluation Metrics
    Metric                       Interpretation for this project

    Accuracy                     Share of all test messages classified correctly.

    Spam precision               Of messages predicted as spam, the share that were actually spam.

    Spam recall                  Of actual spam messages, the share detected by the model.

    Spam F1-score                Harmonic mean of spam precision and spam recall.

                                 Mean F1 across five stratified folds on training data; standard deviation indicates fold-
    Cross-validation F1
                                 to-fold variation.


4.2 Model Comparison
                                                                                   Spam
    Model                        CV F1 mean       CV F1 SD       Test accuracy                       Spam recall      Spam F1
                                                                                   precision

    Linear SVM                   93.35%           1.43 pp        98.55%            98.29%            89.84%           93.88%

    Logistic Regression          79.76%           2.41 pp        96.12%            98.89%            69.53%           81.65%

    Multinomial Naive Bayes      79.30%           2.28 pp        96.32%            100.00%           70.31%           82.57%


The standard deviations shown above are the fold-level standard deviations of the five cross-validation F1 scores. “pp” means
percentage points.


                 Figure 5. Recorded five-fold cross-validation F1, test accuracy, and spam F1 comparison.

Model selection: Linear SVM was selected because it achieved the highest mean cross-validation F1 (93.35%), highest
held-out test accuracy (98.55%), and highest spam-class F1-score (93.88%) among the three evaluated classifiers .


                                                                                                                                Page 7


5. Final Linear SVM Results
The selected Linear SVM was evaluated on 1,032 test messages: 904 ham and 128 spam. The class-specific
results from the recorded classification report are summarised below.

        Class / metric                 Precision             Recall                  F1-score             Support

        Ham                            99%                   100%                    99%                  904

        Spam                           98%                   90%                     94%                  128

        Accuracy                       -                     -                       98.55%               1,032

        Macro average                  98%                   95%                     97%                  1,032

        Weighted average               99%                   99%                     99%                  1,032


                   Figure 6. Linear SVM confusion matrix; rows are actual labels and columns are predicted labels.

5.1 Confusion Matrix Interpretation
       Outcome                   Count          Meaning

       True negative             902            Ham correctly predicted as ham.

       False positive            2              Ham incorrectly predicted as spam.

       False negative            13             Spam incorrectly predicted as ham.

       True positive             115            Spam correctly predicted as spam.


The classifier correctly labelled 1,017 of 1,032 test messages. The 13 false negatives are operationally important because they
represent spam messages missed by the classifier. The two false positives show that a small number of legitimate messages
were incorrectly flagged.

5.2 Error Analysis
The notebook reported two false positives and thirteen false negatives. The false-positive examples included short
conversational messages. The false-negative examples included subscription, service, promotional, dating, and transactional-
style messages. This indicates that some spam content resembles ordinary conversation or contains language patterns not
sufficiently captured by the learned features. High precision means most messages flagged as spam were spam in this test set,
while 89.84% recall means some spam remained undetected. A deployment should therefore treat predictions as a filtering
signal rather than a guarantee.


                                                                                                                          Page 8


6. Prediction System and Functional Testing
A Python prediction function was built around the selected pipeline. In the final Colab follow-up, the
incoming SMS was passed through the same clean_sms normalisation function used during
training before prediction. The pipeline returns one of two labels: SPAM MESSAGE or
LEGITIMATE MESSAGE.

6.1 Sample Message Tests
         Sample input type                                 Recorded prediction

         Prize / free reward claim                         SPAM MESSAGE

         College-related personal message                  LEGITIMATE MESSAGE

         Urgent cash reward message                        SPAM MESSAGE

         Personal call-back message                        LEGITIMATE MESSAGE

         Free contest entry message                        SPAM MESSAGE

         Meeting arrangement message                       LEGITIMATE MESSAGE


These six manually selected examples demonstrate the prediction function. They are illustrative functional
checks, not a separate statistically representative test set and not an additional accuracy estimate.

6.2 Model Persistence and Reload Check
The       selected       scikit-learn     pipeline      was          saved      using    joblib     at
Minor_Project_Spam/final_models/final_spam_svm_pipeline.joblib. A subsequent Colab verification loaded
the saved artifact and compared its prediction with the original in-memory model for the same cleaned
sample message. Both returned class label 1, and the equality assertion passed.

6.3 Limitations
  The working dataset contains 5,158 records after duplicate removal and is limited to
   English SMS messages from the supplied corpus.
  The class distribution is imbalanced: 87.55% ham and 12.45% spam after
   deduplication.
  The test evaluation is based on a random stratified holdout from the same source
   corpus; there is no external or time-based validation in this experiment.
  Spam wording changes over time. New scams, obfuscated URLs, multilingual text,
   misspellings, and evolving promotional language may reduce performance.
  The model produces a class label, not a calibrated probability or explanation for an
   individual prediction.
  The joblib pipeline contains the TF-IDF vectoriser and classifier; the text-cleaning helper
   must also be retained and applied consistently at inference time.

6.4 Responsible Use
The prototype should not automatically delete or permanently block messages without user review.
SMS content can contain phone numbers, account details, or other private information; any future
deployment should minimise retention, protect stored messages, and make false-positive
correction possible.


                                                                                                    Page 9


## 7. CONCLUSION

The project successfully demonstrates the design, development, and evaluation of an educational SMS Spam Message Classification System using Natural Language Processing (NLP) and supervised machine learning techniques. The primary objective was to build a system capable of automatically distinguishing between legitimate (ham) and unwanted spam messages by analysing their textual content. The project followed a structured machine learning workflow, covering dataset acquisition, data inspection, data cleaning, exploratory data analysis, text normalisation, feature extraction, model development, performance evaluation, error analysis, prediction, and model persistence.

The SMS Spam Collection dataset was used to develop and evaluate the proposed classification system. Initially, the uploaded dataset contained 5,572 records and five columns. The analysis retained the two relevant columns representing message labels and message text. Data quality checks identified no missing values, empty messages, or unexpected labels in the required fields. A total of 414 additional duplicate copies of exact label-message pairs were removed, resulting in a final working dataset of 5,158 unique records. This dataset consisted of 4,516 legitimate messages (ham) and 642 spam messages. Exploratory Data Analysis was performed to understand the class distribution, message-length patterns, and frequently occurring words in both categories. The analysis showed that spam messages were generally longer than legitimate messages in this particular dataset and contained recurring promotional terms such as “free”, “txt”, “mobile”, and “claim”. These findings helped identify useful textual patterns for the classification task.

Natural Language Processing techniques were applied to transform the raw SMS messages into a consistent representation suitable for machine learning. The text normalisation process included HTML entity handling, conversion to lowercase, URL normalisation, removal of unnecessary punctuation, and whitespace handling. Tokenisation and stop-word removal were also explored as part of the text analysis. CountVectorizer and TF-IDF (Term Frequency–Inverse Document Frequency) were implemented to convert messages into numerical feature vectors. The final classification pipeline used TF-IDF features based on unigrams and bigrams, allowing the models to learn from individual words as well as adjacent word combinations. A stratified 80:20 train-test split was applied, producing 4,126 training messages and 1,032 testing messages while maintaining the approximate class proportions.

Three supervised machine learning algorithms, namely Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine (SVM), were trained and compared. Five-fold stratified cross-validation was performed on the training dataset to assess model performance and consistency. The classifiers were evaluated using accuracy, precision, recall, F1-score, and confusion matrices. Among the three evaluated algorithms, Linear SVM achieved the strongest overall results. It obtained a mean cross-validation F1-score of approximately 93.35% and a held-out test accuracy of 98.55%. Its spam-class precision was 98.29%, recall was 89.84%, and F1-score was 93.88%. These findings indicate that Linear SVM was the most suitable classifier among the models tested under the recorded experimental setup.

The confusion matrix provided a more detailed understanding of the selected model's classification performance. Out of 1,032 test messages, the model correctly classified 902 legitimate messages and 115 spam messages. It incorrectly classified two legitimate messages as spam and failed to identify 13 actual spam messages. Although the model achieved high overall accuracy and spam precision, the remaining false negatives demonstrate that some unwanted messages may still be classified as legitimate. Similarly, false positives may cause ordinary personal communications to be incorrectly flagged. Therefore, the evaluation highlights the importance of considering class-specific precision and recall rather than relying only on overall accuracy.

A functional SMS prediction system was developed using the selected Linear SVM pipeline. The prediction function accepts a new SMS message, applies the same text-cleaning procedure used during model development, and generates a classification result as either “SPAM MESSAGE” or “LEGITIMATE MESSAGE”. Multiple sample messages containing promotional offers, prize notifications, urgent reward claims, and ordinary personal communications were used to demonstrate the prediction functionality. The selected TF-IDF and Linear SVM pipeline was saved using Joblib. A subsequent model reload verification was also performed, in which the original and reloaded models generated the same prediction for the tested input. This confirmed that the saved model artifact could be loaded and reused for subsequent predictions, provided that the same text-cleaning function is also applied.

Despite the encouraging results, the developed system has certain limitations. The working dataset contains a relatively small collection of English-language SMS messages and is not necessarily representative of current messaging environments. The dataset also has an imbalanced class distribution, with legitimate messages forming the majority class. Furthermore, the evaluation was performed using a stratified holdout from the same source dataset, and no independent external or time-based validation was conducted. Spam messages continuously evolve through new promotional strategies, shortened URLs, spelling variations, obfuscated words, and multilingual content. Consequently, a model trained on historical examples may not recognise all previously unseen spam patterns. The reported test accuracy should therefore be interpreted only in the context of the selected dataset and experimental split.

Several improvements can be considered in future development. The system could be evaluated using larger, more recent, and independent SMS datasets to examine its ability to generalise to unseen messages. Additional feature extraction methods, character-level n-grams, alternative text representations, and other classification algorithms could be explored through controlled experiments. Future work could also include threshold analysis, improved handling of class imbalance, systematic examination of misclassified messages, and periodic model retraining to adapt to changing spam patterns. A simple web-based or mobile interface could further improve usability by allowing users to enter messages and view classification results interactively. Any practical implementation should also include user review, privacy protection, and mechanisms to correct false predictions.

In conclusion, the project achieved its main educational objective of developing an end-to-end machine learning prototype for SMS spam detection. It provided practical experience in dataset preparation, exploratory data analysis, natural language processing, feature extraction, supervised classification, model comparison, performance evaluation, error analysis, and model deployment preparation. Linear SVM emerged as the best-performing classifier among the three tested models, achieving 98.55% test accuracy and a 93.88% spam-class F1-score. The successful development of the prediction function and verification of the saved model further demonstrated the practical implementation and reusability of the trained pipeline. Overall, the project establishes a structured foundation for further work in automated text classification and intelligent spam filtering. However, its results remain specific to the recorded dataset and evaluation procedure and should not be considered a guarantee of performance on future or unrelated SMS messages.

8. Reproducibility and Project Artifacts
   Artifact                    Purpose / location

   Spam_Message_Classi Google Colab notebook containing the workflow, code cells, saved
   fication.ipynb      outputs, and recorded evaluation.

   final_spam_svm_pipeli
                               Saved TF-IDF + Linear SVM scikit-learn pipeline.
   ne.joblib

                               spam.csv uploaded from the Kaggle SMS Spam Collection dataset
   Dataset file
                               page.

                               Model comparison table, three classifier confusion matrices, and
   Evaluation evidence
                               error-analysis outputs recorded in the notebook.

                               Python runtime in Google Colab; Pandas 2.2.3, NumPy 2.4.6,
   Environment recorded
                               scikit-learn 1.6.1.


9. References
[1] UCI Machine Learning Repository / Kaggle dataset mirror, “SMS Spam Collection Dataset,”
   https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset (accessed 10 Dec. 2026).
[2] scikit-learn developers, “Text feature extraction,” scikit-learn documentation, https://scikit-
   learn.org/stable/modules/feature_extraction.html#text-feature-extraction.
[3] scikit-learn developers, “TfidfVectorizer,” scikit-learn API documentation, https://scikit-
   learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html.
[4] scikit-learn developers, “Naive Bayes,” “Logistic Regression,” and “Linear Support Vector
   Classification,” scikit-learn documentation, https://scikit-
   learn.org/stable/supervised_learning.html.
[5] scikit-learn developers, “Model evaluation,” scikit-learn documentation, https://scikit-
   learn.org/stable/modules/model_evaluation.html.
[6] NLTK Project, “Natural Language Toolkit Documentation,” https://www.nltk.org/.
[7] pandas development team, “Getting started tutorials,”
   https://pandas.pydata.org/docs/user_guide/10min.html.

Acknowledgement and Academic Integrity Note
The project uses a publicly available labelled SMS dataset and the open-source Python
ecosystem. AI-based assistance was used for selected coding guidance, debugging explanations,
and report drafting. The numerical findings in this report are transcribed from the recorded
notebook outputs and the follow-up prediction-function verification; the student should review the
report and ensure that the submitted notebook and artifacts correspond to the final described
implementation.

 FINAL NOTE
 Reported performance is specific to the recorded split and dataset. It should not be
 interpreted as a guarantee of detection accuracy on future or unrelated SMS traffic.


                                                                                                      Page 11
