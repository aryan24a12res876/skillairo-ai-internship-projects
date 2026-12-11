# Health Risk Prediction System — Major Internship Project Report

**Author:** Aryan Rathour  
**Programme:** Skillairo Training & Internship — October 2026 Batch  
**Domain:** Artificial Intelligence and Machine Learning  
**Institution:** Indian Institute of Technology Patna  
**Report date:** 11 December 2026

> Educational machine-learning classification prototype using the UCI Cleveland Heart Disease dataset. This is not a clinical diagnostic, screening, triage, or treatment tool.

**This Markdown edition is a text-accessible companion to the designed report.** Figure captions and report text are retained; original chart images are referenced by captions but are not embedded in this text edition.

---

MAJOR INTERNSHIP
PROJECT REPORT

HEALTH RISK
PREDICTION SYSTEM
An educational machine-learning classification prototype using the UCI Cleveland
Heart Disease dataset


                     Figure 1. End-to-end project workflow represented in the submitted notebook.


SUBMITTED BY

ARYAN RATHOUR
B.Sc. (Hons.) - Computer Science and Data Analytics
Indian Institute of Technology Patna
Domain: Artificial Intelligence and Machine Learning
Programme: Skillairo Training & Internship - October 2026 Batch

SUBMITTED TO
Skillairo Edutech Pvt. Ltd.
Report date: 11 December 2026

INTERPRETATION BOUNDARY
This is a small-sample educational classification exercise. Its output is a dataset-label prediction, not an
individual clinical risk assessment, medical diagnosis, or treatment recommendation.


Abstract
This project develops an educational machine-learning classification prototype using the Cleveland
subset of the UCI Heart Disease dataset. The dataset contains 303 records with 13 input features and
an original target coded from 0 to 4. For the project, target 0 was mapped to class 0 (no disease-
associated indicator) and targets 1-4 were mapped to class 1 (disease-associated indicator). Initial
quality checks identified six missing feature values (four in ca and two in thal) and no exact duplicate
rows. A stratified 80:20 split produced 242 training records and 61 test records. Preprocessing was
implemented as a scikit-learn pipeline: median imputation and standardisation for numerical fields, and
most-frequent imputation and one-hot encoding for categorical fields. Logistic Regression, Decision
Tree, and Random Forest were first compared using five-fold stratified cross-validation. Three additional
algorithms (RBF SVM, Extra Trees, and K-Nearest Neighbors) were subsequently evaluated using
repeated stratified five-fold cross-validation with three repeats. Hyperparameter search was performed
on the training subset. The final selected tuned model was class-weight-balanced Logistic Regression
with C=1. On the recorded 61-record holdout, it achieved 86.89% accuracy, 81.25% precision, 92.86%
recall, 86.67% F1-score, 81.82% specificity, and 0.9665 ROC-AUC. The results are exploratory and are
not evidence of clinical validity or suitability for diagnosis.
Executive Summary
The notebook selection process prioritised cross-validation F1-score. Logistic Regression ranked first
among the baseline models and also achieved the highest tuned cross-validation F1 among the three
models passed to RandomizedSearchCV. The final tuned model retained a high positive-class recall on
the holdout, while its accuracy and F1 were lower than the earlier untuned baseline result. Both results
are reported transparently rather than presenting tuning as an improvement on every metric.
  Final tuned test
                             Recall                     F1-score                      ROC-AUC
  accuracy
  86.89%                     92.86%                     86.67%                        0.9665


Project at a Glance
Item                                                Recorded project detail
                                                    UCI Cleveland Heart Disease, 303 records; 13 predictors +
Dataset
                                                    target
                                                    164 class-0 records (54.13%); 139 class-1 records
Binary target
                                                    (45.87%)
Missing values                                      4 in ca; 2 in thal; handled inside preprocessing pipelines
Train / test                                        242 training records / 61 holdout records; stratified
                                                    Six algorithms across baseline and repeated-CV
Models evaluated
                                                    experiments
Final selected model                                Logistic Regression; class_weight=balanced; C=1
Saved artifact                                      Major_Project_Heart/final_models/final_heart_pipeline.joblib


MAIN FINDING
The final tuned model achieved 86.89% accuracy and 92.86% recall on the recorded 61-record holdout. The earlier
untuned baseline Logistic Regression achieved 88.52% holdout accuracy; tuning did not improve every holdout
metric.


1. Introduction
Cardiovascular disease is a major public-health concern, and structured clinical datasets are commonly
used to study how statistical and machine-learning methods behave on health-related variables. This
project uses the Cleveland subset of the UCI Heart Disease dataset as a teaching and experimentation
resource. The dataset contains a small number of patient records and a mixture of numerical and
categorical attributes, making it suitable for demonstrating an end-to-end tabular classification workflow
[1].
1.1 Problem Statement
Given 13 coded patient attributes, develop a supervised classification model that predicts
whether the dataset target indicates absence (original target 0) or presence (original targets 1-
4) of a disease-associated indicator. The work focuses on data preparation, fair model
comparison, transparent evaluation, and reproducibility. The classification label must not be
interpreted as a clinical diagnosis.
1.2 Project Objectives
   Load and inspect the Cleveland dataset and document its schema, missing values, duplicates, and
    target distribution.
   Convert the original five-level target into a binary research label while preserving the original target
    column.
   Explore numerical and categorical feature distributions and selected relationships with the binary
    target.
   Build a preprocessing pipeline that imputes missing values, scales numerical features, and encodes
    categorical features.
   Compare Logistic Regression, Decision Tree, Random Forest, RBF SVM, Extra Trees, and K-
    Nearest Neighbors using cross-validation.
   Tune candidate models using training-only cross-validation and evaluate the selected pipeline on the
    recorded holdout.
   Interpret model behaviour with confusion matrices, ROC-AUC, permutation importance, and a
    sample prediction.
   Save the fitted preprocessing-and-classifier pipeline for subsequent reuse.
1.3 End-to-End Workflow


Figure 1. Workflow from dataset acquisition and EDA to preprocessing, model selection, evaluation and prediction.

1.4 Scope
The deliverable is an offline educational prototype developed in Google Colab with Python. It
does not connect to a hospital information system, wearable device, diagnostic instrument, or
live clinical workflow. No claims are made about deployment readiness, prospective
performance, or clinical utility.


2. Dataset Description and Target Definition
The notebook downloads the processed Cleveland file from the UCI Machine Learning Repository and
assigns 14 column names: 13 input features and one target. The UCI repository describes the target as
an integer from 0 to 4 and notes that common Cleveland experiments distinguish absence (0) from
presence (1, 2, 3, 4) [1].
2.1 Dataset Profile
 Property                                                     Observed value
                                                              UCI Machine Learning Repository - Heart Disease,
 Source
                                                              Cleveland processed file
 Records                                                      303
 Columns                                                      14 (13 input features + 1 original target)
 Feature types                                                Mixed categorical, integer-coded and continuous values
 Exact duplicate rows                                         0
 Missing values                                               6 total: ca = 4; thal = 2


2.2 Input Feature Dictionary
 Feature                               Description (dataset coding)                  Notebook treatment
 age                                   Age in years                                  Numerical
 sex                                   Dataset code for sex                          Categorical
 cp                                    Chest-pain category code                      Categorical
 trestbps                              Resting blood pressure (mm Hg)                Numerical
 chol                                  Serum cholesterol (mg/dl)                     Numerical
                                       Fasting blood sugar >120 mg/dl
 fbs                                                                                 Categorical
                                       indicator
 restecg                               Resting ECG category code                     Categorical
 thalach                               Maximum heart rate achieved                   Numerical
 exang                                 Exercise-induced angina indicator             Categorical
                                       ST depression induced by exercise
 oldpeak                                                                             Numerical
                                       relative to rest
                                       Peak-exercise ST-segment slope
 slope                                                                               Categorical
                                       category
 ca                                    Major vessels count (0-3)                     Categorical/count
 thal                                  Thal test category code                       Categorical


2.3 Target Mapping
 Original target           Binary label                       Project interpretation             Count
                                                              No disease-associated
 0                         0                                                                     164
                                                              indicator
                                                              Disease-associated indicator
 1, 2, 3, 4                1                                                                     139
                                                              present


The binary target contains 164 class-0 records (54.13%) and 139 class-1 records (45.87%). This is a
moderately imbalanced distribution, though less skewed than the original five-level counts. The report
uses “disease-associated indicator” to describe the modelling label and avoids interpreting it as an
individual diagnosis.


3. Exploratory Data Analysis
3.1 Target Distribution


                       Figure 2. Binary target distribution: 164 class-0 and 139 class-1 records.

3.2 Numerical Feature Distributions
The notebook examined age, resting blood pressure, serum cholesterol, maximum heart rate, and oldpeak. Their
recorded means were 54.44 years, 131.69 mm Hg, 246.69 mg/dl, 149.61 beats/minute (dataset field thalach), and
1.04 for oldpeak, respectively. These summaries describe this dataset only.


                            Figure 3. Histograms for the five numerical features in the notebook.


3. Exploratory Data Analysis (continued)
3.3 Categorical Feature Distributions


   Figure 4. Counts for categorical and coded-count features (sex, cp, fbs, restecg, exang, slope, ca and thal).
The distributions show that some encoded categories are sparse (for example, restecg category 1 and
thal category 6). Sparse categories are relevant when interpreting results from a dataset with only 303
records.


4. Feature Relationships and Correlation
4.1 Numerical Features by Binary Target
Boxplots compare the observed distributions for class 0 and class 1. In the recorded plots, the
class-1 group shows a lower median thalach and a higher median oldpeak than the class-0
group. These are descriptive differences in this sample and do not establish causality or clinical
significance.


                        Figure 5. Numerical-feature boxplots grouped by binary target.


4. Feature Relationships and Correlation (continued)
4.2 Pearson Correlation in the Notebook


               Figure 6. Correlation heatmap for numerical features and the binary target.
 Feature vs target_binary                            Recorded correlation
 age                                                 +0.22
 trestbps                                            +0.15
 chol                                                +0.09
 thalach                                             -0.42
 oldpeak                                             +0.42


The largest absolute correlations among these plotted variables were observed for oldpeak
(+0.42) and thalach (-0.42). Correlation is a measure of linear association and should not be
used to infer cause, treatment effect, or individual-level risk.


 5. Data Preparation and Preprocessing
 5.1 Train-Test Partition
 The 303 rows were divided using an 80:20 stratified split, random_state=42. Stratification preserved the
 approximate binary class proportions in both subsets.
 Subset                            Total                         Class 0                      Class 1
 Training                          242                           131                          111

 Testing                           61                            33                           28


 5.2 Preprocessing Pipeline
Feature group                              Missing-value treatment               Transformation
Numerical: age, trestbps, chol, thalach,
                                           Median imputation                     StandardScaler
oldpeak

Categorical/coded: sex, cp, fbs,
                                           Most-frequent imputation              OneHotEncoder(handle_unknown="ignore")
restecg, exang, slope, ca, thal


 A ColumnTransformer combined the numerical and categorical pipelines. The submitted
 preprocessing check reported 28 transformed columns from the 13 original inputs. During
 model evaluation, preprocessing was included inside each scikit-learn Pipeline, so imputation,
 scaling, and encoding were fitted within each training fold and applied to its validation fold.
 LEAKAGE CONTROL
 The model pipelines fit preprocessing on training folds only during cross-validation. The test
 subset was transformed using the fitted training pipeline; it was not used to fit the imputer,
 scaler, or encoder.


 5.3 Software Environment
 Component                                                       Recorded version / setting
 Python environment                                              Google Colab runtime (Python 3)
 Pandas                                                          2.2.3
 NumPy                                                           2.4.6
 scikit-learn                                                    1.6.1
 Visualization                                                   Matplotlib and Seaborn
 Reproducibility                                                 random_state=42 in data split and relevant estimators


 5.4 Binary Target Construction
 The original target column was retained. A separate target_binary field was created as (target >
 0).astype(int), giving 0 for original value 0 and 1 for original values 1-4. The input matrix
 excluded both target columns to avoid target leakage.


   6. Baseline Model Development and Evaluation
   Three required classifiers were trained in pipelines containing the preprocessing transformer
   and the classifier. Five-fold StratifiedKFold cross-validation (shuffle=True, random_state=42)
   was performed on the 242-record training set. Each model was then fitted on the full training
   subset and evaluated on the same 61-record holdout.
Baseline
                CV accuracy     CV precision      CV recall         CV F1             Test accuracy   Test F1
model
Logistic
                84.71%          87.68%            78.34%            82.45%            88.52%          88.14%
Regression
Random
                81.39%          81.29%            77.39%            79.00%            85.25%          84.75%
Forest

Decision Tree   69.80%          67.82%            68.42%            67.68%            73.77%          74.19%


                     Figure 7. Baseline results transcribed from the notebook comparison table .

   BASELINE MODEL SELECTION
   Logistic Regression ranked first on baseline five-fold CV F1 (82.45%) and achieved 88.52% test
   accuracy. It was therefore selected for the initial GridSearchCV experiment. The baseline result is kept
   distinct from the later tuned result.


6. Baseline Model Development and Evaluation (continued)
6.1 Baseline Confusion Matrices


                          Figure 8a. Logistic Regression baseline confusion matrix.


                             Figure 8b. Decision Tree baseline confusion matrix.


                            Figure 8c. Random Forest baseline confusion matrix.


    7. Extended Model Comparison and
    Hyperparameter Search
    7.1 Repeated Stratified Cross-Validation
    The notebook extended the comparison to six algorithms and used RepeatedStratifiedKFold
    with five folds and three repeats (15 validation folds in total) on the training subset. The table
    reports mean scores over the repeated folds.
Model              CV accuracy       CV precision       CV recall         CV F1 mean        CV F1 SD           CV ROC-AUC

Logistic
                   81.96%            83.53%             76.51%            79.46%            6.21 pp            88.96%
Regression

KNN                81.40%            80.82%             78.62%            79.44%            5.25 pp            86.74%

RBF SVM            80.44%            79.50%             78.62%            78.73%            5.65 pp            87.92%

Extra Trees        79.63%            78.35%             77.14%            77.36%            6.57 pp            88.91%


Random Forest      79.74%            79.31%             76.19%            77.35%            6.64 pp            88.80%


Decision Tree      70.65%            67.22%             71.38%            68.80%            7.32 pp            70.65%


        Figure 9. Mean F1 across repeated five-fold CV; training-only cross-validation results, not holdout test scores.

    The strongest candidates by recorded repeated-CV F1 ranking were Logistic Regression, K-
    Nearest Neighbors, and RBF SVM. Cross-validation scores in this extended comparison differ
    from the earlier baseline CV results because the resampling design and experiment stage
    differ.


   7. Extended Model Comparison and
   Hyperparameter Search (continued)
   7.2 Grid Search CV on the Baseline Winner
   The first tuning experiment searched Logistic Regression C values [0.01, 0.1, 1, 10, 100] using
   five-fold CV and F1 scoring. It evaluated 25 fits and selected C=10 with a best CV F1 of 0.8363
   (83.63%). On the holdout, this C=10 model produced confusion matrix [[28, 5], [3, 25]],
   corresponding to 86.89% accuracy, 83.33% precision, 89.29% recall, 86.21% F1, and 84.85%
   specificity.
   7.3 Randomized Search CV Across Top Three Models
   The top three models from the repeated-CV comparison were tuned with
   RandomizedSearchCV, five-fold StratifiedKFold, F1 scoring, and 25 sampled configurations per
   candidate (where available).

Tuned candidate                      Best CV F1                        Recorded search note


                                                                       class_weight=balanced; C=1
Logistic Regression                  83.65%
                                                                       (selected)


                                                                       Selected from repeated-CV top
K-Nearest Neighbors                  83.06%
                                                                       three


                                                                       Selected from repeated-CV top
RBF SVM                              82.70%
                                                                       three


   Logistic Regression achieved the highest best CV F1 (0.836544) and was chosen as the final
   tuned candidate, with C=1 and class_weight=balanced.
 TUNING INTERPRETATION
 Cross-validation selection and holdout performance did not move in the same direction. The C=10
 GridSearchCV run and the later RandomizedSearchCV run are distinct experiments. The final model
 was selected by the latter cross-validation result; tuning is not described as a universal improvement
 on every holdout metric.


8. Final Tuned Model: Holdout Evaluation
The final model selected by the last RandomizedSearchCV comparison was class-weight-
balanced Logistic Regression with C=1. It was evaluated on the recorded holdout of 61 rows
(33 class 0 and 28 class 1). The final metrics below are taken from the notebook output.
Metric                                         Final value                                Meaning
Accuracy                                       86.89%                                     53 of 61 holdout records classified correctly.
                                                                                          Among predicted positive cases, 81.25%
Precision (class 1)                            81.25%
                                                                                          were class 1.
                                                                                          26 of 28 class-1 holdout cases were
Recall / sensitivity (class 1)                 92.86%
                                                                                          detected.
                                                                                          Harmonic mean of positive-class precision
F1-score (class 1)                             86.67%
                                                                                          and recall.
                                                                                          27 of 33 class-0 holdout cases were correctly
Specificity                                    81.82%
                                                                                          identified.
                                                                                          Ranking metric based on the model score;
ROC-AUC                                        0.9665
                                                                                          not accuracy.


              Figure 10. Final tuned Logistic Regression confusion matrix (rows: actual class; columns: predicted class).

8.1 Confusion Matrix Interpretation
 Actual / predicted                            Predicted class 0                          Predicted class 1
 Actual class 0                                27 (true negative)                         6 (false positive)
 Actual class 1                                2 (false negative)                         26 (true positive)


The model detected 26 of 28 class-1 records and missed two. It also correctly identified 27 of 33 class-0
records, while six class-0 records were labelled positive. This operating point favours positive-class
recall over specificity. The confusion matrix must be read in the context of the small holdout size: each
record changes the reported accuracy by about 1.64 percentage points.


8. Final Tuned Model: Holdout Evaluation (continued)
8.2 Comparison with Earlier Baseline
 Metric                                       Untuned baseline Logistic Regression             Final tuned Logistic Regression
 Test accuracy                                88.52%                                           86.89%
 Positive-class precision                     83.87%                                           81.25%
 Positive-class recall                        92.86%                                           92.86%
 Positive-class F1                            88.14%                                           86.67%
 Specificity                                  84.85%                                           81.82%


The untuned baseline Logistic Regression achieved 88.52% holdout accuracy and 88.14% class-1 F1. The final
balanced tuned model achieved 86.89% accuracy and 86.67% F1, while retaining 92.86% recall. The final model
was selected using the later training-only cross-validation comparison, not because it improved every holdout
metric.

9. Feature Interpretation and Sample Prediction
9.1 Permutation Feature Importance
Permutation importance was calculated on the 61-record test subset using F1 scoring and 30 repeats. It measures
the change in model score when a feature column is shuffled. It is a model-dependence diagnostic for this split, not
a causal ranking or clinical importance assessment.


                            Figure 11. Permutation importance for the final tuned Logistic Regression pipeline.

 Feature                                      Mean importance                                  Std. dev.
 ca                                           +0.0567                                          0.0283
 cp                                           +0.0411                                          0.0295
 thal                                         +0.0247                                          0.0244
 slope                                        +0.0158                                          0.0175
 oldpeak                                      +0.0132                                          0.0146
 restecg                                      -0.0093                                          0.0093


The largest positive permutation effects were recorded for ca, cp, thal, slope, and oldpeak. Several features have
small or negative mean effects in this one test-set analysis. A negative estimate means that shuffling the feature
slightly increased F1 on the observed sample; it does not prove that the feature is harmful or irrelevant.


9. Feature Interpretation and Sample Prediction
(continued)
9.2 Demonstration Prediction
Example input                                          Recorded model output

One holdout row from the notebook (row index 219; 13
                                                       No disease-associated indicator detected
input attributes)


The notebook demonstrates that the saved pipeline accepts a row with the original 13 input fields and
returns a binary class label. This is a functional demonstration only. It is not a risk score, not a medical
opinion, and must not be used to make healthcare decisions.
9.3 Model Persistence
The        final      tuned      scikit-learn   pipeline     was      saved       with     Joblib      at
Major_Project_Heart/final_models/final_heart_pipeline.joblib. The notebook also saved a model-
comparison CSV and feature-importance CSV. The saved object includes preprocessing and the fitted
classifier, so future inference can use the same transformations without manually reconstructing them.

10. Limitations, Responsible Use and Future Work
10.1 Limitations
   Small dataset: the Cleveland subset contains 303 records. A 61-record holdout is too small to
    support precise estimates of real-world performance; one prediction changes accuracy by
    approximately 1.64 percentage points.
   Historical and population scope: the dataset is a historical Cleveland clinical collection and may not
    represent present-day patients, other locations, or different care settings.
   Missing values: six values were missing in ca and thal. Imputation was applied within the fitted
    preprocessing pipeline, but imputation cannot recover the unknown original values.
   Holdout reuse: the same stratified holdout was used in the recorded baseline comparison and final
    evaluation sequence. The notebook did not provide an independent external test cohort or time-
    based validation.
   Metric trade-offs: the final tuned model favoured recall (92.86%) while specificity was 81.82%. False-
    positive and false-negative costs depend on a defined clinical workflow and cannot be chosen by
    model metrics alone.
   Feature importance uncertainty: permutation importance was computed on a small holdout. Negative
    or near-zero estimates can be unstable and should not be interpreted as evidence of no relationship.
   No clinical validation: the project did not perform prospective validation, calibration assessment for
    clinical use, subgroup fairness analysis, external replication, or comparison against clinician
    judgement.
10.2 Responsible Use
This prototype is strictly for educational machine-learning study. Its predictions must not be used for
diagnosis, screening, treatment selection, emergency triage, or reassurance that a person does not
have heart disease. A prediction of class 0 does not rule out disease, and a prediction of class 1 does
not establish disease. Any real healthcare use would require appropriate clinical oversight,
representative data, independent validation, regulatory and privacy review, calibration, and assessment
of harms across relevant patient groups.


10. Limitations, Responsible Use and Future Work
(continued)
10.3 Future Work
   Validate on larger, newer, and independent datasets, with temporal and external validation splits.
   Use nested cross-validation or a pre-specified development/validation/test design to reduce selection
    optimism.
   Assess calibration, decision thresholds, confidence intervals, and subgroup performance where sample sizes
    permit.
   Investigate missing-data sensitivity, robust encoding, feature stability, and alternative model families under a
    documented protocol.
   Build a secure demonstration interface only for educational use, with clear warnings and no clinical decision
    functionality.

11. Conclusion
This project completed an end-to-end educational machine-learning workflow for classifying the binary target
derived from the UCI Cleveland Heart Disease dataset. The work covered data acquisition, schema inspection,
target transformation, exploratory data analysis, missing-value handling, feature encoding, numerical scaling,
model comparison, hyperparameter search, evaluation, interpretation, sample prediction, and model persistence.
The notebook-based workflow provides a reproducible demonstration of how a mixed-type clinical dataset can be
prepared and used in a supervised classification experiment.
The dataset contained 303 records and 13 input features. The original target values 1-4 were grouped as the
positive class and value 0 as the negative class, resulting in 139 positive and 164 negative records. Four missing
values were identified in ca and two in thal; no duplicate rows were found. A stratified split created 242 training
records and 61 holdout records. Numerical features were median-imputed and standardised, while categorical
features were imputed using their most frequent values and one-hot encoded. Keeping these operations inside the
model pipeline helped ensure that preprocessing was fitted within the training data during cross-validation.
In the baseline experiment, Logistic Regression achieved the highest five-fold cross-validation F1-score (82.45%)
and the best baseline holdout accuracy (88.52%) among Logistic Regression, Random Forest, and Decision Tree.
An extended repeated stratified cross-validation experiment compared six algorithms. The three strongest
candidates by the recorded repeated-CV F1 ranking - Logistic Regression, KNN, and RBF SVM - were then tuned
with RandomizedSearchCV. Logistic Regression achieved the highest tuned CV F1 (83.65%) with
class_weight=balanced and C=1, and was selected as the final tuned model.
On the recorded 61-record holdout, the final tuned model achieved 86.89% accuracy, 81.25% positive-class
precision, 92.86% recall, 86.67% F1-score, 81.82% specificity, and ROC-AUC of 0.9665. Its confusion matrix
contained 27 true negatives, 6 false positives, 2 false negatives, and 26 true positives. The model detected most
positive-class records in this holdout, but some negative-class records were classified as positive. The earlier
untuned Logistic Regression baseline had higher holdout accuracy and F1 than the final tuned model. This
difference is important: tuning improved the selected cross-validation score, but did not improve every metric on
the recorded holdout.
Permutation importance identified ca, cp, thal, slope, and oldpeak as the largest positive contributors to the model
score in the recorded test-set shuffling experiment. These results describe model sensitivity on this sample, not
causal effects or medical significance. A sample-row prediction demonstrated that the fitted pipeline accepts the
original 13 input fields and returns a class label. The pipeline was saved with Joblib for reuse.
Overall, the project achieved its educational objective of developing and evaluating a complete tabular
classification pipeline. Its main contribution is not a clinical diagnostic tool, but a documented exercise in data
quality, preprocessing, cross-validation, model selection, error interpretation, and reproducible machine-learning
implementation. The limited sample size, historical dataset, small holdout, and absence of external validation mean
that the reported metrics should not be generalised to real-world clinical settings. Future work should focus on
independent validation, larger and more representative datasets, uncertainty and calibration analysis, subgroup
evaluation, and careful assessment of risks before any healthcare-facing application is considered.


12. Reproducibility and Project Artifacts
Artifact                                                Purpose / recorded location
                                                        Google Colab notebook containing the data preparation,
Health_Risk_Prediction_System.ipynb                     EDA, model comparisons, tuning, evaluation and saved
                                                        outputs.
                                                        Final tuned preprocessing + Logistic Regression
final_heart_pipeline.joblib                             pipeline, saved under
                                                        Major_Project_Heart/final_models/.
                                                        Baseline Logistic Regression, Random Forest and
heart_model_comparison.csv
                                                        Decision Tree comparison.
                                                        Six-model repeated stratified cross-validation
advanced_heart_model_comparison.csv
                                                        comparison (generated in the advanced analysis stage).
final_metrics.csv                                       Final tuned model holdout metrics.
                                                        Permutation feature importance and standard deviations
final_feature_importance.csv
                                                        for the final model.
                                                        Target distribution, numerical histograms, categorical
PNG figures                                             feature counts, boxplots, correlation heatmap, confusion
                                                        matrices, and feature importance.


13. References
      [1] A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, “Heart Disease,” UCI Machine
       Learning Repository, dataset 45. DOI: 10.24432/C52P4X.
       https://archive.ics.uci.edu/dataset/45/heart+disease
      [2] scikit-learn developers, “Pipeline and composite estimators,” scikit-learn documentation.
       https://scikit-learn.org/stable/modules/compose.html
      [3] scikit-learn developers, “Preprocessing data,” scikit-learn documentation. https://scikit-
       learn.org/stable/modules/preprocessing.html
      [4] scikit-learn developers, “Model selection: choosing estimators and their parameters,” scikit-
       learn documentation. https://scikit-learn.org/stable/model_selection.html
      [5] scikit-learn developers, “Classification metrics,” scikit-learn documentation. https://scikit-
       learn.org/stable/modules/model_evaluation.html
      [6] scikit-learn developers, “Permutation feature importance,” scikit-learn documentation.
       https://scikit-learn.org/stable/modules/permutation_importance.html
      [7] pandas development team, “pandas documentation.” https://pandas.pydata.org/docs/
      [8] seaborn developers, “seaborn: statistical data visualization.” https://seaborn.pydata.org/
Acknowledgement and Academic Integrity Note
The project uses the publicly available UCI Cleveland Heart Disease dataset and open-source Python
libraries. AI-based assistance was used for selected coding guidance, debugging explanations, and
report drafting. All numerical findings in this report are transcribed from the uploaded Colab notebook
outputs. The student should review the report and ensure that the submitted notebook, code, and saved
artifacts correspond to the final described implementation.
 FINAL NOTE
 Reported results are specific to the dataset, split, preprocessing, and evaluation procedures recorded in the
 notebook. They are not a guarantee of performance on other datasets or in clinical practice.
