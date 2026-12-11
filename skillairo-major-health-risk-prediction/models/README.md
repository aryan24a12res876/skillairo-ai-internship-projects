# Major project model artifact

The notebook's final cell saves the final tuned pipeline as:

`Major_Project_Heart/final_models/final_heart_pipeline.joblib`

The uploaded backup ZIP contained an earlier file named `heart_prediction_pipeline.joblib`, not the final `final_heart_pipeline.joblib` reported by the latest notebook. The earlier artifact was not included here because its compatibility could not be confirmed in the current runtime. Export the final model from the current Colab runtime after running the final save cell, then add it to this folder. Use a compatible scikit-learn version (the recorded environment used 1.6.1) when loading Joblib artifacts.
