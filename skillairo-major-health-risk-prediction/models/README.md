# Major project model artifact

## Expected final artifact

The current notebook's final save cell exports the tuned preprocessing + Logistic Regression pipeline as:

`Major_Project_Heart/final_models/final_heart_pipeline.joblib`

The selected model in the report is Logistic Regression with `class_weight=balanced` and `C=1`.

## Uploaded file reviewed: `heart_prediction_pipeline.joblib`

A file with this name was supplied separately. Its pickle metadata identifies scikit-learn 1.6.1 and a Logistic Regression estimator with `class_weight=None`. It therefore does not match the final tuned model described in the report. It also could not be loaded in the available scikit-learn 1.8.0 runtime because the private class `_RemainderColsList` is no longer available. For these reasons it is intentionally **not published as the final model artifact**.

## How to export the correct model

In the latest Google Colab notebook, run the final model-training and save cells (including the cell that creates `final_heart_model`). Then run:

```python
import os
import joblib
from google.colab import files

output_path = "/content/final_heart_pipeline.joblib"
joblib.dump(final_heart_model, output_path)
files.download(output_path)
```

Upload the resulting `final_heart_pipeline.joblib` into this `models/` folder. Keep the scikit-learn version at 1.6.1 when loading the artifact, matching the recorded training environment.

**Compatibility and safety:** Joblib uses Python pickle serialization. Only load model files from trusted sources. A successful file upload does not by itself guarantee that the serialized model is compatible with another Python/scikit-learn version.
