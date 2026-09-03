
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from feature_pipeline import StructuralFeatureExtractor
from feature_pipeline import TfidfURLTransformer

# -----------------------------
# Test URLs
# -----------------------------
urls_to_test = [
    "br-icloud.com.br",
    "http://www.garage-pirenne.be/index.php?option=com_content&view=article&id=70&vsig70_0=15",
    "http://9779.info/%E5%84%BF%E7%AB%A5%E7%AB%8B%E4%BD%93%E7%BA%B8%E8%B4%B4%E7%94%BB/",
    "http://www.pashminaonline.com/pure-pashminas",
    "signin.eby.de.zukruygxctzmmqi.civpro.co.za",
    "https://www.goal.com/en-ng",
    "https://www.coursera.org/my-learning?myLearningTab=IN_PROGRESS",
    "https://www.legit.ng/?opera",
    "https://xvideos.com",
    "https://chatgpt.com/",
    "https://www.lasu.edu.ng/",
    "https://immigration.gov.ng/",
    "https://gemini.google.com/app",
    "https://grok.com/",
    "https://chat.deepseek.com/",
    "https://www.google.com/",
    'google.com',
    'youtube.com',
    'facebook.com',
    'microsoft.com',
    'apple.com',
    'amazon.com',
    'netflix.com',
    'linkedin.com',
    'twitter.com',
    'instagram.com',
    'reddit.com',
    'github.com',
    'stackoverflow.com',
    'wikipedia.org',
    'paypal.com',
    'ebay.com',
    'chase.com',
    'bankofamerica.com',
    'wellsfargo.com',
    'outlook.com',
    'live.com',
    'yahoo.com',
    'dropbox.com',
    'spotify.com',
    'zoom.us',
    'adobe.com'
]


# -----------------------------
# Predict function
# -----------------------------
def model_tflite(model_path="model_artifact_fine_tuned/model.tflite", 
                 pipeline_path = "model_artifact_fine_tuned/feature_pipeline.pkl", 
                 #pipeline_path="model_artifact/feature_pipeline.pkl", 
                 test_csv="prediction/test_urls.csv", 
                 save_predictions=True):
    """
    Loads the TFLite model and feature pipeline,
    performs inference on test URLs, and returns labeled predictions.
    """

    print("🔹 Loading feature pipeline and TFLite model...")
    pipeline = joblib.load(pipeline_path)

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("🔹 Loading test data...")
    df_test = pd.DataFrame(urls_to_test, columns=['url'])
    #df_test = pd.read_csv(test_csv)

    X_test = df_test["url"]
    has_label = "label" in df_test.columns
    y_test = df_test["label"].map({"benign": 0, "malicious": 1}) if has_label else None

    print("🔹 Extracting features from test URLs...")
    #X_test_transformed = pipeline.transform(X_test).astype(np.float32)
    X_test_transformed = pipeline.transform(X_test)

    print("🔹 Running inference on TFLite model...")
    y_pred_prob = []
    for i in range(X_test_transformed.shape[0]):
        input_data = np.expand_dims(X_test_transformed[i], axis=0)
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]["index"])
        y_pred_prob.append(output_data[0][0])

    y_pred_prob = np.array(y_pred_prob)
    y_pred_bin = (y_pred_prob >= 0.6).astype(int)
    y_pred_label = np.where(y_pred_bin == 1, "malicious", "benign")
    df_test["prediction"] = y_pred_label
    df_test['probability'] = y_pred_prob

    if has_label:
        print("\n✅ Evaluation Metrics:")
        print("Accuracy:", accuracy_score(y_test, y_pred_bin))
        print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_bin))
        print("\nClassification Report:\n", classification_report(y_test, y_pred_bin))
    else:
        print("✅ Predictions generated (no labels found for evaluation).")

    if save_predictions:
        out_file = test_csv
        df_test.to_csv(out_file, index=False)
        print(f"✅ Predictions saved to {out_file}")
    else:
        print("\n✅ Predictions not saved (save_predictions=False).")

    # Display a few predictions for confirmation
    print("\n🔹 Sample predictions:")
    sample = df_test[["url", "prediction", "probability"]].head(14)
    print(sample.to_string(index=False))

    return df_test


# Main run
if __name__ == "__main__":
    results = model_tflite(model_path="model_artifact_fine_tuned/model.tflite", 
                           pipeline_path = "model_artifact_fine_tuned/feature_pipeline.pkl", 
                           #pipeline_path="model_artifact/feature_pipeline.pkl", 
                           test_csv="predictions_tuned/test_urls.csv", 
                           save_predictions=True)
