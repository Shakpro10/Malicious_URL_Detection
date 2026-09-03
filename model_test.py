import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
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
    'https://google.com',
    'https://youtube.com',
    'https://facebook.com',
    'https://microsoft.com',
    'https://apple.com',
    'https://amazon.com',
    'https://netflix.com',
    'https://linkedin.com',
    'https://twitter.com',
    'https://instagram.com',
    'https://reddit.com',
    'https://github.com',
    'https://stackoverflow.com',
    'https://wikipedia.org',
    'https://paypal.com',
    'https://ebay.com',
    'https://chase.com',
    'https://bankofamerica.com',
    'https://wellsfargo.com',
    'https://outlook.com',
    'https://live.com',
    'https://yahoo.com',
    'https://dropbox.com',
    'https://spotify.com',
    'https://zoom.us',
    'https://adobe.com',

    "https://firebasestorage.googleapis.com/v0/b/loloer3434.firebasestorage.app/o/CIFRADO%20FFF3333%2Fpesky%20(5).txt?alt=media&token=7e30d39e-c339-4bf9-82f6-84ca73f9407b",
    "https://firebasestorage.googleapis.com/v0/b/loloer3434.firebasestorage.app/o/CIFRADO%20FFF3333%2Fdllsky%20(1).txt?alt=media&token=534a43d1-25fa-4b07-9351-33997cb48df4",
    "http://176.46.152.62:5858/022b63ba1671438baf93c3478a38c1f3_crypted_build.exe",
    "http://47.111.146.110:8090/02.08.2022.exe",
    "http://91.197.122.35:4443/sshd",
    "http://91.92.240.104/H5ZDZnmKtSuIn1f.exe",
    "http://91.92.240.104/3nxW7k1nAOzhQuf.exe",
    "http://200.59.88.128:40230/i",
    "http://200.59.88.128:40230/bin.sh",
    "https://ybgctdtbzvgpdxjivafy.supabase.co/storage/v1/object/public/nano/image.jpg",
    "http://178.16.55.189/newdef/random.exe",
    "http://158.94.209.216/mipsshell",
    "http://158.94.209.216/mpslshell",
    "http://158.94.209.216/1",
    "http://103.194.248.230:53393/i",
    "http://92.241.140.155:56283/i",
    "http://103.77.241.50/ohshit.sh",
    "http://188.126.240.54:58062/i",
    "http://91.235.116.149/ohshit.sh",
    "https://github.com/Ziobigiu84/site/raw/refs/heads/main/Launcher.zip",
    "https://google.com",
    "https://mail.ru",
    "https://microsoft.com",
    "https://facebook.com",
    "https://cloudflare.com",
    "https://googleapis.com",
    "https://amazonaws.com",
    "https://dzen.ru",
    "https://youtube.com",
    "https://apple.com",
    "https://instagram.com",
    "https://gstatic.com",
    "https://office.com",
    "https://twitter.com",
    "https://gtld-servers.net",
    "https://live.com",
    "https://akamai.net",
    "https://linkedin.com",
    "https://googlevideo.com",
    "https://googletagmanager.com",
]


# -----------------------------
# Predict function
# -----------------------------
def best_model(model_path="model_artifact_fine_tuned/model.keras",
                    pipeline_path="model_artifact_fine_tuned/feature_pipeline.pkl",
                    test_csv="predictions_tuned/model_url.csv",
                    save_predictions=True):
    """
    Loads the trained LSTM model and feature pipeline,
    runs predictions on test URLs, and returns labeled predictions.
    """

    print("🔹 Loading feature pipeline and Dense model...")
    pipeline = joblib.load(pipeline_path)
    model = tf.keras.models.load_model(model_path)

    print("🔹 Loading test data...")
    df_test = pd.DataFrame(urls_to_test, columns=['url'])
    #df_test = pd.read_csv(test_csv)

    X_test = df_test["url"]
    has_label = "label" in df_test.columns
    y_test = df_test["label"].map({"benign": 0, "malicious": 1}) if has_label else None

    print("🔹 Extracting features from test URLs...")
    X_test_transformed = pipeline.transform(X_test)

    print("🔹 Making predictions...")
    y_pred_prob = model.predict(X_test_transformed)
    y_pred_bin = (y_pred_prob >= 0.5).astype(int).ravel()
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
    sample = df_test[["url", "prediction", "probability"]].head(80)
    print(sample.to_string(index=False))

    return df_test

# Main run
if __name__ == "__main__":
    results = best_model(model_path="model_artifact_fine_tuned/model.keras",
                    pipeline_path="model_artifact_fine_tuned/feature_pipeline.pkl",
                    test_csv="predictions_tuned/model_url.csv",
                    save_predictions=True)
