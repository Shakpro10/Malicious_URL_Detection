import pandas as pd
import numpy as np
import joblib
import time
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, roc_curve
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from xgboost.callback import EarlyStopping
from preprocessing import PreprocessingPipeline

TRUSTED_DOMAINS = {
    # Perfect trust (1.0)
    "google.com": 1.0, "youtube.com": 1.0, "gmail.com": 1.0, "live.com": 1.0, "yahoo.com": 1.0,
    "microsoft.com": 1.0, "outlook.com": 1.0, "apple.com": 1.0, "icloud.com": 1.0,
    "wikipedia.org": 1.0, "chatgpt.com": 1.0, "openai.com": 1.0, "bing.com": 1.0,
    "gemini.google.com": 1.0, "copilot.microsoft.com": 1.0, "dropbox.com": 1.0,
    "deepseek.com": 1.0, "bard.google.com": 1.0, "grok.com": 1.0,

    # High trust (0.7) — social & commerce
    "facebook.com": 0.8, "instagram.com": 0.8, "twitter.com": 0.8, "x.com": 0.8,
    "linkedin.com": 0.8, "tiktok.com": 0.8, "snapchat.com": 0.8,
    "amazon.com": 0.8, "ebay.com": 0.8, "paypal.com": 0.8, "stripe.com": 0.8,
    "spotify.com": 0.8, "netflix.com": 0.8, "reddit.com": 0.8, "whatsapp.com": 0.8, 
    "wechat.com": 0.8, "discord.com": 0.8,

    # Medium trust (0.5) — tech, SaaS, misc.
    "github.com": 0.7, "gitlab.com": 0.7, "bitbucket.org": 0.7, "stackoverflow.com": 0.7,
    "medium.com": 0.7, "zoom.us": 0.7, "slack.com": 0.7, "notion.so": 0.7, "heroku.com": 0.7,
    "dev.to": 0.7, "digitalocean.com": 0.7, "aws.amazon.com": 0.7, "cloudflare.com": 0.7,

    # Low trust (0.3) — banks (avoid false negatives)
    "chase.com": 0.5, "bankofamerica.com": 0.5, "citibank.com": 0.5, "wellsfargo.com": 0.5,
    "capitalone.com": 0.5, "hsbc.com": 0.5, "barclays.com": 0.5, "alibaba.com": 0.5,
    "aliexpress.com": 0.5, "shopify.com": 0.5, "etsy.com": 0.5, "walmart.com": 0.5,
    "zenithbank.com": 0.5, "gtbank.com": 0.5, "firstbank.com": 0.5, "accessbank.com": 0.5,
    "fidelitybank.ng": 0.5, "uba.com": 0.5, "sterlingbank.com.ng": 0.5, "polarisbank.com.ng": 0.5,
    "kuda.com": 0.5, "opay.com": 0.5, "paga.com": 0.5, "remita.net": 0.5, "flutterwave.com": 0.5,
    "paystack.com": 0.5, "globusbank.com": 0.5, "providusbank.com": 0.5, "ecobank.com": 0.5,
    "keystonebankng.com": 0.5, "wema.com": 0.5, "suntrustng.com": 0.5, "fnbnigeria.com": 0.5,
    "standardchartered.com": 0.5, "unionbankng.com": 0.5, "stanbicibtcnigeria.com": 0.5,
    "accessbankplc.com": 0.5, "jumia.com.ng": 0.5, "konga.com": 0.5, "temu.com.ng": 0.5
}

class ThresholdedXGB:
    """Wrapper for XGBClassifier that applies a custom prediction threshold."""
    def __init__(self, model, threshold=0.5):
        self.model = model
        self.threshold = threshold
        
    def predict(self, X):
        proba = self.model.predict_proba(X)[:, 1]
        return (proba > self.threshold).astype(int)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


class XGBModelTrainer:
    def __init__(self, use_smote=False, test_size=0.1, val_size=0.1, random_state=42):
        self.use_smote = use_smote
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.metrics = {}
        
    def load_data(self, df):
        """Load and prepare data"""
        self.df = df
        print(f"Dataset shape: {df.shape}")
        print(f"Label distribution: {dict(df['label'].value_counts())}")
        
        return df
        
    def prepare_features(self, df):
        """Prepare features using preprocessing pipeline"""
        urls = df['url']
        labels = df['label']
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            urls, labels, test_size=self.test_size, random_state=self.random_state, stratify=labels)
        
        val_size_adjusted = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=self.random_state, stratify=y_temp)

        self.X_train_data = pd.DataFrame(X_train, columns=['url'])
        self.X_val_data = pd.DataFrame(X_val, columns=['url'])
        self.X_test_data = pd.DataFrame(X_test, columns=['url'])
        self.y_train = y_train.values
        self.y_val = y_val.values
        self.y_test = y_test.values
        
        print(f"Training set: {len(self.X_train_data)} samples")
        print(f"Validation set: {len(self.X_val_data)} samples")
        print(f"Test set: {len(self.X_test_data)} samples")
        
        return self.X_train_data, self.X_val_data, self.X_test_data, self.y_train, self.y_val, self.y_test
    
    def create_preprocessor(self, n_tfidf_features=200):
        """Create and fit preprocessing pipeline"""
        self.preprocessor = PreprocessingPipeline(n_tfidf_features=n_tfidf_features, 
                                                  min_df=3, max_df=0.98,
                                                  trusted_domains=TRUSTED_DOMAINS
        )
        
        print("Fitting preprocessing pipeline...")
        start_time = time.time()
        self.preprocessor.fit(self.X_train_data, self.y_train)
        print(f"Preprocessing pipeline fitted in {time.time() - start_time:.2f}s")
        
        return self.preprocessor
    
    def transform_features(self):
        """Transform all datasets using fitted preprocessor"""
        print("Transforming training data...")
        start_time = time.time()
        self.X_train_transformed = self.preprocessor.transform(self.X_train_data)
        print(f"Training data transformed in {time.time() - start_time:.2f}s")
        
        print("Transforming validation data...")
        start_time = time.time()
        self.X_val_transformed = self.preprocessor.transform(self.X_val_data)
        print(f"Validation data transformed in {time.time() - start_time:.2f}s")
        
        print("Transforming test data...")
        start_time = time.time()
        self.X_test_transformed = self.preprocessor.transform(self.X_test_data)
        print(f"Test data transformed in {time.time() - start_time:.2f}s")
        
        # --- ALIGN FEATURE SELECTION TO PREPROCESSING ---
        selected_features = self.preprocessor.get_feature_names()
        self.feature_names = selected_features  # Save for later importance check
        print(f"Total features after preprocessing and selection: {len(selected_features)}")

        return self.X_train_transformed, self.X_val_transformed, self.X_test_transformed
    
    def apply_smote(self):
        """Apply SMOTE if enabled"""
        if self.use_smote:
            print("Applying SMOTE...")
            smote = SMOTE(sampling_strategy=0.5, random_state=self.random_state)
            self.X_train_transformed, self.y_train = smote.fit_resample(
                self.X_train_transformed, self.y_train)
            print(f"After SMOTE, training set size: {self.X_train_transformed.shape[0]} samples")
        
        return self.X_train_transformed, self.y_train
    

    def train_model(self):
        """Train XGBoost model using XGBClassifier + EarlyStopping"""
        print("Training XGBoost model using XGBClassifier...")
        start_time = time.time()

        # Initialize XGBClassifier
        self.model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            eta=0.1,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",  # use "gpu_hist" if GPU available
            verbosity=1,
            n_jobs=4,
            use_label_encoder=False,
            n_estimators=200
        )

        # Fit with early stopping
        self.model.fit(
            self.X_train_transformed,
            self.y_train,
            eval_set=[(self.X_val_transformed, self.y_val)],
            early_stopping_rounds=30,
            verbose=True
        )

        print(f"Model training completed in {time.time() - start_time:.2f}s")
        return self.model

        
    def evaluate_model(self, use_optimal_threshold=True):
        """Evaluate model performance"""
        print("Evaluating model...")
        
        y_test_pred_proba = self.model.predict_proba(self.X_test_transformed)[:, 1]
        
        # Compute optimal threshold using ROC
        fpr, tpr, thresholds = roc_curve(self.y_test, y_test_pred_proba)
        optimal_idx = np.argmax(tpr - fpr)
        roc_based_threshold  = thresholds[optimal_idx]
        print(f"Optimal threshold (ROC-based): {roc_based_threshold:.3f}")

        # Apply rule: if optimal threshold < 0.7, set to 0.7
        if roc_based_threshold < 0.7:
            print("⚠ Optimal threshold below 0.7, using 0.7 instead for prediction consistency")
            self.optimal_threshold = 0.7
        else:
            self.optimal_threshold = roc_based_threshold

        # Decide which threshold to use
        threshold = self.optimal_threshold if use_optimal_threshold else 0.75

        # Predictions
        y_train_pred = (self.model.predict(self.X_train_transformed) > threshold).astype(int)
        y_val_pred = (self.model.predict(self.X_val_transformed) > threshold).astype(int)
        y_test_pred = (y_test_pred_proba > threshold).astype(int)

        # Metrics
        self.metrics = {
            'train_accuracy': accuracy_score(self.y_train, y_train_pred),
            'val_accuracy': accuracy_score(self.y_val, y_val_pred),
            'test_accuracy': accuracy_score(self.y_test, y_test_pred),
            'test_precision': precision_score(self.y_test, y_test_pred),
            'test_recall': recall_score(self.y_test, y_test_pred),
            'test_f1': f1_score(self.y_test, y_test_pred),
            'test_auc': roc_auc_score(self.y_test, y_test_pred_proba)
        }

        print(f"\nMODEL PERFORMANCE:")
        print(f"  Training Accuracy: {self.metrics['train_accuracy']:.3f}")
        print(f"  Validation Accuracy: {self.metrics['val_accuracy']:.3f}")
        print(f"  Test Accuracy: {self.metrics['test_accuracy']:.3f}")
        print(f"  Test Precision: {self.metrics['test_precision']:.3f}")
        print(f"  Test Recall: {self.metrics['test_recall']:.3f}")
        print(f"  Test F1-Score: {self.metrics['test_f1']:.3f}")
        print(f"  Test AUC-ROC: {self.metrics['test_auc']:.3f}")

        print(f"\nDetailed Classification Report:")
        print(classification_report(self.y_test, y_test_pred))

        return self.metrics

        
    def save_artifacts(self, output_dir="."):
        """Save model and artifacts"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model as JSON (Booster instead of pickle)
        model_path = os.path.join(output_dir, "xgboost_model.json")
        self.model.save_model(model_path)
        print(f"✅ XGBoost model saved: {model_path}")

        # Save model as pickle
        model_pickle_path = os.path.join(output_dir, "xgboost_model.pkl")
        with open(model_pickle_path, "wb") as f:
            joblib.dump(self.model, f)
        print(f"✅ XGBoost model saved as pickle: {model_pickle_path}")

        # --- NEW: Save model in binary format for ONNX/TFLite ---
        model_bin_path = os.path.join(output_dir, "xgboost_model.bin")
        self.model.save_model(model_bin_path)
        print(f"✅ XGBoost model saved as binary: {model_bin_path}")
        
        # Save preprocessor
        preprocessor_path = os.path.join(output_dir, "preprocessing_pipeline.pkl")
        self.preprocessor.save(preprocessor_path)
        print(f"✅ Preprocessing pipeline saved: {preprocessor_path}")
        
        # Save label encoder (if used)
        if self.label_encoder is not None:
            label_encoder_path = os.path.join(output_dir, "label_encoder.pkl")
            joblib.dump(self.label_encoder, label_encoder_path)
            print(f"✅ Label encoder saved: {label_encoder_path}")
        
        # Save feature metadata
        feature_metadata = self.preprocessor.get_feature_metadata()
        metadata_path = os.path.join(output_dir, "feature_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(feature_metadata, f, indent=2)
        print(f"✅ Feature metadata saved: {metadata_path}")
        
        # Save training metrics
        metrics_path = os.path.join(output_dir, "training_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"✅ Training metrics saved: {metrics_path}")
        
        # Save complete metadata
        complete_metadata = {
            'model_type': 'xgboost_url_classifier',
            'dataset_size': len(self.df),
            'n_features': self.X_train_transformed.shape[1],
            'feature_names': self.preprocessor.get_feature_names(),
            'metrics': self.metrics,
            'preprocessor_info': {
                'structural_features': len(self.preprocessor.feature_extractor.structural_feature_names_),
                'tfidf_features': len(self.preprocessor.feature_extractor.tfidf_feature_names_),
                'selected_features': len(self.preprocessor.get_feature_names())
            },
            'training_parameters': {
                'use_smote': self.use_smote,
                'test_size': self.test_size,
                'val_size': self.val_size,
                'random_state': self.random_state
            },
            'created': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        complete_metadata_path = os.path.join(output_dir, "model_metadata.json")
        with open(complete_metadata_path, 'w') as f:
            json.dump(complete_metadata, f, indent=2)
        print(f"✅ Complete metadata saved: {complete_metadata_path}")


    def run_training(self, df, n_tfidf_features=200, output_dir="."):
        """Complete training pipeline"""
        print("🛡️ XGBoost URL Classification Training")
        print("=" * 50)
        
        # Load and prepare data
        self.load_data(df)
        self.prepare_features(df)
        
        # Create and fit preprocessor
        self.create_preprocessor(n_tfidf_features=n_tfidf_features)
        
        # Transform features
        self.transform_features()
        
        # Apply SMOTE if enabled
        self.apply_smote()
        
        # Train model
        self.train_model()
        
        # Feature importance
        importances = self.model.feature_importances_
        feature_names = self.preprocessor.get_feature_names()

        # Convert importances to Python float
        importances = [float(i) for i in importances]

        # Map feature names to importances
        feature_importance_dict = dict(zip(feature_names, importances))

        # Check trust_score importance
        trust_score_importance = feature_importance_dict.get('trust_score', None)
        print(f"Trust Score Importance: {trust_score_importance:.5f}")

        # Optional: Save feature importance to file
        fi_path = os.path.join(output_dir, "feature_importances.json")
        with open(fi_path, 'w') as f:
            json.dump(feature_importance_dict, f, indent=2)
        print(f"✅ Feature importances saved: {fi_path}")


        # Evaluate model
        self.evaluate_model()
        
        # Wrap model with optimal threshold
        thresholded_model = ThresholdedXGB(self.model, threshold=self.optimal_threshold)

        # Save thresholded model
        model_pickle_path = os.path.join(output_dir, "xgboost_model_thresholded.pkl")
        joblib.dump(thresholded_model, model_pickle_path)
        print(f"✅ Thresholded XGBoost model saved: {model_pickle_path}")

        # Save artifacts
        self.save_artifacts(output_dir)
        
        print(f"\n🎯 TRAINING COMPLETED")
        print("=" * 25)
        print(f"📊 Test Accuracy: {self.metrics['test_accuracy']:.1%}")
        print(f"📈 Test F1-Score: {self.metrics['test_f1']:.3f}")
        print(f"🏠 Output directory: {output_dir}")
        
        return self.model, self.metrics


def load_dataset(dataset_path="./dataset"):
    """Load and combine datasets"""
    try:
        import os
        df1_path = os.path.join(dataset_path, "URL_dataset.csv")
        df2_path = os.path.join(dataset_path, "Phishing_URLs.csv")
        
        if not os.path.exists(df1_path):
            raise FileNotFoundError(f"Dataset file not found: {df1_path}")
        if not os.path.exists(df2_path):
            raise FileNotFoundError(f"Dataset file not found: {df2_path}")
        
        df1 = pd.read_csv(df1_path)
        df2 = pd.read_csv(df2_path)
        
        df1 = df1.rename(columns={'type': 'label'})
        df1['label'] = df1['label'].map({'legitimate': 0, 'phishing': 1}).astype(int)

        df2 = df2.rename(columns={'Type': 'label'})
        df2['label'] = df2['label'].map({'Phishing': 1}).astype(int)
        
        df = pd.concat([df1, df2], ignore_index=True)
        df['url'] = df['url'].astype(str).str.strip()
        df = df[df['url'] != '']
        df.drop_duplicates(inplace=True)
        df = df.reset_index(drop=True)
        
        print(f"✅ Dataset loaded: {len(df)} URLs")
        return df
    
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        return None


if __name__ == "__main__":
    # Example usage as standalone script
    df = load_dataset()
    if df is not None:
        trainer = XGBModelTrainer(use_smote=True)
        model, metrics = trainer.run_training(df, output_dir="./model_artifacts")