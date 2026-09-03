import pandas as pd
import numpy as np
import re
import math
import time
import joblib
import os
from urllib.parse import urlparse
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import tldextract
from collections import Counter

# -----------------------------
# Trusted domains (whitelist)
# -----------------------------
TRUSTED_DOMAINS = {
    # Perfect trust (1.0)
    "google.com": 1.0, "youtube.com": 1.0, "gmail.com": 1.0, "live.com": 1.0, "yahoo.com": 1.0,
    "microsoft.com": 1.0, "outlook.com": 1.0, "apple.com": 1.0, "icloud.com": 1.0,
    "wikipedia.org": 1.0, "chatgpt.com": 1.0, "openai.com": 1.0, "bing.com": 1.0,
    "gemini.google.com": 1.0, "copilot.microsoft.com": 1.0, "dropbox.com": 1.0,
    "deepseek.com": 1.0, "bard.google.com": 1.0, "grok.com": 1.0,

    # High trust (0.9) — social & commerce
    "facebook.com": 0.9, "instagram.com": 0.9, "twitter.com": 0.9, "x.com": 0.9,
    "linkedin.com": 0.9, "tiktok.com": 0.9, "snapchat.com": 0.9,
    "amazon.com": 0.9, "ebay.com": 0.9, "paypal.com": 0.9, "stripe.com": 0.9,
    "spotify.com": 0.9, "netflix.com": 0.9, "reddit.com": 0.9, "whatsapp.com": 0.9, 
    "wechat.com": 0.9, "discord.com": 0.9,

    # Medium trust (0.8) — tech, SaaS, misc.
    "github.com": 0.8, "gitlab.com": 0.8, "bitbucket.org": 0.8, "stackoverflow.com": 0.8,
    "medium.com": 0.8, "zoom.us": 0.8, "slack.com": 0.8, "notion.so": 0.8, "heroku.com": 0.8,
    "dev.to": 0.8, "digitalocean.com": 0.8, "aws.amazon.com": 0.8, "cloudflare.com": 0.8,

    # Low trust (0.6) — banks (avoid false negatives)
    "chase.com": 0.6, "bankofamerica.com": 0.6, "citibank.com": 0.6, "wellsfargo.com": 0.6,
    "capitalone.com": 0.6, "hsbc.com": 0.6, "barclays.com": 0.6, "6libaba.com": 0.6,
    "aliexpress.com": 0.6, "shopify.com": 0.6, "etsy.com": 0.6, "walmart.com": 0.6,
    "zenithbank.com": 0.6, "gtbank.com": 0.6, "firstbank.com": 0.6, "accessbank.com": 0.6,
    "fidelitybank.ng": 0.6, "uba.com": 0.6, "sterlingbank.com.ng": 0.6, "polarisbank.com.ng": 0.6,
    "kuda.com": 0.6, "opay.com": 0.6, "paga.com": 0.6, "remita.net": 0.6, "flutterwave.com": 0.6,
    "paystack.com": 0.6, "globusbank.com": 0.6, "providusbank.com": 0.6, "ecobank.com": 0.6,
    "keystonebankng.com": 0.6, "wema.com": 0.6, "suntrustng.com": 0.6, "fnbnigeria.com": 0.6,
    "standardchartered.com": 0.6, "unionbankng.com": 0.6, "stanbicibtcnigeria.com": 0.6,
    "accessbankplc.com": 0.6, "jumia.com.ng": 0.6, "konga.com": 0.6, "temu.com.ng": 0.6
}

# -----------------------------
# URL Feature Extractor
# -----------------------------
class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts structural features from URLs and produces a sparse matrix
    combined with TF-IDF features supplied via `tfidf_vectorizer`.

    CHANGES from original:
    - Added `is_trusted_domain` feature (whitelist)
    - Removed `has_port`, `special_chars_ratio`, and `encoded_char_count` as they
      were noisy / low-value for our validation experiments.
    - Kept entropy but it can be toggled off if experiments show no benefit.
    - Adjusted `subdomain_count` and `has_subdomain` handling.
    """

    def __init__(self, tfidf_vectorizer, trusted_domains=None):
        self.tfidf_vectorizer = tfidf_vectorizer
        self.trusted_domains = trusted_domains or TRUSTED_DOMAINS

    def _preprocess_url(self, url):
        url = str(url).lower()
        # keep characters relevant for tokenization (letters and digits)
        url = re.sub(r"[^a-z0-9]", " ", url)
        url = re.sub(r"([a-z])([0-9])", r"\1 \2", url)
        url = re.sub(r"([0-9])([a-z])", r"\1 \2", url)
        url = re.sub(r"([a-z])([A-Z])", r"\1 \2", url)

        tokens = url.split()
        URL_STOPWORDS = {"www", "com", "http", "https", "html", "htm", "php", "asp", "jsp"}
        tokens = [t for t in tokens if t not in URL_STOPWORDS]

        return " ".join(tokens)

    def _calculate_entropy(self, text):
        if not text:
            return 0.0
        counts = Counter(text)
        probs = [count / len(text) for count in counts.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)

    def _extract_structural_features(self, urls):
        suspicious_tlds = {'tk', 'ml', 'ga', 'cf', 'xyz', 'top', 'info', 'biz', 'cc', 'pw', 'online', 'site', 'club', 'fun'}
        high_trust_tlds = {'edu', 'gov', 'mil'}
        suspicious_words = {
            'admin', 'password', 'auth', 'webmail', 'paypal', 'apple', 'google', 'microsoft',
            'login', 'signin', 'verify', 'verification', 'confirm', 'confirmation', 'alert',
            'suspend', 'suspended', 'locked', 'frozen'
        }

        features_list = []
        urls = urls.astype(str).str.strip()

        for idx, url_str in enumerate(urls):
            features = {}
            if not url_str:
                default_features = [
                    'url_length', 'domain_length', 'path_length', 'query_length',
                    'dot_count', 'dash_count', 'underscore_count', 'slash_count',
                    'question_count', 'equal_count', 'ampersand_count', 'percent_count',
                    'has_ip', 'is_https', 'has_suspicious_tld', 'has_subdomain',
                    'url_entropy', 'domain_entropy', 'digits_ratio', 'suspicious_word_count',
                    'punycode_detected', 'subdomain_count', 'query_param_count', 'is_trusted_domain'
                ]
                features = {key: 0 for key in default_features}
                features_list.append(features)
                continue

            try:
                parsed = urlparse(url_str)
                extracted = tldextract.extract(url_str)
                registered_domain = ".".join(part for part in [extracted.domain, extracted.suffix] if part)
                domain_lower = parsed.netloc.lower()

                features['url_length'] = len(url_str)
                features['domain_length'] = len(parsed.netloc)
                features['path_length'] = len(parsed.path)
                features['query_length'] = len(parsed.query or '')

                features['dot_count'] = url_str.count('.')
                features['dash_count'] = url_str.count('-')
                features['underscore_count'] = url_str.count('_')
                features['slash_count'] = url_str.count('/')
                features['question_count'] = url_str.count('?')
                features['equal_count'] = url_str.count('=')
                features['ampersand_count'] = url_str.count('&')
                features['percent_count'] = url_str.count('%')

               # Detect IP addresses (IPv4 or IPv6) in the domain/netloc
                ipv4_pattern = r'\b\d{1,3}(?:\.\d{1,3}){3}\b'
                ipv6_pattern = r'([0-9a-fA-F:]{2,})'   # lightweight check for IPv6 inside [ ]

                features['is_ipv4'] = 1 if re.search(ipv4_pattern, parsed.netloc) else 0
                features['is_ipv6'] = 1 if re.search(ipv6_pattern, parsed.netloc) else 0
                features['has_ip'] = 1 if (features['is_ipv4'] or features['is_ipv6']) else 0

                # removed has_port - noisy in practice (many benign services include port tokens in examples)
                # features['has_port'] = 1 if ':' in parsed.netloc and not parsed.scheme in parsed.netloc else 0

                
                features['is_https'] = 1 if parsed.scheme == 'https' else 0
                features['has_suspicious_tld'] = 1 if extracted.suffix in suspicious_tlds else 0
                features['has_high_trust_tld'] = 1 if extracted.suffix in high_trust_tlds else 0
                features['has_subdomain'] = 1 if extracted.subdomain else 0

                features['url_entropy'] = self._calculate_entropy(url_str)
                features['domain_entropy'] = self._calculate_entropy(parsed.netloc)

                url_len = len(url_str)
                features['digits_ratio'] = len(re.findall(r'\d', url_str)) / url_len if url_len > 0 else 0
                # removed special_chars_ratio - often redundant with counts and TF-IDF
                # features['special_chars_ratio'] = len(re.findall(r'[^a-zA-Z0-9]', url_str)) / url_len if url_len > 0 else 0


                features['suspicious_word_count'] = sum(1 for word in suspicious_words if word in url_str.lower())
                features['punycode_detected'] = 1 if 'xn--' in parsed.netloc else 0
                # removed encoded_char_count - low signal in our datasets
                # features['encoded_char_count'] = len(re.findall(r'%[0-9a-fA-F]{2}', url_str))

                features['subdomain_count'] = len(extracted.subdomain.split('.')) if extracted.subdomain else 0
                features['query_param_count'] = len(parsed.query.split('&')) if parsed.query else 0

                 # NEW: trust_score (soft reputation)
                trust_score = 0.0
                if registered_domain:
                    registered_domain_lower = registered_domain.lower()
                    for td, score in self.trusted_domains.items():
                        if registered_domain_lower == td.lower() or registered_domain_lower.endswith('.' + td.lower()):
                            trust_score = score
                            break

                # Boost trust if high-trust TLD
                if extracted.suffix in high_trust_tlds:
                    trust_score = max(trust_score, 0.9)   # force minimum trust score        
                
                features['trust_score'] = trust_score
                features['is_trusted_domain'] = 1 if trust_score > 0 else 0

                features_list.append(features)

            except Exception:
                default_features = [
                    'url_length', 'domain_length', 'path_length', 'query_length',
                    'dot_count', 'dash_count', 'underscore_count', 'slash_count',
                    'question_count', 'equal_count', 'ampersand_count', 'percent_count',
                    'is_ipv4', 'is_ipv6', 'has_ip', 'is_https', 'has_suspicious_tld', 'has_high_trust_tld',
                    'has_subdomain', 'url_entropy', 'domain_entropy', 'digits_ratio', 'suspicious_word_count',
                    'punycode_detected', 'subdomain_count', 'query_param_count', 'trust_score', 'is_trusted_domain'
                ]
                features = {key: 0 for key in default_features}
                features_list.append(features)

        return pd.DataFrame(features_list)

    def fit(self, X, y=None):
        url_tokens = X['url'].astype(str).apply(self._preprocess_url)
        self.tfidf_vectorizer.fit(url_tokens)
        return self

    def transform(self, X):
        print("Extracting structural features...")
        start_time = time.time()
        X_structural = self._extract_structural_features(X['url'])
        print(f"Structural features extracted: {X_structural.shape[1]} (Time: {time.time() - start_time:.2f}s)")

        print("Extracting TF-IDF features...")
        start_time = time.time()
        url_tokens = X['url'].astype(str).apply(self._preprocess_url)
        tfidf_features = self.tfidf_vectorizer.transform(url_tokens)
        print(f"TF-IDF features extracted: {tfidf_features.shape[1]} (Time: {time.time() - start_time:.2f}s)")

        print("Combining features...")
        start_time = time.time()
        X_structural_sparse = csr_matrix(X_structural.values.astype(np.float32))
        X_combined = hstack([X_structural_sparse, tfidf_features], format='csr')

        self.structural_feature_names_ = list(X_structural.columns)
        self.tfidf_feature_names_ = list(self.tfidf_vectorizer.get_feature_names_out())
        self.combined_feature_names_ = self.structural_feature_names_ + self.tfidf_feature_names_
        self.idf_scores_ = self.tfidf_vectorizer.idf_

        print(f"Final sparse feature matrix shape: {X_combined.shape} (Time: {time.time() - start_time:.2f}s)")

        return X_combined


# -----------------------------
# Feature Selector (updated num_structural_features)
# -----------------------------
class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, n_tfidf_features=200):
        self.n_tfidf_features = n_tfidf_features
        self.selected_indices_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        print("Selecting features with XGBoost importance...")
        start_time = time.time()

        import xgboost as xgb

        X_sparse = X if hasattr(X, 'tocsr') else csr_matrix(X)

        # UPDATED: number of structural features after changes above
        num_structural_features = 28  # was 26 in original; adjusted to match extractor

        # Train temporary XGB to get feature importances
        temp_classifier = xgb.XGBClassifier(
            n_estimators=100,
            objective='binary:logistic',
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            tree_method='hist'
        )

        # Optionally subsample for huge datasets
        if X_sparse.shape[0] > 100000:
            sample_idx = np.random.choice(X_sparse.shape[0], 100000, replace=False)
            X_train_sample = X_sparse[sample_idx]
            y_train_sample = y[sample_idx]
        else:
            X_train_sample = X_sparse
            y_train_sample = y

        temp_classifier.fit(X_train_sample, y_train_sample)

        # Get feature importance scores
        importance_scores = temp_classifier.get_booster().get_score(importance_type='gain')
        feature_indices = [int(k[1:]) for k in importance_scores.keys()]
        feature_scores = [importance_scores[f'f{idx}'] for idx in feature_indices]

        all_scores = np.zeros(X_sparse.shape[1])
        for idx, score in zip(feature_indices, feature_scores):
            all_scores[idx] = score

        self.structural_indices = list(range(num_structural_features))

        tfidf_indices_original = np.arange(num_structural_features, X_sparse.shape[1])
        tfidf_scores = all_scores[num_structural_features:]

        # Ensure exactly n_tfidf_features are selected
        if len(tfidf_scores) > 0:
            n_tfidf = min(self.n_tfidf_features, len(tfidf_scores))
            top_tfidf_indices_local = np.argsort(tfidf_scores)[::-1][:n_tfidf]
            top_tfidf_indices_global = tfidf_indices_original[top_tfidf_indices_local]
        else:
            top_tfidf_indices_global = []

        self.selected_indices_ = self.structural_indices + top_tfidf_indices_global.tolist()
        self.feature_importances_ = all_scores[self.selected_indices_]

        print(f"Feature selection completed (Time: {time.time() - start_time:.2f}s)")
        print(f"Selected {len(self.selected_indices_)} features ({num_structural_features} structural + {len(top_tfidf_indices_global)} TF-IDF)")

        return self

    def transform(self, X):
        # Use sparse indexing if X is sparse
        if hasattr(X, 'tocsr'):
            return X[:, self.selected_indices_]
        else:
            return X[:, self.selected_indices_]


# -----------------------------
# Preprocessing Pipeline
# -----------------------------
class PreprocessingPipeline:
    def __init__(self, n_tfidf_features=200, min_df=3, max_df=0.98, trusted_domains=None):
        # Updated TF-IDF: reduced max_features to limit noise and use word tokens
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=max_df,
            max_features=3000,
            stop_words=None,
            token_pattern=r'(?u)\b[a-zA-Z]{2,}\b'
        )
        self.feature_extractor = URLFeatureExtractor(self.tfidf_vectorizer, trusted_domains=trusted_domains or TRUSTED_DOMAINS)
        self.feature_selector = FeatureSelector(n_tfidf_features=n_tfidf_features)
        self.is_fitted = False

    def fit(self, X, y):
        print("Fitting preprocessing pipeline...")
        self.feature_extractor.fit(X, y)
        X_transformed = self.feature_extractor.transform(X)
        self.feature_selector.fit(X_transformed, y)
        self.is_fitted = True
        return self

    def transform(self, X):
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transformation")
        X_transformed = self.feature_extractor.transform(X)
        X_selected = self.feature_selector.transform(X_transformed)
        print(f"Features after selection: {X_selected.shape}")  # will show (1, 228)
        return X_selected

    def get_feature_names(self):
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
        selected_feature_names = [self.feature_extractor.combined_feature_names_[i]
                                for i in self.feature_selector.selected_indices_]
        return selected_feature_names

    def get_feature_metadata(self):
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")

        selected_feature_names = self.get_feature_names()
        feature_metadata = []

        # Structural features (no IDF score)
        structural_features = [name for name in selected_feature_names
                             if name in self.feature_extractor.structural_feature_names_]
        for name in structural_features:
            feature_metadata.append(f"{name} : idf_score=None")

        # TF-IDF features with IDF scores
        tfidf_features = [(name, self.feature_extractor.idf_scores_[i - len(self.feature_extractor.structural_feature_names_)])
                         for i, name in enumerate(selected_feature_names)
                         if name not in self.feature_extractor.structural_feature_names_]

        tfidf_features_sorted = sorted(tfidf_features, key=lambda x: x[1], reverse=True)
        for name, idf_score in tfidf_features_sorted:
            feature_metadata.append(f"{name} : idf_score={idf_score:.4f}")

        return feature_metadata

    def save(self, filepath):
        joblib.dump(self, filepath)
        print(f"Preprocessing pipeline saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        pipeline = joblib.load(filepath)
        print(f"Preprocessing pipeline loaded from {filepath}")
        return pipeline


def create_preprocessing_pipeline(n_tfidf_features=200, min_df=3, max_df=0.98):
    return PreprocessingPipeline(n_tfidf_features=n_tfidf_features, min_df=min_df, max_df=max_df)


if __name__ == "__main__":
    # Example usage as standalone script
    print("Preprocessing Pipeline - Standalone Test")
    print("=" * 40)

    # Create sample data for testing
    sample_urls = [
        "https://www.example.com/path?query=1",
        "http://test-site.com/admin/login",
        "https://google.com/search?q=test"
    ]
    sample_labels = [0, 1, 0]

    X_sample = pd.DataFrame({'url': sample_urls})
    y_sample = np.array(sample_labels)

    # Create and fit pipeline
    pipeline = create_preprocessing_pipeline(n_tfidf_features=50, min_df=1, max_df=1.0)
    pipeline.fit(X_sample, y_sample)

    # Transform data
    X_transformed = pipeline.transform(X_sample)
    print(f"Transformed data shape: {X_transformed.shape}")

    # Get feature info
    feature_names = pipeline.get_feature_names()
    feature_metadata = pipeline.get_feature_metadata()

    print(f"Number of features: {len(feature_names)}")
    print("First 10 feature names:")
    for name in feature_names[:10]:
        print(f"  - {name}")

    print("Preprocessing pipeline test completed successfully!")

    print(len(pipeline.feature_extractor.structural_feature_names_))
    print(len(pipeline.feature_extractor.tfidf_feature_names_))
    print(pipeline.get_feature_names())

    # -----------------------------
    # Quick test for is_trusted_domain
    # -----------------------------
    print("\nTesting is_trusted_domain feature:")
    extractor = URLFeatureExtractor(TfidfVectorizer(), trusted_domains=TRUSTED_DOMAINS)
    df_test = pd.DataFrame({
        'url': [
            'https://chatgpt.com',
            'https://www.chatgpt.com',
            'https://sub.chatgpt.com',
            'https://gemini.google.com/app',
            'https://chat.deepseek.com/',
            'https://grok.com/',
            'https://copilot.microsoft.com/',
            'https://malicious-site.tk'
        ]
    })
    features_df = extractor._extract_structural_features(df_test['url'])
    print(features_df[['trust_score', 'is_trusted_domain']])
