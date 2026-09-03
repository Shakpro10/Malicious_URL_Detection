import os
import re
import math
import json
import joblib
import numpy as np
import pandas as pd
import tldextract
from urllib.parse import urlparse, ParseResult
from collections import Counter
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, FeatureUnion
import tensorflow as tf


# ============================
# Trusted Domains (binary only)
# ============================
"""TRUSTED_DOMAINS = {
    "google.com", "youtube.com", "gmail.com", "live.com", "yahoo.com",
    "microsoft.com", "outlook.com", "apple.com", "icloud.com",
    "wikipedia.org", "chatgpt.com", "openai.com", "bing.com",
    "gemini.google.com", "copilot.microsoft.com", "dropbox.com",
    "deepseek.com", "bard.google.com", "grok.com", "temu.com.ng",
    "facebook.com", "instagram.com", "twitter.com", "x.com",
    "linkedin.com", "tiktok.com", "snapchat.com", "konga.com",
    "amazon.com", "ebay.com", "paypal.com", "stripe.com",
    "spotify.com", "netflix.com", "reddit.com", "whatsapp.com", 
    "wechat.com", "discord.com", "accessbankplc.com", "jumia.com.ng",
    "github.com", "gitlab.com", "bitbucket.org", "stackoverflow.com",
    "medium.com", "zoom.us", "slack.com", "notion.so", "heroku.com",
    "dev.to", "digitalocean.com", "aws.amazon.com", "cloudflare.com",
    "chase.com", "bankofamerica.com", "citibank.com", "wellsfargo.com",
    "capitalone.com", "hsbc.com", "barclays.com", "6libaba.com",
    "aliexpress.com", "shopify.com", "etsy.com", "walmart.com",
    "zenithbank.com", "gtbank.com", "firstbank.com", "accessbank.com",
    "fidelitybank.ng", "uba.com", "sterlingbank.com.ng", "polarisbank.com.ng",
    "kuda.com", "opay.com", "paga.com", "remita.net", "flutterwave.com",
    "paystack.com", "globusbank.com", "providusbank.com", "ecobank.com",
    "keystonebankng.com", "wema.com", "suntrustng.com", "fnbnigeria.com",
    "standardchartered.com", "unionbankng.com", "stanbicibtcnigeria.com"   
}"""

# ============================
# 1️⃣ Helper Functions
# ============================

def normalize_url(url):
    """Ensure URLs have http:// and wrap IPv6 correctly."""
    url = str(url).strip()
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    ipv6_pattern = r'(?<!\[)(?:[0-9a-fA-F]{1,4}:){2,}[0-9a-fA-F]{1,4}(?!\])'
    match = re.match(r'http://(' + ipv6_pattern + r')(/.*)?', url)
    if match:
        ip, rest = match.group(1), match.group(2) or ''
        url = f"http://[{ip}]{rest}"
    return url


def safe_parse(url):
    """Parse URL safely to avoid ValueError crashes."""
    try:
        return urlparse(url)
    except ValueError:
        return ParseResult(scheme='', netloc='', path=url, params='', query='', fragment='')


def _calculate_entropy(text):
    """Calculate Shannon entropy of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    probs = [count / len(text) for count in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


# ============================
# 2️⃣ Custom Transformers
# ============================

class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts handcrafted structural features from URLs."""

    def __init__(self):
        self.suspicious_tlds = {'tk', 'ml', 'ga', 'cf', 'xyz', 'top', 'info', 'biz', 'cc', 'pw', 'online', 'site', 'club', 'fun'}
        self.high_trust_tlds = {
            'gov', 'mil', 'gouv', 'govt', 'gc', 'edu', 'ac', 'academy', 'school', 'college', 'university', 'sch','int', 'un', 'eu', 
            'epa', 'nato', 'who', 'unesco', 'gov.ng', 'mil.ng', 'com.ng', 'net.ng', 'org.ng', 'name.ng', 'sch.ng', 'edu.ng', 'ac.ng', 
            'lagosstate.gov.ng', 'firs.gov.ng', 'ncc.gov.ng', 'nena.gov.ng', 'nafdac.gov.ng', 'nnpcgroup.com', 'customs.gov.ng', 
            'immigration.gov.ng', 'nipost.gov.ng', 'ncc.gov.ng', 'inecnigeria.org', 'cbn.gov.ng', 'edu.uk', 'ac.uk', 'gov.uk', 'edu.us', 
            'gov.us', 'edu.au', 'gov.au', 'edu.ca', 'gc.ca', 'edu.in', 'gov.in', 'edu.cn', 'gov.cn', 'edu.jp', 'go.jp', 'edu.za', 'gov.za', 
            'edu.sg', 'gov.sg', 'edu.ke', 'go.ke', 'edu.br', 'gov.br', 'edu.fr', 'gouv.fr', 'edu.de', 'bund.de', 'org', 'ngo', 'foundation', 
            'charity'}
        
        self.suspicious_words = {
            'admin', 'password', 'auth', 'webmail', 'paypal', 'apple', 'google', 'microsoft', 'login', 'signin', 'verify', 'verification', 
            'confirm', 'confirmation', 'alert', 'ebayisapi', 'suspend', 'suspended', 'locked', 'frozen', 'php', 'wp', 'include', 'tmp', 
            'cmd', 'webscr', 'option', 'wiki', 'index', 'bank', 'account', 'update', 'free', 'lucky', 'service','bonus'}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame({'url': X})
        df['url'] = df['url'].astype(str).str.strip().apply(normalize_url)
        df_stripped = df['url'].astype(str).str.strip().apply(normalize_url)
        parsed = df_stripped.apply(safe_parse)
        extractor = tldextract.TLDExtract(cache_dir="tld_cache")
        extracted = df_stripped.apply(lambda x: extractor(x))
        registered_domain = extracted.apply(lambda x: ".".join(part for part in [x.domain, x.suffix] if part))
        domain_lower = parsed.apply(lambda x: x.netloc.lower())

        # --- Structural features ---
        df_out = pd.DataFrame()
        # --- TLD FEATURES ---
        df_out["has_suspicious_tld"] = registered_domain.apply(lambda x: int(any(x.endswith(t) for t in self.suspicious_tlds)))
        df_out["has_high_trust_tld"] = registered_domain.apply(lambda x: int(any(x.endswith(t) for t in self.high_trust_tlds)))
        df_out["has_subdomain"] = extracted.apply(lambda x: int(bool(x.subdomain)))
        df_out["suspicious_word_count"] = df_stripped.apply(lambda x: sum(1 for w in self.suspicious_words if w in x.lower()))
        df_out["tld_length"] = extracted.apply(lambda x: len(x.suffix) if x.suffix else 0)
        df_out["url_entropy"] = df_stripped.apply(_calculate_entropy)
        df_out['domain_entropy'] = domain_lower.apply(_calculate_entropy)

        # --- PROTOCOL FEATURES ---
        df_out["has_https"] = parsed.apply(lambda x: int(x.scheme == "https"))
        df_out["has_http"] = parsed.apply(lambda x: int(x.scheme == "http"))

        # --- PHP FEATURES ---
        df_out["has_php_extension"] = df_stripped.str.lower().apply(lambda x: int(".php" in x))
        df_out["count_php"] = df_stripped.str.lower().apply(lambda x: x.count("php"))

        # --- WORDPRESS FEATURES ---
        df['has_wp_content'] = df_stripped.str.lower().apply(lambda x: int('wp-content' in x or 'wp_content' in x))

        # --- FILE EXTENSION FEATURES ---
        df_out["has_html"] = df_stripped.str.lower().apply(lambda x: int(".html" in x))
        df_out["has_htm"] = df_stripped.str.lower().apply(lambda x: int(".htm" in x))

        # --- DOMAIN FEATURES ---
        df_out["has_org_domain"] = parsed.apply(lambda x: int(".org" in x.netloc))
        df_out["subdomain_count"] = extracted.apply(lambda x: len(x.subdomain.split(".")) if x.subdomain else 0)
        df_out["domain_length"] = parsed.apply(lambda x: len(x.netloc))

        # --- URL STRUCTURE FEATURES ---
        df_out["url_length"] = df_stripped.apply(len)
        df_out["path_length"] = parsed.apply(lambda x: len(x.path))
        df_out["num_subdirectories"] = parsed.apply(lambda x: x.path.count("/"))
        #df_out["has_query"] = parsed.apply(lambda x: int(bool(x.query)))
        df_out["query_param_count"] = parsed.apply(lambda x: len(x.query.split("&")) if x.query else 0)
        df_out["query_length"] = parsed.apply(lambda x: len(x.query or ""))
        df_out["num_special_chars"] = df_stripped.apply(lambda x: len(re.findall(r"[%&=?]", x)))
    
        # First directory length
        def get_fd_length(url_path):
            """Returns the length of the first directory in a URL path."""
            try:
                parts = url_path.strip('/').split('/')
                return len(parts[0]) if parts else 0
            except Exception:
                return 0
            
        df_out["fd_length"] = parsed.apply(lambda x: get_fd_length(x.path))

        # --- RATIO FEATURES ---
        df_out["path_to_url_ratio"] = df.apply(lambda r: len(parsed[r.name].path) / len(r["url"]) if len(r["url"]) > 0 else 0, axis=1)
        df_out["query_to_url_ratio"] = df.apply(lambda r: len(parsed[r.name].query) / len(r["url"]) if len(r["url"]) > 0 else 0, axis=1)
        df_out["digits_ratio"] = df_stripped.apply(lambda x: len(re.findall(r"\d", x)))

        # --- CHARACTER COUNTS ---
        df_out["dot_count"] = df_stripped.str.count(".")
        df_out["dash_count"] = df_stripped.str.count("-")
        df_out["underscore_count"] = df_stripped.str.count("_")
        df_out["question_count"] = df_stripped.str.count("\?")
        df_out["equal_count"] = df_stripped.str.count("=")
        df_out["ampersand_count"] = df_stripped.str.count("&")
        df_out["percent_count"] = df_stripped.str.count("%")
        #df_out["at_count"] = df_stripped.str.count("@")
        df_out["www_count"] = df_stripped.str.count("www")
        df_out["letter_count"] = df_stripped.apply(lambda x: sum(c.isalpha() for c in x))
        df_out["encoded_char_count"] = df_stripped.apply(lambda x: len(re.findall(r"%[0-9a-fA-F]{2}", x)))

        # --- IP ADDRESS FEATURES ---
        # Detect IP addresses (IPv4 or IPv6) in the domain/netloc
        ipv4_pattern = r'\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.|$)){4}\b'
        ipv6_pattern = (
            r'\b(?:'
            r'(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,7}:|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,5}(?::[0-9A-Fa-f]{1,4}){1,2}|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,4}(?::[0-9A-Fa-f]{1,4}){1,3}|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,3}(?::[0-9A-Fa-f]{1,4}){1,4}|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,2}(?::[0-9A-Fa-f]{1,4}){1,5}|'
            r'[0-9A-Fa-f]{1,4}:(?:(?::[0-9A-Fa-f]{1,4}){1,6})|'
            r':(?:(?::[0-9A-Fa-f]{1,4}){1,7}|:)|'
            r'fe80:(?::[0-9A-Fa-f]{0,4}){0,4}%[0-9a-zA-Z]{1,}|'
            r'::(ffff(?::0{1,4}){0,1}:){0,1}'
            r'((25[0-5]|(2[0-4]|1{0,1}\d|)\d)\.){3,3}'
            r'(25[0-5]|(2[0-4]|1{0,1}\d|)\d)|'
            r'(?:[0-9A-Fa-f]{1,4}:){1,4}:'
            r'((25[0-5]|(2[0-4]|1{0,1}\d|)\d)\.){3,3}'
            r'(25[0-5]|(2[0-4]|1{0,1}\d|)\d)'
            r')\b'
        )

        def detect_ip(p):
            return int(bool(re.search(ipv4_pattern, p.netloc) or re.search(ipv6_pattern, p.netloc)))

        df_out["has_ip"] = parsed.apply(detect_ip)

        # --- SHORTENER DETECTION ---
        # Precompile regex for efficiency
        shortening_pattern = re.compile(
            r'(bit\.ly|goo\.gl|tinyurl\.com?|ow\.ly|t\.co|is\.gd|j\.mp|buff\.ly|'
            r'bitly\.com|rebrand\.ly|t\.ly|shorturl\.at|v\.gd|tiny\.cc|snip\.ly|'
            r'bit\.do|soo\.gd|shrtco\.de|trib\.al|lnkd\.in|git\.io|qr\.ae|db\.tt|'
            r'po\.st|bc\.vc|u\.to|cutt\.ly|adf\.ly|short\.io|yourls\.org|clk\.im|'
            r'tinu\.be|2\.gp|x\.co|hyperurl\.co|t2m\.io|capsulink\.com|linktr\.ee|'
            r'lnk\.bio|smarturl\.it|rb\.gy|snip\.ng|sml\.ng|goto\.ng|9ja\.link|linknaija\.com)',
            re.IGNORECASE
        )

        df_out["short_url"] = df_stripped.apply(lambda x: int(bool(shortening_pattern.search(x))))

        # --- SLASH FEATURES ---
        # Function for slash count
        def count_slashes(url): 
            slash_count = url.count('/')
            
            # Adjust only if URL has 'http://' or 'https://'
            if url.startswith('http://') or url.startswith('https://'):
                slash_count -= 2  # remove the two after the scheme
            
            # Prevent negative count (edge cases)
            return max(slash_count, 0)
        
        df_out["slash_count"] = df_stripped.apply(count_slashes)

        # --- TRUSTED DOMAIN FEATURE ---
        # df_out["is_trusted"] = domain_lower.apply(lambda x: int(x in TRUSTED_DOMAINS))

        return df_out.values


class TfidfURLTransformer(BaseEstimator, TransformerMixin):
    """TF-IDF vectorizer for URLs with preprocessing and feature selection."""

    def __init__(self, k_best=175, max_features=5000):
        self.vectorizer = TfidfVectorizer(
            preprocessor=self._preprocess_url,
            ngram_range=(1, 2),
            min_df=0.000025,
            max_df=0.85,
            max_features=max_features,
            token_pattern=r'(?u)\b[a-zA-Z]{2,}\b'
        )
        self.selector = SelectKBest(chi2, k=k_best)

    @staticmethod
    def _preprocess_url(url):
        url = url.lower()
        url = re.sub(r"[^a-z0-9]", " ", url)
        url = re.sub(r"([a-z])([0-9])", r"\1 \2", url)
        url = re.sub(r"([0-9])([a-z])", r"\1 \2", url)
        tokens = url.split()
        URL_STOPWORDS = {"www", "com", "http", "https", "html", "php", "asp", "jsp"}
        tokens = [t for t in tokens if t not in URL_STOPWORDS]
        return " ".join(tokens)

    def fit(self, X, y):
        X_tfidf = self.vectorizer.fit_transform(X)
        self.selector.fit(X_tfidf, y)
        return self

    def transform(self, X):
        X_tfidf = self.vectorizer.transform(X)
        X_selected = self.selector.transform(X_tfidf)
        return X_selected.toarray().astype(np.float32)


# ============================
# 3️⃣ Build Full Pipeline
# ============================

def build_feature_pipeline():
    """Constructs and returns the complete preprocessing pipeline."""
    structural_pipe = Pipeline([
        ('struct_features', StructuralFeatureExtractor()),
        ('scaler', StandardScaler())
    ])
   
    tfidf_pipe = Pipeline([
        ('tfidf', TfidfURLTransformer())
    ])

    combined = FeatureUnion([
        ('structural', structural_pipe),
        ('tfidf', tfidf_pipe)
    ])

    return combined


# ============================
# 4️⃣ Save the pipeline
# ============================

if __name__ == "__main__":
    print("🚀 Building full feature engineering pipeline...")

    # Dummy fit for saving the pipeline (replace with your actual training data)
    df = pd.read_csv("dataset/cleaned_dataset.csv")
    X = df["url"]
    y = df["label"].map({'benign': 0, 'malicious': 1})

    pipeline = build_feature_pipeline()
    pipeline.fit(X, y)

    os.makedirs("model_artifact_fine_tuned", exist_ok=True)

    # Save with joblib (more efficient than pickle)
    joblib.dump(pipeline, "model_artifact_fine_tuned/feature_pipeline.pkl")
    print("✅ Saved: feature_pipeline.pkl")

