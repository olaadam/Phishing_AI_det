"""Etap 2: cechy URL-i (TF-IDF + cechy strukturalne i słowa kluczowe) oraz TF-IDF dla e-maili."""

import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

KEYWORDS = {
    "login", "signin", "secure", "verify", "account", "update", "bank", "confirm", "password",
    "webscr", "billing", "wallet", "support", "security", "paypal", "ebay", "apple",
    "microsoft", "amazon", "alert", "suspend", "unlock",
}
IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def normalize_url(url):
    # Usuwamy schemat
    return re.sub(r"^[a-z][a-z0-9+.-]*://", "", str(url).strip().lower())


def url_stats(urls):
    """Cechy strukturalne: długości (URL, host, ścieżka), liczniki znaków, subdomeny, IP/port, słowa kluczowe."""
    rows = []
    for url in urls:
        u = normalize_url(url)
        netloc = re.split(r"[/?#]", u, maxsplit=1)[0]
        host_port = netloc.split("@")[-1]  # przy "bank.pl@evil.com" prawdziwym hostem jest evil.com
        host = host_port.split(":")[0]
        path = u[len(netloc):]
        digits = sum(c.isdigit() for c in u)
        words = set(re.findall(r"[a-z]{3,}", u))
        rows.append([len(u), len(host), len(path), u.count("."), u.count("-"), u.count("@"), digits,
                     digits / max(len(u), 1), u.count("/"), path.partition("?")[2].count("="),
                     max(host.count(".") - 1, 0), bool(IPV4.match(host)), ":" in host_port,
                     len(words & KEYWORDS)])
    return np.array(rows, dtype=float)


class UrlFeatures:
    def fit(self, urls):
        texts = [normalize_url(u) for u in urls]
        # N-gramy znakowe 1-5
        self.chars = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=200_000,
                                     min_df=3, sublinear_tf=True).fit(texts)
        # Słowa i pary słów
        self.words = TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), max_features=200_000,
                                     min_df=2, sublinear_tf=True).fit(texts)
        # Cechy strukturalne
        self.scaler = MinMaxScaler().fit(url_stats(urls))
        return self

    def transform(self, urls):
        texts = [normalize_url(u) for u in urls]
        # przycięcie do [0, 1], bo MultinomialNB nie przyjmuje wartości ujemnych
        stats = np.clip(self.scaler.transform(url_stats(urls)), 0, 1)
        return hstack([self.chars.transform(texts), self.words.transform(texts), csr_matrix(stats)]).tocsr()


def email_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, min_df=2,
                           stop_words="english", sublinear_tf=True)
