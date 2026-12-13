"""Etap 1: pobranie zbiorów z Kaggle (tylko gdy brak lokalnej kopii) i czyszczenie."""

import shutil
from pathlib import Path

import pandas as pd

from features import normalize_url

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
URL_DATASET = ("taruntiwarihp/phishing-site-urls", RAW_DIR / "phishing_site_urls.csv")
EMAIL_DATASET = ("subhajournal/phishingemails", RAW_DIR / "phishing_emails.csv")


def _raw_csv(kaggle_id, path):
    if not path.exists():
        import kagglehub
        source = next(Path(kagglehub.dataset_download(kaggle_id)).rglob("*.csv"))
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, path)
    return pd.read_csv(path)


def clean(texts, labels, key):
    """Usuwa puste teksty, nieznane etykiety, duplikaty i obiekty z dwiema różnymi etykietami.

    `key` normalizuje tekst przed porównaniem, żeby np. "HTTP://a.com" i "a.com"
    nie trafiły jednocześnie do treningu i testu.
    """
    df = pd.DataFrame({"text": texts.astype(str).str.strip(), "is_phishing": labels})
    df = df[(df["text"] != "") & df["is_phishing"].notna()]
    k = df["text"].map(key)
    conflict = df.groupby(k)["is_phishing"].transform("nunique") > 1
    return df[~conflict & ~k.duplicated()].astype({"is_phishing": int}).reset_index(drop=True)


def load_urls():
    raw = _raw_csv(*URL_DATASET).dropna()
    return clean(raw["URL"], raw["Label"].map({"bad": 1, "good": 0}), normalize_url)


def load_emails():
    raw = _raw_csv(*EMAIL_DATASET).dropna()
    labels = raw["Email Type"].map({"Phishing Email": 1, "Safe Email": 0})
    return clean(raw["Email Text"], labels, lambda t: " ".join(t.split()))
