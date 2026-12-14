"""Bramka pocztowa: jedna decyzja na e-mail z oceny treści i oceny linków.

Wynik modelu treści i wynik najgorszego linku (model URL) są zamieniane na
prawdopodobieństwa, a regresja logistyczna uczy się, ile waży każdy z nich.
W korpusie e-maili linki w phishingu to głównie zwykłe strony spamowe, więc
do nauki wag dokładamy legalne e-maile z doklejonym linkiem z generatora
(phishingowym -> 1, legalnym -> 0). Bez tego bramka ignorowałaby linki.
Dokładamy też phishingowe e-maile z losowym linkiem z generatora (-> 1), żeby
niewinny link nie działał jak alibi dla phishingowej treści. Bez tego bramka
zaniżała wagę treści i przepuszczała ~4 razy więcej phishingu niż sam model treści.
"""

import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from model_tuning import scores, select_threshold

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gateway.joblib"
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)


def extract_urls(text):
    urls = (u.rstrip(".,;:!?_-") for u in URL_RE.findall(str(text)))
    return list(dict.fromkeys(u for u in urls if len(u) > 4))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _calibrator(raw_scores, y):
    """Platt scaling: surowy wynik SVM -> prawdopodobieństwo."""
    return LogisticRegression().fit(np.c_[raw_scores], y)


class Gateway:
    def __init__(self, email_vec, email_model, url_features, url_model, text_cal, url_cal):
        self.email_vec, self.email_model, self.text_cal = email_vec, email_model, text_cal
        self.url_features, self.url_model, self.url_cal = url_features, url_model, url_cal

    def text_probability(self, texts):
        raw = scores(self.email_model, self.email_vec.transform(texts))
        return self.text_cal.predict_proba(np.c_[raw])[:, 1]

    def links(self, texts):
        """[(url, p_phishing), ...] dla każdego e-maila."""
        per_email = [extract_urls(t) for t in texts]
        flat = [u for urls in per_email for u in urls]
        if not flat:
            return [[] for _ in texts]
        raw = scores(self.url_model, self.url_features.transform(flat))
        probs = iter(self.url_cal.predict_proba(np.c_[raw])[:, 1])
        return [[(u, float(next(probs))) for u in urls] for urls in per_email]

    @staticmethod
    def features(p_text, links):
        # brak linków = 0 (żaden dowód); celowo bez cechy "czy są linki", bo w korpusie
        # legalne e-maile częściej mają linki i bramka nauczyłaby się tego artefaktu
        worst = [_logit(max(p for _, p in l)) if l else 0.0 for l in links]
        return np.c_[_logit(p_text), worst]

    def probability(self, texts):
        texts = list(texts)
        return self.combiner.predict_proba(self.features(self.text_probability(texts), self.links(texts)))[:, 1]

    def predict(self, texts):
        return (self.probability(texts) > self.threshold).astype(int)

    def explain(self, text):
        p_text, links = self.text_probability([text]), self.links([text])
        x = self.features(p_text, links)[0]
        w = self.combiner.coef_[0]
        p = self.combiner.predict_proba(x[None])[0, 1]
        return {"is_phishing": p > self.threshold, "probability": p, "threshold": self.threshold,
                "text_probability": p_text[0], "links": links[0],
                # wkład w log-odds decyzji: dodatni pcha w stronę phishingu
                "text_contribution": w[0] * x[0], "links_contribution": w[1] * x[1]}


def train_gateway(email_vec, email_model, X_train, train, X_val, val,
                  url_features, url_model, X_url_val, y_url_val, augment_urls):
    gw = Gateway(email_vec, email_model, url_features, url_model,
                 _calibrator(scores(email_model, X_val), val["is_phishing"]),
                 _calibrator(scores(url_model, X_url_val), y_url_val))
    y = train["is_phishing"].to_numpy()
    texts = train["text"].tolist()
    # Model treści zna swój trening prawie na pamięć, więc do nauki wag bierzemy wyniki
    # out-of-fold: każdy e-mail oceniony przez model, który go nie widział.
    oof = cross_val_predict(clone(email_model), X_train, y, cv=5, method="decision_function")
    p_text = gw.text_cal.predict_proba(np.c_[oof])[:, 1]

    rng = np.random.default_rng(0)
    X, labels = [gw.features(p_text, gw.links(texts))], [y]
    # legalna treść + link: etykieta = etykieta linku; phishingowa treść + dowolny link: nadal phishing
    for cls, seed in ((0, 0), (1, 1)):
        chosen = rng.choice(np.flatnonzero(y == cls), min(len(augment_urls), (y == cls).sum()), replace=False)
        links = augment_urls.sample(len(chosen), random_state=seed)
        aug_texts = [f"{texts[i]}\n\n{u}" for i, u in zip(chosen, links["url"])]
        X.append(gw.features(p_text[chosen], gw.links(aug_texts)))
        labels.append(links["is_phishing"].to_numpy() if cls == 0 else np.ones(len(chosen), dtype=int))
    gw.combiner = LogisticRegression().fit(np.vstack(X), np.concatenate(labels))
    gw.threshold = select_threshold(gw.probability(val["text"]), val["is_phishing"])[0]
    return gw


def save_gateway(gw, path=MODEL_PATH):
    # stop_words_ trzyma miliony odrzuconych n-gramów i nie jest potrzebne do transform
    for vec in (gw.email_vec, gw.url_features.chars, gw.url_features.words):
        vec.__dict__.pop("stop_words_", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gw, path, compress=3)


def load_gateway(path=MODEL_PATH):
    return joblib.load(path)
