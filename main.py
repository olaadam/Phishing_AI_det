"""Cały eksperyment: python main.py

1. URL-e: cechy, strojenie NB i LinearSVC, wynik na teście, ataki z generatora (per technika).
2. E-maile: TF-IDF, strojenie NB i LinearSVC, wynik na teście.
3. Bramka: treść + linki w jednej decyzji, porównanie wariantów i scenariusze ataków.
Wyniki trafiają do results/, wytrenowana bramka do models/gateway.joblib (dla demo.py).
"""

import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from features import UrlFeatures, email_vectorizer
from gateway import save_gateway, train_gateway
from load_prepare_data import load_emails, load_urls
from model_tuning import NB_GRID, SVM_GRID, predict, select_threshold, tune
from synthetic_urls import generate_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def split(df):
    """Stratyfikowany podział 60% trening / 10% walidacja / 30% test."""
    trainval, test = train_test_split(df, test_size=0.3, random_state=42, stratify=df["is_phishing"])
    train, val = train_test_split(trainval, test_size=1 / 7, random_state=42, stratify=trainval["is_phishing"])
    return train, val, test


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "fpr": fp / max(fp + tn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def report(name, m):
    ok = "TAK" if m["f1"] > 0.92 and m["fpr"] < 0.02 else "NIE"
    print(f"{name:32s} F1={m['f1']:.4f}  FPR={m['fpr']:.4f}  precision={m['precision']:.4f}  "
          f"recall={m['recall']:.4f}  kryterium: {ok}")


def section(title):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def train_and_test(X_train, X_val, X_test, train, val, test, prefix, objective="f1"):
    """Stroi NB i LinearSVC na walidacji (kryterium progu: `objective`); zwraca {nazwa: (model, próg, predykcje na teście)} i metryki."""
    models, results = {}, {}
    for name, grid in [("Naive Bayes", NB_GRID), ("LinearSVC", SVM_GRID)]:
        model, threshold = tune(grid, X_train, train["is_phishing"], X_val, val["is_phishing"], name, objective)
        pred = predict(model, threshold, X_test)
        models[name], results[name] = (model, threshold, pred), metrics(test["is_phishing"], pred)
    for name, m in results.items():
        report(f"{prefix} test | {name}", m)
    return models, results


def url_experiment():
    section("1. URL-e — taruntiwarihp/phishing-site-urls")
    train, val, test = split(load_urls())
    print(f"URL-i: trening {len(train)}, walidacja {len(val)}, test {len(test)}")
    features = UrlFeatures().fit(train["text"])
    X_train, X_val, X_test = (features.transform(d["text"]) for d in (train, val, test))
    # próg URL: najwyższy recall przy FPR <= MAX_FPR (przepuszczony link jest groźniejszy niż fałszywy alarm)
    models, results = train_and_test(X_train, X_val, X_test, train, val, test, "URL", objective="recall")

    print("\nAtaki z generatora — odsetek oznaczonych jako phishing (legalne = fałszywe alarmy):")
    synthetic = generate_dataset(4000, seed=43)
    X_syn = features.transform(synthetic["url"])
    for name, (model, threshold, _) in models.items():
        synthetic[name] = predict(model, threshold, X_syn)
    by_technique = synthetic.groupby(["is_phishing", "technique"])[list(models)].mean()
    print(by_technique.round(3).to_string())

    parts = {"features": features, "model": models["LinearSVC"][0], "X_val": X_val, "y_val": val["is_phishing"]}
    confusion = {f"URL — {n}": (test["is_phishing"], m[2]) for n, m in models.items()}
    return {"test": results, "threat_model": by_technique.reset_index().to_dict("records")}, parts, confusion


def good_word_attack(train, texts, n_words=30):
    """Dokleja słowa najbardziej typowe dla legalnej poczty (Lowd & Meek 2005)."""
    counts = CountVectorizer(stop_words="english", token_pattern=r"[a-z]{4,}", min_df=5)
    X = counts.fit_transform(train["text"].str.lower())
    y = train["is_phishing"].to_numpy()
    legit, phish = (np.asarray(X[y == c].sum(axis=0)).ravel() + 1 for c in (0, 1))
    ratio = np.log(legit / legit.sum()) - np.log(phish / phish.sum())
    good = counts.get_feature_names_out()[np.argsort(-ratio)[:50]]
    rng = random.Random(42)
    return [t + "\n\n" + " ".join(rng.choice(good) for _ in range(n_words)) for t in texts]


def email_experiment():
    section("2. E-maile — subhajournal/phishingemails")
    train, val, test = split(load_emails())
    print(f"E-maile: trening {len(train)}, walidacja {len(val)}, test {len(test)}")
    vec = email_vectorizer().fit(train["text"])
    X_train, X_val, X_test = (vec.transform(d["text"]) for d in (train, val, test))
    models, results = train_and_test(X_train, X_val, X_test, train, val, test, "E-mail")
    model, threshold, _ = models["LinearSVC"]
    parts = {"vec": vec, "model": model, "threshold": threshold, "train": train, "val": val, "test": test,
             "X_train": X_train, "X_val": X_val}
    confusion = {f"E-mail — {n}": (test["is_phishing"], m[2]) for n, m in models.items()}
    return {"test": results}, parts, confusion


def gateway_experiment(url, email):
    section("3. Bramka pocztowa — treść + linki w jednej decyzji")
    gw = train_gateway(email["vec"], email["model"], email["X_train"], email["train"], email["X_val"], email["val"],
                       url["features"], url["model"], url["X_val"], url["y_val"],
                       augment_urls=generate_dataset(4000, seed=100))
    w = gw.combiner.coef_[0]
    print(f"Wagi: treść {w[0]:.2f}, najgorszy link {w[1]:.2f} | próg {gw.threshold:.3f}")

    def text_only(texts):
        return predict(email["model"], email["threshold"], email["vec"].transform(texts))

    def worst_link(texts):
        return np.array([max((p for _, p in l), default=0.0) for l in gw.links(texts)])

    link_threshold = select_threshold(worst_link(email["val"]["text"]), email["val"]["is_phishing"])[0]
    variants = {"tylko treść": text_only,
                "tylko linki": lambda texts: (worst_link(texts) > link_threshold).astype(int),
                "bramka": gw.predict}

    test = email["test"]
    results = {"weights": {"text": w[0], "link": w[1]}, "test": {}}
    for name, variant in variants.items():
        results["test"][name] = metrics(test["is_phishing"], variant(test["text"].tolist()))
        report(f"E-mail test | {name}", results["test"][name])

    # link z generatora doklejony do e-maili ze zbioru testowego (inny seed niż przy nauce wag)
    synthetic = generate_dataset(2000, seed=7)
    phishing_links = synthetic.loc[synthetic["is_phishing"] == 1, "url"].tolist()
    bank_links = synthetic.loc[synthetic["technique"] == "real_bank", "url"].tolist()
    legit = test.loc[test["is_phishing"] == 0, "text"].tolist()[:800]
    attacked = good_word_attack(email["train"], test.loc[test["is_phishing"] == 1, "text"].tolist())

    def add_link(texts, links):
        return [f"{t}\n\n{links[i % len(links)]}" for i, t in enumerate(texts)]

    scenarios = {
        "legalny + link phishingowy (wykryć)": add_link(legit, phishing_links),
        "good-word attack (wykryć)": attacked,
        "good-word attack + link phishingowy (wykryć)": add_link(attacked, phishing_links),
        "legalny + link prawdziwego banku (fałszywy alarm)": add_link(legit, bank_links),
    }
    table = pd.DataFrame({name: {s: variant(texts).mean() for s, texts in scenarios.items()}
                          for name, variant in variants.items()})
    print("\nScenariusze ataków — odsetek oznaczonych jako phishing:")
    print(table.round(3).to_string())
    results["scenarios"] = table.to_dict("index")

    save_gateway(gw)
    return results, {"Bramka (treść + linki)": (test["is_phishing"], gw.predict(test["text"].tolist()))}


def plot(confusion, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 15), constrained_layout=True)
    for ax, (title, (y, pred)) in zip(axes.flat, confusion.items()):
        ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Legalny", "Phishing"],
                                                cmap="Blues", values_format=",", ax=ax, colorbar=False)
        ax.set_title(title)
    for ax in axes.flat[len(confusion):]:
        ax.axis("off")
    fig.savefig(path, dpi=110)


def main():
    url_results, url_parts, confusion = url_experiment()
    email_results, email_parts, email_confusion = email_experiment()
    gateway_results, gateway_confusion = gateway_experiment(url_parts, email_parts)
    confusion.update(email_confusion)
    confusion.update(gateway_confusion)

    RESULTS_DIR.mkdir(exist_ok=True)
    results = {"urls": url_results, "emails": email_results, "gateway": gateway_results}
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    plot(confusion, RESULTS_DIR / "confusion_matrices.png")
    print("\nZapisano results/metrics.json, results/confusion_matrices.png i models/gateway.joblib")


if __name__ == "__main__":
    main()
