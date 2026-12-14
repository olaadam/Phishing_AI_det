"""Testy bez internetu i bez prawdziwych danych: kluczowe funkcje + cały main.py i demo.py na danych syntetycznych."""

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import demo
from features import normalize_url, url_stats
from gateway import extract_urls
from load_prepare_data import clean
from model_tuning import select_threshold
from synthetic_urls import generate_dataset

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("max_fpr", [0.0, 0.05, 0.2])
@pytest.mark.parametrize("objective", ["f1", "recall"])
def test_select_threshold_matches_brute_force(seed, max_fpr, objective):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    s = np.round(y + rng.normal(0, 1, 300), 1)  # zaokrąglenie daje remisy wyników
    threshold, value, fpr = select_threshold(s, y, max_fpr, objective)

    def value_fpr(t):
        pred = s > t
        tp, fp = (pred & (y == 1)).sum(), (pred & (y == 0)).sum()
        v = 2 * tp / (tp + fp + y.sum()) if objective == "f1" else tp / y.sum()
        return v, fp / (y == 0).sum()

    candidates = [value_fpr(t) for t in np.r_[np.unique(s) - 1e-9, s.max()]]
    best = max((v for v, r in candidates if r <= max_fpr), default=0)
    assert value == pytest.approx(best)
    assert value_fpr(threshold)[0] == pytest.approx(value)
    if value > 0:  # przy remisie kryterium wybierany jest próg z najmniejszym FPR
        assert fpr == pytest.approx(min(r for v, r in candidates if r <= max_fpr and v == pytest.approx(best)))
    assert value_fpr(threshold)[1] == pytest.approx(fpr)
    assert fpr <= max_fpr


def test_url_features():
    assert normalize_url("HTTPS://WWW.Bank.pl/Login ") == "www.bank.pl/login"
    a, b, c = url_stats(["https://192.168.1.1:8080/paypal/login", "192.168.1.1:8080/paypal/login",
                         "docs.python.org/3.1.2.4/verify"])
    assert (a == b).all()  # schemat nie zmienia cech
    assert a[11] == 1 and a[12] == 1 and a[13] == 2  # host to IP, jest port; słowa kluczowe: paypal, login
    assert c[11] == 0  # wzorzec IP w ścieżce to nie host-IP
    at_sign = url_stats(["www.bank.pl@evil.com/verify"])[0]
    assert at_sign[1] == len("evil.com")  # host po @


def test_clean_drops_duplicates_conflicts_and_unknown():
    texts = pd.Series(["a.com/x", "HTTP://A.com/x", "b.com", "B.com", "c.com", " ", "d.com"])
    labels = pd.Series([1, 1, 0, 1, 0, 0, None])
    out = clean(texts, labels, normalize_url)
    assert out["text"].tolist() == ["a.com/x", "c.com"]  # duplikat, sprzeczne etykiety, pusty, brak etykiety


def test_extract_urls():
    assert extract_urls("see http://a.com/x, www.b.org. and http://a.com/x") == ["http://a.com/x", "www.b.org"]
    assert extract_urls("list: https://lists.x.net/info____") == ["https://lists.x.net/info"]
    assert extract_urls("no links, just example.com") == []


def test_demo_read_email():
    stream = io.StringIO("first\nsecond\nKONIEC\n\nKONIEC\nthird\n")
    assert demo.read_email(stream) == "first\nsecond"
    assert demo.read_email(stream) == "third"
    assert demo.read_email(stream) is None


def _emails(n):
    rows = []
    for i in range(n):
        if i % 2:
            rows.append((f"Urgent: verify your account password now, case {i}. Click the link below.", "Phishing Email"))
        else:
            rows.append((f"Team meeting notes {i}, agenda for the weekly project review. "
                         f"Archive: http://lists.example.org/pipermail/team/{i}", "Safe Email"))
    return pd.DataFrame(rows, columns=["Email Text", "Email Type"])


def test_main_and_demo_end_to_end(tmp_path):
    """main.py i demo.py na danych syntetycznych w kopii projektu: sprawdza, że całość działa."""
    for f in ["main.py", "load_prepare_data.py", "features.py", "model_tuning.py", "gateway.py",
              "synthetic_urls.py", "demo.py"]:
        shutil.copy(REPO / f, tmp_path / f)
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    urls = generate_dataset(4000, seed=1)
    pd.DataFrame({"URL": urls["url"], "Label": urls["is_phishing"].map({1: "bad", 0: "good"})}).to_csv(
        raw / "phishing_site_urls.csv", index=False)
    _emails(1500).to_csv(raw / "phishing_emails.csv", index=False)

    run = subprocess.run([sys.executable, "main.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    results = json.loads((tmp_path / "results" / "metrics.json").read_text())
    for task in ("urls", "emails"):
        for model in ("Naive Bayes", "LinearSVC"):
            assert results[task]["test"][model]["f1"] > 0.9  # przy zepsutym pipeline F1 spada do ~0.5
    assert results["gateway"]["test"]["bramka"]["f1"] > 0.9
    assert (tmp_path / "results" / "confusion_matrices.png").exists()

    demo_run = subprocess.run(
        [sys.executable, "demo.py"], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        input="Urgent: verify your account password now. Click the link below.\nKONIEC\n"
              "Team meeting notes, agenda for the weekly project review.\n"
              "Archive: http://lists.example.org/pipermail/team/7\n",
    )
    assert demo_run.returncode == 0, demo_run.stderr
    assert "WERDYKT: PHISHING" in demo_run.stdout and "WERDYKT: NIE PHISHING" in demo_run.stdout
