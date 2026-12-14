"""Etap 3: strojenie Naive Bayes / LinearSVC i progu decyzji na zbiorze walidacyjnym.

Dla każdej wartości hiperparametru model uczy się na treningu, a na walidacji
wybierany jest próg przy FPR <= MAX_FPR (zapas względem wymaganych 2%), który
maksymalizuje wybrane kryterium:
* "f1"     - najwyższe F1 (e-maile, bramka);
* "recall" - najwyższy recall, czyli pełne wykorzystanie budżetu FPR (URL-e: mniej
             przepuszczonych linków kosztem większej liczby fałszywych alarmów).
Zbiór testowy nie bierze udziału w żadnym wyborze.
"""

import numpy as np
from sklearn.base import clone
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

MAX_FPR = 0.015
NB_GRID = [MultinomialNB(alpha=a) for a in (0.01, 0.03, 0.1, 0.3, 1.0)]
SVM_GRID = [LinearSVC(C=c, dual=True, max_iter=5000, random_state=42) for c in (0.1, 0.3, 1.0, 3.0)]


def scores(model, X):
    """Im wyższy wynik, tym bardziej phishing (SVM: funkcja decyzyjna, NB: log-odds)."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    log_proba = model.predict_log_proba(X)
    return log_proba[:, 1] - log_proba[:, 0]


def select_threshold(s, y, max_fpr=MAX_FPR, objective="f1"):
    """Próg maksymalizujący `objective` ("f1" albo "recall") przy FPR <= max_fpr; phishing gdy wynik > próg.

    Zwraca (próg, wartość kryterium, FPR). Przy remisie wybiera próg z mniejszym FPR.
    """
    s, y = np.asarray(s, dtype=float), np.asarray(y)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[s[1:] != s[:-1], True]  # próg można postawić tylko między różnymi wynikami
    s, tp, fp = s[last], tp[last], fp[last]
    value = 2 * tp / (tp + fp + y.sum()) if objective == "f1" else tp / max(y.sum(), 1)
    fpr = fp / (len(y) - y.sum())
    value = np.where(fpr > max_fpr, -1, value)
    i = int(np.argmax(value))
    if value[i] < 0:
        return float(s[0]), 0.0, 0.0  # żaden próg nie spełnia limitu: nic nie oznaczamy
    lower = s[i + 1] if i + 1 < len(s) else s[i] - 1
    return (s[i] + lower) / 2, float(value[i]), float(fpr[i])


def tune(grid, X_train, y_train, X_val, y_val, name="", objective="f1"):
    # Zwraca (model, próg)
    best = None
    for model in grid:  # dla kazdej wartosci alpha / C 
        # uczenie na treningu 
        model = clone(model).fit(X_train, y_train)
        # najlepszy próg na walidacji
        threshold, value, fpr = select_threshold(scores(model, X_val), y_val, objective=objective)
        print(f"  {name} {model}: walidacja {objective}={value:.4f} FPR={fpr:.4f}")
        # zapamietaj najlepsza wersje 
        if best is None or value > best[0]:
            best = (value, model, threshold)
    return best[1], best[2]


def predict(model, threshold, X):
    return (scores(model, X) > threshold).astype(int)
