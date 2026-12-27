"""Usporedba kandidata na DialMAGE dev dijelu.

Pokretanje (svaka reprezentacija zasebno, moze usporedno):
    python train_text.py tfidf|minilm|bge|hybrid
"""
import sys
import time

import pandas as pd

from common import (MAIN_SOURCES, ROOT, combine, fit, load, load_emb, load_many, make_tfidf, scores, timed_predict)

GRID = {"logreg": [0.3, 1, 3], "svm": [0.03, 0.1, 0.3], "nb": [0.1, 0.5], "rf": [1]}
DEV = "dialmage_dev"


def features(rep, train_texts, dev_texts):
    """Vraca parove (tezina, X_train, X_dev)."""
    if rep in ("minilm", "bge"):
        return [(None, load_emb(rep, MAIN_SOURCES), load_emb(rep, [DEV]))]
    vec = make_tfidf()
    a, b = vec.fit_transform(train_texts), vec.transform(dev_texts)
    if rep == "tfidf":
        return [(None, a, b)]
    da, db = load_emb("bge", MAIN_SOURCES), load_emb("bge", [DEV])
    return [(w, combine(a, da, w), combine(b, db, w)) for w in (0.5, 1, 2)]


def main(rep):
    X_text, y = load_many(MAIN_SOURCES)
    dev_text, y_dev, _ = load(DEV)
    rows = []
    for weight, X, X_dev in features(rep, X_text, dev_text):
        for kind, grid in GRID.items():
            if (kind == "nb" and rep != "tfidf") or (kind == "rf" and weight not in (None, 1)):
                continue
            for C in grid:
                start = time.time()
                clf = fit(kind, X, y, C)
                pred, ms = timed_predict(clf, X_dev)
                rows.append({"rep": rep, "clf": kind, "C": C, "weight": weight, **scores(y_dev, pred),
                             "fit_s": time.time() - start, "ms_per_msg": ms})
                print(f"{rep} {kind} C={C} w={weight} F1={rows[-1]['macro_f1']:.3f} "
                      f"({rows[-1]['fit_s']:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(ROOT / f"results/dev_{rep}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
