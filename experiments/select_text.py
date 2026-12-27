"""Primjenjuje PRAVILO_ODABIRA.md, jednom otvara test i sprema odabrani model.

Pokretanje: python select_text.py
"""
import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from common import (CHAT_LABELS, MAIN_SOURCES, ROOT, SEED, combine, fit, load, load_emb, load_many, make_tfidf, scores,
                    timed_predict)

RES = ROOT / "results"
ALL_LABELS = ["neutral", "positive", "frustration_anger", "sadness", "fear"]
SOURCES = {"samo dair-ai": ("dair_train",), "samo GoEmotions": ("goemo_train",), "samo sinteticki": ("synth_train",),
           "sva tri": MAIN_SOURCES, "sva tri + DialMAGE": (*MAIN_SOURCES, "dialmage_train")}
TESTS = {"DialMAGE (chatbot)": "dialmage_test", "dair-ai": "dair_test", "GoEmotions": "goemo_test"}


def choose(table):
    """Pravila 4 i 5: najbolji Macro F1; unutar 0.01 odlucuje odziv na frustraciju, zatim brzina."""
    near = table[table["macro_f1"] >= table["macro_f1"].max() - 0.01]
    return near.sort_values(["recall_frustration_anger", "ms_per_msg"], ascending=[False, True]).iloc[0]


class Model:
    def __init__(self, rep, kind, C, weight):
        self.rep, self.C, self.weight = rep, C, weight
        self.kind = "svm_cal" if kind == "svm" else kind
        self.emb = {"minilm": "minilm", "bge": "bge", "hybrid": "bge"}.get(rep)

    def _x(self, names, texts, train=False):
        dense = load_emb(self.emb, names) if self.emb else None
        if self.rep in ("minilm", "bge"):
            return dense
        if train:
            self.vec = make_tfidf().fit(texts)
        sparse = self.vec.transform(texts)
        return sparse if self.rep == "tfidf" else combine(sparse, dense, self.weight)

    def train(self, names):
        texts, y = load_many(names)
        self.clf = fit(self.kind, self._x(names, texts, train=True), y, self.C)
        return self

    def predict(self, name):
        texts, y, _ = load(name)
        return y, *timed_predict(self.clf, self._x([name], texts))


def bootstrap(y, pred, groups, n=1000):
    """95 % interval; ponovno se uzorkuju cijeli dijalozi, jer poruke istog dijaloga nisu neovisne."""
    rng, ids = np.random.default_rng(SEED), np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in ids}
    vals = []
    for _ in range(n):
        idx = np.concatenate([index[g] for g in rng.choice(ids, len(ids))])
        vals.append(scores(y[idx], pred[idx])["macro_f1"])
    return np.percentile(vals, [2.5, 97.5])


def main():
    dev = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("dev_*.csv"))])
    missing = {"tfidf", "minilm", "bge", "hybrid"} - set(dev["rep"])
    if missing:
        sys.exit(f"Nedostaju rezultati za: {missing}")
    best = dev.sort_values("macro_f1", ascending=False).groupby(["rep", "clf"], as_index=False).first()
    best = best.sort_values("macro_f1", ascending=False)
    best.to_csv(RES / "1_usporedba_dev.csv", index=False)
    print(best[["rep", "clf", "C", "weight", "macro_f1", "accuracy", "f1_neutral", "f1_positive",
                "f1_frustration_anger", "recall_frustration_anger", "ms_per_msg"]].round(3).to_string(index=False))
    win = choose(best)
    spec = (win["rep"], win["clf"], win["C"], win["weight"])
    print("\nODABRANO:", spec)

    rows, models = [], {}
    for name, sources in SOURCES.items():
        models[name] = Model(*spec).train(sources)
        row = {"treniranje": name}
        for test_name, test in TESTS.items():
            y, pred, _ = models[name].predict(test)
            labels = [k for k in ALL_LABELS if k in set(y)]
            row[test_name] = scores(y, pred, labels)["macro_f1"]
        rows.append(row)
    cross = pd.DataFrame(rows)
    cross.to_csv(RES / "2_prijenos_test.csv", index=False)
    print("\nMacro F1 na testu, po izvoru treniranja\n" + cross.round(3).to_string(index=False))

    groups = pd.read_csv(ROOT / "data/processed/dialmage_test.csv")["dialogue_id"].to_numpy()[load("dialmage_test")[2]]
    report = {}
    for name in ("sva tri", "sva tri + DialMAGE"):
        y, pred, ms = models[name].predict("dialmage_test")
        lo, hi = bootstrap(y, pred, groups)
        y_dev, pred_dev, _ = models[name].predict("dialmage_dev")
        report[name] = {**scores(y, pred), "ci95": [lo, hi], "ms_per_msg": ms,
                        "dev_macro_f1": scores(y_dev, pred_dev)["macro_f1"]}
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=ALL_LABELS, normalize=None, cmap="Blues",
                                                colorbar=False, xticks_rotation=30, ax=ax)
        ax.set(title=f"DialMAGE test, trenirano: {name}", xlabel="Predviđeno", ylabel="Stvarno")
        fig.tight_layout()
        fig.savefig(RES / f"matrica_{'s' if 'DialMAGE' in name else 'bez'}_dialmage.png", dpi=150)
        joblib.dump({"spec": spec, "vectorizer": getattr(models[name], "vec", None), "classifier": models[name].clf,
                     "embedding": models[name].emb, "weight": models[name].weight, "labels": ALL_LABELS},
                    ROOT / f"models/text_{'s' if 'DialMAGE' in name else 'bez'}_dialmage.joblib")
    y = load("dialmage_test")[1]
    report["vecinska klasa"] = scores(y, np.full(len(y), "neutral", dtype=object))
    (RES / "3_test.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("\n" + pd.DataFrame(report).T.drop(columns=["ci95"]).astype(float).round(3).to_string())
    print({k: np.round(v["ci95"], 3).tolist() for k, v in report.items() if "ci95" in v})


if __name__ == "__main__":
    main()
