"""Bira pragove pracenja trenda na DialMAGE dev i jednom ih provjerava na testu.

Pitanje: prepoznaje li se frustracija bolje kad gledamo tijek razgovora nego samo zadnju poruku?
Pokretanje: python tune_trend.py bez|s      (model bez ili s DialMAGE porukama u treningu)
"""
import itertools
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from common import ROOT, SEED, combine

sys.path.insert(0, str(ROOT.parent / "sentiment_service"))
from emotion_state import FRUSTRATED, TARGET, update  # noqa: E402

GRID = {"alpha": [0.3, 0.5, 0.7, 0.85], "repeat": [0.0, 0.2, 0.4, 0.6], "enter": np.round(np.arange(0.1, 0.71, 0.05), 2),
        "gap": [0.0, 0.05, 0.1, 0.15]}


def load_split(model, name):
    """Sve korisnicke poruke, i one bez oznake, jer i one mijenjaju stanje razgovora."""
    df = pd.read_csv(ROOT / f"data/processed/{name}.csv")
    texts = df["text"].fillna("").astype(str)
    dense = np.load(ROOT / f"data/embeddings/{model['embedding']}_{name}.npy") if model["embedding"] else None
    X = dense if model["vectorizer"] is None else model["vectorizer"].transform(texts)
    if model["vectorizer"] is not None and dense is not None:
        X = combine(X, dense, model["weight"])
    df["p"] = model["classifier"].predict_proba(X)[:, list(model["classifier"].classes_).index(TARGET)]
    return df.assign(text=texts).sort_values(["dialogue_id", "turn"]).reset_index(drop=True)


def track(df, params):
    out = []
    for _, dialogue in df.groupby("dialogue_id", sort=False):
        state = None
        for text, p in zip(dialogue["text"], dialogue["p"]):
            state = update(state, text, {TARGET: p}, params)
            out.append((state["average"], state["state"] == FRUSTRATED, state["event"] is not None))
    return pd.DataFrame(out, columns=["average", "frustrated", "event"], index=df.index)


def measure(df, pred, score):
    keep = df["label"].notna()
    y = (df["label"] == TARGET)[keep]
    p, r, f, _ = precision_recall_fscore_support(y, pred[keep], average="binary", zero_division=0)
    return {"precision": p, "recall": r, "f1": f, "avg_precision": average_precision_score(y, score[keep])}


def difference(df, a, b, n=1000):
    """95 % interval za razliku F1 (a - b), uz ponovno uzorkovanje cijelih dijaloga."""
    keep = df["label"].notna().to_numpy()
    y, a, b = (df["label"] == TARGET).to_numpy()[keep], a.to_numpy()[keep], b.to_numpy()[keep]
    groups = df["dialogue_id"].to_numpy()[keep]
    ids, rng = np.unique(groups), np.random.default_rng(SEED)
    index = {g: np.flatnonzero(groups == g) for g in ids}
    f1 = lambda t, p: 2 * (t & p).sum() / max(t.sum() + p.sum(), 1)
    vals = []
    for _ in range(n):
        i = np.concatenate([index[g] for g in rng.choice(ids, len(ids))])
        vals.append(f1(y[i], a[i]) - f1(y[i], b[i]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def main(which):
    model = joblib.load(ROOT / f"models/text_{which}_dialmage.joblib")
    dev, test = load_split(model, "dialmage_dev"), load_split(model, "dialmage_test")

    # I jedna poruka dobiva svoj najbolji prag, inace usporedba ne bi bila postena.
    single = max(np.round(np.arange(0.05, 0.96, 0.01), 2), key=lambda t: measure(dev, dev["p"] >= t, dev["p"])["f1"])
    rows = []
    for alpha, repeat, enter, gap in itertools.product(*GRID.values()):
        params = {"alpha": alpha, "repeat": repeat, "enter": float(enter), "exit": float(max(enter - gap, 0.02))}
        t = track(dev, params)
        rows.append({**params, **measure(dev, t["frustrated"], t["average"]), "events": int(t["event"].sum())})
    grid = pd.DataFrame(rows).sort_values("f1", ascending=False)
    grid.to_csv(ROOT / f"results/4_trend_dev_{which}.csv", index=False)
    best = grid.iloc[0][["alpha", "repeat", "enter", "exit"]].astype(float).to_dict()

    report = {"params": best, "single_threshold": float(single)}
    for name, df in (("dev", dev), ("test", test)):
        t, one = track(df, best), df["p"] >= single
        no_repeat = track(df, {**best, "repeat": 0.0})
        report[name] = {"jedna poruka": measure(df, one, df["p"]),
                        "trend bez ponavljanja": measure(df, no_repeat["frustrated"], no_repeat["average"]),
                        "trend": measure(df, t["frustrated"], t["average"]),
                        "razlika_f1_ci95": difference(df, t["frustrated"], one)}
        print(f"\n{name}\n" + pd.DataFrame({k: v for k, v in report[name].items() if isinstance(v, dict)}).T.round(3).to_string())
        print("trend - jedna poruka, 95 % interval za F1:", np.round(report[name]["razlika_f1_ci95"], 3))
    print("\nodabrano na dev:", best, "| prag za jednu poruku:", single)
    (ROOT / f"results/5_trend_{which}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
