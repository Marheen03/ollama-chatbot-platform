"""Zajednicko za sve pokuse s tekstualnim modelom."""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
ROOT = Path(__file__).parent
MAIN_SOURCES = ("dair_train", "goemo_train", "synth_train")
CHAT_LABELS = ["neutral", "positive", "frustration_anger"]  # klase koje DialMAGE sadrzi
SEED = 42


def load(name):
    """Vraca tekstove, oznake i masku redaka koji imaju oznaku."""
    df = pd.read_csv(ROOT / f"data/processed/{name}.csv")
    keep = df["label"].notna().to_numpy()
    return df.loc[keep, "text"].astype(str).to_numpy(), df.loc[keep, "label"].to_numpy(), keep


def load_many(names):
    parts = [load(n) for n in names]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def load_emb(model, names):
    return np.concatenate([np.load(ROOT / f"data/embeddings/{model}_{n}.npy")[load(n)[2]] for n in names])


def make_tfidf():
    # Bez stop-rijeci: engleski popis brise "not", "no" i "never", a one mijenjaju emociju.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 max_features=80_000, sublinear_tf=True)),
    ])


def combine(sparse, dense, weight):
    """Hibrid: oba bloka imaju normirane retke, a weight odreduje utjecaj embeddinga."""
    return sp.hstack([sparse, sp.csr_matrix(dense * weight)], format="csr")


def make_clf(kind, C=1.0):
    if kind == "logreg":
        return LogisticRegression(C=C, max_iter=400, class_weight="balanced")
    if kind == "svm":
        return LinearSVC(C=C, class_weight="balanced")
    if kind == "svm_cal":  # daje vjerojatnosti, sto treba za pracenje trenda
        return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=3)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=5,
                                      class_weight="balanced_subsample", random_state=SEED)
    if kind == "nb":
        return MultinomialNB(alpha=C)
    raise ValueError(kind)


def fit(kind, X, y, C=1.0):
    clf = make_clf(kind, C)
    return clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y)) if kind == "nb" else clf.fit(X, y)


def scores(y, pred, labels=CHAT_LABELS):
    recalls = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    f1s = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    return {"macro_f1": f1s.mean(), "accuracy": float(np.mean(y == pred)),
            **{f"f1_{k}": v for k, v in zip(labels, f1s)},
            **{f"recall_{k}": v for k, v in zip(labels, recalls)}}


def timed_predict(clf, X):
    start = time.perf_counter()
    pred = clf.predict(X)
    return pred, (time.perf_counter() - start) * 1000 / X.shape[0]
