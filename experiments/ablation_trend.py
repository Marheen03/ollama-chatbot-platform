"""Odakle dolazi dobitak trenda? Svaka inacica dobiva vlastite pragove na devu, zatim jedno mjerenje na testu.

Pokretanje: python ablation_trend.py <inacica>   (vidi CASES), pa `python ablation_trend.py tablica`
"""
import itertools
import json
import sys

import joblib
import numpy as np
import pandas as pd

from common import ROOT
from tune_trend import TARGET, difference, load_split, measure, track
from emotion_state import DEFAULTS  # noqa: E402  (putanju dodaje tune_trend)

ENTER, GAPS = np.round(np.arange(0.1, 0.81, 0.05), 2), [0.0, 0.05, 0.1]
CASES = {  # alpha, repeat, koristi li detektor, smije li jedna poruka biti dovoljna
    "samo ponavljanje, bez detektora": ([0.2, 0.3, 0.5, 0.7], [0.8], False, True),
    "detektor + prosjek, bez ponavljanja": ([0.3, 0.5, 0.7, 0.85], [0.0], True, True),
    "detektor + ponavljanje, bez prosjeka": ([1.0], [0.2, 0.4, 0.6, 0.8], True, True),
    "sve": ([0.3, 0.5, 0.7], [0.4, 0.6, 0.8], True, True),
    "sve, jedna poruka nije dovoljna": ([0.2, 0.3, 0.4, 0.5], [0.4, 0.6, 0.8], True, False),
}
OUT = ROOT / "results/ablation"


def run(case):
    alphas, repeats, detector, single_ok = CASES[case]
    model = joblib.load(ROOT / "models/text_s_dialmage.joblib")
    dev, test = load_split(model, "dialmage_dev"), load_split(model, "dialmage_test")
    if not detector:
        dev["p"], test["p"] = 0.0, 0.0
    best = None
    for alpha, repeat, enter, gap in itertools.product(alphas, repeats, ENTER, GAPS):
        if not single_ok and enter <= alpha:  # iz mirnog stanja jedna poruka dize prosjek najvise do alpha
            continue
        params = {"alpha": alpha, "repeat": repeat, "enter": float(enter), "exit": float(round(max(enter - gap, .02), 2))}
        t = track(dev, params)
        f1 = measure(dev, t["frustrated"], t["average"])["f1"]
        if best is None or f1 > best[0]:
            best = (f1, params)
    t = track(test, best[1])
    one = load_split(model, "dialmage_test")["p"] >= json.loads((ROOT / "results/5_trend_s.json").read_text())["single_threshold"]
    OUT.mkdir(exist_ok=True)
    row = {"inacica": case, "dev_f1": best[0], **measure(test, t["frustrated"], t["average"]),
           "razlika_ci95": difference(test, t["frustrated"], one), "params": best[1]}
    (OUT / f"{list(CASES).index(case)}.json").write_text(json.dumps(row, ensure_ascii=False))


def final():
    """Postavke koje aplikacija stvarno koristi: DEFAULTS iz emotion_state.py."""
    model = joblib.load(ROOT / "models/text_s_dialmage.joblib")
    dev, test = load_split(model, "dialmage_dev"), load_split(model, "dialmage_test")
    single = json.loads((ROOT / "results/5_trend_s.json").read_text())["single_threshold"]
    d, t = track(dev, DEFAULTS), track(test, DEFAULTS)
    row = {"inacica": "KONACNO (jedna poruka nije dovoljna, uz histerezu)",
           "dev_f1": measure(dev, d["frustrated"], d["average"])["f1"], **measure(test, t["frustrated"], t["average"]),
           "razlika_ci95": difference(test, t["frustrated"], test["p"] >= single), "params": DEFAULTS}
    (OUT / "9.json").write_text(json.dumps(row, ensure_ascii=False))


def table():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    single = json.loads((ROOT / "results/5_trend_s.json").read_text())
    test = pd.read_csv(ROOT / "data/processed/dialmage_test.csv")
    rate = (test["label"].dropna() == TARGET).mean()
    rows = [{"inacica": "uvijek 'frustriran'", "precision": rate, "recall": 1.0, "f1": 2 * rate / (1 + rate),
             "avg_precision": rate},
            {"inacica": "detektor, samo jedna poruka", "dev_f1": single["dev"]["jedna poruka"]["f1"],
             **single["test"]["jedna poruka"]}, *rows]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/6_ablacija_trenda.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    {"tablica": table, "konacno": final}.get(sys.argv[1], lambda: run(sys.argv[1]))()
