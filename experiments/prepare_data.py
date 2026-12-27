"""Svodi sve skupove na zajednickih 5 klasa i sprema ih u data/processed/.

Pokretanje: python prepare_data.py
"""
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
LABELS = ["neutral", "positive", "frustration_anger", "sadness", "fear"]

DAIR = {"joy": "positive", "love": "positive", "anger": "frustration_anger",
        "sadness": "sadness", "fear": "fear"}  # surprise ispada

# Ekmanove grupe iz rada GoEmotions (Demszky i sur., 2020).
# Ispadaju: grupa "surprise" (realization, surprise, curiosity, confusion) i disgust, jer ih nemamo u klasama.
_EKMAN = {
    "frustration_anger": ["anger", "annoyance", "disapproval"],
    "fear": ["fear", "nervousness"],
    "positive": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
                 "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "neutral": ["neutral"],
}
GOEMO = {src: dst for dst, srcs in _EKMAN.items() for src in srcs}
SYNTH = {"POSITIVE": "positive", "NEGATIVE": "frustration_anger", "NEUTRAL": "neutral"}
# EmoWOZ: 1 = fearful/sad/disappointed (mijesano) i 3 = apologetic ispadaju
EMOWOZ = {0: "neutral", 2: "frustration_anger", 4: "frustration_anger", 5: "positive", 6: "positive"}


def norm(text):
    """Kljuc za duplikate: mala slova, samo slova i brojke."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def hf_names(path, column):
    info = json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"][column]
    return (info.get("feature") or info)["names"]


def load_dair(split):
    path = RAW / f"dair_{split}.parquet"
    names, df = hf_names(path, "label"), pd.read_parquet(path)
    return pd.DataFrame({"text": df["text"], "label": [DAIR.get(names[i]) for i in df["label"]]}).dropna()


def load_goemo(split):
    path = RAW / f"goemo_{split}.parquet"
    names, df = hf_names(path, "labels"), pd.read_parquet(path)
    rows = []
    for text, ids in zip(df["text"], df["labels"]):
        mapped = {GOEMO.get(names[i]) for i in ids}
        if len(mapped) == 1 and None not in mapped:  # samo jednoznacni primjeri
            rows.append((text, mapped.pop()))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_synth():
    df = pd.read_csv(ROOT.parent / "dataset/data/sentiment_dataset.csv")
    return pd.DataFrame({"text": df["text"], "label": df["label"].map(SYNTH)})


def load_dialmage():
    dialogs = json.loads((RAW / "emowoz_emowoz-dialmage.json").read_text())
    split_ids = json.loads((RAW / "emowoz_data-split.json").read_text())
    out = {}
    for split in ("train", "dev", "test"):
        rows = []
        for did in split_ids[split]["dialmage"]:
            key = did if did in dialogs else f"{did}.json"
            if key not in dialogs:
                continue
            for turn, item in enumerate(dialogs[key]["log"]):
                if item["emotion"] and item["text"].strip():
                    emo = item["emotion"][-1]["emotion"]
                    rows.append((item["text"].strip(), EMOWOZ.get(emo), emo, key, turn))
        out[split] = pd.DataFrame(rows, columns=["text", "label", "emowoz", "dialogue_id", "turn"])
    return out


def clean_train(df, banned):
    df = df.assign(key=df["text"].map(norm))
    df = df[(df["key"] != "") & ~df["key"].isin(banned)]
    conflicting = df.groupby("key")["label"].nunique()
    df = df[~df["key"].isin(conflicting[conflicting > 1].index)]
    return df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dm = load_dialmage()
    evals = {"dialmage_dev": dm["dev"], "dialmage_test": dm["test"],
             "dair_val": load_dair("validation"), "dair_test": load_dair("test"),
             "goemo_val": load_goemo("validation"), "goemo_test": load_goemo("test")}
    banned = {norm(t) for df in evals.values() for t in df["text"]}
    trains = {"dair_train": load_dair("train"), "goemo_train": load_goemo("train"),
              "synth_train": load_synth(), "dialmage_train": dm["train"].dropna(subset=["label"])[["text", "label"]]}
    for name, df in trains.items():
        cleaned = clean_train(df, banned)
        assert not {norm(t) for t in cleaned["text"]} & banned
        cleaned.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:15} {len(df):6} -> {len(cleaned):6}  {cleaned['label'].value_counts().to_dict()}")
    for name, df in evals.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:15} {len(df):6}            {df['label'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
