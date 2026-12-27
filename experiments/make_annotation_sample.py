"""Uzorak od 300 pravih poruka chatbotu (WildChat-1M, ODC-BY) za rucno oznacavanje.

150 nasumicnih + 150 s rijecima koje cesto prate emociju, jer bi u cisto nasumicnom uzorku
gotovo sve bilo neutralno. Vrsta uzorka zapisana je odvojeno, da oznacivaci budu slijepi.

Pokretanje: python make_annotation_sample.py data/raw/wildchat_shard.parquet
"""
import random
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).parent / "annotation"
CUES = {
    "frustration": r"\b(still (not|doesn|isn|wrong)|not what i|that'?s wrong|you'?re wrong|incorrect|doesn'?t work|"
                   r"didn'?t work|stop (it|that|doing|saying|repeating|being)|useless|again you|i (already )?(said|told)|annoying|ridiculous|wtf)\b",
    "sadness": r"\b(?:i|i'm|im|me|my)\b.*\b(sad|depressed|lonely|heartbroken|miss (him|her|my)|i cried|hopeless|grief)\b",
    "fear": r"\b(?:i|i'm|im|me|my)\b.*\b(worried|anxious|scared|afraid|nervous|panic|terrified)\b",
    "positive": r"\b(thanks|thank you|great job|awesome|perfect|love it|amazing|excellent)\b",
}
QUOTA = {"frustration": 60, "sadness": 30, "fear": 30, "positive": 30}


def usable(text):
    """2-50 rijeci, pretezno latinica, bez poveznica i oznaka koda."""
    return (2 <= len(text.split()) <= 50 and sum(c.isascii() for c in text) / len(text) > 0.95
            and not re.search(r"https?://|<[a-z?/]|[{};]\s*$", text))


def candidates(path):
    cols = ["conversation", "language", "toxic", "redacted"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=cols):
        for row in batch.to_pylist():
            conv = row["conversation"]
            if row["language"] != "English" or row["toxic"] or row["redacted"] or len(conv) < 4:
                continue
            turns = [i for i in range(2, len(conv)) if conv[i]["role"] == "user"
                     and usable(conv[i]["content"] or "")]
            if turns:
                yield conv, turns


def main(path):
    rng = random.Random(42)
    pools, seen = {k: [] for k in ["random", *CUES]}, set()
    for conv, turns in candidates(path):
        if rng.random() < 0.3:  # nasumicni dio bira se prije trazenja rijeci, pa ostaje reprezentativan
            stratum, i = "random", rng.choice(turns)
        else:
            hits = [(k, t) for k, rx in CUES.items() for t in turns if re.search(rx, conv[t]["content"].lower())]
            if not hits:
                continue
            stratum, i = min(hits, key=lambda h: len(pools[h[0]]))  # prednost rjedim skupinama
        text = " ".join(conv[i]["content"].split())
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        pools[stratum].append((text, " ".join((conv[i - 1]["content"] or "").split())[:300]))
    print({k: len(v) for k, v in pools.items()})
    rows = [(s, *r) for s, n in QUOTA.items() for r in rng.sample(pools[s], min(n, len(pools[s])))]
    rows += [("random", *r) for r in rng.sample(pools["random"], 300 - len(rows))]  # manjak ide u nasumicni dio
    rng.shuffle(rows)
    df = pd.DataFrame(rows, columns=["stratum", "poruka", "prethodni_odgovor_bota"])
    df.insert(0, "id", range(1, len(df) + 1))
    OUT.mkdir(exist_ok=True)
    df[["id", "stratum"]].to_csv(OUT / "NE_OTVARATI_vrsta_uzorka.csv", index=False)
    for who in ("reo", "marin"):
        target = OUT / f"oznake_{who}.csv"
        if target.exists():
            sys.exit(f"{target} vec postoji, ne prepisujem oznake.")
        df[["id", "prethodni_odgovor_bota", "poruka"]].assign(oznaka="", nesiguran="").to_csv(target, index=False)
    print(df["stratum"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
