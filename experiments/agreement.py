"""Slaganje oznacivaca. Pokretanje: python agreement.py"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

DIR = Path(__file__).parent / "annotation"
LABELS = ["neutral", "positive", "frustration_anger", "sadness", "fear"]


def main():
    a, b = (pd.read_csv(DIR / f"oznake_{who}.csv", dtype=str).fillna("") for who in ("reo", "marin"))
    df = a.merge(b, on=["id", "poruka", "prethodni_odgovor_bota"], suffixes=("_reo", "_marin"))
    for who in ("reo", "marin"):
        col = df[f"oznaka_{who}"] = df[f"oznaka_{who}"].str.strip().str.lower()
        if not col.isin(LABELS).all():
            sys.exit(f"oznake_{who}.csv: prazne ili nepoznate oznake u retcima id = "
                     f"{df.loc[~col.isin(LABELS), 'id'].tolist()[:20]}")
    x, y = df["oznaka_reo"], df["oznaka_marin"]
    print(f"Poruka: {len(df)}, jednako: {(x == y).mean():.1%}, Cohenov kappa: {cohen_kappa_score(x, y):.2f}")
    print(pd.DataFrame(confusion_matrix(x, y, labels=LABELS), index=LABELS, columns=LABELS))
    df[x != y].assign(dogovor="").to_csv(DIR / "za_dogovor.csv", index=False)
    print("Neslaganja su u annotation/za_dogovor.csv; upisite konacnu oznaku u stupac 'dogovor'.")


if __name__ == "__main__":
    main()
