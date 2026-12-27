"""Racuna i sprema embeddinge svih skupova. Pokretanje: python embed.py minilm|bge"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache"))
MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge": "BAAI/bge-small-en-v1.5"}


def main(name):
    import numpy as np
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(int(os.environ.get("THREADS", 6)))
    model = SentenceTransformer(MODELS[name], device="cpu")
    model.max_seq_length = 128
    out = ROOT / "data/embeddings"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((ROOT / "data/processed").glob("*.csv")):
        texts = pd.read_csv(path)["text"].astype(str).tolist()
        start = time.time()
        emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        np.save(out / f"{name}_{path.stem}.npy", emb.astype("float32"))
        print(f"{name} {path.stem} {emb.shape} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
