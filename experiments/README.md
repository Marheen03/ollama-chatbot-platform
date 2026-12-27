# Pokusi: detektor emocija

Sve se pokreće iz ove mape. Podaci, embeddinzi, modeli i `.venv` nisu u gitu.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

| Korak | Naredba | Izlaz |
|---|---|---|
| 1. Priprema podataka | `python prepare_data.py` | `data/processed/*.csv`, zajedničkih 5 klasa |
| 2. Embeddinzi | `python embed.py minilm`, `python embed.py bge` | `data/embeddings/` |
| 3. Usporedba kandidata | `python train_text.py tfidf` (i `minilm`, `bge`, `hybrid`) | `results/dev_*.csv` |
| 4. Odabir i test | `python select_text.py` | `results/1_*.csv`, `2_*.csv`, `3_test.json`, matrice, `models/` |
| 5. Trend | `python tune_trend.py s`, zatim `python ablation_trend.py` (inačice su u `CASES`, pa `konacno` i `tablica`) | `results/5_*.json`, `6_ablacija_trenda.csv` |
| 6. LLM kao detektor | `python llm_detector.py llama3.2:3b --context 6` | `results/llm_*.jsonl` |
| 7. Ručne oznake | upute su u `annotation/UPUTE.md`, zatim `python agreement.py` | κ i popis za dogovor |

Glavni rezultati su u `results/SAZETAK.md`. Pravilo po kojem biramo model zapisano je prije pokusa u `PRAVILO_ODABIRA.md`.

## Izvorni podaci (`data/raw/`)

| Datoteka | Izvor | Licenca |
|---|---|---|
| `dair_{train,validation,test}.parquet` | [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion), mapa `split` | samo obrazovanje i istraživanje |
| `goemo_{train,validation,test}.parquet` | [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions), mapa `simplified` | Apache 2.0 |
| `emowoz_emowoz-dialmage.json`, `emowoz_data-split.json` | [EmoWOZ](https://zenodo.org/records/6506504) | CC BY-NC 4.0 |
| `wildchat_shard.parquet` | [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M), `train-00002-of-00014` | ODC-BY |
