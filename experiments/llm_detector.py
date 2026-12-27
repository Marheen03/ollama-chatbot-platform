"""LLM kao detektor emocija, bez treniranja, na istim podacima kao klasifikator.

Treba pokrenut Ollama posluzitelj (Kaggle ili INFOCOV). Prekid nije problem: nastavlja gdje je stao.
    python llm_detector.py llama3.2:3b --split dialmage_dev               # samo zadnja poruka
    python llm_detector.py llama3.2:3b --split dialmage_dev --context 6   # i prethodnih 6 poruka
"""
import argparse
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

from common import CHAT_LABELS, ROOT, scores

LABELS = ["neutral", "positive", "frustration_anger", "sadness", "fear"]
PROMPT = """Classify the emotion the user expresses in their LAST message to a chatbot.

- neutral: a question, request or fact with no emotion
- positive: satisfaction, joy or real gratitude
- frustration_anger: dissatisfaction, annoyance or anger, correcting the bot, repeating a request it failed
- sadness: sadness, disappointment, loneliness
- fear: worry, anxiety, fear

Return JSON with the key "emotion"."""
SCHEMA = {"type": "object", "properties": {"emotion": {"type": "string", "enum": LABELS}}, "required": ["emotion"]}


def ask(host, model, user):
    body = {"model": model, "stream": False, "format": SCHEMA, "options": {"temperature": 0, "seed": 42},
            "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        content = json.load(resp)["message"]["content"]
    try:
        label = json.loads(content)["emotion"]
    except (ValueError, KeyError, TypeError):
        label = None
    return label if label in LABELS else "invalid"


def build_input(row, logs, context):
    if not context:
        return f"LAST message: {row.text}"
    turns = logs[row.dialogue_id]["log"][max(0, row.turn - context):row.turn]
    first = row.turn - len(turns)
    history = "\n".join(f"{'User' if (first + i) % 2 == 0 else 'Chatbot'}: {t['text']}"
                        for i, t in enumerate(turns) if t["text"].strip())
    return f"Conversation so far:\n{history or '(empty)'}\n\nLAST message: {row.text}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--split", default="dialmage_dev", choices=["dialmage_dev", "dialmage_test"])
    ap.add_argument("--context", type=int, default=0, help="koliko prethodnih poruka LLM vidi")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    args = ap.parse_args()

    df = pd.read_csv(ROOT / f"data/processed/{args.split}.csv").dropna(subset=["label"]).head(args.limit)
    logs = json.loads((ROOT / "data/raw/emowoz_emowoz-dialmage.json").read_text())
    out = ROOT / f"results/llm_{args.model.replace(':', '-').replace('/', '-')}_{args.split}_ctx{args.context}.jsonl"
    done = {}
    if out.exists():
        done = {(r["dialogue_id"], r["turn"]): r for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as fh:
        for row in df.itertuples():
            if (row.dialogue_id, row.turn) in done:
                continue
            start = time.perf_counter()
            pred = ask(args.host, args.model, build_input(row, logs, args.context))
            rec = {"dialogue_id": row.dialogue_id, "turn": row.turn, "label": row.label, "pred": pred,
                   "s": time.perf_counter() - start}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[row.dialogue_id, row.turn] = rec
    res = pd.DataFrame([done[k] for k in zip(df["dialogue_id"], df["turn"])])
    summary = scores(res["label"].to_numpy(), res["pred"].to_numpy(), CHAT_LABELS)
    print({k: round(float(v), 3) for k, v in summary.items()})
    print(f"neispravnih odgovora: {(res['pred'] == 'invalid').sum()}, sekundi po poruci: {np.median(res['s']):.2f}")


if __name__ == "__main__":
    main()
