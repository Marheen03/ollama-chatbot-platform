"""Pet varijanti chatbota (V0-V4) i kontrola s namjerno pogresnom emocijom.

Varijante se razlikuju samo po sistemskom promptu; razgovor i LLM su isti.
"""
import json
import random
from pathlib import Path

PROMPTS = Path(__file__).parent.parent / "prompts"
TEXT = {p.stem: p.read_text(encoding="utf-8").strip() for p in PROMPTS.glob("*.md") if p.stem != "README"}
WORDS = json.loads((PROMPTS / "words.json").read_text(encoding="utf-8"))
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V3_pogresno")
MIN_CONFIDENCE = 0.5  # ispod ovoga detektor u promptu kaze "unclear"


def needs(variant):
    """Koji izvor emocije varijanta treba: None, "llm" ili "detector"."""
    return {"V0": None, "V1": None, "V2": "llm"}.get(variant, "detector")


def emotion_word(emotion, confidence):
    sure = confidence == "high" if isinstance(confidence, str) else confidence >= MIN_CONFIDENCE
    return WORDS["emotion"][emotion if sure else "unclear"]


def wrong_emotion(emotion, seed):
    return random.Random(seed).choice([e for e in WORDS["emotion"] if e not in (emotion, "unclear")])


def system_prompt(variant, emotion=None, confidence=None, trend=None, seed=0):
    if variant == "V0":
        return TEXT["base"]
    if variant == "V1":
        return TEXT["rules"]
    if variant == "V3_pogresno":
        emotion, confidence = wrong_emotion(emotion, seed), 1.0
    parts = [TEXT["rules"], TEXT["signal"].format(emotion=emotion_word(emotion, confidence))]
    if variant == "V4":
        parts.append(TEXT["trend"].format(trend=WORDS["trend"][trend]))
    return "\n\n".join(parts)
