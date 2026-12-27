import sys

import pytest

from common import ROOT
from variants import TEXT, VARIANTS, WORDS, needs, system_prompt, wrong_emotion

sys.path.insert(0, str(ROOT.parent / "sentiment_service"))
import emotion_state  # noqa: E402

SIGNAL = {"emotion": "frustration_anger", "confidence": 0.9, "trend": "frustriran"}


def test_same_signal_text_whatever_the_source():
    assert system_prompt("V2", "sadness", "high") == system_prompt("V3", "sadness", 0.9)


def test_each_variant_adds_only_its_own_part():
    v1, v3, v4 = (system_prompt(v, **SIGNAL) for v in ("V1", "V3", "V4"))
    assert v3.startswith(v1) and v4.startswith(v3) and len(v1) < len(v3) < len(v4)
    assert "frustration or anger" not in v1


@pytest.mark.parametrize("confidence", ["low", 0.3])
def test_low_confidence_is_unclear(confidence):
    assert "unclear" in system_prompt("V3", "sadness", confidence)


def test_control_never_shows_the_true_emotion():
    assert all(wrong_emotion("sadness", s) not in ("sadness", "unclear") for s in range(50))


def test_every_state_and_variant_has_words():
    states = {emotion_state.STABLE, emotion_state.WORSENING, emotion_state.FRUSTRATED, emotion_state.RECOVERING}
    assert set(WORDS["trend"]) == states
    assert all("{" not in system_prompt(v, **SIGNAL) for v in VARIANTS)
    assert [needs(v) for v in ("V1", "V2", "V4")] == [None, "llm", "detector"]
    assert "JSON" in TEXT["infer_emotion"]
