import json

from emotion_state import FRUSTRATED, RECOVERING, STABLE, WORSENING, update


def run(turns, **params):
    states, prev = [], None
    for i, turn in enumerate(turns):
        text, p = turn if isinstance(turn, tuple) else (f"{'abcdefghij'[i] * 12}", turn)
        prev = update(prev, text, {"frustration_anger": p}, params)
        states.append(prev)
    return states


def names(states):
    return [s["state"] for s in states]


def test_patient_to_angry_enters_frustration_once():
    states = run([0.05, 0.1, 0.1, 0.8, 0.9, 0.9, 0.85])
    assert names(states)[-1] == FRUSTRATED
    assert sum(bool(s["event"]) and s["event"]["to"] == FRUSTRATED for s in states) == 1


def test_one_bad_message_is_not_frustration():
    assert FRUSTRATED not in names(run([0.05, 0.05, 0.9, 0.05, 0.05]))
    assert FRUSTRATED not in names(run([0.95]))


def test_recovery_is_recorded_then_stable():
    states = run([0.9, 0.9, 0.9, 0.05, 0.05, 0.05, 0.05])
    i = names(states).index(RECOVERING)
    assert states[i]["event"] == {"from": FRUSTRATED, "to": RECOVERING}
    assert names(states)[-1] == STABLE


def test_hysteresis_prevents_flicker():
    assert names(run([0.9, 0.9, 0.2, 0.35, 0.2, 0.4, 0.3]))[1:] == [FRUSTRATED] * 6


def test_rising_signal_is_worsening():
    assert names(run([0.05, 0.2, 0.4]))[-1] == WORSENING


def test_repeating_the_request_raises_the_signal():
    same = run([("Book a table for two", 0.2), ("book a table for two!", 0.2)])
    other = run([("Book a table for two", 0.2), ("Is there parking nearby?", 0.2)])
    assert same[1]["repeated"] and not other[1]["repeated"]
    assert same[1]["average"] > other[1]["average"]


def test_empty_messages_are_not_repeats():
    assert not run([("", 0.1), ("?!", 0.1)])[1]["repeated"]


def test_state_survives_json():
    first = update(None, "hello", {"frustration_anger": 0.3})
    assert update(json.loads(json.dumps(first)), "again", {"frustration_anger": 0.6}) == \
           update(first, "again", {"frustration_anger": 0.6})
