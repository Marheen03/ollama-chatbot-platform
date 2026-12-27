"""Prati kako se frustracija korisnika mijenja kroz razgovor.

Isti modul koriste servis i pokusi. Stanje je obican rjecnik, pa se moze spremiti u Mongo
uz poruku i poslati natrag kod sljedece:

    state = update(None, "It doesn't work", {"frustration_anger": 0.6, "neutral": 0.4})
    state = update(state, "It still doesn't work", {...})
    state["state"], state["event"]
"""
import re
from difflib import SequenceMatcher

STABLE, WORSENING, FRUSTRATED, RECOVERING = "stabilno", "pogorsanje", "frustriran", "oporavak"
TARGET = "frustration_anger"

# alpha, enter, exit i repeat odabrani su na EmoWOZ DialMAGE dev dijelu (experiments/results/SAZETAK.md).
DEFAULTS = {
    "alpha": 0.3,        # tezina nove poruke; manja je od "enter" da jedna poruka nije dovoljna
    "enter": 0.35,       # prosjek iznad kojeg je korisnik frustriran
    "exit": 0.30,        # prosjek ispod kojeg to prestaje biti; nizi od "enter" da stanje ne titra
    "slope": 0.1,        # prosjecni rast signala po poruci koji znaci pogorsanje
    "repeat": 0.8,       # koliko ponovljen zahtjev podize signal
    "similarity": 0.85,  # slicnost iznad koje poruku smatramo ponovljenom
}
WINDOW = 3  # broj zadnjih korisnickih poruka za nagib i ponavljanje


def _normalize(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def is_repeat(text, previous, threshold):
    text = _normalize(text)
    return bool(text) and any(SequenceMatcher(None, text, p, autojunk=False).ratio() >= threshold for p in previous)


def update(prev, text, probs, params=None):
    """Vraca novo stanje nakon jedne korisnicke poruke. `prev` je None na pocetku razgovora."""
    cfg = {**DEFAULTS, **(params or {})}
    prev = prev or {"state": STABLE, "average": None, "signals": [], "recent": [], "turn": 0}

    repeated = is_repeat(text, prev["recent"], cfg["similarity"])
    signal = float(probs[TARGET])
    if repeated:
        signal += (1 - signal) * cfg["repeat"]

    # Prije prve poruke pretpostavljamo mirnog korisnika, pa jedna losa poruka nije odmah frustracija.
    before = prev["average"] if prev["average"] is not None else 0.0
    average = cfg["alpha"] * signal + (1 - cfg["alpha"]) * before
    signals = [*prev["signals"], signal][-WINDOW:]
    slope = (signals[-1] - signals[0]) / (len(signals) - 1) if len(signals) > 1 else 0.0

    was_frustrated = prev["state"] == FRUSTRATED
    if average >= (cfg["exit"] if was_frustrated else cfg["enter"]):
        state = FRUSTRATED
    elif was_frustrated:
        state = RECOVERING
    elif slope >= cfg["slope"]:
        state = WORSENING
    else:
        state = STABLE

    event = None if state == prev["state"] else {"from": prev["state"], "to": state}
    return {"state": state, "average": average, "slope": slope, "signals": signals, "repeated": repeated,
            "recent": [*prev["recent"], _normalize(text)][-WINDOW:], "turn": prev["turn"] + 1, "event": event}
