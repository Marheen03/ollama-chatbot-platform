# Promptovi

Backend i pokusi čitaju iste datoteke, pa se u pokusu mjeri točno ono što aplikacija radi.

| Varijanta | Sistemski prompt |
|---|---|
| V0 | `base.md` |
| V1 | `rules.md` |
| V2 | `rules.md` + `signal.md`, emociju procijeni LLM pomoću `infer_emotion.md` |
| V3 | `rules.md` + `signal.md`, emociju daje vanjski detektor |
| V4 | kao V3, uz `trend.md` |

Riječi za `{emotion}` i `{trend}` su u `words.json`. Niska sigurnost daje `unclear`.
V2, V3 i V4 dobivaju signal istim riječima, pa se razlikuje samo izvor.

## Odakle pravila (oznake iz `litterature/popis.md`)

| Pravilo | Radovi |
|---|---|
| 1. rješenje ili slušanje | Hor01 |
| 2. kratko i konkretno priznanje situacije | Rhe24, Goy26 |
| 3. ne umanjuj osjećaj | Hig12 (poruke usmjerene na osobu) |
| 3. ne potvrđuj svaki zaključak | nema izravnog izvora, naša odluka |
| 4. isprika za konkretnu grešku i drugačiji korak | Hil20 |
| 5. ne glumi osjećaje | Sei24, Hua26o |
