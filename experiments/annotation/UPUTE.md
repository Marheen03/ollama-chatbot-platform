# Upute za označavanje

Svatko ispunjava **samo svoju** datoteku (`oznake_reo.csv`, `oznake_marin.csv`) i ne gleda tuđu dok obje nisu gotove. Datoteku `NE_OTVARATI_vrsta_uzorka.csv` ne otvarajte prije kraja.

U stupac `oznaka` upišite jednu riječ. Označavate **emociju koju korisnik pokazuje u poruci**, a ne temu poruke. Prethodni odgovor bota služi samo za kontekst.

| Oznaka | Kada | Primjer |
|---|---|---|
| `neutral` | pitanje, zahtjev ili podatak bez emocije | "Can you give me a source for that?" |
| `positive` | zadovoljstvo, zahvala koja nije samo pristojnost, veselje | "Finally, that fixed it!" |
| `frustration_anger` | nezadovoljstvo botom ili situacijom, ljutnja, ispravljanje, ponavljanje istog zahtjeva | "I already told you, that's not what I asked." |
| `sadness` | tuga, razočaranje, usamljenost | "I failed again and I don't know why I try." |
| `fear` | strah, briga, tjeskoba | "I'm worried the test results will be bad." |

- Obični "thanks" uz novi zahtjev je `neutral`.
- Emocija lika u priči nije emocija korisnika, pa je to `neutral`.
- Ako ima više emocija, upišite jaču.
- Ako niste sigurni, svejedno odaberite oznaku i u stupac `nesiguran` upišite `x`.

Kad su obje datoteke gotove, pokrenite `python agreement.py`. Dobit ćete slaganje (κ) i popis poruka oko kojih se treba dogovoriti.

Poruke su iz skupa WildChat-1M (licenca ODC-BY). To su prave poruke korisnika ChatGPT-a, pa ih ne objavljujte izvan seminara.
