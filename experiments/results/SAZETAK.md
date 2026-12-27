# Rezultati faza 1 i 2 (27.12.2026.)

## Glavno

1. **Detektor treniran samo na tweetovima, Redditu i sintetičkim porukama gotovo ne vidi frustraciju u razgovoru s botom:** prepozna 4,5 % takvih poruka. Kad u trening dodamo prave razgovore čovjeka i bota (EmoWOZ DialMAGE), prepozna ih 42 %.
2. **dair-ai/emotion daje najbolji rezultat na sebi, a najgori na porukama chatbotu.** Nema neutralnu klasu, pa svaka obična poruka dobije neku emociju.
3. **Praćenje razgovora pomaže:** F1 za frustraciju raste s 0,577 na 0,625 (95 % interval razlike: 0,004 do 0,087). Pomažu i prosjek i ponavljanje zahtjeva, a najviše zajedno.
4. **Detektor i dalje često griješi.** Kad trend kaže "frustriran", točan je u oko 55 % slučajeva.

## Prijenos između skupova (Macro F1 na testu, isti model)

| Treniranje | DialMAGE (chatbot) | dair-ai | GoEmotions |
|---|---|---|---|
| samo dair-ai | **0,070** | **0,887** | 0,362 |
| samo GoEmotions | 0,414 | 0,486 | 0,666 |
| samo naš sintetički | 0,414 | 0,221 | 0,309 |
| sva tri | 0,447 | 0,829 | 0,660 |
| sva tri + DialMAGE | **0,630** | 0,822 | 0,662 |

Uvijek "neutral" na DialMAGE-u daje 0,235. Prosjek je po klasama koje pojedini test sadrži (DialMAGE 3, dair-ai 4, GoEmotions 5), pa se redovi smiju uspoređivati unutar stupca, a stupci međusobno samo okvirno.

## Odabir modela (dev, trenirano na sva tri skupa)

| Reprezentacija | Najbolji klasifikator | Macro F1 | Odziv na frustraciju |
|---|---|---|---|
| TF-IDF | Random Forest | 0,476 | 0,030 |
| **hibrid** | **logistička regresija** | **0,475** | **0,047** |
| BGE-small | logistička regresija | 0,445 | 0,057 |
| MiniLM | logistička regresija | 0,441 | 0,081 |

Prva dva su unutar 0,01, pa po `PRAVILO_ODABIRA.md` odlučuje odziv na frustraciju. Sve kombinacije su u `1_usporedba_dev.csv`.

**Zamrznuti model:** `models/text_s_dialmage.joblib`, hibrid TF-IDF + BGE (težina 0,5) i logistička regresija (C = 0,3).

| Klasa (DialMAGE test) | F1 | Odziv | Poruka |
|---|---|---|---|
| neutral | 0,708 | 0,777 | 683 |
| positive | 0,688 | 0,821 | 67 |
| frustration_anger | 0,495 | 0,417 | 508 |

Macro F1 je 0,630 (95 % interval 0,589 do 0,668). Matrice zabune: `matrica_s_dialmage.png` i `matrica_bez_dialmage.png`.

## Trend: odakle dolazi dobitak (frustracija, DialMAGE test)

| Inačica | Preciznost | Odziv | F1 | Prosječna preciznost |
|---|---|---|---|---|
| uvijek "frustriran" | 0,404 | 1,000 | 0,575 | 0,404 |
| detektor, samo zadnja poruka | 0,472 | 0,740 | 0,577 | 0,574 |
| samo ponavljanje, bez detektora | 0,558 | 0,598 | 0,577 | 0,627 |
| detektor + prosjek | 0,479 | 0,909 | 0,627 | 0,633 |
| detektor + ponavljanje | 0,535 | 0,774 | 0,633 | 0,665 |
| sve, bez ograničenja | 0,648 | 0,677 | 0,662 | 0,748 |
| **konačno** | 0,554 | 0,717 | 0,625 | 0,711 |

Pragovi svake inačice birani su na devu. Konačna ima dva dodatna uvjeta: jedna loša poruka nije dovoljna za "frustriran", a prag za izlaz niži je od praga za ulaz. To košta oko 0,04 F1, ali se stanje rjeđe mijenja (na devu 267 umjesto 351 promjena).

## Ograničenja koja moraju u seminar

- **DialMAGE su samo razgovori o rezervacijama** (hoteli, restorani, vlakovi). Za obični chatbot rezultat može biti drugačiji. Zato trebamo svojih 300 ručno označenih poruka.
- **Frustracija često nije u samoj poruci.** U devu 42 % frustriranih poruka ima najviše 3 riječi, a kod 31 % isti se tekst javlja i s drugom oznakom.
- **Tuga i strah nisu provjereni na porukama chatbotu.** DialMAGE ih nema, a u našem uzorku ih je po ključnim riječima nađeno samo 5.
- **Stanje "pogoršanje" je slabo.** Na devu je iza njega frustrirano 34 % sljedećih poruka, a iza "stabilno" 31 %. Ne smijemo tvrditi da predviđa frustraciju.
- **Test je za trend korišten više puta:** osnovno mjerenje, provjera dijelova i konačne postavke. Pragovi su uvijek birani na devu, ali je odluka o dodatnim provjerama donesena nakon prvog pogleda na test.
