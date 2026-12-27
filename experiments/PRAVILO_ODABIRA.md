# Pravilo odabira tekstualnog modela

Zapisano 27.12.2026., **prije** prvog pokretanja pokusa.

1. Kandidati: reprezentacija (TF-IDF, MiniLM, BGE-small, hibrid) × klasifikator (logistička regresija, linearni SVM, Random Forest, Naive Bayes samo za TF-IDF). Bez perceptrona.
2. Svi kandidati treniraju na istim podacima: dair-ai/emotion + GoEmotions + naš sintetički skup.
3. Hiperparametri i odabir: službeni **dev** dio EmoWOZ DialMAGE (razgovori čovjeka i chatbota).
4. Pobjednik: najveći **Macro F1** na devu, kroz klase koje dev sadrži (neutral, positive, frustration_anger). Predviđena `sadness` ili `fear` računa se kao pogreška.
5. Ako su kandidati unutar 0.01 od najboljeg: veći odziv na `frustration_anger`, zatim brže predviđanje.
6. **Test** dio otvara se jednom, nakon odabira.
7. Treniranje s dodanim DialMAGE train dijelom prijavljuje se kao zaseban uvjet.

## Dopuna nakon pokusa (27.12.2026.)

Pravilo nije reklo koji od dva uvjeta treniranja ide u aplikaciju. Zamrznut je model treniran **s DialMAGE train dijelom**, jer je na **devu** bolji (0,602 prema 0,475). Konfiguracija je ona odabrana pravilima 1–5 i nije ponovno podešavana.
