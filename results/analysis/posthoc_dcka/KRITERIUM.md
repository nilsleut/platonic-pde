# dCKA-Prüfung zu platonic-pde (Kriterium vor der Rechnung auf Seeds 3 bis 5 festgelegt, 30.12.2026)

Art: Absicherung eines bestehenden Manuskripts, kein Befund und kein neuer Kandidat. `../platonic-pde` wird nur gelesen.

## Frage
Cui et al. (NeurIPS 2022, `kb/papers/2202.00095.md`) ziehen die Ähnlichkeit der rohen Eingaben aus den Ähnlichkeitsmatrizen ab (dCKA). Die Surrogate des Papers enthalten nur die Beschreibungen, nicht die volle Eingabe. Beide Modelle könnten deshalb bloss dieselben feinen Eingabedetails linear weitergeben. Bleibt die Lücke, wenn zusätzlich zur Entfernung der Beschreibungen die Eingabeähnlichkeit im Residualraum abgezogen wird?

## Was beim Festlegen bekannt war
- Seeds 3 bis 5: die Paper-Werte (P3, P4) und die Zellen-Prüfung. Kein dCKA-Wert.
- Seed 0 (explorativ, beide Sätze): alles, auch die dCKA-Werte. Auf `forced` 0 lag die Lücke E3_uv bei rund 0.13 gegen 0.12 bei P3. Das Ergebnis "hält" ist also erwartet; die Schwellen stammen aus dem Paper und wurden nicht angepasst.

## Rechnung
Seeds 3 bis 5, `decay_matched` und `forced` (6 Fälle), Poseidon-B gegen DPOT-S, 4×4. Entfernungen, Surrogate (Saaten 1000 bis 1019) und CKA wie im Paper (aus `zellen.py`).
- dCKA nach Cui et al., Gl. 3 bis 11: ein KQ-Skalar je Schicht, negative Eigenwerte weg, neu normieren, linearer Kern.
- Eingabe K0: Endzustand (u, v), Zusatz `_uv`. Nebenrechnung mit Wirbelstärke, Zusatz `_om`. DPOT sieht zusätzlich die Vorgeschichte; sie steckt nicht in K0.
- **E3_uv, E4_uv (entscheidend):** nach 3 bzw. 4 Blöcken, dann K0 im selben Residualraum abgezogen, für trainierte Modelle und Surrogate gleich.

## Gültigkeit (sonst kein Urteil)
1. P3 und P4 treffen die Werte in main.tex auf höchstens 0.005.
2. Kontrolle "eingabe" (Stärke 2): Surrogate, die zusätzlich nur die rohe Eingabe teilen, gewinnen in P3 mindestens 0.05 und in E3_uv höchstens 0.02.
3. Kontrolle "fremd" (Stärke 1): Surrogate, die etwas anderes teilen, gewinnen in P3 mindestens 0.05 und behalten in E3_uv mindestens 80 % davon.
Auf Seed 0 erfüllt: eingabe 0.11 und 0.14, danach -0.13 und -0.14; fremd 0.14 und 0.15, danach 0.16 und 0.18. Tot- und Weiter-Pfad sind damit erreichbar.

## Regel (Schwellen wie im Paper)
Eine Variante besteht, wenn der trainierte Wert in mindestens 5 von 6 Fällen über dem 95. Perzentil der 20 Surrogate liegt UND die mittlere Lücke mindestens 0.05 beträgt.
- **hält:** E3_uv und E4_uv bestehen. **teilweise:** genau eine. **fällt:** keine.
Immer berichten: Anteil der Lücke, der bleibt (E3_uv/P3, E4_uv/P4). Unter 80 % gehört ins Paper, auch bei "hält".

## Nur berichtet, ohne Einfluss auf das Urteil
- E3_om, E4_om
- R3: 20 Hauptkomponenten der restlichen Wirbelstärke als weiterer Block, entfernt und in den Surrogaten
- D_uv, D_om: dCKA allein, ohne Entfernung der Beschreibungen. Wie nahe kommen Surrogate, die nur Beschreibungen enthalten, dem trainierten Wert, und liegen sie über Permutations-Null und gemischten Gewichten?
