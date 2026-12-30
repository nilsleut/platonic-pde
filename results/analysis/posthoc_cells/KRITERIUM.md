# Zellen-Prüfung zu platonic-pde (Kriterium vor der Rechnung festgelegt, 30.12.2026)

Art: Absicherung eines bestehenden Manuskripts, kein Befund und kein neuer Kandidat. `../platonic-pde` wird nur gelesen.

## Frage
Jeder Satz (`decay_matched`, `forced`) hat 192 Strömungen in 4 Zellen zu 48 (2 Familien von Anfangsbedingungen × 2 Viskositäten). Das Paper entfernt die Zellzugehörigkeit nie ausdrücklich, und das Rauschen der Surrogate ist über die Zellen hinweg unabhängig. Unterscheiden sich die Residuen beider Modelle zwischen den Zellen, erzeugt das eine Lücke, die nur "Familie und Viskosität" bedeutet. Wie viel der Lücke (0.151 und 0.126) bleibt, wenn die Zellen als weitere Beschreibung gelten?

## Daten
Seeds 3 bis 5, beide Sätze (6 Fälle), Poseidon-B gegen DPOT-S, 4×4-Pooling. Die Daten sind im Paper schon ausgewertet; dies ist eine nachträgliche Analyse.

## Rechnung
- P3: Paper, 3 Blöcke. P4: Paper, 4 Blöcke.
- Z3, Z4: dasselbe plus Zellen. Die 3 Zellkontraste werden zuletzt linear entfernt und stehen standardisiert im Kernel der Surrogate; Rauschbreite aus dem Residuum nach dieser Entfernung.
- Je 20 Surrogat-Ziehungen, Saaten 1000 bis 1019 wie im Paper. Lücke = trainiert minus Mittel der Surrogate.

## Gültigkeit (sonst kein Urteil)
1. P3 und P4 treffen je Fall die Werte in main.tex (trainiert und Surrogat-Mittel) auf höchstens 0.005.
2. Positivkontrolle: Zwei Surrogate mit künstlichen, je Modell unabhängig gezogenen Zell-Verschiebungen (30 % der Rauschvarianz) zeigen ohne Zellentfernung eine Zusatz-Übereinstimmung von mindestens 0.02 im Mittel, nach Zellentfernung höchstens 0.005 im Betrag.

## Regel (dieselben Schwellen wie im Paper)
Ein Fall besteht, wenn der trainierte Wert über dem 95. Perzentil der 20 Surrogate liegt. Eine Variante besteht bei mindestens 5 von 6 Fällen UND mittlerer Lücke mindestens 0.05.
- **hält:** Z3 und Z4 bestehen.
- **teilweise:** genau eine besteht.
- **fällt:** keine besteht.
Dazu immer berichten: Anteil der Lücke, der bleibt (Z3/P3, Z4/P4). Bleiben unter 80 %, gehört das ins Paper, auch bei "hält".

## Nur berichtet, ohne Einfluss auf das Urteil
- 95. Perzentil der Null bei Permutation nur innerhalb der Zellen (200 Ziehungen) gegen freie Permutation, beide im P3-Residuum
- Anteil der Residualvarianz zwischen den Zellen je Modell (P3, Mittel über Schichten)

## Nachtrag N1 (nach dem ersten Lauf, vor dem zweiten)
Der erste Lauf (`fall_*.json` und `resultat.json` direkt in diesem Ordner; der zweite schreibt nach `lauf2/`) war ungültig: Abweichung vom Paper 0.0063, erlaubt 0.005. Seine Zahlen waren beim Schreiben dieses Nachtrags bekannt (Z3 und Z4 je 6 von 6, es blieben 98 und 97 % der Lücke). Ursache (`diagnose2.py`): Das 4×4-Grobfeld hat bei inkompressibler Strömung nur Rang 39, die 40. Hauptkomponente ist Rundungsrauschen und hängt an torch/float32. Mit dem torch-Grobfeld stimmen alle 6 trainierten P3-Werte auf 5 Stellen.

Änderung: Grobfeld wie im Original in torch/float32. Schwellen, Gültigkeit und Regel bleiben gleich. Zusätzlich berichtet, ohne Einfluss auf das Urteil: alle vier Varianten mit 39 Komponenten (`_39`).

Die Nachricht von Commit d57959b nennt diesen Nachtrag, er steht aber erst im folgenden Commit.
