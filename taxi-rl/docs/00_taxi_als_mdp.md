# 00 – Taxi als MDP

Alle Zahlen auf dieser Seite stammen aus `experiments/01_baseline.py`:
`results/logs/01_mdp_facts.md`, `results/logs/01_state_examples.txt`,
`results/logs/01_baseline_summary.md`, `results/logs/01_baseline_eval.csv`, `results/logs/01_baseline_returns.csv`.

## Idee und Bezug zum Unterricht
- Folien: Woche 3–4 «Grundlagen RL» (Agent-Umwelt-Schleife, MDP), Woche 7 «Markov-Eigenschaft».
- Ein MDP besteht aus **(S, A, P, R, γ)**. Der Agent sieht einen Zustand `s`, wählt eine Aktion `a`,
  die Umwelt antwortet mit Reward `r` und neuem Zustand `s'`, gezogen aus `P(s' | s, a)`.
- Ziel: eine Policy `π(a|s)`, die den erwarteten diskontierten Return `G = Σ γ^k · R_{t+k+1}` maximiert.

## Umgebung und Version
- Gymnasium 1.4.0, Umgebung **`Taxi-v4`** (`Taxi-v3` ist nicht mehr registriert).
- Erzeugt über `src/env_utils.py: make_env(rainy, fickle, render_mode)`.

## Die Bausteine des MDP

### Zustandsraum S
| Grösse | Wert |
|---|---|
| Anzahl Zustände | 500 |
| Startzustände | 300 |
| Erreichbare Zustände (Standard und rainy) | 404 |

Ein Zustand ist eine Zahl 0–499. Er codiert vier Dinge:

`s = ((Zeile · 5 + Spalte) · 5 + Passagierort) · 4 + Ziel`

- Zeile, Spalte: Taxiposition, je 0–4 → 25 Positionen
- Passagierort: 0–3 = R, G, Y, B, 4 = im Taxi → 5 Werte
- Ziel: 0–3 = R, G, Y, B → 4 Werte
- 25 · 5 · 4 = **500**

`decode_state(env, s)` macht daraus wieder `(Zeile, Spalte, Passagierort, Ziel)`. Der Test
`test_decode_state_matches_formula` prüft das für alle 500 Zustände.

**Warum nur 404 erreichbar?** Startzustände haben einen wartenden Passagier, der nicht schon am Ziel
steht: 25 Positionen · 4 Orte · 3 andere Ziele = **300**. Dazu kommen die Zustände mit Passagier im Taxi:
25 · 4 = **100**. Und schliesslich die **4** Zustände direkt nach dem Abliefern
(Taxi und Passagier am Ziel). Zusammen 404. Die restlichen 96 Zustände («Passagier wartet an seinem
eigenen Ziel» mit Taxi woanders) kommen nie vor. Gezählt wird mit einer Breitensuche über `P`
(`reachable_states`). Das ist für später wichtig: Policies vergleichen wir nur auf den 404 erreichbaren
Zuständen.

### Aktionen A
6 Aktionen: 0 Süd, 1 Nord, 2 Ost, 3 West, 4 Abholen, 5 Absetzen.

### Rewards R
In `P` kommen genau drei Rewards vor: **−1, −10, +20**.
- −1 für jeden Schritt (auch Fahrt gegen eine Wand und korrektes Abholen)
- +20 fürs Abliefern am richtigen Ziel
- −10 für Abholen oder Absetzen am falschen Ort

Besonderheit: Wer den Passagier an einer *anderen* Haltestelle (nicht am Ziel) absetzt, bekommt nur −1.
Der Passagier steht danach an dieser Haltestelle und muss wieder abgeholt werden.

### Übergänge P
`env.unwrapped.P[s][a]` ist eine Liste von `(Wahrscheinlichkeit, s', r, terminated)`. Beispiel aus
`01_mdp_facts.md`, Zustand 243 (Taxi bei Zeile 2, Spalte 2, Passagier bei R, Ziel B):

| Aktion | P standard | P rainy |
|---|---|---|
| Süd | (1.00, 343, −1, False) | (0.80, 343, −1, False), (0.10, 263, −1, False), (0.10, 223, −1, False) |
| Nord | (1.00, 143, −1, False) | (0.80, 143, −1, False), (0.10, 223, −1, False), (0.10, 263, −1, False) |
| Ost | (1.00, 263, −1, False) | (0.80, 263, −1, False), (0.10, 143, −1, False), (0.10, 343, −1, False) |
| West | (1.00, 223, −1, False) | (0.80, 223, −1, False), (0.10, 343, −1, False), (0.10, 143, −1, False) |
| Abholen | (1.00, 243, −10, False) | (1.00, 243, −10, False) |
| Absetzen | (1.00, 243, −10, False) | (1.00, 243, −10, False) |

- **Standard:** deterministisch, jede Aktion hat genau einen Folgezustand.
- **rainy:** Fahraktionen sind stochastisch (0.8 gewünscht, je 0.1 seitlich). Abholen und Absetzen
  bleiben deterministisch. Weil das in `P` steht, kann DP in Phase 1 damit rechnen.
- **fickle:** Der Zielwechsel steht **nicht** in `P`. Er passiert nur in `step()`.

### Diskontfaktor γ
γ gehört nicht zur Umgebung, wir wählen ihn im Algorithmus (Phase 1: γ ∈ {0.6, 0.9, 0.99}).

### Episodenende
- **terminated:** Passagier korrekt abgeliefert. In ganz `P` gibt es genau **4** terminale Übergänge
  (s, a): Taxi mit Passagier steht an einem der vier Ziele und setzt ab.
- **truncated:** nach **200** Schritten (TimeLimit-Wrapper). Das ist kein echtes Ende des MDP,
  sondern ein Abbruch von aussen. Für TD-Methoden heisst das später: bei `truncated` weiter
  bootstrappen, nur bei `terminated` ist der Wert des Folgezustands 0.

### Ein Stück Episode (aus `01_state_examples.txt`)
Legende: T = Taxi leer, X = Taxi mit Passagier, p = wartender Passagier, z = Ziel.

```
Nach reset(seed=42):
Zustand 386: Taxi bei (Zeile 3, Spalte 4), Passagier G, Ziel Y
+---------+
|R: | : :p|
| : | : : |
| : : : : |
| | : | :T|
|z| : |B: |
+---------+
```
Nach drei Mal Nord steht das Taxi auf G. Abholen gibt −1, der Zustand wechselt auf 98
(Passagier im Taxi):
```
Aktion Abholen -> Reward -1, terminated=False, action_mask=[1, 0, 0, 1, 0, 1]
Zustand 98: Taxi bei (Zeile 0, Spalte 4), Passagier im Taxi, Ziel Y
+---------+
|R: | : :X|
| : | : : |
| : : : : |
| | : | : |
|z| : |B: |
+---------+
```
Ein Feld weiter westlich nochmals Abholen kostet −10, der Zustand bleibt gleich (78 → 78).
Ebenso Absetzen mitten auf der Strasse (−10).

Wichtig zu `info["action_mask"]`: Die Maske zeigt, welche Aktionen den **Zustand verändern**, nicht welche
«erlaubt» oder «gut» sind. Auf G (Zeile 0, Spalte 4) sind Nord und Ost auf 0 (Spielfeldrand), Abholen auf 0, weil der
Passagier schon im Taxi sitzt, und Absetzen auf 1, weil G eine Haltestelle ist. Wir verwenden die Maske in den tabellarischen Methoden **nicht**, damit
der Agent selbst lernt, dass unerlaubte Aktionen teuer sind.

## Warum ist der Zustand Markov?
Die Markov-Eigenschaft verlangt `P(s_{t+1}, r_{t+1} | s_t, a_t) = P(s_{t+1}, r_{t+1} | s_0, a_0, …, s_t, a_t)`:
Die Zukunft hängt nur vom aktuellen Zustand und der Aktion ab, nicht vom Weg dorthin.

Bei Taxi stimmt das, weil der Zustand alles Nötige enthält: wo das Taxi ist, wo der Passagier ist und
wohin er will. Wände und Haltestellen sind fest. Mehr braucht man nicht, um den nächsten Schritt
vorherzusagen. Das sieht man direkt am Code: `P[s][a]` ist nur über `s` und `a` indexiert. Das gilt
auch im Regen, denn die Zufälligkeit hängt nur von `(s, a)` ab.

Zwei Einschränkungen, die wir festhalten:
1. **fickle_passenger** macht die Umgebung streng genommen **nicht mehr Markov** in der beobachteten
   Zustandsnummer. Ob der Passagier noch das Ziel wechseln wird, entscheidet ein verborgener Zufall
   beim `reset` (`fickle_step`), und es passiert nur beim ersten Feldwechsel nach dem Abholen.
   Zwei Episoden im selben Zustand können also verschieden weiterlaufen, je nach Vorgeschichte.
   Darum steht der Zielwechsel auch nicht in `P`. Das prüfen wir in Phase 4.
2. **Zeitlimit:** Die verbleibenden Schritte bis 200 stehen nicht im Zustand. Weil der Abbruch fast nie
   eine Rolle spielt, sobald eine Policy gut ist, behandeln wir ihn als Abbruch und nicht als Teil
   des MDP (siehe oben).

## Baseline: Random-Agent
- Datei: `src/agents/random_agent.py`. Er wählt jede der 6 Aktionen mit Wahrscheinlichkeit 1/6.
- Evaluation mit `evaluate()`: 1000 Episoden pro Seed, Seeds 0–4. Werte: Mittelwert ± Std über Seeds.

| Variante | Erfolgsrate | Ø Return | Ø Schritte |
|---|---|---|---|
| standard | 0.048 ± 0.011 | −773.2 ± 3.1 | 196.8 ± 0.8 |
| rainy | 0.040 ± 0.005 | −774.0 ± 3.5 | 197.1 ± 0.5 |
| fickle | 0.058 ± 0.006 | −767.3 ± 3.0 | 195.4 ± 0.6 |
| rainy+fickle | 0.056 ± 0.003 | −768.6 ± 1.4 | 195.7 ± 0.2 |

Herkunft der Rewards (Standard-Umgebung, alle Schritte aller 5000 Episoden):

| Reward | Anzahl | Anteil |
|---|---|---|
| −1 | 662 872 | 67.4 % |
| −10 | 320 788 | 32.6 % |
| +20 | 239 | 0.024 % |

Lernkurve: `results/plots/01_baseline_random.png`. Sie ist flach bei etwa −770, wie erwartet, denn der
Agent lernt nichts.

![Random-Baseline](../results/plots/01_baseline_random.png)

### Interpretation
- Der Random-Agent liefert in rund **5 %** der Episoden ab. Fast jede Episode läuft bis zum Abbruch
  nach 200 Schritten.
- Der stark negative Return kommt vor allem von den **−10-Strafen**: Ein Drittel aller Aktionen sind
  Abholen oder Absetzen (2 von 6), und die sind fast immer am falschen Ort. Rund ein Drittel der Schritte
  kostet deshalb −10. Grobe Rechnung: ⅔ · (−1) + ⅓ · (−10) ≈ −4 pro Schritt, mal ~197 Schritte ≈ −790.
  Gemessen sind −773, weil ein paar Abhol- und Absetzaktionen doch erlaubt sind (−1) und weil einige
  Episoden früher enden.
- Die vier Varianten unterscheiden sich kaum. Die Abstände liegen in der Grössenordnung der
  Streuung zwischen den Seeds, wir interpretieren sie nicht. Das ist plausibel: Ein Agent, der den
  Zustand ignoriert, merkt auch nichts von Regen oder einem anderen Ziel.
- Messlatte für alle weiteren Methoden: **Erfolgsrate ≈ 0.05, Ø Return ≈ −770**.

## Learnings
- Ein MDP wird greifbar, wenn man `P` direkt anschaut: Taxi ist ein kleines, vollständig bekanntes MDP
  mit 500 Zuständen. Das macht es ideal, um DP (Modell bekannt) mit modellfreien Methoden zu vergleichen.
- Die Reward-Struktur steuert das Verhalten: Die −10-Strafe macht Zufallsverhalten sehr teuer, und das
  +20 ist so selten, dass ein Zufallsagent es kaum je sieht. Genau das wird für Monte Carlo
  (Phase 2) ein Problem.
- Markov ist eine Eigenschaft der Zustandsbeschreibung, nicht der Welt: Mit dem launischen Passagier
  fehlt eine verborgene Information im Zustand, und schon gilt die Markov-Eigenschaft nicht mehr ganz.
