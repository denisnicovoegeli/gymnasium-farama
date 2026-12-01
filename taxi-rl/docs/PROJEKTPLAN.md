# Projektplan: RL-Projekt Taxi

Ziel: Gymnasium **Taxi** mit allen Methoden aus dem Unterricht lösen, sauber vergleichen und die
Learnings dokumentieren. Abgabe: GitHub-Repo mit dokumentierten Ansätzen und eine Präsentation.

Die Geschichte des Projekts:
**Modell bekannt (DP) → aus ganzen Episoden lernen (MC) → nach jedem Schritt lernen (TD) →
Tabelle durch ein Netz ersetzen (DQN)**, dazu Experimente zu Hyperparametern und Zufall.

---

## Die Umgebung (Kurzfassung)
- 5×5-Gitter, Taxi holt Passagier an einem von 4 Orten (R, G, Y, B) ab und bringt ihn zum Ziel.
- 500 diskrete Zustände (404 erreichbar), 6 Aktionen: Süd, Nord, Ost, West, Abholen, Absetzen.
- Rewards: −1 pro Schritt, +20 für erfolgreiches Abliefern, −10 für unerlaubtes Abholen/Absetzen.
- Episode endet beim Abliefern (terminated) oder nach 200 Schritten (truncated).
- `is_rainy=True`: Taxi fährt nur mit 80 % in die gewünschte Richtung, sonst rutscht es seitlich.
- `fickle_passenger=True`: Passagier kann nach dem Abholen mit 30 % sein Ziel wechseln.
- `info["action_mask"]` zeigt, welche Aktionen den Zustand verändern.

## Zielstruktur des Repos

```
taxi-rl/
├── README.md
├── CLAUDE.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── env_utils.py
│   ├── evaluate.py
│   ├── plotting.py
│   ├── policy_compare.py
│   └── agents/
│       ├── __init__.py
│       ├── random_agent.py
│       ├── dp.py
│       ├── monte_carlo.py
│       ├── q_learning.py
│       ├── sarsa.py
│       └── dqn.py
├── experiments/
│   ├── __init__.py
│   ├── 01_baseline.py
│   ├── 02_dp.py
│   ├── 03_mc_vs_td.py
│   ├── 04_hyperparams.py
│   ├── 05_rainy_fickle.py
│   ├── 06_dqn.py
│   └── 07_make_gifs.py
├── tests/
│   ├── test_env_utils.py
│   ├── test_dp.py
│   └── test_agents_smoke.py
├── results/
│   ├── plots/
│   ├── logs/
│   └── gifs/
├── docs/
│   ├── PROJEKTPLAN.md
│   ├── VORLAGE_ANSATZ.md
│   ├── 00_taxi_als_mdp.md
│   ├── 01_dynamic_programming.md
│   ├── 02_monte_carlo.md
│   ├── 03_td_qlearning_sarsa.md
│   ├── 04_experimente.md
│   ├── 05_dqn.md
│   └── 06_learnings.md
└── presentation/
```

Hinweis: Dateinamen mit führender Ziffer lassen sich nicht direkt importieren. Experimente werden
deshalb mit `python experiments/03_mc_vs_td.py` gestartet (mit `sys.path`-Anpassung auf das
Repo-Root am Dateianfang) oder entsprechend umbenannt (`exp03_mc_vs_td.py`). Entscheide dich für
eine Variante und halte sie in CLAUDE.md fest.

---

## Phase 0 – Setup und Taxi als MDP (Woche 1)

**Lernziel:** MDP-Bausteine (S, A, R, P, γ) und die Agent-Umwelt-Schleife an einem konkreten Beispiel verstehen.
**Folien:** Woche 3–4 (Grundlagen RL), Woche 7 (Markov-Eigenschaft).

Aufgaben:
1. Repo-Struktur, `requirements.txt` (gymnasium, numpy, pandas, matplotlib, pytest,
   stable-baselines3, torch, imageio, tqdm), `.gitignore`.
2. `env_utils.py`: `make_env`, `decode_state` (gibt Taxi-Zeile, -Spalte, Passagierort, Ziel zurück).
3. `evaluate.py` und `plotting.py` gemäss Schnittstellen in CLAUDE.md.
4. `random_agent.py` und `experiments/01_baseline.py`: Random-Agent über 1000 Episoden, Werte als CSV.
5. Kleines Skript oder Abschnitt im Experiment, das ein paar Zustände decodiert und das Spielfeld
   mit `render_mode="ansi"` ausgibt (für die Doku).
6. Tests: `make_env` funktioniert mit allen Flag-Kombinationen, `decode_state` ist korrekt.
7. `docs/00_taxi_als_mdp.md`: Zustandsraum, Aktionen, Rewards, Übergänge, Episodenende, warum der
   Zustand Markov ist, Baseline-Ergebnis des Random-Agenten.

**Fertig, wenn:** `pytest` grün, Baseline-CSV vorhanden, Doku-Seite geschrieben.

## Phase 1 – Dynamic Programming (Woche 1–2)

**Lernziel:** Bellman-Erwartungs- und Optimalitätsgleichung anwenden. Modellbasiertes Lösen.
**Folien:** Woche 7 «Bellman equation», Woche 4 «Model-Based RL».

Aufgaben (`src/agents/dp.py`):
1. `policy_evaluation(P, policy, gamma, theta)` – iterativ nach Bellman-Erwartungsgleichung.
2. `policy_iteration(P, gamma, theta)` – Evaluation + Greedy-Verbesserung bis stabil.
3. `value_iteration(P, gamma, theta)` – Bellman-Optimalitätsgleichung.
4. Alle Funktionen geben zusätzlich die Anzahl Iterationen und den Verlauf von max|ΔV| zurück.
5. `experiments/02_dp.py`:
   - Konvergenz (Iterationen, Δ-Verlauf) für γ ∈ {0.6, 0.9, 0.99}.
   - V* als Heatmap auf dem 5×5-Gitter für eine feste Passagier-Ziel-Kombination
     (einmal Passagier wartend, einmal im Taxi).
   - Optimale Policy mit `evaluate()` testen.
   - Optimale Policy als `results/optimal_policy.npy` speichern (Referenz für alle Methoden).
   - Gleiches für `is_rainy=True` (P enthält dann die Rutsch-Wahrscheinlichkeiten).
6. Test: Value Iteration und Policy Iteration liefern dieselbe Policy (auf erreichbaren Zuständen
   denselben Wert).
7. `docs/01_dynamic_programming.md` nach Vorlage.

## Phase 2 – Monte Carlo (Woche 2)

**Lernziel:** Lernen aus vollständigen Episoden ohne Bootstrapping, `Q ← Q + α(G − Q)`. ε-greedy.
**Folien:** Woche 4 «Monte Carlo» (Maus-Katze-Beispiel), Woche 5–6 «Estimation using MC & DP».

Aufgaben (`src/agents/monte_carlo.py`):
1. First-Visit MC Control mit ε-greedy, Varianten: konstantes α und Mittelwert (1/N).
2. ε-Verlauf als Parameter (gleiche Hilfsfunktion wie später bei TD wiederverwenden:
   `src/agents/exploration.py` mit `epsilon_schedule(kind, start, end, n_episodes)`).
3. In `experiments/03_mc_vs_td.py` vorbereiten (MC-Teil), Lernkurve und Evaluation.
4. Beobachten und dokumentieren: Wie lang sind die Episoden am Anfang? Wie wirkt sich das
   200-Schritte-Limit aus?
5. `docs/02_monte_carlo.md`.

## Phase 3 – TD: Q-Learning und SARSA (Woche 3)

**Lernziel:** TD-Fehler `R + γ·V(s') − V(s)` verstehen. Off-Policy (Q-Learning) vs. On-Policy (SARSA).
**Folien:** Woche 5–7 «Temporal differences», «reward prediction error».

Aufgaben:
1. `q_learning.py` und `sarsa.py` mit derselben Signatur wie MC.
2. `experiments/03_mc_vs_td.py` fertigstellen: gleiches Episodenbudget (z.B. 5000), gleiche
   Hyperparameter, 5 Seeds. Ein gemeinsamer Lernkurven-Plot MC / Q-Learning / SARSA.
3. Pro Methode: `evaluate()` der greedy Policy und `agreement_with_optimal()` gegenüber DP.
4. Ergebnistabelle als CSV und Markdown-Tabelle (automatisch erzeugt) in `results/`.
5. `docs/03_td_qlearning_sarsa.md`.

## Phase 4 – Experimente (Woche 3–4)

**Lernziel:** Exploration vs. Exploitation, Einfluss der Hyperparameter, Verhalten bei Zufall.
**Folien:** Woche 4 (ε-greedy, Lernrate), Woche 5 (V und Q).

`experiments/04_hyperparams.py` (mit Q-Learning, optional zusätzlich SARSA):
1. α ∈ {0.05, 0.1, 0.5}
2. γ ∈ {0.6, 0.9, 0.99}
3. ε-Verlauf: konstant 0.1, linear 1.0→0.05, exponentiell 1.0→0.05
4. Pro Parameter ein Plot, alle anderen Parameter auf Standardwerten.

`experiments/05_rainy_fickle.py`:
1. `is_rainy=True`: Q-Learning vs. SARSA vs. DP-Optimum (DP mit dem regnerischen P).
2. `fickle_passenger=True`: Q-Learning vs. SARSA. Hinweis: DP über P bildet den Zielwechsel
   eventuell nicht ab; das prüfen und dokumentieren.
3. Beides kombiniert.

Vor jedem Experiment in `docs/04_experimente.md` eine **Erwartung (Hypothese)** notieren und
danach mit dem Ergebnis vergleichen.

## Phase 5 – DQN (Woche 4–5)

**Lernziel:** Funktionsapproximation statt Tabelle: neuronales Netz, Replay Buffer, Target Network.
Verstehen, wann Deep RL sinnvoll ist.
**Folien:** Woche 5–7 «Q(s,a)», DQN.

Aufgaben (`src/agents/dqn.py`):
1. Observation-Wrapper: (a) One-Hot (500 Dimensionen), (b) decodierte Features
   (One-Hot von Zeile, Spalte, Passagierort, Ziel = 5+5+5+4 = 19 Dimensionen).
2. DQN mit Stable-Baselines3 trainieren, beide Encodings, 3–5 Seeds, gleiches Schrittbudget.
3. Optional (für das Verständnis): minimale eigene DQN-Implementierung in PyTorch mit Replay Buffer
   und Target Network, klar kommentiert.
4. Vergleich mit Q-Tabelle: Erfolgsrate, benötigte Umgebungsschritte bis Konvergenz, Rechenzeit.
5. `docs/05_dqn.md` mit der Antwort auf: «Lohnt sich DQN bei Taxi?»

## Phase 6 – Doku und Präsentation (Woche 5–6)

1. `experiments/07_make_gifs.py`: GIF des besten Agenten und eines Random-Agenten (`render_mode="rgb_array"`).
2. README fertigstellen (siehe unten).
3. `docs/06_learnings.md`: Gesamtfazit, Fehlschläge und was wir daraus gelernt haben.
4. Endkontrolle: frischer Clone, `pip install -r requirements.txt`, `pytest`, ein Experiment laufen lassen.

---

## Aufbau des README (Abgabe)
1. Titel, Gruppe, Modul, Dozent
2. Ziel und Fragestellung
3. Die Umgebung in Kürze (mit GIF)
4. Setup und wie man jedes Experiment startet
5. Ergebnistabelle aller Methoden (automatisch erzeugt)
6. Hauptplot: Lernkurven aller Methoden
7. Tabelle «Konzept aus dem Unterricht → wo im Projekt»
8. Links zu den Seiten in `docs/`
9. Wichtigste Learnings (5–7 Punkte)

## Tabelle Konzept → Projekt (ins README übernehmen)

| Konzept | Folien | Wo im Projekt |
|---|---|---|
| MDP: Zustand, Aktion, Reward, γ | W3–4 | Phase 0, docs/00 |
| Markov-Eigenschaft | W7 | Phase 0, docs/00 |
| Bellman-Gleichung | W7 | Phase 1, dp.py |
| Model-based vs. model-free | W4 | Phase 1 vs. Phase 2–3 |
| V(s) und Q(s,a) | W5–7 | Phase 1 (V*), Phase 3 (Q-Tabelle) |
| Monte Carlo, kein Bootstrapping | W4–6 | Phase 2 |
| Temporal Difference, TD-Fehler | W5–7 | Phase 3 |
| ε-greedy, Exploration vs. Exploitation | W4 | Phase 2–4 |
| Lernrate α | W4 | Phase 4 |
| DQN | W5–7 | Phase 5 |

## Präsentation (10 Folien + Demo)
1. Das Problem: Taxi als MDP
2. Unser Vorgehen: DP → MC → TD → DQN
3. Goldstandard DP: V* als Heatmap
4. Monte Carlo: warum es hier langsam ist
5. Q-Learning vs. SARSA
6. Gesamtvergleich: alle Lernkurven + Tabelle
7. Hyperparameter: α, γ, ε-Verlauf
8. Regen und launischer Passagier
9. DQN: lohnt sich das?
10. Learnings und Fazit
Demo: GIF bester Agent vs. Random-Agent.

## Offene Punkte (beim Dozenten klären)
- Abgabetermin Repo und Präsentationstermin
- Präsentationsdauer, Live-Demo erwünscht?
- Reicht README + docs/ oder braucht es einen Bericht?
- Gewichtung der drei Kriterien
- DQN mit Stable-Baselines3 ausreichend oder eigene Implementierung erwartet?
