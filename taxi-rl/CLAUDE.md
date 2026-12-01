# CLAUDE.md – RL-Projekt Taxi (FHNW, Modul Reinforcement Learning)

## Worum es geht
Gruppenprojekt im Modul Reinforcement Learning bei Prof. Dr. Manuel Renold (FHNW, Wirtschafts-KI).
Wir lösen die Gymnasium-Umgebung **Taxi** mit allen Methoden aus dem Unterricht, vergleichen sie
und dokumentieren unsere Learnings. Bewertet werden **Originalität, Machbarkeit und Präsentation**.
Der Dozent will sehen, dass wir den Stoff aus seinen Folien anwenden und verschiedene
Trainingsansätze vergleichen.

Der vollständige Plan steht in `docs/PROJEKTPLAN.md`. Lies ihn vor jeder Phase.

## Oberstes Ziel: Wir wollen dabei RL LERNEN
- Implementiere die tabellarischen Methoden (DP, MC, Q-Learning, SARSA) **selbst mit NumPy**,
  nicht mit einer Bibliothek. Nur DQN darf Stable-Baselines3 verwenden (plus optional eigene PyTorch-Version).
- Jede Update-Regel im Code bekommt einen Kommentar mit der Formel und dem Bezug zur Folie,
  z.B. `# TD-Fehler: R + γ·Q(s',a') − Q(s,a)  (Folie Woche 6/7 "Temporal differences")`.
- Code lieber einfach und lesbar als clever. Keine unnötigen Abstraktionen.
- Arbeite **Phase für Phase**. Nach jeder Phase: kurze Zusammenfassung, was gebaut wurde,
  welche Ergebnisse herauskamen und was wir daraus lernen. Dann auf Freigabe warten.

## Sprache
- Code, Variablen, Funktionsnamen: Englisch.
- Kommentare, Docstrings, README, docs/: Deutsch (Schweizer Rechtschreibung, «ss» statt «ß»).

## Technik
- Python 3.12, Abhängigkeiten in `pyproject.toml` (uv, mit `uv.lock`) und gleichlautend in `requirements.txt`.
- Umgebung: `gymnasium` (aktuelle Version). Verwende `Taxi-v4`, falls verfügbar, sonst `Taxi-v3`
  und dokumentiere das. Die Parameter `is_rainy` und `fickle_passenger` brauchen eine aktuelle
  Gymnasium-Version: prüfen und im README festhalten.
- Übergangsmodell für DP: `env.unwrapped.P[s][a] -> [(prob, next_state, reward, terminated), ...]`.
- Reproduzierbarkeit: Jeder Lauf bekommt einen Seed (`env.reset(seed=...)`, `np.random.default_rng(seed)`).
  Standard: 5 Seeds pro Konfiguration (0–4).
- Ergebnisse werden **nur von Skripten** erzeugt: Logs als CSV in `results/logs/`, Plots als PNG in
  `results/plots/`, GIFs in `results/gifs/`. Nie Ergebnisse von Hand eintragen.

## Festgestellte Umgebung (Phase 0, Stand 30.11.2026)
- Gymnasium 1.4.0, Python 3.12. Registriert ist nur `Taxi-v4` (kein `Taxi-v3` mehr).
- Projektort: `~/Projekte/Reinforcement Learning/taxi-rl`, bewusst **ausserhalb von iCloud** (iCloud hatte
  gelöschte Dateien zurückgeholt und venvs dupliziert). Projekt nicht wieder nach ~/Documents legen.
- `is_rainy` (0.8 / 0.1 / 0.1) steckt im Übergangsmodell `P`. `fickle_passenger` (30 %) wird nur in
  `step()` umgesetzt und ist **nicht** in `P` enthalten.

## Gemeinsame Schnittstellen (nicht ändern ohne Rückfrage)
- `src/env_utils.py`: `make_env(rainy=False, fickle=False, render_mode=None)`, `decode_state(env, s)`
- `src/evaluate.py`: `evaluate(policy, env_kwargs, n_episodes=1000, seed=0) -> dict`
  mit `success_rate`, `mean_return`, `mean_steps`. `policy` ist eine Funktion `state -> action`
  oder ein Array der Länge 500.
- `src/plotting.py`: `plot_learning_curves(curves: dict[str, np.ndarray], title, path, window=100)`
  zeichnet Mittelwert ± Standardabweichung über Seeds, geglättet mit gleitendem Mittel.
- Jeder Agent in `src/agents/` hat `train(env, n_episodes, seed, **hparams) -> (Q_or_policy, returns_per_episode)`.
- `src/policy_compare.py`: `agreement_with_optimal(policy, optimal_policy, reachable_states) -> float`.

## Befehle
- Setup: `uv sync` im Ordner `taxi-rl` (liest `pyproject.toml` + `uv.lock`, erzeugt `taxi-rl/.venv`
  mit Python 3.12). Ohne uv: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
  Es gibt genau **eine** Umgebung: `taxi-rl/.venv`. Neue Pakete mit `uv add <paket>` hinzufügen und dieselbe
  Mindestversion in `requirements.txt` nachtragen (beide Dateien synchron halten).
- Tests: `uv run pytest -q` (oder `pytest -q` mit aktivierter `.venv`)
- Experiment: `python experiments/03_mc_vs_td.py` oder `python -m experiments.03_mc_vs_td`, immer vom
  Repo-Root aus (jedes Experiment läuft für sich).
  **Entscheid (Phase 0):** Die Dateinamen behalten die führende Ziffer. Jedes Experiment fügt am
  Dateianfang das Repo-Root in `sys.path` ein, damit beide Aufrufe funktionieren.

## Was du nicht tun sollst
- Keine Ergebnisse oder Zahlen in die Doku schreiben, die nicht aus `results/` stammen.
- Keine Hyperparameter «schönen», um ein gewünschtes Ergebnis zu bekommen. Wenn eine Methode
  schlecht abschneidet, ist das ein Ergebnis und wird erklärt.
- Keine grossen Dateien (Modelle > 10 MB, venv) committen. `.gitignore` entsprechend pflegen.
