# RL-Projekt Taxi

Gruppenprojekt im Modul Reinforcement Learning (FHNW, Wirtschafts-KI), Dozent Prof. Dr. Manuel Renold.
Wir lösen die Gymnasium-Umgebung **Taxi** mit den Methoden aus dem Unterricht und vergleichen sie:
**DP → Monte Carlo → TD (Q-Learning, SARSA) → DQN**.

> Dieses README wird in Phase 6 fertiggestellt. Der Plan steht in [docs/PROJEKTPLAN.md](docs/PROJEKTPLAN.md).

## Umgebung und Version
- Gymnasium **1.4.0** (Mindestversion 1.3.0, weil dort `is_rainy` und `fickle_passenger` für `Taxi-v4`
  korrigiert wurden). Getestet mit Python 3.12.
- Verwendet wird **`Taxi-v4`**. `Taxi-v3` ist in Gymnasium 1.4.0 nicht mehr registriert.
- `is_rainy=True`: Fahrt mit 80 % in die gewünschte Richtung, je 10 % seitlich. Steht im Übergangsmodell `P`.
- `fickle_passenger=True`: Passagier wechselt mit 30 % einmal das Ziel (erster Feldwechsel nach dem Abholen).
  Steht **nicht** in `P`, sondern nur in `step()`.

## Setup
Mit [uv](https://docs.astral.sh/uv/) (empfohlen), im Ordner `taxi-rl`:
```bash
uv sync
uv run pytest -q
```
Ohne uv (Python 3.12):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Experimente (vom Repo-Root aus)
Mit `uv run python …` oder mit aktivierter `.venv` (`source .venv/bin/activate`).

| Nr. | Befehl | Inhalt |
|---|---|---|
| 01 | `python experiments/01_baseline.py` | Taxi als MDP, Random-Baseline |
| 02 | `python experiments/02_dp.py` | Policy und Value Iteration, V*-Heatmaps, Referenz-Policy (~1 min) |

## Dokumentation
- [00 – Taxi als MDP](docs/00_taxi_als_mdp.md)
- [01 – Dynamic Programming](docs/01_dynamic_programming.md)
