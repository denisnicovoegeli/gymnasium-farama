# MDP-Kennzahlen Taxi-v4 (automatisch erzeugt von experiments/01_baseline.py)

| Grösse | Wert |
|---|---|
| Anzahl Zustände | 500 |
| Anzahl Aktionen | 6 (Süd, Nord, Ost, West, Abholen, Absetzen) |
| Startzustände | 300 |
| Erreichbare Zustände (Standard) | 404 |
| Erreichbare Zustände (rainy) | 404 |
| Rewards in P | [-10, -1, 20] |
| Terminale Übergänge (s, a) in P | 4 |
| max_episode_steps (TimeLimit) | 200 |

## Übergänge aus Zustand 243: Taxi bei (Zeile 2, Spalte 2), Passagier R, Ziel B

| Aktion | P standard: (prob, s', r, terminated) | P rainy |
|---|---|---|
| Süd | (1.00, 343, -1, False) | (0.80, 343, -1, False), (0.10, 263, -1, False), (0.10, 223, -1, False) |
| Nord | (1.00, 143, -1, False) | (0.80, 143, -1, False), (0.10, 223, -1, False), (0.10, 263, -1, False) |
| Ost | (1.00, 263, -1, False) | (0.80, 263, -1, False), (0.10, 143, -1, False), (0.10, 343, -1, False) |
| West | (1.00, 223, -1, False) | (0.80, 223, -1, False), (0.10, 343, -1, False), (0.10, 143, -1, False) |
| Abholen | (1.00, 243, -10, False) | (1.00, 243, -10, False) |
| Absetzen | (1.00, 243, -10, False) | (1.00, 243, -10, False) |
