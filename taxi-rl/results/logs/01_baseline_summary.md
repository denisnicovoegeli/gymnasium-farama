# Random-Baseline (automatisch erzeugt von experiments/01_baseline.py)

evaluate(): 1000 Episoden pro Seed, Seeds [0, 1, 2, 3, 4]. Angabe: Mittelwert ± Std über Seeds.

| Variante | Erfolgsrate | Ø Return | Ø Schritte |
|---|---|---|---|
| standard | 0.048 ± 0.011 | -773.2 ± 3.1 | 196.8 ± 0.8 |
| rainy | 0.040 ± 0.005 | -774.0 ± 3.5 | 197.1 ± 0.5 |
| fickle | 0.058 ± 0.006 | -767.3 ± 3.0 | 195.4 ± 0.6 |
| rainy+fickle | 0.056 ± 0.003 | -768.6 ± 1.4 | 195.7 ± 0.2 |

## Herkunft der Rewards (Standard-Umgebung, alle Schritte aller Episoden)

| Reward | Anzahl | Anteil |
|---|---|---|
| -1 | 662872 | 67.372% |
| -10 | 320788 | 32.604% |
| 20 | 239 | 0.024% |
