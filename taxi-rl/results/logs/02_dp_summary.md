# Dynamic Programming (automatisch erzeugt von experiments/02_dp.py)

θ = 1e-08. Startpolicy der Policy Iteration: überall «Süd».

## Konvergenz

| Umgebung | Methode | γ | Iterationen | Sweeps total | Sekunden |
|---|---|---|---|---|---|
| standard | value_iteration | 0.6 | 19 | 19 | 0.02 |
| standard | policy_iteration | 0.6 | 17 | 627 | 0.57 |
| standard | value_iteration | 0.9 | 19 | 19 | 0.02 |
| standard | policy_iteration | 0.9 | 17 | 2835 | 2.46 |
| standard | value_iteration | 0.99 | 19 | 19 | 0.02 |
| standard | policy_iteration | 0.99 | 17 | 29363 | 25.29 |
| rainy | value_iteration | 0.6 | 34 | 34 | 0.06 |
| rainy | policy_iteration | 0.6 | 10 | 372 | 0.58 |
| rainy | value_iteration | 0.9 | 59 | 59 | 0.10 |
| rainy | policy_iteration | 0.9 | 9 | 1467 | 2.27 |
| rainy | value_iteration | 0.99 | 71 | 71 | 0.11 |
| rainy | policy_iteration | 0.99 | 9 | 14743 | 22.65 |

## Evaluation der greedy Policy aus Value Iteration (1000 Episoden × Seeds [0, 1, 2, 3, 4])

| Umgebung | γ | Erfolgsrate | Ø Return | Ø Schritte |
|---|---|---|---|---|
| rainy | 0.6 | 1.000 ± 0.000 | 3.89 ± 0.19 | 17.11 ± 0.19 |
| rainy | 0.9 | 1.000 ± 0.000 | 3.90 ± 0.19 | 17.10 ± 0.19 |
| rainy | 0.99 | 1.000 ± 0.000 | 3.93 ± 0.17 | 17.07 ± 0.17 |
| standard | 0.6 | 1.000 ± 0.000 | 7.88 ± 0.08 | 13.12 ± 0.08 |
| standard | 0.9 | 1.000 ± 0.000 | 7.88 ± 0.08 | 13.12 ± 0.08 |
| standard | 0.99 | 1.000 ± 0.000 | 7.88 ± 0.08 | 13.12 ± 0.08 |

## Vergleich VI / PI und Gleichstände (nur 404 erreichbare Zustände)

| Umgebung | γ | max abs(V_VI − V_PI) | gleiche Aktion VI/PI | PI-Aktion optimal | Zustände mit >1 optimaler Aktion | Referenz-Policy (γ=0.99) hier optimal | Ø V* Start | Ø V^random Start |
|---|---|---|---|---|---|---|---|---|
| standard | 0.6 | 0.00e+00 | 0.802 | 1.000 | 160 | 1.000 | -2.382 | -9.850 |
| standard | 0.9 | 0.00e+00 | 0.802 | 1.000 | 160 | 1.000 | -1.263 | -39.386 |
| standard | 0.99 | 0.00e+00 | 0.802 | 1.000 | 160 | 1.000 | 6.327 | -384.804 |
| rainy | 0.6 | 6.65e-11 | 0.993 | 1.000 | 4 | 0.960 | -2.445 | -9.850 |
| rainy | 0.9 | 5.88e-10 | 1.000 | 1.000 | 0 | 0.990 | -3.763 | -39.384 |
| rainy | 0.99 | 4.38e-10 | 1.000 | 1.000 | 0 | 1.000 | 2.248 | -385.529 |
