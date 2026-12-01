# 01 – Dynamic Programming

Alle Zahlen stammen aus `experiments/02_dp.py`: `results/logs/02_dp_summary.md`,
`results/logs/02_dp_convergence.csv`, `results/logs/02_pi_trace_standard_g099.csv`, `results/logs/02_dp_eval.csv`.

## Idee und Bezug zum Unterricht
- Folien: Woche 7 «Bellman equation», Woche 4 «Model-Based RL».
- DP ist **modellbasiert**: Wir kennen `P(s'|s,a)` und `R` vollständig und rechnen die Werte direkt aus.
  Es wird keine einzige Episode gespielt.
- **Bellman-Erwartungsgleichung** (Wert einer gegebenen Policy π):
  `V^π(s) = Σ_a π(a|s) · Σ_{s'} P(s'|s,a) · [ R + γ · V^π(s') ]`
- **Bellman-Optimalitätsgleichung** (Wert der besten Policy):
  `V*(s) = max_a Σ_{s'} P(s'|s,a) · [ R + γ · V*(s') ]`
- In eigenen Worten: Der Wert eines Zustands ist der Reward des nächsten Schritts plus der abgezinste
  Wert dessen, wo man danach landet. Man wendet diese Gleichung immer wieder auf alle Zustände an,
  bis sich nichts mehr ändert.

## Umsetzung
- Datei: `src/agents/dp.py`, reines NumPy, eine Schleife über alle 500 Zustände pro Sweep.
- `q_from_v(P, V, γ, s)`: der gemeinsame Baustein, ein Schritt vorausschauen. Ist ein Übergang terminal,
  zählt `V(s')` nicht (Faktor `1 − terminated`).
- `policy_evaluation`: wendet die Erwartungsgleichung an, bis `max|ΔV| < θ`. Synchrone Variante: Der neue
  Sweep rechnet nur mit den alten Werten. Funktioniert für deterministische (Array) und stochastische
  Policies (Matrix 500×6).
- `policy_iteration`: bewerten → greedy verbessern → bis stabil. Startpolicy überall «Süd».
- `value_iteration`: wendet die Optimalitätsgleichung an und liest am Schluss die greedy Policy ab.
- **Designentscheid «stabil»:** Bei Policy Iteration wechseln wir die Aktion nur, wenn eine andere *echt*
  besser ist (Toleranz 1e-9). Sonst kann die Schleife zwischen gleich guten Aktionen hin und her springen
  und endet nie.
- `optimal_action_mask`: alle Aktionen, deren `Q(s,a)` höchstens 1e-6 unter dem Maximum liegt.

## Hyperparameter
| Parameter | Wert | Warum |
|---|---|---|
| γ | 0.6, 0.9, 0.99 | Vorgabe Projektplan. Von «kurzsichtig» bis «weitsichtig». |
| θ | 1e-8 | Sehr streng, damit V* als Referenz für alle späteren Methoden taugt. |
| Startpolicy PI | überall «Süd» | Einfach und bewusst schlecht: Damit endet anfangs keine Episode. |
| Referenz-γ | 0.99 | `results/optimal_policy.npy` wird mit γ = 0.99 gespeichert. |

## Erwartung (vor dem Experiment)
Notiert am 30.11.2026, bevor `experiments/02_dp.py` zum ersten Mal lief.

- **Konvergenz:** Value Iteration braucht umso mehr Iterationen, je grösser γ ist, weil der Fehler pro
  Sweep etwa um den Faktor γ schrumpft. Ohne Regen ist Taxi deterministisch, und jede Episode endet unter
  der optimalen Policy nach höchstens etwa 20 Schritten. Deshalb erwarten wir dort, dass V* nach ungefähr
  so vielen Sweeps exakt stimmt (max|ΔV| fällt auf 0). Mit Regen erwarten wir eine geometrisch abfallende
  Δ-Kurve, also mehr Iterationen.
- **Policy Iteration** braucht nur wenige Verbesserungsschritte (unter 20), aber jede Policy Evaluation
  kostet viele Sweeps. Insgesamt hat sie wohl mehr Sweeps als Value Iteration.
- **Optimale Policy:** Für alle drei γ liefert die greedy Policy in 100 % der Episoden ab (ohne Regen),
  mit Ø etwa 13 Schritten und einem Ø Return von etwa +8. Mit Regen leicht weniger Return und mehr Schritte,
  aber weiterhin nahe 100 % Erfolg. Bei γ = 0.6 sind die Wertunterschiede weit weg vom Ziel sehr klein.
  Wir sind gespannt, ob die Policy trotzdem überall richtig ist.
- **VI und PI** liefern dasselbe V*. Die Policies können sich bei gleichwertigen Aktionen unterscheiden
  (z.B. erst Nord, dann Ost oder umgekehrt).

## Ergebnisse

### Konvergenz
| Umgebung | Methode | γ = 0.6 | γ = 0.9 | γ = 0.99 |
|---|---|---|---|---|
| standard | Value Iteration: Sweeps | 19 | 19 | 19 |
| standard | Policy Iteration: Verbesserungen / Sweeps | 17 / 627 | 17 / 2 835 | 17 / 29 363 |
| rainy | Value Iteration: Sweeps | 34 | 59 | 71 |
| rainy | Policy Iteration: Verbesserungen / Sweeps | 10 / 372 | 9 / 1 467 | 9 / 14 743 |

Rechenzeit (aus `02_dp_convergence.csv`, schwankt leicht von Lauf zu Lauf): Value Iteration unter 0.2 s,
Policy Iteration bei γ = 0.99 über 20 s.

![Konvergenz Value Iteration](../results/plots/02_dp_convergence_vi.png)

- **Ohne Regen** braucht Value Iteration für jedes γ genau **19 Sweeps**, dann ist ΔV exakt 0.
  Warum? Die Umgebung ist deterministisch, und jeder Zustand erreicht das Ziel in wenigen Schritten. Nach
  k Sweeps sind alle Zustände korrekt, die höchstens k Schritte vom Ende entfernt sind. Die Werte
  «wachsen» rückwärts vom Ziel aus durchs Gitter. γ bestimmt nur, wie *gross* die Änderungen
  unterwegs sind, nicht wie viele Sweeps es braucht.
- **Mit Regen** gibt es Kreise mit Wahrscheinlichkeit > 0 (man kann beliebig oft wegrutschen). Der Fehler
  schrumpft dann geometrisch, etwa um den Faktor γ pro Sweep. Darum 34 → 59 → 71 Sweeps.

![Konvergenz Policy Iteration](../results/plots/02_dp_convergence_pi.png)

**Policy Iteration** braucht wenige Verbesserungsschritte, aber viele Sweeps. Der Verlauf
(`02_pi_trace_standard_g099.csv`, standard, γ = 0.99) zeigt warum:

| Verbesserung | Sweeps der Evaluation | Zustände, die unter π nie enden | geänderte Zustände |
|---|---|---|---|
| 1 | 1 834 | 500 | 4 |
| 2 | 1 834 | 488 | 20 |
| 5 | 1 834 | 397 | 34 |
| 10 | 1 834 | 161 | 47 |
| 15 | 1 834 | 9 | 6 |
| 16 | 1 834 | 3 | 3 |
| 17 | 19 | 0 | 0 |

Mit «überall Süd» liefert kein Zustand je ab, also gilt überall `V^π = −1/(1−γ) = −100`. Bis die Evaluation
diesen Wert auf θ genau erreicht, braucht sie jedes Mal 1 834 Sweeps. Jede Verbesserung «repariert» die
Zustände direkt neben dem schon gelösten Bereich, wieder rückwärts vom Ziel aus. Erst wenn alle Zustände
abliefern, ist die Evaluation schnell (19 Sweeps). Je grösser γ, desto langsamer konvergiert der Wert
einer Endlosschleife: Daher 627 → 2 835 → 29 363 Sweeps.

### V* und optimale Policy
![V* standard](../results/plots/02_v_star_heatmap.png)
![V* rainy](../results/plots/02_v_star_heatmap_rainy.png)

- Links wartet der Passagier bei R: Alle Pfeile führen zu R, der Wert steigt Richtung R (10.7 direkt auf R).
- Rechts sitzt der Passagier im Taxi, Ziel B: Die Pfeile führen um die Wände herum zu B, wo Absetzen +20 bringt.
  Man sieht schön, wie die Wände (rote Linien) Umwege erzwingen. Zum Beispiel muss das Taxi von Spalte 0–2
  zuerst auf Zeile 2, um die Wand vor B zu umfahren.
- Mit Regen sind alle Werte tiefer (z.B. 7.7 statt 10.7 auf R), weil Rutschen Schritte kostet. Die Policy
  wählt teilweise andere Wege: Oben rechts fährt sie bei wartendem Passagier zuerst nach Westen statt nach Süden.

### Evaluation der optimalen Policy (5 Seeds × 1000 Episoden)
| Umgebung | γ | Erfolgsrate | Ø Return | Ø Schritte |
|---|---|---|---|---|
| standard | 0.6 / 0.9 / 0.99 | 1.000 | 7.88 ± 0.08 | 13.12 ± 0.08 |
| rainy | 0.6 | 1.000 | 3.89 ± 0.19 | 17.11 ± 0.19 |
| rainy | 0.9 | 1.000 | 3.90 ± 0.19 | 17.10 ± 0.19 |
| rainy | 0.99 | 1.000 | 3.93 ± 0.17 | 17.07 ± 0.17 |

Zum Vergleich der Random-Agent: Erfolgsrate 0.048, Ø Return −773.2. Die Unterschiede zwischen den γ im Regen
liegen innerhalb der Streuung.

### VI gegen PI und gleichwertige Aktionen (404 erreichbare Zustände)
| Umgebung | γ | max abs(V_VI − V_PI) | gleiche Aktion | PI-Aktion optimal | Zustände mit > 1 optimaler Aktion | Referenz-Policy (γ = 0.99) hier optimal |
|---|---|---|---|---|---|---|
| standard | 0.6 / 0.9 / 0.99 | 0 | 0.802 | 1.000 | 160 | 1.000 |
| rainy | 0.6 | 6.65e-11 | 0.993 | 1.000 | 4 | 0.960 |
| rainy | 0.9 | 5.88e-10 | 1.000 | 1.000 | 0 | 0.990 |
| rainy | 0.99 | 4.38e-10 | 1.000 | 1.000 | 0 | 1.000 |

- VI und PI finden dasselbe V*. Ohne Regen wählen sie aber nur in 80.2 % der Zustände **dieselbe** Aktion.
  Der Grund: In **160** der 404 Zustände gibt es mehrere gleich gute Aktionen (z.B. erst Nord, dann West
  oder umgekehrt). Beide Policies sind trotzdem überall optimal.
- Mit Regen verschwinden diese Gleichstände fast: Weil seitliches Rutschen je nach Wand anders ausgeht,
  sind zwei Wege selten exakt gleich gut.
- Ohne Regen ist die optimale Policy für alle drei γ dieselbe. Mit Regen hängt sie von γ ab: Die γ = 0.99-Policy
  ist bei γ = 0.6 nur in 96 % der Zustände optimal. Ein kurzsichtiger Agent nimmt bei Rutschgefahr andere Risiken in Kauf.

### Werte über die Startzustände
| Umgebung | γ | Ø V* | Ø V^random |
|---|---|---|---|
| standard | 0.6 | −2.382 | −9.850 |
| standard | 0.9 | −1.263 | −39.386 |
| standard | 0.99 | 6.327 | −384.804 |

V^random stammt aus `policy_evaluation` mit der Zufallspolicy π(a|s) = 1/6 (Bellman-Erwartungsgleichung).
Bei γ = 0.6 ist V* im Mittel **negativ**, obwohl jede Episode mit Return +7.88 endet: Das +20 am Ende ist nach
~13 Schritten mit 0.6¹³ ≈ 0.001 abgezinst und zählt fast nichts. **V ist der diskontierte Return, nicht der
Episoden-Return.** Für die Policy spielt das hier keine Rolle, für den Vergleich von Zahlen schon.

## Was hat funktioniert, was nicht
- Value Iteration ist auf Taxi extrem schnell (unter 0.2 s) und liefert eine perfekte Policy.
- Policy Iteration ist mit unserer Umsetzung viel langsamer, weil jede Evaluation bei V = 0 neu beginnt
  und schlechte Policies mit Endlosschleifen sehr langsam konvergieren. Eine bekannte Verbesserung wäre,
  die Evaluation mit dem V der vorherigen Policy zu starten oder nach wenigen Sweeps abzubrechen
  (modifizierte Policy Iteration). Wir haben das bewusst nicht gemacht, um die Grundform zu zeigen.
- Ohne die Toleranz im Stabilitätstest würde Policy Iteration wegen der 160 Gleichstände riskieren, endlos
  zwischen gleich guten Aktionen zu wechseln.

## Vergleich mit der Erwartung
- ✓ Ohne Regen ist V* nach rund 20 Sweeps exakt (19). ✗ Dass mehr γ mehr Iterationen braucht, stimmt
  nur mit Regen. Ohne Regen ist die Anzahl Sweeps unabhängig von γ.
- ✓ Policy Iteration braucht wenige Verbesserungen (9–17) und insgesamt viel mehr Sweeps. Wie extrem
  (29 363 Sweeps), hatten wir unterschätzt.
- ✓ 100 % Erfolg, Ø 13.12 Schritte und Ø Return 7.88 ohne Regen. Mit Regen 100 % Erfolg bei 17.1 Schritten.
- ✓ Auch bei γ = 0.6 ist die Policy ohne Regen überall optimal.
- ✓ VI und PI: gleiches V*, verschiedene, aber gleich gute Aktionen.

## Konsequenz für die nächsten Phasen
- `results/optimal_policy.npy` (γ = 0.99) ist die Referenz. Weil es 160 Zustände mit mehreren optimalen
  Aktionen gibt, wäre «gleiche Aktion wie die Referenz» als Mass unfair. Darum speichern wir zusätzlich
  `results/optimal_actions.npy` (alle optimalen Aktionen pro Zustand) für `agreement_with_optimal` in Phase 3.
- Für `fickle_passenger` kann DP den Zielwechsel nicht abbilden, weil er nicht in P steht. Das wird in Phase 4 geprüft.

## Learnings
- Mit einem bekannten Modell ist RL «nur» Rechnen: Die Bellman-Gleichung, wiederholt angewendet, liefert
  die optimale Policy, ohne eine einzige Episode zu spielen.
- Werte breiten sich rückwärts vom Ziel aus. Das sieht man bei Value Iteration (19 Sweeps) genauso wie bei
  Policy Iteration (die Zahl der nie endenden Zustände schrumpft von 500 auf 0).
- γ verändert die Zahlen in V stark (sogar das Vorzeichen), aber in einer deterministischen Welt nicht die
  beste Policy. Erst mit Zufall (Regen) wird γ auch für das Verhalten wichtig.
