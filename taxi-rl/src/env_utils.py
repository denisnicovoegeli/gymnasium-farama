"""Hilfsfunktionen rund um die Taxi-Umgebung.

Taxi als MDP (Folien Woche 3–4):
- S: 500 diskrete Zustände = 5 Zeilen × 5 Spalten × 5 Passagierorte × 4 Ziele
- A: 6 Aktionen (Süd, Nord, Ost, West, Abholen, Absetzen)
- R: −1 pro Schritt, +20 fürs Abliefern, −10 für unerlaubtes Abholen/Absetzen
- P: env.unwrapped.P[s][a] -> [(prob, next_state, reward, terminated), ...]
- γ: wählen wir selbst im Algorithmus (nicht Teil der Umgebung)
"""

from collections import deque

import gymnasium as gym

ENV_ID = "Taxi-v4"

# Reihenfolge der Aktionen wie in Gymnasium
ACTION_NAMES = ["Süd", "Nord", "Ost", "West", "Abholen", "Absetzen"]

# Passagierort 0–3 = Haltestelle, 4 = im Taxi. Ziel ist immer eine Haltestelle 0–3.
LOCATION_NAMES = ["R", "G", "Y", "B", "im Taxi"]


def make_env(rainy=False, fickle=False, render_mode=None):
    """Erzeugt die Taxi-Umgebung.

    rainy:  Taxi fährt nur mit 80 % in die gewünschte Richtung, sonst je 10 % seitlich.
            Das steckt im Übergangsmodell P (DP kann damit rechnen).
    fickle: Passagier wechselt mit 30 % nach dem Abholen einmal sein Ziel.
            Das passiert nur in step(), NICHT in P.
    """
    return gym.make(
        ENV_ID,
        is_rainy=rainy,
        fickle_passenger=fickle,
        render_mode=render_mode,
    )


def decode_state(env, s):
    """Zerlegt eine Zustandsnummer 0–499 in ihre vier Bestandteile.

    Rückgabe: (taxi_row, taxi_col, passenger_loc, destination)
    passenger_loc: 0–3 = R, G, Y, B; 4 = im Taxi. destination: 0–3.

    Codierung von Gymnasium: s = ((row · 5 + col) · 5 + passenger_loc) · 4 + destination
    """
    taxi_row, taxi_col, passenger_loc, destination = env.unwrapped.decode(int(s))
    return int(taxi_row), int(taxi_col), int(passenger_loc), int(destination)


def describe_state(env, s):
    """Lesbare Beschreibung eines Zustands, z.B. für die Doku."""
    row, col, pas, dest = decode_state(env, s)
    return (
        f"Zustand {s}: Taxi bei (Zeile {row}, Spalte {col}), "
        f"Passagier {LOCATION_NAMES[pas]}, Ziel {LOCATION_NAMES[dest]}"
    )


def start_states(env):
    """Alle Zustände, in denen eine Episode starten kann (Startverteilung > 0)."""
    dist = env.unwrapped.initial_state_distrib
    return [s for s in range(len(dist)) if dist[s] > 0]


def reachable_states(env):
    """Alle Zustände, die von einem Startzustand aus erreichbar sind (Breitensuche über P).

    Ein Zustand gilt als erreichbar, wenn ein Übergang mit Wahrscheinlichkeit > 0
    dorthin führt. Nach einem terminalen Übergang geht es nicht weiter.
    Hinweis: Der Zielwechsel des launischen Passagiers steht nicht in P und wird
    hier nicht berücksichtigt.
    """
    P = env.unwrapped.P
    seen = set(start_states(env))
    queue = deque(seen)
    while queue:
        s = queue.popleft()
        for transitions in P[s].values():
            for prob, s_next, _reward, terminated in transitions:
                if prob > 0 and s_next not in seen:
                    seen.add(s_next)
                    if not terminated:
                        queue.append(s_next)
    return sorted(seen)
