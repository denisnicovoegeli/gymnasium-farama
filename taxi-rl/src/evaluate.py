"""Einheitliche Evaluation einer Policy (für alle Methoden gleich)."""

import numpy as np

from src.env_utils import make_env


def _as_function(policy):
    """Erlaubt Policy als Funktion state -> action oder als Array der Länge 500."""
    if callable(policy):
        return policy
    table = np.asarray(policy)
    if table.shape != (500,):
        raise ValueError(f"Policy-Array muss Länge 500 haben, hat Form {table.shape}")
    return lambda s: int(table[s])


def evaluate(policy, env_kwargs=None, n_episodes=1000, seed=0):
    """Lässt die Policy n_episodes Episoden spielen und misst das Ergebnis.

    Episode i startet mit env.reset(seed=seed + i). Damit sehen alle Methoden
    bei gleichem seed dieselben Startzustände (fairer Vergleich).

    Erfolg = Passagier am Ziel abgeliefert (terminated). Abbruch nach 200 Schritten
    (truncated) zählt als Misserfolg.
    """
    env_kwargs = env_kwargs or {}
    act = _as_function(policy)
    env = make_env(**env_kwargs)

    returns, steps, successes = [], [], []
    for i in range(n_episodes):
        state, _info = env.reset(seed=seed + i)
        episode_return, n_steps = 0.0, 0
        terminated = truncated = False
        # Agent-Umwelt-Schleife (Folie Woche 3): Zustand -> Aktion -> Reward, neuer Zustand
        while not (terminated or truncated):
            action = act(state)
            state, reward, terminated, truncated, _info = env.step(action)
            episode_return += reward
            n_steps += 1
        returns.append(episode_return)
        steps.append(n_steps)
        successes.append(terminated)
    env.close()

    return {
        "success_rate": float(np.mean(successes)),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_steps": float(np.mean(steps)),
        "std_steps": float(np.std(steps)),
        "n_episodes": n_episodes,
    }
