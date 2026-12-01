"""Gemeinsame Plot-Funktionen."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ohne Fenster, nur Dateien schreiben
import matplotlib.pyplot as plt
import numpy as np


def moving_average(x, window):
    """Gleitender Mittelwert über die letzten `window` Werte (am Anfang über weniger)."""
    x = np.asarray(x, dtype=float)
    cumsum = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        start = max(0, i + 1 - window)
        out[i] = (cumsum[i + 1] - cumsum[start]) / (i + 1 - start)
    return out


def plot_learning_curves(curves, title, path, window=100):
    """Zeichnet Lernkurven: Mittelwert ± Standardabweichung über Seeds.

    curves: {Name: Array der Form (n_seeds, n_episodes)} mit dem Return pro Episode.
    Jede Seed-Kurve wird zuerst mit einem gleitenden Mittel geglättet,
    danach wird über die Seeds gemittelt.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, data in curves.items():
        data = np.atleast_2d(np.asarray(data, dtype=float))
        smoothed = np.array([moving_average(run, window) for run in data])
        mean, std = smoothed.mean(axis=0), smoothed.std(axis=0)
        episodes = np.arange(1, data.shape[1] + 1)
        ax.plot(episodes, mean, label=f"{name} (n={data.shape[0]} Seeds)")
        ax.fill_between(episodes, mean - std, mean + std, alpha=0.25)

    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Return (gleitendes Mittel, Fenster {window})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
