"""Experiment 01: Taxi als MDP und Random-Baseline.

Start (vom Repo-Root aus):  python experiments/01_baseline.py
                    oder:   python -m experiments.01_baseline

Erzeugt:
- results/logs/01_mdp_facts.md          Kennzahlen des MDP (Zustände, Startzustände, P-Beispiele)
- results/logs/01_state_examples.txt    Decodierte Zustände mit ANSI-Spielfeld
- results/logs/01_baseline_returns.csv  Return pro Episode (5 Seeds × 1000 Episoden)
- results/logs/01_baseline_eval.csv     evaluate() pro Seed und Umgebungsvariante
- results/logs/01_baseline_summary.md   Zusammenfassung als Markdown-Tabelle
- results/plots/01_baseline_random.png  «Lernkurve» des Random-Agenten
"""

import re
import sys
from pathlib import Path

# Repo-Root in den Suchpfad, damit «python experiments/01_baseline.py» funktioniert
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.agents import random_agent
from src.env_utils import (
    ACTION_NAMES,
    describe_state,
    make_env,
    reachable_states,
    start_states,
)
from src.evaluate import evaluate
from src.plotting import plot_learning_curves

SEEDS = [0, 1, 2, 3, 4]
N_EPISODES = 1000
LOGS = ROOT / "results" / "logs"
PLOTS = ROOT / "results" / "plots"

VARIANTS = {
    "standard": dict(rainy=False, fickle=False),
    "rainy": dict(rainy=True, fickle=False),
    "fickle": dict(rainy=False, fickle=True),
    "rainy+fickle": dict(rainy=True, fickle=True),
}

# Gymnasium markiert im ANSI-Render die Felder mit Farben. Für Markdown ersetzen wir
# die farbigen Felder durch Buchstaben (Farbcode -> Marker).
EXAMPLE_ACTIONS = [1, 1, 1, 4, 3, 4, 0, 5]

ANSI_MARKERS = {"43": "T", "42": "X", "34;1": "p", "35": "z"}
ANSI_CELL = re.compile(r"\x1b\[([0-9;]+)m([^\x1b])\x1b\[0m")
LEGEND = "Legende: T = Taxi leer, X = Taxi mit Passagier, p = wartender Passagier, z = Ziel"


def ansi_to_markers(text):
    """Ersetzt farbige Felder durch Marker. Steht das Taxi auf einem markierten Feld, gewinnt das Taxi."""

    def repl(m):
        code, char = m.group(1), m.group(2)
        return char if char in "TX" else ANSI_MARKERS.get(code, char)

    # Mehrfach anwenden, weil Farben verschachtelt sein können (Taxi auf Passagierfeld)
    while ANSI_CELL.search(text):
        text = ANSI_CELL.sub(repl, text)
    return text


def _fmt(transitions):
    """Übergangsliste mit gerundeten Wahrscheinlichkeiten."""
    return ", ".join(f"({p:.2f}, {s}, {r}, {t})" for p, s, r, t in transitions)


def write_mdp_facts():
    """Kennzahlen des MDP direkt aus der Umgebung auslesen (nichts von Hand)."""
    env = make_env()
    rainy_env = make_env(rainy=True)
    P, P_rainy = env.unwrapped.P, rainy_env.unwrapped.P

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    starts = start_states(env)
    reachable = reachable_states(env)
    reachable_rainy = reachable_states(rainy_env)

    # Welche Rewards kommen in P überhaupt vor?
    rewards = sorted({r for s in P for a in P[s] for (_, _, r, _) in P[s][a]})
    n_terminal_transitions = sum(
        1 for s in P for a in P[s] for (_, _, _, t) in P[s][a] if t
    )

    # Beispielzustand: Taxi bei (2, 2), Passagier bei R (0), Ziel B (3)
    s = env.unwrapped.encode(2, 2, 0, 3)
    lines = [
        "# MDP-Kennzahlen Taxi-v4 (automatisch erzeugt von experiments/01_baseline.py)",
        "",
        "| Grösse | Wert |",
        "|---|---|",
        f"| Anzahl Zustände | {n_states} |",
        f"| Anzahl Aktionen | {n_actions} ({', '.join(ACTION_NAMES)}) |",
        f"| Startzustände | {len(starts)} |",
        f"| Erreichbare Zustände (Standard) | {len(reachable)} |",
        f"| Erreichbare Zustände (rainy) | {len(reachable_rainy)} |",
        f"| Rewards in P | {rewards} |",
        f"| Terminale Übergänge (s, a) in P | {n_terminal_transitions} |",
        f"| max_episode_steps (TimeLimit) | {env.spec.max_episode_steps} |",
        "",
        f"## Übergänge aus {describe_state(env, s)}",
        "",
        "| Aktion | P standard: (prob, s', r, terminated) | P rainy |",
        "|---|---|---|",
    ]
    for a in range(n_actions):
        lines.append(f"| {ACTION_NAMES[a]} | {_fmt(P[s][a])} | {_fmt(P_rainy[s][a])} |")
    (LOGS / "01_mdp_facts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    env.close()
    rainy_env.close()


def write_state_examples():
    """Ein paar Zustände decodieren und das Spielfeld als Text ausgeben."""
    env = make_env(render_mode="ansi")
    out = [LEGEND, ""]
    state, _ = env.reset(seed=42)
    out.append("Nach reset(seed=42):")
    out.append(describe_state(env, state))
    out.append(ansi_to_markers(env.render()))
    # Ein paar feste Aktionen, um Bewegung, unerlaubtes Abholen und Wände zu zeigen
    for a in EXAMPLE_ACTIONS:
        state, reward, terminated, truncated, info = env.step(a)
        out.append(
            f"Aktion {ACTION_NAMES[a]} -> Reward {reward}, terminated={terminated}, "
            f"action_mask={info['action_mask'].tolist()}"
        )
        out.append(describe_state(env, state))
        out.append(ansi_to_markers(env.render()))
    (LOGS / "01_state_examples.txt").write_text("\n".join(out), encoding="utf-8")
    env.close()


def run_random_training():
    """Random-Agent 1000 Episoden pro Seed spielen lassen (Return pro Episode)."""
    rows, curves = [], []
    for seed in SEEDS:
        env = make_env()
        _policy, returns = random_agent.train(env, N_EPISODES, seed)
        env.close()
        curves.append(returns)
        rows += [
            {"seed": seed, "episode": ep, "return": r} for ep, r in enumerate(returns)
        ]
    pd.DataFrame(rows).to_csv(LOGS / "01_baseline_returns.csv", index=False)
    plot_learning_curves(
        {"Random": np.array(curves)},
        "Random-Agent auf Taxi-v4 (Baseline)",
        PLOTS / "01_baseline_random.png",
    )


def run_random_evaluation():
    """evaluate() für den Random-Agenten auf allen vier Umgebungsvarianten."""
    rows = []
    for variant, env_kwargs in VARIANTS.items():
        for seed in SEEDS:
            policy = random_agent.make_random_policy(seed)
            result = evaluate(policy, env_kwargs, n_episodes=N_EPISODES, seed=seed * 10_000)
            rows.append({"variant": variant, "seed": seed, **result})
    df = pd.DataFrame(rows)
    df.to_csv(LOGS / "01_baseline_eval.csv", index=False)
    return df


def run_reward_breakdown():
    """Woher kommt der Return? Zählt die Rewards (−1, −10, +20) des Random-Agenten."""
    counts = {-1: 0, -10: 0, 20: 0}
    env = make_env()
    for seed in SEEDS:
        policy = random_agent.make_random_policy(seed)
        for i in range(N_EPISODES):
            state, _ = env.reset(seed=seed * 10_000 + i)
            terminated = truncated = False
            while not (terminated or truncated):
                state, reward, terminated, truncated, _ = env.step(policy(state))
                counts[int(reward)] += 1
    env.close()
    total = sum(counts.values())
    return {r: (c, c / total) for r, c in counts.items()}


def write_summary(df, breakdown):
    agg = (
        df.groupby("variant", sort=False)[["success_rate", "mean_return", "mean_steps"]]
        .agg(["mean", "std"])
    )
    lines = [
        "# Random-Baseline (automatisch erzeugt von experiments/01_baseline.py)",
        "",
        f"evaluate(): {N_EPISODES} Episoden pro Seed, Seeds {SEEDS}. Angabe: Mittelwert ± Std über Seeds.",
        "",
        "| Variante | Erfolgsrate | Ø Return | Ø Schritte |",
        "|---|---|---|---|",
    ]
    for variant, row in agg.iterrows():
        lines.append(
            f"| {variant} "
            f"| {row[('success_rate', 'mean')]:.3f} ± {row[('success_rate', 'std')]:.3f} "
            f"| {row[('mean_return', 'mean')]:.1f} ± {row[('mean_return', 'std')]:.1f} "
            f"| {row[('mean_steps', 'mean')]:.1f} ± {row[('mean_steps', 'std')]:.1f} |"
        )
    lines += [
        "",
        "## Herkunft der Rewards (Standard-Umgebung, alle Schritte aller Episoden)",
        "",
        "| Reward | Anzahl | Anteil |",
        "|---|---|---|",
    ]
    for r, (c, share) in breakdown.items():
        lines.append(f"| {r} | {c} | {share:.3%} |")
    (LOGS / "01_baseline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    write_mdp_facts()
    write_state_examples()
    run_random_training()
    df = run_random_evaluation()
    breakdown = run_reward_breakdown()
    write_summary(df, breakdown)


if __name__ == "__main__":
    main()
