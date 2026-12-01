"""Experiment 02: Dynamic Programming (Policy Iteration und Value Iteration).

Start (vom Repo-Root aus):  python experiments/02_dp.py

Erzeugt:
- results/logs/02_dp_convergence.csv   Iterationen, Sweeps, Rechenzeit pro Methode, γ und Umgebung
- results/logs/02_dp_deltas.csv        Verlauf von max|ΔV| pro Sweep
- results/logs/02_dp_eval.csv          evaluate() der optimalen Policy (5 Seeds × 1000 Episoden)
- results/logs/02_pi_trace_standard_g099.csv  Verlauf der Policy Iteration (standard, γ = 0.99)
- results/logs/02_dp_summary.md        Zusammenfassung als Markdown
- results/plots/02_dp_convergence_vi.png, 02_dp_convergence_pi.png
- results/plots/02_v_star_heatmap.png, 02_v_star_heatmap_rainy.png
- results/optimal_policy.npy (+ _rainy)    Referenz-Policy (γ = 0.99) für alle späteren Methoden
- results/optimal_actions.npy (+ _rainy)   Alle optimalen Aktionen pro Zustand (500×6, bool)
- results/v_star.npy (+ _rainy)            V* für γ = 0.99
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.dp import optimal_action_mask, policy_evaluation, policy_iteration, value_iteration
from src.env_utils import LOCATION_NAMES, make_env, reachable_states, start_states
from src.evaluate import evaluate

GAMMAS = [0.6, 0.9, 0.99]
REFERENCE_GAMMA = 0.99
THETA = 1e-8
SEEDS = [0, 1, 2, 3, 4]
N_EVAL_EPISODES = 1000
ENVS = {"standard": dict(rainy=False), "rainy": dict(rainy=True)}

RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
PLOTS = RESULTS / "plots"


def solve_all():
    """VI und PI für jede Umgebung und jedes γ. Gibt Lösungen und Logs zurück."""
    solutions, conv_rows, delta_rows = {}, [], []
    for env_name, kwargs in ENVS.items():
        P = make_env(**kwargs).unwrapped.P
        for gamma in GAMMAS:
            for method, solver in [("value_iteration", value_iteration), ("policy_iteration", policy_iteration)]:
                t0 = time.perf_counter()
                policy, V, info = solver(P, gamma, THETA)
                seconds = time.perf_counter() - t0
                solutions[(env_name, method, gamma)] = (policy, V)
                if method == "policy_iteration" and env_name == "standard" and gamma == REFERENCE_GAMMA:
                    write_pi_trace(info["history"], gamma)
                conv_rows.append({
                    "env": env_name, "method": method, "gamma": gamma,
                    "n_iterations": info["n_iterations"],
                    "n_sweeps": info.get("n_eval_sweeps", info["n_iterations"]),
                    "seconds": round(seconds, 3),
                })
                delta_rows += [
                    {"env": env_name, "method": method, "gamma": gamma, "sweep": i + 1, "delta": d}
                    for i, d in enumerate(info["deltas"])
                ]
                print(f"{env_name:8s} {method:16s} γ={gamma}: {conv_rows[-1]}")
    pd.DataFrame(conv_rows).to_csv(LOGS / "02_dp_convergence.csv", index=False)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(LOGS / "02_dp_deltas.csv", index=False)
    return solutions, pd.DataFrame(conv_rows), deltas


def write_pi_trace(history, gamma):
    """Verlauf der Policy Iteration: Wie viele Zustände enden unter π nie?

    Endet eine Episode unter π nie, sammelt der Zustand −1 pro Schritt für immer:
    V^π(s) = −1 / (1 − γ). Diese Zustände zählen wir (Toleranz 1).
    """
    never_ends = -1 / (1 - gamma)
    rows = [{
        "iteration": h["iteration"],
        "eval_sweeps": h["eval_sweeps"],
        "n_states_never_terminating": int(np.sum(h["V"] <= never_ends + 1)),
        "n_changed": h["n_changed"],
    } for h in history]
    pd.DataFrame(rows).to_csv(LOGS / "02_pi_trace_standard_g099.csv", index=False)


def plot_convergence(deltas, method, path):
    """max|ΔV| pro Sweep, logarithmisch. Ein Δ von exakt 0 wird bei 1e-12 gezeichnet."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, env_name in zip(axes, ENVS):
        for gamma in GAMMAS:
            d = deltas[(deltas.env == env_name) & (deltas.method == method) & (deltas.gamma == gamma)]
            ax.semilogy(d.sweep, np.maximum(d.delta, 1e-12), label=f"γ = {gamma} ({len(d)} Sweeps)")
        ax.axhline(THETA, color="grey", ls="--", lw=1, label=f"θ = {THETA:g}")
        ax.set_title(f"{env_name}")
        ax.set_xlabel("Sweep")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("max |ΔV|  (0 dargestellt als 1e-12)")
    title = "Value Iteration" if method == "value_iteration" else "Policy Iteration (alle Evaluations-Sweeps)"
    fig.suptitle(f"Konvergenz {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


ARROWS = {0: (0, 0.3), 1: (0, -0.3), 2: (0.3, 0), 3: (-0.3, 0)}  # Süd, Nord, Ost, West (y nach unten)


def plot_heatmap(env, V, policy, path, env_name, passenger_loc=0, destination=3):
    """V* auf dem 5×5-Gitter für Passagier wartend bei R und im Taxi, Ziel B. Pfeile = optimale Aktion."""
    desc = env.unwrapped.desc
    locs = env.unwrapped.locs
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, pas in zip(axes, [passenger_loc, 4]):
        grid = np.zeros((5, 5))
        acts = np.zeros((5, 5), dtype=int)
        for r in range(5):
            for c in range(5):
                s = env.unwrapped.encode(r, c, pas, destination)
                grid[r, c], acts[r, c] = V[s], policy[s]
        im = ax.imshow(grid, cmap="viridis")
        fig.colorbar(im, ax=ax, shrink=0.8, label="V*(s)")
        for r in range(5):
            for c in range(5):
                ax.text(c, r + 0.3, f"{grid[r, c]:.1f}", ha="center", va="center", fontsize=8, color="white")
                a = acts[r, c]
                if a in ARROWS:
                    dx, dy = ARROWS[a]
                    ax.arrow(c - dx / 2, r - 0.1 - dy / 2, dx, dy, head_width=0.12, color="white")
                else:
                    ax.text(c, r - 0.1, "Abholen" if a == 4 else "Absetzen", ha="center", fontsize=7,
                            color="red", fontweight="bold")
        # Wände: '|' zwischen Spalte c und c+1 steht in desc[1+r, 2c+2]
        for r in range(5):
            for c in range(4):
                if desc[1 + r, 2 * c + 2] == b"|":
                    ax.plot([c + 0.5, c + 0.5], [r - 0.5, r + 0.5], color="red", lw=3)
        for i, (lr, lc) in enumerate(locs):
            ax.text(lc - 0.38, lr - 0.32, LOCATION_NAMES[i], fontsize=9, color="orange", fontweight="bold")
        where = f"wartet bei {LOCATION_NAMES[pas]}" if pas < 4 else "im Taxi"
        ax.set_title(f"Passagier {where}, Ziel {LOCATION_NAMES[destination]}")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("Spalte")
        ax.set_ylabel("Zeile")
    fig.suptitle(f"V* und optimale Policy, γ = {REFERENCE_GAMMA}, {env_name} (rote Linien = Wände)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_policies(solutions):
    rows = []
    for env_name, kwargs in ENVS.items():
        for gamma in GAMMAS:
            policy, _V = solutions[(env_name, "value_iteration", gamma)]
            for seed in SEEDS:
                res = evaluate(policy, kwargs, n_episodes=N_EVAL_EPISODES, seed=seed * 10_000)
                rows.append({"env": env_name, "gamma": gamma, "seed": seed, **res})
    df = pd.DataFrame(rows)
    df.to_csv(LOGS / "02_dp_eval.csv", index=False)
    return df


def compare_and_save(solutions):
    """Vergleiche VI/PI, zähle Gleichstände, speichere Referenz-Policies."""
    rows = []
    for env_name, kwargs in ENVS.items():
        env = make_env(**kwargs)
        P = env.unwrapped.P
        reach = reachable_states(env)
        starts = start_states(env)
        ref_policy, ref_V = solutions[(env_name, "value_iteration", REFERENCE_GAMMA)]
        for gamma in GAMMAS:
            pi_vi, V_vi = solutions[(env_name, "value_iteration", gamma)]
            pi_pi, V_pi = solutions[(env_name, "policy_iteration", gamma)]
            mask = optimal_action_mask(P, V_vi, gamma)
            uniform = np.full((500, 6), 1 / 6)
            V_rand, _, _ = policy_evaluation(P, uniform, gamma, THETA)
            rows.append({
                "env": env_name,
                "gamma": gamma,
                "max_abs_V_diff_vi_pi": float(np.max(np.abs(V_vi[reach] - V_pi[reach]))),
                "same_action_vi_pi": float(np.mean(pi_vi[reach] == pi_pi[reach])),
                "pi_action_optimal": float(np.mean(mask[reach, pi_pi[reach]])),
                "states_with_ties": int(np.sum(mask[reach].sum(axis=1) > 1)),
                "ref_policy_optimal_here": float(np.mean(mask[reach, ref_policy[reach]])),
                "mean_V_star_start": float(np.mean(V_vi[starts])),
                "mean_V_random_start": float(np.mean(V_rand[starts])),
            })
            if gamma == REFERENCE_GAMMA:
                suffix = "" if env_name == "standard" else "_rainy"
                np.save(RESULTS / f"optimal_policy{suffix}.npy", pi_vi)
                np.save(RESULTS / f"optimal_actions{suffix}.npy", mask)
                np.save(RESULTS / f"v_star{suffix}.npy", V_vi)
                plot_heatmap(env, V_vi, pi_vi, PLOTS / f"02_v_star_heatmap{suffix}.png", env_name)
    return pd.DataFrame(rows)


def write_summary(conv, evals, comp):
    lines = [
        "# Dynamic Programming (automatisch erzeugt von experiments/02_dp.py)",
        "",
        f"θ = {THETA:g}. Startpolicy der Policy Iteration: überall «Süd».",
        "",
        "## Konvergenz",
        "",
        "| Umgebung | Methode | γ | Iterationen | Sweeps total | Sekunden |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in conv.iterrows():
        lines.append(f"| {r.env} | {r.method} | {r.gamma} | {r.n_iterations} | {r.n_sweeps} | {r.seconds:.2f} |")

    agg = evals.groupby(["env", "gamma"])[["success_rate", "mean_return", "mean_steps"]].agg(["mean", "std"])
    lines += [
        "",
        f"## Evaluation der greedy Policy aus Value Iteration ({N_EVAL_EPISODES} Episoden × Seeds {SEEDS})",
        "",
        "| Umgebung | γ | Erfolgsrate | Ø Return | Ø Schritte |",
        "|---|---|---|---|---|",
    ]
    for (env_name, gamma), r in agg.iterrows():
        lines.append(
            f"| {env_name} | {gamma} "
            f"| {r[('success_rate', 'mean')]:.3f} ± {r[('success_rate', 'std')]:.3f} "
            f"| {r[('mean_return', 'mean')]:.2f} ± {r[('mean_return', 'std')]:.2f} "
            f"| {r[('mean_steps', 'mean')]:.2f} ± {r[('mean_steps', 'std')]:.2f} |"
        )
    lines += [
        "",
        "## Vergleich VI / PI und Gleichstände (nur 404 erreichbare Zustände)",
        "",
        "| Umgebung | γ | max abs(V_VI − V_PI) | gleiche Aktion VI/PI | PI-Aktion optimal | Zustände mit >1 optimaler Aktion "
        f"| Referenz-Policy (γ={REFERENCE_GAMMA}) hier optimal | Ø V* Start | Ø V^random Start |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in comp.iterrows():
        lines.append(
            f"| {r.env} | {r.gamma} | {r.max_abs_V_diff_vi_pi:.2e} | {r.same_action_vi_pi:.3f} "
            f"| {r.pi_action_optimal:.3f} | {r.states_with_ties} | {r.ref_policy_optimal_here:.3f} "
            f"| {r.mean_V_star_start:.3f} | {r.mean_V_random_start:.3f} |"
        )
    text = "\n".join(lines) + "\n"
    (LOGS / "02_dp_summary.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    solutions, conv, deltas = solve_all()
    plot_convergence(deltas, "value_iteration", PLOTS / "02_dp_convergence_vi.png")
    plot_convergence(deltas, "policy_iteration", PLOTS / "02_dp_convergence_pi.png")
    comp = compare_and_save(solutions)
    evals = evaluate_policies(solutions)
    write_summary(conv, evals, comp)


if __name__ == "__main__":
    main()
