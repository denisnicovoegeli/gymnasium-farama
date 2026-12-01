"""Random-Agent: wählt jede Aktion gleich wahrscheinlich (π(a|s) = 1/6).

Er lernt nichts und dient als untere Messlatte (Baseline) für alle anderen Methoden.
"""

import numpy as np


def make_random_policy(seed, n_actions=6):
    """Gibt eine Policy-Funktion state -> action zurück, die zufällig wählt."""
    rng = np.random.default_rng(seed)
    return lambda state: int(rng.integers(n_actions))


def train(env, n_episodes, seed, **hparams):
    """Gleiche Signatur wie alle Agenten: (Policy, Return pro Episode).

    «Training» heisst hier nur: n_episodes Episoden zufällig spielen und die
    Returns aufzeichnen. Die Policy ändert sich dabei nicht.
    """
    policy = make_random_policy(seed, env.action_space.n)
    returns = np.zeros(n_episodes)
    for ep in range(n_episodes):
        # Erste Episode mit Seed, danach läuft der Zufallsgenerator der Umgebung weiter
        state, _info = env.reset(seed=seed if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            state, reward, terminated, truncated, _info = env.step(policy(state))
            returns[ep] += reward
    return policy, returns
