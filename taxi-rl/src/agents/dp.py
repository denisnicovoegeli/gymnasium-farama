"""Dynamic Programming: Policy Evaluation, Policy Iteration, Value Iteration.

Modellbasiert (Folie Woche 4 «Model-Based RL»): Wir kennen das Übergangsmodell
P[s][a] = [(prob, next_state, reward, terminated), ...] und rechnen damit direkt,
ohne eine einzige Episode zu spielen.

Konvention für das Episodenende: Führt ein Übergang in einen terminalen Zustand
(terminated=True), dann ist der Wert danach 0. Darum steht in allen Formeln
der Faktor (1 − terminated) vor γ·V(s').
"""

import numpy as np

N_STATES = 500
N_ACTIONS = 6


def q_from_v(P, V, gamma, s):
    """Aktionswerte eines Zustands aus V (ein Schritt vorausschauen).

    Q(s,a) = Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · V(s') ]      (Folie Woche 7 «Bellman equation»)
    """
    q = np.zeros(N_ACTIONS)
    for a in range(N_ACTIONS):
        for prob, s_next, reward, terminated in P[s][a]:
            q[a] += prob * (reward + gamma * V[s_next] * (not terminated))
    return q


def _policy_probs(policy):
    """Policy als Matrix π(a|s) der Form (500, 6).

    Erlaubt: deterministische Policy als Array der Länge 500 (eine Aktion pro Zustand)
    oder stochastische Policy als Matrix (500, 6).
    """
    policy = np.asarray(policy)
    if policy.shape == (N_STATES,):
        probs = np.zeros((N_STATES, N_ACTIONS))
        probs[np.arange(N_STATES), policy.astype(int)] = 1.0
        return probs
    if policy.shape == (N_STATES, N_ACTIONS):
        return policy.astype(float)
    raise ValueError(f"Unerwartete Form der Policy: {policy.shape}")


def policy_evaluation(P, policy, gamma, theta=1e-8, max_iterations=100_000):
    """Berechnet V^π iterativ mit der Bellman-Erwartungsgleichung.

    V_{k+1}(s) = Σ_a π(a|s) · Σ_{s'} P(s'|s,a) · [ R + γ · V_k(s') ]
    (Folie Woche 7 «Bellman equation», Erwartungsgleichung)

    Synchrone Variante: Alle Zustände werden aus dem alten V_k berechnet.
    Abbruch, sobald max_s |V_{k+1}(s) − V_k(s)| < theta.

    Rückgabe: (V, n_iterations, deltas) mit deltas = Verlauf von max|ΔV| pro Sweep.
    """
    probs = _policy_probs(policy)
    V = np.zeros(N_STATES)
    deltas = []
    for _ in range(max_iterations):
        V_new = np.zeros(N_STATES)
        for s in range(N_STATES):
            V_new[s] = probs[s] @ q_from_v(P, V, gamma, s)
        delta = np.max(np.abs(V_new - V))
        deltas.append(delta)
        V = V_new
        if delta < theta:
            break
    return V, len(deltas), deltas


def greedy_policy(P, V, gamma):
    """Greedy Policy bezüglich V: π(s) = argmax_a Q(s,a). Bei Gleichstand die erste Aktion."""
    return np.array([int(np.argmax(q_from_v(P, V, gamma, s))) for s in range(N_STATES)])


def optimal_action_mask(P, V, gamma, tol=1e-6):
    """Alle Aktionen, deren Q(s,a) höchstens tol unter dem Maximum liegt (Form 500×6, bool).

    Oft gibt es mehrere gleich gute Aktionen (erst Nord, dann Ost = erst Ost, dann Nord).
    """
    Q = np.array([q_from_v(P, V, gamma, s) for s in range(N_STATES)])
    return Q >= Q.max(axis=1, keepdims=True) - tol


def policy_iteration(P, gamma, theta=1e-8, max_improvements=1000):
    """Policy Iteration: abwechselnd bewerten und greedy verbessern, bis die Policy stabil ist.

    1. Policy Evaluation:  V^π mit der Bellman-Erwartungsgleichung
    2. Policy Improvement: π'(s) = argmax_a Σ_{s'} P(s'|s,a) · [ R + γ · V^π(s') ]
    (Folie Woche 7 «Bellman equation», Woche 4 «Model-Based RL»)

    Startpolicy: überall Aktion 0 (Süd).
    Stabil heisst: In keinem Zustand ist eine Aktion echt besser als die bisherige.
    Wir prüfen das mit Toleranz, sonst kann die Schleife bei gleich guten Aktionen
    endlos zwischen ihnen hin und her wechseln.

    Rückgabe: (policy, V, info) mit info = {n_iterations, n_eval_sweeps, deltas, history}.
    n_iterations = Anzahl Verbesserungsschritte, deltas = max|ΔV| aller Evaluations-Sweeps.
    """
    policy = np.zeros(N_STATES, dtype=int)
    all_deltas, history = [], []
    for iteration in range(1, max_improvements + 1):
        V, n_sweeps, deltas = policy_evaluation(P, policy, gamma, theta)
        all_deltas += deltas
        n_changed = 0

        stable = True
        for s in range(N_STATES):
            q = q_from_v(P, V, gamma, s)
            best = int(np.argmax(q))
            if q[best] > q[policy[s]] + 1e-9:  # nur wechseln, wenn echt besser
                policy[s] = best
                stable = False
                n_changed += 1
        history.append({"iteration": iteration, "eval_sweeps": n_sweeps, "n_changed": n_changed, "V": V})
        if stable:
            break
    info = {
        "n_iterations": iteration,
        "n_eval_sweeps": len(all_deltas),
        "deltas": all_deltas,
        "history": history,  # pro Verbesserungsschritt: Sweeps, geänderte Zustände, V^π
    }
    return policy, V, info


def value_iteration(P, gamma, theta=1e-8, max_iterations=100_000):
    """Value Iteration mit der Bellman-Optimalitätsgleichung.

    V_{k+1}(s) = max_a Σ_{s'} P(s'|s,a) · [ R + γ · V_k(s') ]
    (Folie Woche 7 «Bellman equation», Optimalitätsgleichung)

    Abbruch, sobald max|ΔV| < theta. Danach greedy Policy aus V*.
    Rückgabe: (policy, V, info) mit info = {n_iterations, deltas}.
    """
    V = np.zeros(N_STATES)
    deltas = []
    for _ in range(max_iterations):
        V_new = np.array([np.max(q_from_v(P, V, gamma, s)) for s in range(N_STATES)])
        delta = np.max(np.abs(V_new - V))
        deltas.append(delta)
        V = V_new
        if delta < theta:
            break
    policy = greedy_policy(P, V, gamma)
    return policy, V, {"n_iterations": len(deltas), "deltas": deltas}


def train(env, n_episodes, seed, gamma=0.99, theta=1e-8):
    """Gemeinsame Agenten-Signatur. DP braucht keine Episoden zum Lernen.

    Wir rechnen die optimale Policy per Value Iteration aus und spielen danach
    n_episodes Episoden greedy, damit die Returns mit den anderen Methoden vergleichbar sind.
    """
    policy, _V, _info = value_iteration(env.unwrapped.P, gamma, theta)
    returns = np.zeros(n_episodes)
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            state, reward, terminated, truncated, _ = env.step(int(policy[state]))
            returns[ep] += reward
    return policy, returns
