"""Tests für src/agents/dp.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.agents.dp import (
    optimal_action_mask,
    policy_evaluation,
    policy_iteration,
    q_from_v,
    value_iteration,
)
from src.env_utils import make_env, reachable_states

GAMMA = 0.9  # kleiner als 0.99, damit Policy Iteration im Test schnell ist


@pytest.fixture(scope="module", params=[False, True], ids=["standard", "rainy"])
def solved(request):
    env = make_env(rainy=request.param)
    P = env.unwrapped.P
    pi_vi, V_vi, _ = value_iteration(P, GAMMA)
    pi_pi, V_pi, _ = policy_iteration(P, GAMMA)
    return env, P, pi_vi, V_vi, pi_pi, V_pi


def test_vi_and_pi_have_same_values(solved):
    env, _P, _pi_vi, V_vi, _pi_pi, V_pi = solved
    reach = reachable_states(env)
    np.testing.assert_allclose(V_vi[reach], V_pi[reach], atol=1e-6)


def test_vi_and_pi_policies_are_both_optimal(solved):
    """Beide Policies wählen auf allen erreichbaren Zuständen eine optimale Aktion.

    Exakt gleich müssen sie nicht sein: Bei Gleichstand (z.B. Nord-dann-Ost vs.
    Ost-dann-Nord) dürfen sie verschiedene, aber gleich gute Aktionen wählen.
    """
    env, P, pi_vi, V_vi, pi_pi, _V_pi = solved
    reach = reachable_states(env)
    optimal = optimal_action_mask(P, V_vi, GAMMA)
    assert all(optimal[s, pi_vi[s]] for s in reach)
    assert all(optimal[s, pi_pi[s]] for s in reach)


def test_bellman_optimality_holds(solved):
    """V*(s) = max_a Q(s,a) für alle Zustände (Fixpunkt der Optimalitätsgleichung)."""
    _env, P, _pi_vi, V_vi, _pi_pi, _V_pi = solved
    for s in range(500):
        assert V_vi[s] == pytest.approx(np.max(q_from_v(P, V_vi, GAMMA, s)), abs=1e-6)


def test_policy_evaluation_of_optimal_policy_gives_v_star(solved):
    _env, P, pi_vi, V_vi, _pi_pi, _V_pi = solved
    V_eval, _, _ = policy_evaluation(P, pi_vi, GAMMA)
    np.testing.assert_allclose(V_eval, V_vi, atol=1e-6)


def test_known_value_r_to_g():
    """Taxi auf R, Passagier auf R, Ziel G.

    Optimal: Abholen, 8 Felder fahren (2× Süd, 4× Ost, 2× Nord wegen der Wände), Absetzen.
    Das sind 9 Schritte mit −1 und danach +20:
    V = −Σ_{k=0}^{8} γ^k + γ^9 · 20
    """
    env = make_env()
    _pi, V, _ = value_iteration(env.unwrapped.P, GAMMA)
    s = env.unwrapped.encode(0, 0, 0, 1)
    expected = -sum(GAMMA**k for k in range(9)) + GAMMA**9 * 20
    assert V[s] == pytest.approx(expected, abs=1e-6)


def test_random_policy_is_worse_than_optimal():
    env = make_env()
    P = env.unwrapped.P
    _pi, V_star, _ = value_iteration(P, GAMMA)
    uniform = np.full((500, 6), 1 / 6)
    V_rand, _, _ = policy_evaluation(P, uniform, GAMMA)
    reach = reachable_states(env)
    assert np.all(V_rand[reach] <= V_star[reach] + 1e-9)
