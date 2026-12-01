"""Tests für src/env_utils.py, src/evaluate.py und src/plotting.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.agents import random_agent
from src.env_utils import decode_state, make_env, reachable_states, start_states
from src.evaluate import evaluate
from src.plotting import moving_average, plot_learning_curves

FLAG_COMBOS = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("rainy,fickle", FLAG_COMBOS)
def test_make_env_all_flag_combinations(rainy, fickle):
    env = make_env(rainy=rainy, fickle=fickle)
    assert env.spec.id == "Taxi-v4"
    assert env.observation_space.n == 500
    assert env.action_space.n == 6
    assert env.unwrapped.fickle_passenger == fickle

    state, info = env.reset(seed=0)
    assert 0 <= state < 500
    assert info["action_mask"].shape == (6,)
    state, reward, terminated, truncated, info = env.step(0)
    assert 0 <= state < 500
    assert reward in (-1, -10, 20)
    env.close()


@pytest.mark.parametrize("rainy", [False, True])
def test_transition_probabilities_sum_to_one(rainy):
    P = make_env(rainy=rainy).unwrapped.P
    for s in range(500):
        for a in range(6):
            assert sum(p for p, *_ in P[s][a]) == pytest.approx(1.0)


def test_rainy_move_probabilities():
    """Im Regen: 0.8 gewünschte Richtung, je 0.1 seitlich (Taxi in der Mitte, Fahrt nach Süden)."""
    env = make_env(rainy=True)
    s = env.unwrapped.encode(2, 2, 0, 3)
    probs = sorted(p for p, *_ in env.unwrapped.P[s][0])
    assert probs == pytest.approx([0.1, 0.1, 0.8])


def test_decode_state_matches_formula():
    """s = ((row · 5 + col) · 5 + passenger_loc) · 4 + destination, für alle 500 Zustände."""
    env = make_env()
    for s in range(500):
        row, col, pas, dest = decode_state(env, s)
        assert 0 <= row < 5 and 0 <= col < 5 and 0 <= pas < 5 and 0 <= dest < 4
        assert ((row * 5 + col) * 5 + pas) * 4 + dest == s


def test_decode_state_known_example():
    env = make_env()
    # Taxi (3, 1), Passagier im Taxi (4), Ziel G (1)
    s = ((3 * 5 + 1) * 5 + 4) * 4 + 1
    assert decode_state(env, s) == (3, 1, 4, 1)


def test_decode_state_after_reset_matches_render():
    """Taxi-Position aus decode_state stimmt mit der Hervorhebung im ANSI-Render überein."""
    env = make_env(render_mode="ansi")
    state, _ = env.reset(seed=123)
    row, col, pas, dest = decode_state(env, state)
    assert pas != dest and pas < 4  # Startzustand: Passagier wartet, nicht am Ziel
    lines = env.render().split("\n")
    assert "\x1b[" in lines[1 + row]  # Zeile des Taxis enthält Farbcodes


def test_start_and_reachable_states():
    env = make_env()
    assert len(start_states(env)) == 300  # 25 Positionen × 4 Orte × 3 andere Ziele
    assert len(reachable_states(env)) == 404  # 400 + 4 Zustände direkt nach dem Abliefern


def test_evaluate_with_array_and_function():
    table = np.zeros(500, dtype=int)  # immer «Süd»: liefert nie ab
    res = evaluate(table, n_episodes=5, seed=0)
    assert res["success_rate"] == 0.0
    assert res["mean_steps"] == 200
    assert res["mean_return"] == -200

    res_fn = evaluate(lambda s: 0, n_episodes=5, seed=0)
    assert res_fn["mean_return"] == res["mean_return"]


def test_evaluate_is_reproducible():
    r1 = evaluate(random_agent.make_random_policy(7), n_episodes=20, seed=3)
    r2 = evaluate(random_agent.make_random_policy(7), n_episodes=20, seed=3)
    assert r1 == r2


def test_moving_average_and_plot(tmp_path):
    assert moving_average([1, 2, 3, 4], 2).tolist() == [1.0, 1.5, 2.5, 3.5]
    curves = {"A": np.random.default_rng(0).normal(size=(3, 50))}
    path = plot_learning_curves(curves, "Test", tmp_path / "plot.png", window=10)
    assert path.exists()
