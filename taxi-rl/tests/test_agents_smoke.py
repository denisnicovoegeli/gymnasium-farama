"""Smoke-Tests: Jeder Agent läuft mit der gemeinsamen train()-Signatur durch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import dp, random_agent
from src.env_utils import make_env


def test_random_agent_train_signature():
    env = make_env()
    policy, returns = random_agent.train(env, n_episodes=3, seed=0)
    assert returns.shape == (3,)
    assert 0 <= policy(0) < 6
    env.close()


def test_random_agent_is_reproducible():
    _, r1 = random_agent.train(make_env(), n_episodes=3, seed=1)
    _, r2 = random_agent.train(make_env(), n_episodes=3, seed=1)
    assert r1.tolist() == r2.tolist()


def test_dp_train_signature():
    env = make_env()
    policy, returns = dp.train(env, n_episodes=3, seed=0, gamma=0.9)
    assert policy.shape == (500,)
    assert returns.shape == (3,)
    assert (returns > 0).all()  # optimale Policy liefert immer ab, Return positiv
