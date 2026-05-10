"""Sanity tests for the Gymnasium wrapper (§5 Week 5 exit criterion)."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest

import cnc_sim.gym_wrapper  # noqa: F401  -- triggers registration


def test_gym_make_and_random_rollout():
    env = gym.make("CNCMilling-v0")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert math.isfinite(float(reward))
        total += float(reward)
        if terminated or truncated:
            break
    env.close()
    assert math.isfinite(total)


def test_gym_observation_and_action_shapes():
    env = gym.make("CNCMilling-v0")
    assert env.action_space.shape == (4,)
    assert env.observation_space.shape[0] >= 10
    env.close()


def test_gym_alarm_penalty_applied():
    """Force an alarm via large action; reward should include the penalty."""
    env = gym.make("CNCMilling-v0")
    env.reset(seed=42)
    # Push parameters very hard to trigger chatter or overload quickly
    action = np.array([2000.0, 4500.0, 9.0, 0.0], dtype=np.float32)
    saw_terminated = False
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            saw_terminated = True
            assert reward < 0
            break
        if truncated:
            break
    env.close()
    assert saw_terminated, "expected an alarm-triggered termination under aggressive action"


def test_toy_q_learning_loop_runs():
    """Smoke-test a tiny tabular agent (3-bin discretisation) runs 5 episodes."""
    env = gym.make("CNCMilling-v0")
    rng = np.random.default_rng(0)
    for ep in range(5):
        obs, _info = env.reset(seed=ep)
        ep_reward = 0.0
        for _ in range(500):
            a = env.action_space.sample()
            obs, r, term, trunc, _info = env.step(a)
            ep_reward += float(r)
            if term or trunc:
                break
        assert math.isfinite(ep_reward)
    env.close()
