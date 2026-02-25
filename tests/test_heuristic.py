"""Tests for the heuristic PD controller."""

import numpy as np

from parametric_lunar_lander.env import ParameterizedLunarLander
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig
from parametric_lunar_lander.heuristic import heuristic_policy


class TestHeuristicBasics:
    """Basic contract tests for the heuristic controller."""

    def test_returns_correct_shape(self):
        obs = np.zeros(15, dtype=np.float32)
        action = heuristic_policy(obs)
        assert action.shape == (2,)

    def test_returns_float32(self):
        obs = np.zeros(15, dtype=np.float32)
        action = heuristic_policy(obs)
        assert action.dtype == np.float32

    def test_actions_in_range(self):
        """Actions should be clipped to [-1, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            obs = rng.uniform(-2, 2, size=15).astype(np.float32)
            action = heuristic_policy(obs)
            assert np.all(action >= -1.0) and np.all(action <= 1.0)

    def test_works_with_8d_obs(self):
        """Should work with just the 8D base state too."""
        obs = np.zeros(8, dtype=np.float32)
        action = heuristic_policy(obs)
        assert action.shape == (2,)


class TestHeuristicPerformance:
    """Performance tests: heuristic should land with default physics."""

    def test_runs_without_crash(self):
        """Run 200 steps without error."""
        env = ParameterizedLunarLander(render_mode=None)
        obs, _ = env.reset(seed=42)
        for _ in range(200):
            action = heuristic_policy(obs)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                break
        env.close()

    def test_landing_rate_default_physics(self):
        """With default physics, heuristic should land at least 30% of the time."""
        env = ParameterizedLunarLander(
            render_mode=None,
            physics_config=LunarLanderPhysicsConfig(
                wind_power=0.0, turbulence_power=0.0,
            ),
        )
        n_episodes = 20
        landings = 0

        for seed in range(n_episodes):
            obs, _ = env.reset(seed=seed)
            for _ in range(400):
                action = heuristic_policy(obs)
                obs, reward, terminated, _, _ = env.step(action)
                if terminated:
                    if reward >= 100:  # +100 = landed
                        landings += 1
                    break

        env.close()
        rate = landings / n_episodes
        assert rate >= 0.30, f"Landing rate {rate:.0%} < 30%"

    def test_degradation_under_hard_physics(self):
        """With hard physics, heuristic should perform worse (lower reward)."""
        def run_episodes(config, n=10):
            env = ParameterizedLunarLander(render_mode=None, physics_config=config)
            total_reward = 0.0
            for seed in range(n):
                obs, _ = env.reset(seed=seed)
                ep_reward = 0.0
                for _ in range(300):
                    action = heuristic_policy(obs)
                    obs, reward, terminated, _, _ = env.step(action)
                    ep_reward += reward
                    if terminated:
                        break
                total_reward += ep_reward
            env.close()
            return total_reward / n

        default_config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        hard_config = LunarLanderPhysicsConfig(
            gravity=-12.0, main_engine_power=7.0, lander_density=8.0,
            wind_power=0.0, turbulence_power=0.0,
        )

        default_reward = run_episodes(default_config)
        hard_reward = run_episodes(hard_config)

        # Hard physics should produce lower mean reward.
        assert hard_reward < default_reward
