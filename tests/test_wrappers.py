"""Tests for Lunar Lander RL wrappers."""
import numpy as np
import pytest
import gymnasium
from gymnasium import spaces

from parametric_lunar_lander.env import ParameterizedLunarLander
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig
from parametric_lunar_lander.wrappers import RaycastWrapper


@pytest.fixture
def base_env():
    """Default ParameterizedLunarLander for testing."""
    env = ParameterizedLunarLander()
    yield env
    env.close()


class TestRaycastWrapper:
    """RaycastWrapper appends terrain ray distances to observations."""

    def test_obs_shape_default(self, base_env):
        """Default 7 rays -> obs shape (22,) = 15 base + 7 rays."""
        env = RaycastWrapper(base_env)
        obs, _ = env.reset(seed=42)
        assert obs.shape == (22,)
        env.close()

    def test_obs_shape_custom_rays(self, base_env):
        """Custom ray count changes obs shape."""
        env = RaycastWrapper(base_env, n_rays=11)
        obs, _ = env.reset(seed=42)
        assert obs.shape == (26,)  # 15 + 11
        env.close()

    def test_obs_space_matches(self, base_env):
        """observation_space should match actual obs shape."""
        env = RaycastWrapper(base_env, n_rays=7)
        obs, _ = env.reset(seed=42)
        assert obs in env.observation_space
        env.close()

    def test_base_obs_preserved(self, base_env):
        """First 15 dims should match unwrapped env's obs."""
        base_env.reset(seed=42)
        # Step once to get a non-reset observation
        base_action = np.array([0.0, 0.0], dtype=np.float32)
        base_obs, _, _, _, _ = base_env.step(base_action)

        # Now create wrapped env with same seed
        env2 = ParameterizedLunarLander()
        wrapped = RaycastWrapper(env2, n_rays=7)
        wrapped.reset(seed=42)
        wrapped_obs, _, _, _, _ = wrapped.step(base_action)

        np.testing.assert_array_almost_equal(
            wrapped_obs[:15], base_obs,
            err_msg="Base obs should be preserved in first 15 dims",
        )
        wrapped.close()

    def test_ray_values_in_range(self, base_env):
        """Ray distances should be in [0, 1]."""
        env = RaycastWrapper(base_env, n_rays=7)
        obs, _ = env.reset(seed=42)
        rays = obs[15:]
        assert np.all(rays >= 0.0), f"Rays below 0: {rays}"
        assert np.all(rays <= 1.0), f"Rays above 1: {rays}"
        env.close()

    def test_rays_detect_ground(self, base_env):
        """At least one ray should detect terrain (distance < 1)."""
        env = RaycastWrapper(base_env, n_rays=7)
        obs, _ = env.reset(seed=42)
        rays = obs[15:]
        assert np.any(rays < 1.0), "At least one ray should detect ground"
        env.close()

    def test_rays_change_during_descent(self, base_env):
        """Ray distances should change as lander descends."""
        env = RaycastWrapper(base_env, n_rays=7)
        obs0, _ = env.reset(seed=42)
        # Let lander fall for a few steps
        for _ in range(20):
            obs1, _, terminated, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            if terminated:
                break
        rays0 = obs0[15:]
        rays1 = obs1[15:]
        assert not np.allclose(rays0, rays1), "Rays should change during descent"
        env.close()

    def test_info_preserved(self, base_env):
        """Info dict should still contain physics_config and terrain."""
        env = RaycastWrapper(base_env, n_rays=7)
        _, info = env.reset(seed=42)
        assert "physics_config" in info
        assert "terrain_segments" in info
        env.close()

    def test_ego_vs_world_differ_when_tilted(self):
        """Ego and world frame should give different results when lander is tilted."""
        # Run both for several steps (lander will tilt from random impulse)
        env_ego = RaycastWrapper(ParameterizedLunarLander(), n_rays=7, frame="ego")
        env_world = RaycastWrapper(ParameterizedLunarLander(), n_rays=7, frame="world")

        env_ego.reset(seed=42)
        env_world.reset(seed=42)

        # After several steps, lander should have some tilt
        action = np.array([0.0, 0.0], dtype=np.float32)
        for _ in range(30):
            obs_ego, _, t1, _, _ = env_ego.step(action)
            obs_world, _, t2, _, _ = env_world.step(action)
            if t1 or t2:
                break

        # Get lander angle — if it's non-zero, rays should differ
        angle = obs_ego[4]  # obs[4] = angle
        if abs(angle) > 0.01:
            rays_ego = obs_ego[15:]
            rays_world = obs_world[15:]
            assert not np.allclose(rays_ego, rays_world, atol=0.01), (
                f"Ego and world rays should differ when angle={angle:.3f}"
            )
        env_ego.close()
        env_world.close()
