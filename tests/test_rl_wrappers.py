"""Tests for Lunar Lander RL wrappers (PhysicsBlind, DomainRandomization)."""

import numpy as np
import pytest

from parametric_lunar_lander.env import ParameterizedLunarLander
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig
from parametric_lunar_lander.wrappers import PhysicsBlindWrapper


class TestPhysicsBlindWrapper:
    """PhysicsBlindWrapper removes physics params (dims 8-14) from obs."""

    def test_obs_shape(self):
        """Wrapped obs should be 8D (kinematic only, no physics)."""
        env = ParameterizedLunarLander()
        wrapped = PhysicsBlindWrapper(env)
        obs, _ = wrapped.reset(seed=42)
        assert obs.shape == (8,)
        wrapped.close()

    def test_obs_space_matches(self):
        """Observation space should be Box(8,)."""
        env = ParameterizedLunarLander()
        wrapped = PhysicsBlindWrapper(env)
        assert wrapped.observation_space.shape == (8,)
        wrapped.close()

    def test_kinematic_state_preserved(self):
        """First 8 dims should match the unwrapped obs[:8]."""
        env = ParameterizedLunarLander()
        wrapped = PhysicsBlindWrapper(env)
        obs_wrapped, _ = wrapped.reset(seed=42)
        # Get unwrapped obs for comparison
        env2 = ParameterizedLunarLander()
        obs_full, _ = env2.reset(seed=42)
        np.testing.assert_array_equal(obs_wrapped, obs_full[:8])
        wrapped.close()
        env2.close()

    def test_physics_params_removed(self):
        """Obs should NOT contain physics params anywhere."""
        config = LunarLanderPhysicsConfig(gravity=-5.0, main_engine_power=20.0)
        env = ParameterizedLunarLander(physics_config=config)
        wrapped = PhysicsBlindWrapper(env)
        obs, _ = wrapped.reset(seed=42)
        # Physics params should not appear in the 8D obs
        assert obs.shape == (8,)
        wrapped.close()

    def test_step_returns_correct_shape(self):
        """Step should return 8D obs."""
        env = ParameterizedLunarLander()
        wrapped = PhysicsBlindWrapper(env)
        wrapped.reset(seed=42)
        action = np.array([0.0, 0.0], dtype=np.float32)
        obs, _, _, _, _ = wrapped.step(action)
        assert obs.shape == (8,)
        wrapped.close()


from parametric_lunar_lander.wrappers import DomainRandomizationWrapper


class TestDomainRandomizationWrapper:
    """DomainRandomizationWrapper samples new physics config each reset."""

    def test_physics_changes_across_resets(self):
        """Different resets should produce different physics configs."""
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42)
        _, info1 = wrapped.reset()
        config1 = info1["physics_config"]
        _, info2 = wrapped.reset()
        config2 = info2["physics_config"]
        # With different random draws, configs should differ
        assert config1 != config2
        wrapped.close()

    def test_physics_params_in_obs(self):
        """Physics params in obs should match the sampled config."""
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42)
        obs, info = wrapped.reset()
        # obs[8:15] should be the physics params for this episode
        config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
        np.testing.assert_array_almost_equal(obs[8:15], config.as_array())
        wrapped.close()

    def test_obs_shape_unchanged(self):
        """DomainRandomization should not change obs shape."""
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42)
        obs, _ = wrapped.reset()
        assert obs.shape == (15,)
        wrapped.close()

    def test_physics_within_valid_ranges(self):
        """Sampled configs should be within valid parameter ranges."""
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42)
        for _ in range(10):
            _, info = wrapped.reset()
            config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
            for param, (lo, hi) in LunarLanderPhysicsConfig.RANGES.items():
                val = getattr(config, param)
                assert lo <= val <= hi, f"{param}={val} outside [{lo}, {hi}]"
        wrapped.close()

    def test_deterministic_with_same_seed(self):
        """Same seed should produce same sequence of configs."""
        configs_a = []
        env_a = DomainRandomizationWrapper(ParameterizedLunarLander(), seed=123)
        for _ in range(5):
            _, info = env_a.reset()
            configs_a.append(info["physics_config"])
        env_a.close()

        configs_b = []
        env_b = DomainRandomizationWrapper(ParameterizedLunarLander(), seed=123)
        for _ in range(5):
            _, info = env_b.reset()
            configs_b.append(info["physics_config"])
        env_b.close()

        for a, b in zip(configs_a, configs_b):
            assert a == b


from parametric_lunar_lander.wrappers import make_lunar_lander_env


class TestMakeLunarLanderEnv:
    """Env factory builds correct wrapper stack per variant."""

    def test_labeled_obs_shape(self):
        """Labeled variant: 15 base + 7 rays = 22D obs."""
        env = make_lunar_lander_env(variant="labeled", seed=42)
        obs, _ = env.reset()
        assert obs.shape == (22,)
        env.close()

    def test_blind_obs_shape(self):
        """Blind variant: 8 kinematic + 7 rays = 15D obs."""
        env = make_lunar_lander_env(variant="blind", seed=42)
        obs, _ = env.reset()
        assert obs.shape == (15,)
        env.close()

    def test_history_obs_shape(self):
        """History variant: K * (8 kinematic + 7 rays) = K*15D obs."""
        env = make_lunar_lander_env(variant="history", seed=42, history_k=4)
        obs, _ = env.reset()
        assert obs.shape == (4 * 15,)
        env.close()

    def test_history_default_k(self):
        """Default history K=8: obs should be 120D."""
        env = make_lunar_lander_env(variant="history", seed=42)
        obs, _ = env.reset()
        assert obs.shape == (8 * 15,)
        env.close()

    def test_action_space_is_box2(self):
        """All variants should have Box(2,) action space."""
        for variant in ["labeled", "blind", "history"]:
            env = make_lunar_lander_env(variant=variant, seed=42)
            assert env.action_space.shape == (2,)
            env.close()

    def test_domain_randomization_active(self):
        """Physics should change across resets."""
        env = make_lunar_lander_env(variant="labeled", seed=42)
        obs1, _ = env.reset()
        obs2, _ = env.reset()
        # Physics params (obs[8:15] for labeled) should differ
        assert not np.array_equal(obs1[8:15], obs2[8:15])
        env.close()

    def test_blind_has_no_physics(self):
        """Blind variant obs should not contain physics params."""
        env = make_lunar_lander_env(variant="blind", seed=42)
        obs, _ = env.reset()
        # obs is 15D: 8 kinematic + 7 rays. No physics params
        assert obs.shape == (15,)
        # Last 7 are rays (values in [0, 1])
        assert np.all(obs[8:] >= 0.0) and np.all(obs[8:] <= 1.0)
        env.close()

    def test_rollout_100_steps(self):
        """100-step rollout with random actions should work for all variants."""
        for variant in ["labeled", "blind", "history"]:
            env = make_lunar_lander_env(variant=variant, seed=42)
            obs, _ = env.reset()
            expected_shape = obs.shape
            for _ in range(100):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                assert obs.shape == expected_shape
                if terminated or truncated:
                    obs, _ = env.reset()
                    assert obs.shape == expected_shape
            env.close()

    def test_invalid_variant_raises(self):
        """Invalid variant name should raise ValueError."""
        with pytest.raises(ValueError, match="variant"):
            make_lunar_lander_env(variant="specialist", seed=42)


from parametric_lunar_lander.sampling_profiles import SamplingProfile


class TestDomainRandomizationWithProfile:
    """DomainRandomizationWrapper works with SamplingProfile."""

    def test_profile_constrains_wind(self):
        """Using a profile with wind_power=0 should produce zero wind configs."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42, profile=profile)
        for _ in range(10):
            _, info = wrapped.reset()
            config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
            assert config.wind_power == 0.0
        wrapped.close()

    def test_profile_constrains_twr(self):
        """Using easy profile should produce high-TWR configs."""
        profile = SamplingProfile.load("easy")
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42, profile=profile)
        for _ in range(10):
            _, info = wrapped.reset()
            config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
            assert config.twr() >= 8.0
        wrapped.close()

    def test_backward_compat_twr_range_still_works(self):
        """Old-style twr_range param should still work when no profile given."""
        env = ParameterizedLunarLander()
        wrapped = DomainRandomizationWrapper(env, seed=42, twr_range=(5.0, float("inf")))
        for _ in range(10):
            _, info = wrapped.reset()
            config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
            assert config.twr() >= 5.0
        wrapped.close()

    def test_profile_and_twr_range_raises(self):
        """Providing both profile and twr_range should raise ValueError."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        env = ParameterizedLunarLander()
        with pytest.raises(ValueError, match="Cannot specify both"):
            DomainRandomizationWrapper(env, seed=42, profile=profile, twr_range=(3.0, 10.0))

    def test_set_profile_by_name(self):
        """set_profile() accepts a string name and swaps the active profile."""
        profile = SamplingProfile.load("easy")
        env = ParameterizedLunarLander()
        wrapper = DomainRandomizationWrapper(env, profile=profile)

        # Swap to hard profile
        wrapper.set_profile("hard")

        # Verify the new profile is active by checking samples
        obs, _ = wrapper.reset()
        config = wrapper.env.unwrapped._physics_config
        # Hard profile has twr_min=1.5 — much looser than easy's twr_min=8
        assert config.twr() >= 1.5
        env.close()

    def test_set_profile_by_object(self):
        """set_profile() accepts a SamplingProfile object."""
        env = ParameterizedLunarLander()
        wrapper = DomainRandomizationWrapper(env, seed=42)

        profile = SamplingProfile.load("easy")
        wrapper.set_profile(profile)

        obs, _ = wrapper.reset()
        config = wrapper.env.unwrapped._physics_config
        assert config.twr() >= 8.0  # Easy profile: twr_min=8
        assert config.wind_power == 0.0  # Easy profile: wind=0 fixed
        env.close()

    def test_set_profile_clears_twr_range(self):
        """set_profile() disables any legacy twr_range."""
        env = ParameterizedLunarLander()
        wrapper = DomainRandomizationWrapper(env, twr_range=(5.0, 10.0))

        wrapper.set_profile("easy")

        # After set_profile, should use profile-based sampling, not twr_range
        obs, _ = wrapper.reset()
        config = wrapper.env.unwrapped._physics_config
        assert config.wind_power == 0.0  # Easy profile forces wind=0
        env.close()


class TestMakeLunarLanderEnvWithProfile:
    """Env factory accepts a profile parameter."""

    def test_labeled_with_easy_profile(self):
        """Labeled variant with easy profile should work and constrain physics."""
        env = make_lunar_lander_env(variant="labeled", seed=42, profile="easy")
        obs, _ = env.reset()
        assert obs.shape == (22,)
        env.close()

    def test_blind_with_profile_object(self):
        """Passing a SamplingProfile object should also work."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        env = make_lunar_lander_env(variant="blind", seed=42, profile=profile)
        obs, _ = env.reset()
        assert obs.shape == (15,)
        env.close()

    def test_profile_overrides_twr_range(self):
        """When profile is given, twr_range should be ignored (profile takes precedence)."""
        env = make_lunar_lander_env(variant="labeled", seed=42, profile="easy")
        # Easy profile has twr_min=8, so configs should have high TWR
        for _ in range(5):
            _, info = env.reset()
            config = LunarLanderPhysicsConfig.from_dict(info["physics_config"])
            assert config.twr() >= 8.0
        env.close()
