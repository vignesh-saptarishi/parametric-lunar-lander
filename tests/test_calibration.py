"""Tests for the calibration system.

Validates that calibration maneuvers produce measurements matching
analytical Newtonian predictions within tolerance. Also tests caching
behavior and various physics configs.
"""

import pytest

from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig
from parametric_lunar_lander.calibration import (
    calibrate,
    calibrate_free_fall,
    calibrate_full_thrust,
    calibrate_side_thrust,
    calibrate_angular_decay,
    calibrate_hover,
    get_or_calibrate,
    clear_cache,
)
from parametric_lunar_lander.heuristic import heuristic_policy


class TestFreeFall:
    """Free fall maneuver: validates gravity is applied correctly."""

    def test_default_config_passes(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate_free_fall(config)
        assert result.passed, f"Free fall failed: {result.notes}"

    def test_weak_gravity_falls_slower(self):
        """Weaker gravity -> smaller velocity change."""
        weak = LunarLanderPhysicsConfig(gravity=-3.0, wind_power=0.0, turbulence_power=0.0)
        strong = LunarLanderPhysicsConfig(gravity=-10.0, wind_power=0.0, turbulence_power=0.0)
        r_weak = calibrate_free_fall(weak)
        r_strong = calibrate_free_fall(strong)
        # Weaker gravity -> smaller |delta_vy| (less velocity gained from gravity).
        assert abs(r_weak.measured["delta_vy"]) < abs(r_strong.measured["delta_vy"])

    def test_strong_gravity_passes(self):
        config = LunarLanderPhysicsConfig(gravity=-12.0, wind_power=0.0, turbulence_power=0.0)
        result = calibrate_free_fall(config)
        assert result.passed, f"Free fall failed at g=-12: {result.notes}"


class TestFullThrust:
    """Full thrust maneuver: validates main engine power and mass interaction."""

    def test_default_config_passes(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate_full_thrust(config)
        assert result.passed, f"Full thrust failed: {result.notes}"

    def test_stronger_thrust_higher_twr(self):
        """More engine power -> higher thrust-to-weight ratio."""
        weak = LunarLanderPhysicsConfig(main_engine_power=7.0, wind_power=0.0, turbulence_power=0.0)
        strong = LunarLanderPhysicsConfig(main_engine_power=22.0, wind_power=0.0, turbulence_power=0.0)
        r_weak = calibrate_full_thrust(weak)
        r_strong = calibrate_full_thrust(strong)
        assert r_strong.measured["twr"] > r_weak.measured["twr"]

    def test_heavier_lander_lower_twr(self):
        """Heavier lander (higher density) -> lower thrust-to-weight."""
        light = LunarLanderPhysicsConfig(lander_density=3.0, wind_power=0.0, turbulence_power=0.0)
        heavy = LunarLanderPhysicsConfig(lander_density=9.0, wind_power=0.0, turbulence_power=0.0)
        r_light = calibrate_full_thrust(light)
        r_heavy = calibrate_full_thrust(heavy)
        assert r_light.measured["twr"] > r_heavy.measured["twr"]


class TestSideThrust:
    """Side thrust maneuver: validates side engine power."""

    def test_default_config_passes(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate_side_thrust(config)
        assert result.passed, f"Side thrust failed: {result.notes}"

    def test_stronger_side_more_lateral(self):
        """Stronger side engine -> more lateral acceleration."""
        weak = LunarLanderPhysicsConfig(side_engine_power=0.3, wind_power=0.0, turbulence_power=0.0)
        strong = LunarLanderPhysicsConfig(side_engine_power=1.2, wind_power=0.0, turbulence_power=0.0)
        r_weak = calibrate_side_thrust(weak)
        r_strong = calibrate_side_thrust(strong)
        assert abs(r_strong.measured["a_lateral"]) > abs(r_weak.measured["a_lateral"])


class TestAngularDecay:
    """Angular decay maneuver: validates angular damping."""

    def test_zero_damping_constant_velocity(self):
        """With damping=0, angular velocity should stay approximately constant."""
        config = LunarLanderPhysicsConfig(angular_damping=0.0, wind_power=0.0, turbulence_power=0.0)
        result = calibrate_angular_decay(config)
        assert result.passed, f"Angular decay failed: {result.notes}"
        # Decay ratio should be ~1.0 (no decay). Allow leg torque offset.
        assert result.measured["decay_ratio"] > 0.90

    def test_high_damping_decays(self):
        """With damping=3, angular velocity should decay significantly."""
        config = LunarLanderPhysicsConfig(angular_damping=3.0, wind_power=0.0, turbulence_power=0.0)
        result = calibrate_angular_decay(config)
        assert result.passed, f"Angular decay failed: {result.notes}"
        # With damping=3, after 10 steps: factor = (1/1.06)^10 ≈ 0.558
        assert result.measured["decay_ratio"] < 0.70

    def test_more_damping_faster_decay(self):
        """Higher damping -> faster angular velocity decay."""
        low = LunarLanderPhysicsConfig(angular_damping=1.0, wind_power=0.0, turbulence_power=0.0)
        high = LunarLanderPhysicsConfig(angular_damping=4.0, wind_power=0.0, turbulence_power=0.0)
        r_low = calibrate_angular_decay(low)
        r_high = calibrate_angular_decay(high)
        assert r_high.measured["decay_ratio"] < r_low.measured["decay_ratio"]


class TestHover:
    """Hover maneuver: behavioral test with heuristic controller."""

    def test_default_config_survives_some_steps(self):
        """Heuristic should survive at least 50 steps with default physics."""
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate_hover(config, heuristic_policy)
        # The heuristic may land (terminate with +100) within 200 steps,
        # which is a successful outcome. We just check it runs enough steps
        # to be informative.
        assert result.measured["steps_survived"] > 50

    def test_hover_uses_fuel(self):
        """Hover should consume some fuel."""
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate_hover(config, heuristic_policy)
        assert result.measured["fuel_used"] > 0


class TestFullCalibration:
    """Integration tests for the full calibrate() function."""

    def test_default_config_all_pass(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate(config, heuristic_fn=heuristic_policy)
        assert result.all_passed, result.summary()
        assert len(result.maneuvers) == 5  # all 5 maneuvers

    def test_without_heuristic_skips_hover(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        result = calibrate(config)
        assert len(result.maneuvers) == 4  # no hover
        assert "hover" not in result.maneuvers

    def test_summary_returns_string(self):
        config = LunarLanderPhysicsConfig()
        result = calibrate(config)
        s = result.summary()
        assert isinstance(s, str)
        assert "free_fall" in s

    def test_to_dict_roundtrip(self):
        config = LunarLanderPhysicsConfig()
        result = calibrate(config)
        d = result.to_dict()
        assert "config_hash" in d
        assert "maneuvers" in d
        assert d["all_passed"] == result.all_passed


class TestCaching:
    """Tests for calibration result caching."""

    def setup_method(self):
        clear_cache()

    def test_same_config_cached(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        r1 = get_or_calibrate(config)
        r2 = get_or_calibrate(config)
        assert r1 is r2

    def test_different_config_not_cached(self):
        c1 = LunarLanderPhysicsConfig(gravity=-5.0, wind_power=0.0, turbulence_power=0.0)
        c2 = LunarLanderPhysicsConfig(gravity=-8.0, wind_power=0.0, turbulence_power=0.0)
        r1 = get_or_calibrate(c1)
        r2 = get_or_calibrate(c2)
        assert r1 is not r2

    def test_clear_cache_works(self):
        config = LunarLanderPhysicsConfig(wind_power=0.0, turbulence_power=0.0)
        r1 = get_or_calibrate(config)
        clear_cache()
        r2 = get_or_calibrate(config)
        assert r1 is not r2


class TestVariousConfigs:
    """Calibration passes for a variety of physics configs."""

    @pytest.mark.parametrize("gravity", [-3.0, -6.0, -10.0, -12.0])
    def test_gravity_range(self, gravity):
        config = LunarLanderPhysicsConfig(gravity=gravity, wind_power=0.0, turbulence_power=0.0)
        result = calibrate(config)
        assert result.all_passed, result.summary()

    @pytest.mark.parametrize("mep", [6.0, 13.0, 22.0])
    def test_thrust_range(self, mep):
        config = LunarLanderPhysicsConfig(main_engine_power=mep, wind_power=0.0, turbulence_power=0.0)
        result = calibrate(config)
        assert result.all_passed, result.summary()

    @pytest.mark.parametrize("density", [3.0, 5.0, 9.0])
    def test_density_range(self, density):
        config = LunarLanderPhysicsConfig(lander_density=density, wind_power=0.0, turbulence_power=0.0)
        result = calibrate(config)
        assert result.all_passed, result.summary()
