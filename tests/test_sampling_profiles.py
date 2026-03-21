"""Tests for SamplingProfile YAML loading and sampling."""

import numpy as np
import pytest
import yaml
import tempfile
from pathlib import Path

from parametric_lunar_lander.sampling_profiles import SamplingProfile, CurriculumSchedule
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig


class TestSamplingProfileLoading:
    """Loading profiles from YAML files and by name."""

    def test_load_from_dict_minimal(self):
        """A dict with only wind_power=0 should fix wind, leave rest at full range."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        assert profile.overrides["wind_power"] == 0.0
        # Other params should NOT be in overrides
        assert "gravity" not in profile.overrides

    def test_load_from_dict_with_range(self):
        """A [min, max] list should become a tuple range override."""
        profile = SamplingProfile.from_dict({"gravity": [-8.0, -4.0]})
        assert profile.overrides["gravity"] == (-8.0, -4.0)

    def test_load_from_dict_with_twr(self):
        """twr_min and twr_max should be parsed into twr_range tuple."""
        profile = SamplingProfile.from_dict({"twr_min": 5.0, "twr_max": 15.0})
        assert profile.twr_range == (5.0, 15.0)

    def test_load_from_dict_twr_min_only(self):
        """twr_min alone should give (min, inf) range."""
        profile = SamplingProfile.from_dict({"twr_min": 8.0})
        assert profile.twr_range == (8.0, float("inf"))

    def test_load_from_dict_no_twr(self):
        """Without twr keys, twr_range should be None."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        assert profile.twr_range is None

    def test_load_from_yaml_file(self, tmp_path):
        """Load a profile from a YAML file on disk."""
        yaml_content = "wind_power: 0.0\ntwr_min: 8.0\n"
        path = tmp_path / "test.yaml"
        path.write_text(yaml_content)
        profile = SamplingProfile.load(str(path))
        assert profile.overrides["wind_power"] == 0.0
        assert profile.twr_range == (8.0, float("inf"))

    def test_load_by_name_easy(self):
        """load('easy') should find lunar_lander/profiles/easy.yaml."""
        profile = SamplingProfile.load("easy")
        # Easy profile should have wind_power=0 and twr_min=8
        assert profile.overrides["wind_power"] == 0.0
        assert profile.twr_range[0] == 8.0

    def test_load_nonexistent_raises(self):
        """Loading a name that doesn't match a builtin should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            SamplingProfile.load("nonexistent_profile_xyz")

    def test_invalid_param_name_raises(self):
        """Unknown parameter names in YAML should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown"):
            SamplingProfile.from_dict({"bogus_param": 5.0})

    def test_range_outside_full_range_raises(self):
        """Profile ranges that exceed RANGES should raise ValueError."""
        # gravity range is [-12, -2], so [-15, -1] is out of bounds
        with pytest.raises(ValueError, match="gravity"):
            SamplingProfile.from_dict({"gravity": [-15.0, -1.0]})

    def test_scalar_outside_full_range_raises(self):
        """A fixed scalar outside the valid range should raise ValueError."""
        # wind_power range is [0, 30], so 50 is out of bounds
        with pytest.raises(ValueError, match="wind_power"):
            SamplingProfile.from_dict({"wind_power": 50.0})

    def test_full_profile_has_no_overrides(self):
        """The 'full' profile should have no overrides and no TWR constraint."""
        profile = SamplingProfile.load("full")
        assert len(profile.overrides) == 0
        assert profile.twr_range is None


class TestSamplingProfileSampling:
    """Sampling physics configs from a profile."""

    def test_fixed_scalar_always_produces_exact_value(self):
        """A scalar override should produce that exact value every time."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        rng = np.random.default_rng(42)
        for _ in range(20):
            config = profile.sample(rng=rng)
            assert config.wind_power == 0.0

    def test_range_override_samples_within_range(self):
        """A [min, max] override should produce values within that sub-range."""
        profile = SamplingProfile.from_dict({"gravity": [-6.0, -4.0]})
        rng = np.random.default_rng(42)
        for _ in range(50):
            config = profile.sample(rng=rng)
            assert -6.0 <= config.gravity <= -4.0

    def test_unoverridden_params_use_full_range(self):
        """Params not in the profile should span the full RANGES."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0})
        rng = np.random.default_rng(42)
        gravities = [profile.sample(rng=rng).gravity for _ in range(200)]
        # With 200 samples from [-12, -2], min should be below -10, max above -4
        assert min(gravities) < -10.0
        assert max(gravities) > -4.0

    def test_twr_constraint_respected(self):
        """All sampled configs should have TWR within the profile's range."""
        profile = SamplingProfile.from_dict({"twr_min": 8.0})
        rng = np.random.default_rng(42)
        for _ in range(30):
            config = profile.sample(rng=rng)
            assert config.twr() >= 8.0

    def test_deterministic_with_same_rng(self):
        """Same rng seed should produce identical sample sequences."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0, "twr_min": 5.0})
        configs_a = [profile.sample(rng=np.random.default_rng(99)) for _ in range(1)]
        configs_b = [profile.sample(rng=np.random.default_rng(99)) for _ in range(1)]
        assert configs_a[0].to_dict() == configs_b[0].to_dict()

    def test_sample_returns_valid_config(self):
        """Sampled configs should pass LunarLanderPhysicsConfig validation."""
        profile = SamplingProfile.from_dict({
            "gravity": [-8.0, -4.0],
            "angular_damping": [2.0, 5.0],
            "twr_min": 3.0,
        })
        rng = np.random.default_rng(42)
        for _ in range(20):
            config = profile.sample(rng=rng)
            # If validation fails, __post_init__ raises ValueError
            assert isinstance(config, LunarLanderPhysicsConfig)

    def test_impossible_twr_raises(self):
        """If TWR range is impossible to satisfy, should raise RuntimeError."""
        # twr_min=1000 with max gravity and low thrust — effectively impossible
        profile = SamplingProfile.from_dict({
            "gravity": -12.0,
            "main_engine_power": 5.0,
            "lander_density": 10.0,
            "twr_min": 1000.0,
        })
        rng = np.random.default_rng(42)
        with pytest.raises(RuntimeError, match="Could not find"):
            profile.sample(rng=rng, max_attempts=50)


class TestSamplingProfileDescribe:
    """describe() returns a human-readable summary of the profile."""

    def test_describe_returns_string(self):
        """describe() should return a non-empty string."""
        profile = SamplingProfile.from_dict({"wind_power": 0.0, "twr_min": 8.0})
        desc = profile.describe()
        assert isinstance(desc, str)
        assert "wind_power" in desc

    def test_describe_shows_twr(self):
        """describe() should mention TWR constraint if present."""
        profile = SamplingProfile.from_dict({"twr_min": 5.0})
        assert "TWR" in profile.describe() or "twr" in profile.describe()


class TestBuiltinProfiles:
    """All 7 builtin profiles should load and produce valid configs."""

    BUILTIN_NAMES = ["easy", "medium", "hard", "full",
                     "calm-heavy", "windy-stable", "turbulent",
                     "gym-default",
                     "physics-only-easy", "physics-only-medium",
                     "vehicle-only-easy", "vehicle-only-medium"]

    @pytest.mark.parametrize("name", BUILTIN_NAMES)
    def test_builtin_loads(self, name):
        """Each builtin profile should load without error."""
        profile = SamplingProfile.load(name)
        assert isinstance(profile, SamplingProfile)
        assert profile.name == name

    @pytest.mark.parametrize("name", BUILTIN_NAMES)
    def test_builtin_samples_valid_configs(self, name):
        """Each builtin should produce valid configs (10 samples)."""
        profile = SamplingProfile.load(name)
        rng = np.random.default_rng(42)
        for _ in range(10):
            config = profile.sample(rng=rng)
            assert isinstance(config, LunarLanderPhysicsConfig)

    @pytest.mark.parametrize("name", BUILTIN_NAMES)
    def test_builtin_describe(self, name):
        """Each builtin should produce a non-empty description."""
        profile = SamplingProfile.load(name)
        desc = profile.describe()
        assert len(desc) > 0


class TestCurriculumSchedule:
    """Tests for CurriculumSchedule — step-threshold-based profile progression."""

    def test_from_string_basic(self):
        """Parse a simple schedule string."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500000,hard:1500000")
        assert len(schedule.stages) == 3
        assert schedule.stages[0] == (0, "easy")
        assert schedule.stages[1] == (500_000, "medium")
        assert schedule.stages[2] == (1_500_000, "hard")

    def test_from_string_with_suffixes(self):
        """K and M suffixes for readability."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K,hard:1.5M,full:2.5M")
        assert schedule.stages[1] == (500_000, "medium")
        assert schedule.stages[2] == (1_500_000, "hard")
        assert schedule.stages[3] == (2_500_000, "full")

    def test_get_active_profile_initial(self):
        """Step 0 returns the first profile."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K")
        assert schedule.get_active_profile(0) == "easy"
        assert schedule.get_active_profile(100) == "easy"
        assert schedule.get_active_profile(499_999) == "easy"

    def test_get_active_profile_transitions(self):
        """Transitions happen at exact threshold steps."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K,hard:1M")
        assert schedule.get_active_profile(499_999) == "easy"
        assert schedule.get_active_profile(500_000) == "medium"
        assert schedule.get_active_profile(999_999) == "medium"
        assert schedule.get_active_profile(1_000_000) == "hard"
        assert schedule.get_active_profile(5_000_000) == "hard"

    def test_from_string_validates_ascending_thresholds(self):
        """Thresholds must be strictly ascending."""
        with pytest.raises(ValueError, match="ascending"):
            CurriculumSchedule.from_string("easy:0,medium:500K,hard:200K")

    def test_from_string_validates_first_threshold_zero(self):
        """First threshold must be 0."""
        with pytest.raises(ValueError, match="must start at 0"):
            CurriculumSchedule.from_string("easy:100,medium:500K")

    def test_from_string_validates_profile_names(self):
        """Profile names must be loadable."""
        with pytest.raises(FileNotFoundError):
            CurriculumSchedule.from_string("nonexistent_profile:0,easy:500K")

    def test_from_string_single_stage(self):
        """A single stage is valid (equivalent to --profile)."""
        schedule = CurriculumSchedule.from_string("easy:0")
        assert len(schedule.stages) == 1
        assert schedule.get_active_profile(999_999) == "easy"

    def test_describe(self):
        """Human-readable summary for logging."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K,hard:1.5M")
        desc = schedule.describe()
        assert "easy" in desc
        assert "hard" in desc

    def test_profile_names_property(self):
        """All unique profile names in order."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K,hard:1M,full:2M")
        assert schedule.profile_names == ["easy", "medium", "hard", "full"]

    def test_initial_profile_property(self):
        """The first profile in the schedule."""
        schedule = CurriculumSchedule.from_string("easy:0,medium:500K")
        assert schedule.initial_profile == "easy"


class TestPhysicsOnlyProfiles:
    """Verify physics-only profiles fix vehicle params at gym defaults."""

    GYM_VEHICLE_DEFAULTS = {
        "main_engine_power": 13.0,
        "side_engine_power": 0.6,
        "lander_density": 5.0,
        "angular_damping": 0.0,
    }

    @pytest.mark.parametrize("name", ["physics-only-easy", "physics-only-medium"])
    def test_vehicle_params_fixed_at_defaults(self, name):
        """All vehicle params should be exactly the gym defaults every sample."""
        profile = SamplingProfile.load(name)
        rng = np.random.default_rng(42)
        for _ in range(30):
            config = profile.sample(rng=rng)
            for param, default_val in self.GYM_VEHICLE_DEFAULTS.items():
                assert getattr(config, param) == default_val, (
                    f"{name}: {param} should be {default_val}, got {getattr(config, param)}"
                )

    def test_physics_only_easy_no_wind(self):
        """Easy physics-only should have no wind or turbulence."""
        profile = SamplingProfile.load("physics-only-easy")
        rng = np.random.default_rng(42)
        for _ in range(30):
            config = profile.sample(rng=rng)
            assert config.wind_power == 0.0
            assert config.turbulence_power == 0.0

    def test_physics_only_easy_gravity_varies(self):
        """Easy physics-only should have varying gravity."""
        profile = SamplingProfile.load("physics-only-easy")
        rng = np.random.default_rng(42)
        gravities = [profile.sample(rng=rng).gravity for _ in range(100)]
        assert min(gravities) < max(gravities), "Gravity should vary"

    def test_physics_only_medium_wind_varies(self):
        """Medium physics-only should have varying wind."""
        profile = SamplingProfile.load("physics-only-medium")
        rng = np.random.default_rng(42)
        winds = [profile.sample(rng=rng).wind_power for _ in range(100)]
        assert max(winds) > 0.0, "Wind should sometimes be nonzero"


class TestVehicleOnlyProfiles:
    """Verify vehicle-only profiles fix physics params at gym defaults."""

    GYM_PHYSICS_DEFAULTS = {
        "gravity": -10.0,
        "wind_power": 0.0,
        "turbulence_power": 0.0,
    }

    @pytest.mark.parametrize("name", ["vehicle-only-easy", "vehicle-only-medium"])
    def test_physics_params_fixed_at_defaults(self, name):
        """All physics params should be exactly the gym defaults every sample."""
        profile = SamplingProfile.load(name)
        rng = np.random.default_rng(42)
        for _ in range(30):
            config = profile.sample(rng=rng)
            for param, default_val in self.GYM_PHYSICS_DEFAULTS.items():
                assert getattr(config, param) == default_val, (
                    f"{name}: {param} should be {default_val}, got {getattr(config, param)}"
                )

    def test_vehicle_only_easy_high_damping(self):
        """Easy vehicle-only should have angular_damping in [2, 5]."""
        profile = SamplingProfile.load("vehicle-only-easy")
        rng = np.random.default_rng(42)
        for _ in range(30):
            config = profile.sample(rng=rng)
            assert 2.0 <= config.angular_damping <= 5.0

    def test_vehicle_only_medium_wider_damping(self):
        """Medium vehicle-only should allow lower angular_damping (0-3)."""
        profile = SamplingProfile.load("vehicle-only-medium")
        rng = np.random.default_rng(42)
        dampings = [profile.sample(rng=rng).angular_damping for _ in range(100)]
        assert min(dampings) < 1.0, "Should include low damping values"

    def test_vehicle_params_vary(self):
        """Vehicle params (engine power, density) should vary across samples."""
        profile = SamplingProfile.load("vehicle-only-easy")
        rng = np.random.default_rng(42)
        powers = [profile.sample(rng=rng).main_engine_power for _ in range(100)]
        assert min(powers) < max(powers), "main_engine_power should vary"
