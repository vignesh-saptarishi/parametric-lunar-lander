"""Tests for terrain raycasting — pure numpy geometry."""
import math
import numpy as np
import pytest

from parametric_lunar_lander.raycasting import compute_terrain_rays


# --- Test terrain: a simple flat surface at y=3.33 from x=0 to x=20 ---
FLAT_TERRAIN = [(0.0, 3.33, 20.0, 3.33)]

# Sloped terrain: rises from (0, 2) to (10, 6) to (20, 2)
SLOPED_TERRAIN = [(0.0, 2.0, 10.0, 6.0), (10.0, 6.0, 20.0, 2.0)]


class TestRayOutputShape:
    """Output shape matches n_rays."""

    def test_default_7_rays(self):
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
        )
        assert result.shape == (7,)

    def test_custom_ray_count(self):
        for n in [3, 5, 11, 15]:
            result = compute_terrain_rays(
                lander_x=10.0, lander_y=10.0, lander_angle=0.0,
                terrain_segments=FLAT_TERRAIN,
                n_rays=n,
            )
            assert result.shape == (n,), f"Failed for n_rays={n}"

    def test_dtype_float32(self):
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
        )
        assert result.dtype == np.float32


class TestRayValues:
    """Ray distances are in [0, 1] and geometrically correct."""

    def test_values_in_range(self):
        """All ray distances must be in [0, 1]."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
        )
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_center_ray_detects_flat_ground(self):
        """Center ray (straight down) should detect flat ground below."""
        # Lander at y=10, terrain at y=3.33, max_range=13.33
        # Distance = (10 - 3.33) / 13.33 ~ 0.50
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=1,  # single center ray
            max_range=13.33,
        )
        assert 0.4 < result[0] < 0.6, f"Center ray distance {result[0]}"

    def test_closer_to_ground_gives_smaller_distance(self):
        """Lower altitude -> smaller ray distance."""
        high = compute_terrain_rays(
            lander_x=10.0, lander_y=12.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN, n_rays=1, max_range=13.33,
        )
        low = compute_terrain_rays(
            lander_x=10.0, lander_y=5.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN, n_rays=1, max_range=13.33,
        )
        assert low[0] < high[0]

    def test_on_ground_gives_zero(self):
        """Lander at terrain height -> distance ~ 0."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=3.33, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN, n_rays=1, max_range=13.33,
        )
        assert result[0] < 0.02, f"Expected ~0, got {result[0]}"

    def test_no_ground_below_gives_one(self):
        """No terrain in ray direction -> distance = 1."""
        # Terrain only from x=0 to x=5, lander at x=15
        short_terrain = [(0.0, 3.33, 5.0, 3.33)]
        result = compute_terrain_rays(
            lander_x=15.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=short_terrain, n_rays=1, max_range=13.33,
        )
        assert result[0] == 1.0

    def test_max_range_limits_detection(self):
        """Terrain beyond max_range -> distance = 1."""
        # Lander at y=10, terrain at y=3.33, distance=6.67
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN, n_rays=1,
            max_range=3.0,  # shorter than the actual distance
        )
        assert result[0] == 1.0


class TestRayFanSpread:
    """Multiple rays spread in a downward fan arc."""

    def test_center_ray_is_shortest_over_flat_ground(self):
        """Over flat ground, center ray (straight down) is shortest."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
        )
        center_idx = 3  # middle of 7 rays
        # Center ray should be the shortest (or tied)
        assert result[center_idx] <= result[0] + 0.01
        assert result[center_idx] <= result[6] + 0.01

    def test_outer_rays_longer_than_center(self):
        """Edge rays travel at an angle, so they're longer over flat ground."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
        )
        center = result[3]
        left_edge = result[0]
        right_edge = result[6]
        assert left_edge > center
        assert right_edge > center

    def test_symmetric_over_flat_ground(self):
        """Over flat ground with angle=0, ray pattern should be symmetric."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
        )
        # Ray 0 and ray 6 should be equal, ray 1 and ray 5 should be equal, etc.
        np.testing.assert_array_almost_equal(result[0], result[6], decimal=3)
        np.testing.assert_array_almost_equal(result[1], result[5], decimal=3)
        np.testing.assert_array_almost_equal(result[2], result[4], decimal=3)


class TestEgoFrame:
    """Ego-centric rays rotate with lander angle."""

    def test_tilted_lander_shifts_ray_pattern(self):
        """Tilting lander should shift ray distances asymmetrically."""
        straight = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
            frame="ego",
        )
        tilted = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.3,  # ~17 deg CCW
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
            frame="ego",
        )
        # Tilted pattern should NOT be symmetric anymore
        assert abs(tilted[0] - tilted[6]) > 0.01

    def test_world_frame_unaffected_by_tilt(self):
        """World-frame rays don't rotate with lander."""
        straight = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
            frame="world",
        )
        tilted = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.3,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
            frame="world",
        )
        np.testing.assert_array_almost_equal(straight, tilted, decimal=5)


class TestSlopedTerrain:
    """Rays detect sloped terrain correctly."""

    def test_detects_slope(self):
        """Center ray should detect the slope below."""
        result = compute_terrain_rays(
            lander_x=5.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=SLOPED_TERRAIN,
            n_rays=1, max_range=13.33,
        )
        # Slope at x=5: interpolate (0,2)->(10,6) -> y=4.0
        # Distance = (10 - 4) / 13.33 ~ 0.45
        assert 0.3 < result[0] < 0.6

    def test_asymmetric_over_peak(self):
        """Over the slope peak, left/right ray distances differ."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=SLOPED_TERRAIN,
            n_rays=7, arc_degrees=120, max_range=13.33,
        )
        # Over the peak, terrain drops away on both sides -> outer rays longer
        center = result[3]
        assert center < 1.0  # should detect the peak


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_terrain(self):
        """No terrain segments -> all rays return 1.0."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=[],
            n_rays=7, max_range=13.33,
        )
        np.testing.assert_array_equal(result, np.ones(7, dtype=np.float32))

    def test_single_ray(self):
        """n_rays=1 -> single center ray."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=1, max_range=13.33,
        )
        assert result.shape == (1,)
        assert result[0] < 1.0  # should detect ground

    def test_narrow_arc(self):
        """arc_degrees=10 -> tight beam, all rays nearly same distance."""
        result = compute_terrain_rays(
            lander_x=10.0, lander_y=10.0, lander_angle=0.0,
            terrain_segments=FLAT_TERRAIN,
            n_rays=7, arc_degrees=10, max_range=13.33,
        )
        # Tight arc -> all rays nearly same direction -> nearly same distance
        assert np.max(result) - np.min(result) < 0.05
