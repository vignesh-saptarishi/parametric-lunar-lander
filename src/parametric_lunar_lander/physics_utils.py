"""Shared physics computation utilities.

Extracted to avoid duplication between wm_primitives._hover() and
wm/physics_tests._compute_hover_actions().

Constants FPS, SCALE, MAIN_ENGINE_Y_LOCATION are duplicated here from env.py
to avoid importing env.py (which imports Box2D at module level). These are
fixed simulation constants that never change.
"""
import numpy as np

# --- Constants duplicated from env.py to avoid Box2D import dependency ---
FPS = 50  # Physics timestep = 1/50 = 0.02 seconds
SCALE = 30.0  # Pixel-to-world coordinate scaling factor
MAIN_ENGINE_Y_LOCATION = 4  # Y offset of main engine nozzle (pixels)


def compute_hover_thrust(physics_config) -> tuple[float, float]:
    """Compute the action value and m_power for hover equilibrium.

    Derives the main engine action needed to exactly counteract gravity,
    based on Box2D engine mechanics (impulse model, throttle mapping).

    Args:
        physics_config: LunarLanderPhysicsConfig with gravity, lander_density,
            main_engine_power fields.

    Returns:
        (action_value, m_power) tuple. action_value is in [0, 1] for use
        as the main thrust action. m_power is the intermediate power level.
    """
    from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig

    dt = 1.0 / FPS
    mass = physics_config.lander_density * LunarLanderPhysicsConfig.BODY_AREA
    impulse_factor = MAIN_ENGINE_Y_LOCATION / SCALE

    # Required m_power for hover: engine_accel = |gravity|
    m_power = abs(physics_config.gravity) * mass * dt / (
        impulse_factor * physics_config.main_engine_power
    )
    m_power = float(np.clip(m_power, 0.5, 1.0))

    # Invert throttle mapping: m_power = (action + 1) * 0.5
    action_value = float(np.clip(2.0 * m_power - 1.0, 0.0, 1.0))

    return action_value, m_power
