"""parametric-lunar-lander — Gymnasium LunarLander with configurable physics.

A parameterized fork of Gymnasium's LunarLander-v3. Seven continuous physics
parameters (gravity, thrust, density, damping, wind, turbulence) can be varied
per episode for domain randomization, curriculum learning, and physics
generalization research.
"""

import gymnasium

gymnasium.register(
    id="ParametricLunarLander-v0",
    entry_point="parametric_lunar_lander.env:ParameterizedLunarLander",
    max_episode_steps=1000,
)
