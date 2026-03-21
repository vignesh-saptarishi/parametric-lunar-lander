from collections import deque
"""Lunar Lander Gymnasium wrappers.

This module contains wrappers that transform the ParameterizedLunarLander
observation space:

  - RaycastWrapper: appends terrain ray distances to observation
  - PhysicsBlindWrapper: removes physics params (dims 8-14) from obs
  - DomainRandomizationWrapper: samples new physics config each reset
  - make_lunar_lander_env(): factory wiring the correct wrapper stack per variant

See lunar-lander-testbed.md Section 4 for terrain sensing design and
Section 8 for the full wrapper architecture.
"""

import numpy as np
import gymnasium
from gymnasium import spaces
from gymnasium.wrappers import AddRenderObservation, GrayscaleObservation, ResizeObservation

from parametric_lunar_lander.raycasting import compute_terrain_rays
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig
from parametric_lunar_lander.sampling_profiles import SamplingProfile


# Default sensing range in Box2D world units. VIEWPORT_H / SCALE ~ 13.33.
DEFAULT_MAX_RANGE_WORLD = 13.33


class RaycastWrapper(gymnasium.ObservationWrapper):
    """Append terrain ray distances to the observation vector.

    Casts a fan of downward-pointing rays from the lander and intersects
    them with the terrain surface. Each ray returns a normalized distance
    in [0, 1]: 0 = ground contact, 1 = nothing within sensing range.

    Reads lander position and angle directly from the unwrapped env
    (Box2D world coordinates) and terrain segments from
    env.unwrapped.terrain_segments. This avoids denormalization errors.

    The ray parameters (n_rays, arc, range, frame) are set at wrapper
    construction and stay fixed for the env's lifetime. These are
    training-time hyperparameters — change them by wrapping differently,
    not by re-collecting data.

    Args:
        env: A ParameterizedLunarLander (or wrapped version of one).
        n_rays: Number of rays in the downward fan (default 7).
        arc_degrees: Total angular spread of the fan (default 120 deg).
        max_range: Sensing distance in world units (default 13.33 ~ viewport height).
        frame: "ego" (rays rotate with lander) or "world" (fixed downward).
    """

    def __init__(
        self,
        env: gymnasium.Env,
        n_rays: int = 7,
        arc_degrees: float = 120.0,
        max_range: float = DEFAULT_MAX_RANGE_WORLD,
        frame: str = "ego",
    ):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Box), (
            f"RaycastWrapper expects Box obs space, got {type(env.observation_space)}"
        )
        assert frame in ("ego", "world"), f"frame must be 'ego' or 'world', got '{frame}'"

        self.n_rays = n_rays
        self.arc_degrees = arc_degrees
        self.max_range = max_range
        self.frame = frame

        # Extend observation space: original dims + n_rays
        orig_low = env.observation_space.low
        orig_high = env.observation_space.high
        ray_low = np.zeros(n_rays, dtype=np.float32)
        ray_high = np.ones(n_rays, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.concatenate([orig_low, ray_low]),
            high=np.concatenate([orig_high, ray_high]),
            dtype=np.float32,
        )

    def observation(self, obs):
        """Append ray distances to the base observation."""
        # Read lander state directly from Box2D (world coords).
        unwrapped = self.env.unwrapped
        lander = unwrapped.lander

        if lander is None:
            # Before first reset — return max-distance rays
            rays = np.ones(self.n_rays, dtype=np.float32)
        else:
            rays = compute_terrain_rays(
                lander_x=float(lander.position.x),
                lander_y=float(lander.position.y),
                lander_angle=float(lander.angle),
                terrain_segments=unwrapped.terrain_segments,
                n_rays=self.n_rays,
                arc_degrees=self.arc_degrees,
                max_range=self.max_range,
                frame=self.frame,
            )

        return np.concatenate([obs, rays])


class PhysicsLabeledVisualWrapper(gymnasium.ObservationWrapper):
    """Combine a visual (image) observation with physics parameters as Dict obs.

    Takes an env whose observation is a grayscale image (H, W, 1) and augments
    it with the 7 physics parameters read from the underlying
    ParameterizedLunarLander. Returns a Dict observation:
        {"image": (H, W, 1), "physics": (7,)}

    SB3's MultiInputPolicy + CombinedExtractor handles Dict obs natively:
    the image goes through NatureCNN, the physics vector passes through
    unchanged, and both are concatenated before the MLP head.

    This is the visual analogue of the state-vector "labeled" variant, which
    concatenates physics params directly into the 15D state observation.
    The key research question: does the parametric trap from Expt 1 survive
    when physics labels bypass the perception layer entirely?
    """

    # Physics param indices in the raw 15D Lunar Lander observation.
    # dims 8-14: gravity, main_thrust, side_thrust, density, damping,
    #            wind_power, turbulence_power
    PHYSICS_SLICE = slice(8, 15)
    N_PHYSICS = 7

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)

        # The wrapped env must have an image observation space.
        assert isinstance(env.observation_space, spaces.Box), (
            f"PhysicsLabeledVisualWrapper expects Box image obs, "
            f"got {type(env.observation_space)}"
        )
        assert len(env.observation_space.shape) == 3, (
            f"Expected 3D image obs (H, W, C), got shape {env.observation_space.shape}"
        )

        # Reach through wrappers to find the base ParameterizedLunarLander.
        # We need it to read the current physics config each step.
        base = env.unwrapped
        assert hasattr(base, "_physics_config"), (
            "PhysicsLabeledVisualWrapper requires a ParameterizedLunarLander base env"
        )

        # Dict observation space: image + physics vector.
        self.observation_space = spaces.Dict({
            "image": env.observation_space,
            "physics": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.N_PHYSICS,), dtype=np.float32,
            ),
        })

    def observation(self, obs):
        # Read current physics params from the base env's raw state.
        # The base env's _last_obs contains the full 15D state vector,
        # but that's only set after step(). Instead, read from _physics_config
        # which is set at reset() by DomainRandomizationWrapper.
        base = self.env.unwrapped
        raw_state = base._last_obs  # full 15D state from Box2D
        physics = raw_state[self.PHYSICS_SLICE].astype(np.float32)
        return {"image": obs, "physics": physics}


class RewardShapingWrapper(gymnasium.Wrapper):
    """Configurable extra reward shaping on top of the env's built-in reward.

    Two independent shaping terms, either or both can be enabled:

    1. **Time penalty** (time_penalty > 0): A fixed negative reward every step.
       Penalizes slow flight and hovering. The base env has no time cost —
       hovering at medium altitude with small corrections gives ~zero delta
       reward, creating a comfortable local minimum. A time penalty of 0.5
       means every step costs -0.5, so a 600-step hover episode costs -300
       in time penalty alone vs -150 for a 300-step direct descent.

    2. **Angle shaping** (angle_omega > 0): Extra delta-based angle reward
       on top of the base env's -100*|angle| potential. Adds:
           bonus = omega * (|prev_angle| - |current_angle|)
       omega=200 triples the total angle signal (100 base + 200 extra).

    Both read state from the unwrapped env's _last_obs, so they work with
    visual wrappers that replace the observation with pixels.
    """

    def __init__(self, env: gymnasium.Env, time_penalty: float = 0.0,
                 angle_omega: float = 0.0):
        super().__init__(env)
        self.time_penalty = time_penalty
        self.angle_omega = angle_omega
        self._prev_abs_angle = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.angle_omega > 0:
            base = self.env.unwrapped
            self._prev_abs_angle = abs(base._last_obs[4])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Time penalty: constant cost per step.
        if self.time_penalty > 0:
            reward -= self.time_penalty

        # Angle shaping: extra delta-based angle improvement bonus.
        if self.angle_omega > 0:
            base = self.env.unwrapped
            current_abs_angle = abs(base._last_obs[4])
            if self._prev_abs_angle is not None:
                reward += self.angle_omega * (self._prev_abs_angle - current_abs_angle)
            self._prev_abs_angle = current_abs_angle

        return obs, reward, terminated, truncated, info


class KinematicInfoWrapper(gymnasium.Wrapper):
    """Passes kinematic state through the info dict for auxiliary losses.

    Visual agents can't see the state vector, but an aux head needs ground
    truth kinematic targets during training. This wrapper adds
    info["kinematic_state"] = [x, y, vx, vy, angle, angular_vel] each step.

    Must wrap the base env BEFORE visual wrappers (AddRenderObservation etc.)
    so it can read _last_obs. Placed right after DomainRandomizationWrapper
    in the wrapper stack.
    """

    # 6D kinematic state: x, y, vx, vy, angle, angular_vel
    # (skip leg contacts — those are binary, not useful for regression)
    N_KINEMATIC = 6

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        # _last_obs is the full 15D state from Box2D, set every step.
        info["kinematic_state"] = base._last_obs[:self.N_KINEMATIC].copy()
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        info["kinematic_state"] = base._last_obs[:self.N_KINEMATIC].copy()
        return obs, info


class PhysicsBlindWrapper(gymnasium.ObservationWrapper):
    """Remove physics parameters (dims 8-14) from the observation.

    The full Lunar Lander observation is (15,):
      - dims 0-7: kinematic state (x, y, vx, vy, angle, angular_vel, left_leg, right_leg)
      - dims 8-14: physics params (gravity, thrust, density, damping, wind, turbulence)

    This wrapper strips the physics params, leaving only the 8D kinematic
    state. For the "blind" agent variant, this forces the agent to infer
    physics from behavioral cues (how the lander responds to thrust) rather
    than reading the params directly.

    Applied BEFORE RaycastWrapper, so the obs flow is:
      env (15D) -> PhysicsBlind (8D) -> Raycast (8D + n_rays)
    """

    # Number of kinematic dimensions to keep (indices 0-7)
    KINEMATIC_DIMS = 8

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Box), (
            f"PhysicsBlindWrapper expects Box obs, got {type(env.observation_space)}"
        )
        orig_dim = env.observation_space.shape[0]
        assert orig_dim >= 15, (
            f"Expected at least 15-dim obs (full Lunar Lander state), got {orig_dim}"
        )
        self.observation_space = spaces.Box(
            low=env.observation_space.low[:self.KINEMATIC_DIMS],
            high=env.observation_space.high[:self.KINEMATIC_DIMS],
            dtype=env.observation_space.dtype,
        )

    def observation(self, obs):
        return obs[:self.KINEMATIC_DIMS]


class DomainRandomizationWrapper(gymnasium.Wrapper):
    """Sample a new physics configuration on each episode reset.

    On each reset(), this wrapper generates a random LunarLanderPhysicsConfig
    and applies it to the underlying env before delegating to the env's reset
    (which rebuilds the Box2D world with the new physics params).

    This is the core domain randomization mechanism for RL training -- the agent
    faces a different physics regime every episode, forcing it to generalize
    across the parameter space.

    Supports two modes:
      1. Profile-based (preferred): pass a SamplingProfile that defines
         per-parameter ranges and TWR constraints. See sampling_profiles.py.
      2. Legacy twr_range: simple TWR filtering with full parameter ranges.

    Args:
        env: A ParameterizedLunarLander instance (or wrapped version).
        seed: Random seed for reproducible config sampling.
        profile: Optional SamplingProfile controlling parameter ranges.
        twr_range: Optional (min_twr, max_twr) constraint. Cannot be
            used together with profile.
    """

    def __init__(
        self,
        env: gymnasium.Env,
        seed: int = 0,
        profile: SamplingProfile | None = None,
        twr_range: tuple[float, float] | None = None,
    ):
        super().__init__(env)
        if profile is not None and twr_range is not None:
            raise ValueError(
                "Cannot specify both 'profile' and 'twr_range'. "
                "Use profile.twr_range for TWR constraints within a profile."
            )
        self._rng = np.random.default_rng(seed)
        self._profile = profile
        self._twr_range = twr_range

    def reset(self, **kwargs):
        if self._profile is not None:
            # Profile-based sampling — delegates range overrides and TWR
            # constraint to the profile's sample() method.
            new_config = self._profile.sample(rng=self._rng)
        else:
            # Legacy path — uniform from full ranges with optional TWR filter.
            new_config = LunarLanderPhysicsConfig.randomize(
                rng=self._rng, twr_range=self._twr_range,
            )
        # Apply to the underlying env. ParameterizedLunarLander.reset()
        # creates a new Box2D world using self._physics_config, so setting
        # it before reset is sufficient.
        self.env.unwrapped._physics_config = new_config
        return self.env.reset(**kwargs)

    def set_profile(self, profile):
        """Swap the active sampling profile for future resets.

        Called by CurriculumCallback via SubprocVecEnv.env_method() to
        change the physics distribution mid-training. Each subprocess
        independently loads the profile from YAML when given a string name.

        Clears any legacy twr_range, since profile-based and twr_range-based
        sampling are mutually exclusive.

        Args:
            profile: Profile name (string, resolved via SamplingProfile.load())
                or a SamplingProfile object.
        """
        if isinstance(profile, str):
            self._profile = SamplingProfile.load(profile)
        else:
            self._profile = profile
        # Clear legacy twr_range — profile takes over
        self._twr_range = None


def make_lunar_lander_env(
    variant: str,
    seed: int = 0,
    history_k: int = 8,
    n_rays: int = 7,
    arc_degrees: float = 120.0,
    max_range: float = DEFAULT_MAX_RANGE_WORLD,
    ray_frame: str = "ego",
    twr_range: tuple[float, float] | None = None,
    profile: str | SamplingProfile | None = None,
    render_mode: str | None = None,
    frame_size: int = 84,
    angle_shaping_omega: float | None = None,
    time_penalty: float | None = None,
    aux_kinematic: bool = False,
) -> gymnasium.Env:
    """Build a fully wrapped Lunar Lander env for RL training.

    Applies the correct wrapper stack for each agent variant. This is the
    factory function passed to rl_common.training.train() -- it gets called
    once per SubprocVecEnv worker.

    Wrapper order:
      1. DomainRandomizationWrapper -- new physics each reset
      2. PhysicsBlindWrapper (blind/history only) -- strips physics dims
      3. RaycastWrapper -- appends terrain ray distances
      4. HistoryStackWrapper (history only) -- stacks K frames

    Args:
        variant: "labeled", "blind", or "history".
        seed: Random seed for domain randomization and env.
        history_k: Number of obs to stack for 'history' variant.
        n_rays: Number of terrain-sensing rays.
        arc_degrees: Angular spread of the ray fan.
        max_range: Max sensing distance in Box2D world units.
        ray_frame: "ego" (rays rotate with lander) or "world" (fixed).
        twr_range: Optional (min_twr, max_twr) constraint on thrust-to-weight
            ratio for domain randomization. Rejection-samples physics configs
            until TWR falls within this range. Use (3.0, float('inf')) for
            "at least TWR 3" filtering. None = no constraint (full range).
        profile: Optional sampling profile name (string) or SamplingProfile
            object for domain randomization. When set, overrides twr_range.
            String names are resolved via SamplingProfile.load() (builtin
            name or file path). See sampling_profiles.py.

    Returns:
        A wrapped Gymnasium env ready for SB3.
    """
    from parametric_lunar_lander.env import ParameterizedLunarLander

    valid_variants = ("labeled", "blind", "history", "visual", "visual-labeled")
    if variant not in valid_variants:
        raise ValueError(f"variant must be one of {valid_variants}, got '{variant}'")

    # Resolve profile: string name -> SamplingProfile object
    resolved_profile = None
    if profile is not None:
        if isinstance(profile, str):
            resolved_profile = SamplingProfile.load(profile)
        else:
            resolved_profile = profile

    if variant in ("visual", "visual-labeled"):
        # Visual agents see pixel observations, not state vectors.
        # Force render_mode="rgb_array" — the env needs this to produce frames.
        env = ParameterizedLunarLander(render_mode="rgb_array")

        # Domain randomization — new physics each reset (same as other variants).
        if resolved_profile is not None:
            env = DomainRandomizationWrapper(env, seed=seed, profile=resolved_profile)
        else:
            env = DomainRandomizationWrapper(env, seed=seed, twr_range=twr_range)

        # Optional: reward shaping (time penalty and/or angle amplification).
        # Must go BEFORE AddRenderObservation since it reads _last_obs.
        _omega = angle_shaping_omega or 0.0
        _time = time_penalty or 0.0
        if _omega > 0 or _time > 0:
            env = RewardShapingWrapper(env, time_penalty=_time, angle_omega=_omega)

        # Optional: pass kinematic state through info dict for aux losses.
        # Must go BEFORE AddRenderObservation since it reads _last_obs.
        if aux_kinematic:
            env = KinematicInfoWrapper(env)

        # Replace state vector obs with rendered frame.
        # AddRenderObservation calls env.render() each step and returns the
        # (400, 600, 3) uint8 RGB frame as the observation.
        env = AddRenderObservation(env, render_only=True)

        # Resize RGB frame: (400, 600, 3) -> (frame_size, frame_size, 3).
        # Must resize BEFORE grayscale — cv2.resize drops the trailing channel
        # dim when channels=1, producing (N,N) instead of (N,N,1).
        env = ResizeObservation(env, shape=(frame_size, frame_size))

        # Grayscale: (84, 84, 3) -> (84, 84, 1).
        # keep_dim=True preserves the channel dimension for SB3 image detection.
        env = GrayscaleObservation(env, keep_dim=True)

        # Visual-labeled: wrap image obs with physics params as Dict obs.
        # Must come AFTER grayscale (image is final) but BEFORE TimeLimit.
        # Produces {"image": (84, 84, 1), "physics": (7,)} for MultiInputPolicy.
        if variant == "visual-labeled":
            env = PhysicsLabeledVisualWrapper(env)

        # TimeLimit — same 1000-step limit as other variants.
        env = gymnasium.wrappers.TimeLimit(env, max_episode_steps=1000)

        return env

    # Build base env with default physics (will be overwritten by DomainRandomization)
    env = ParameterizedLunarLander(render_mode=render_mode)

    # 1. Domain randomization -- new physics config every reset.
    #    Profile takes precedence over twr_range if both are given.
    if resolved_profile is not None:
        env = DomainRandomizationWrapper(env, seed=seed, profile=resolved_profile)
    else:
        env = DomainRandomizationWrapper(env, seed=seed, twr_range=twr_range)

    # 2. Physics blinding (blind + history variants)
    #    Removes dims 8-14 (physics params), keeping only kinematic state.
    #    Applied BEFORE raycasting so rays get appended to the blinded obs.
    if variant in ("blind", "history"):
        env = PhysicsBlindWrapper(env)

    # 3. Raycasting -- adds terrain ray distances to obs
    #    Reads lander pose from Box2D directly, so it works regardless of
    #    whether PhysicsBlind has been applied.
    env = RaycastWrapper(
        env,
        n_rays=n_rays,
        arc_degrees=arc_degrees,
        max_range=max_range,
        frame=ray_frame,
    )

    # 4. History stacking (history variant only)
    #    Stacks K frames so the agent can infer physics from trajectory context.
    if variant == "history":
        
        env = HistoryStackWrapper(env, k=history_k)

    # 5. Time limit — matches Gymnasium LunarLander-v3 default (1000 steps).
    #    Without this, untrained agents can float for thousands of steps,
    #    accumulating massive fuel/shaping penalties and eventually drifting
    #    out of bounds. TimeLimit sets truncated=True (not terminated) so
    #    the value bootstrap in PPO/SAC works correctly.
    env = gymnasium.wrappers.TimeLimit(env, max_episode_steps=1000)

    return env


class HistoryStackWrapper(gymnasium.ObservationWrapper):
    """Stack the last K observations into a single flat vector.

    This gives the agent a temporal context window without requiring a
    recurrent architecture. Useful for inferring dynamics from recent
    trajectory — e.g., the generalist-history agent variant uses this
    to detect which physics regime is active from recent state transitions.

    The wrapper maintains a deque of the last K observations. On reset(),
    the deque is filled with K copies of the initial observation (zero-padding
    would introduce a distributional shift that could confuse the policy
    during the first K steps). On step(), the new observation is appended
    and the concatenated stack is returned.

    Args:
        env: A Gymnasium env with a flat Box observation space.
        k: Number of observations to stack. Higher K = more temporal
           context but larger input dimension (K * obs_dim).
    """

    def __init__(self, env: gymnasium.Env, k: int = 8):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Box), (
            f"HistoryStackWrapper requires Box obs space, got {type(env.observation_space)}"
        )
        assert len(env.observation_space.shape) == 1, (
            f"HistoryStackWrapper requires 1D obs, got shape {env.observation_space.shape}"
        )

        self.k = k
        self._obs_dim = env.observation_space.shape[0]

        # Build the stacked observation space by tiling the original bounds K times.
        # This preserves the correct low/high ranges for each dimension in the stack.
        low = np.tile(env.observation_space.low, k)
        high = np.tile(env.observation_space.high, k)
        self.observation_space = spaces.Box(
            low=low, high=high, dtype=env.observation_space.dtype,
        )

        # Internal buffer — filled with initial obs on reset
        self._history: deque = deque(maxlen=k)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Fill the entire history with the initial observation so the agent
        # sees a consistent (if repetitive) input from step 0, rather than
        # zeros that don't correspond to any real state.
        self._history.clear()
        for _ in range(self.k):
            self._history.append(obs)
        return self._stack(), info

    def observation(self, obs):
        """Called by step() via ObservationWrapper machinery."""
        self._history.append(obs)
        return self._stack()

    def _stack(self) -> np.ndarray:
        """Concatenate the history deque into a single flat vector.

        Order: [oldest_obs, ..., newest_obs]. The most recent observation
        occupies the last obs_dim elements of the output.
        """
        return np.concatenate(list(self._history), axis=0)
