# parametric-lunar-lander

A parameterized fork of Gymnasium's [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) with 7 continuous physics parameters that can be varied per episode. Built for domain randomization, curriculum learning, and physics generalization research.

## What's different from LunarLander-v3

| | LunarLander-v3 | parametric-lunar-lander |
|---|---|---|
| Physics | Fixed constants | 7 configurable parameters per episode |
| Observation | 8D kinematic state | 15D = 8 kinematic + 7 physics params |
| Action space | Discrete(4) or Box(2) | Box(2) only (continuous) |
| Wind | Boolean flag + fixed power | Continuous wind_power (0 = no wind) |
| Randomization | None | YAML sampling profiles, curriculum schedules |
| Wrappers | None | Raycast, physics-blind, domain randomization, history stacking |

## The 7 parameters

| Parameter | Default | Range | What it controls |
|---|---|---|---|
| `gravity` | -10.0 | [-12, -2] | Gravitational acceleration |
| `main_engine_power` | 13.0 | [5, 25] | Main (upward) thrust scaling |
| `side_engine_power` | 0.6 | [0.2, 1.5] | Lateral thrust scaling |
| `lander_density` | 5.0 | [2.5, 10] | Box2D body density (controls mass) |
| `angular_damping` | 0.0 | [0, 5] | Rotational stability |
| `wind_power` | 15.0 | [0, 30] | Horizontal wind force magnitude |
| `turbulence_power` | 1.5 | [0, 5] | Angular torque disturbance |

Default values reproduce standard LunarLander-v3 behavior exactly.

## Install

```bash
pip install -e .
```

## Quick start

```python
from parametric_lunar_lander.env import ParameterizedLunarLander
from parametric_lunar_lander.physics_config import LunarLanderPhysicsConfig

# Default physics (identical to LunarLander-v3)
env = ParameterizedLunarLander()
obs, info = env.reset()
# obs.shape == (15,): 8 kinematic + 7 physics params

# Custom physics: low gravity, no wind, heavy lander
config = LunarLanderPhysicsConfig(gravity=-4.0, wind_power=0.0, lander_density=8.0)
env = ParameterizedLunarLander(physics_config=config)

# Random physics each episode
config = LunarLanderPhysicsConfig.randomize(rng=np.random.default_rng(42))

# Random physics with thrust-to-weight ratio constraint
config = LunarLanderPhysicsConfig.randomize(twr_range=(5.0, float("inf")))
```

Also registered as a Gymnasium environment:

```python
import gymnasium as gym
import parametric_lunar_lander

env = gym.make("ParametricLunarLander-v0")
obs, info = env.reset()
```

## Sampling profiles

YAML files that define sub-regions of the physics space. Scalar values are fixed, `[min, max]` ranges are sampled uniformly, and `twr_min`/`twr_max` constrain the thrust-to-weight ratio via rejection sampling. Omitted parameters use the full range.

```yaml
# profiles/easy.yaml
wind_power: 0.0
turbulence_power: 0.0
angular_damping: [2.0, 5.0]
twr_min: 8.0
```

```python
from parametric_lunar_lander.sampling_profiles import SamplingProfile

profile = SamplingProfile.load("easy")
config = profile.sample(rng=np.random.default_rng(42))
```

Several builtin profiles are included (`gym-default`, `easy`, `medium`, `hard`, `full`, single-axis variants, etc.). See `profiles/` for the full set.

### Curriculum schedules

Step-threshold-based profile progression for curriculum learning:

```python
from parametric_lunar_lander.sampling_profiles import CurriculumSchedule

schedule = CurriculumSchedule.from_string("easy:0,medium:500K,hard:1.5M,full:3M")
profile_name = schedule.get_active_profile(current_step)
```

## Wrappers

```python
from parametric_lunar_lander.wrappers import make_lunar_lander_env

# "labeled": 22D obs = 8 kinematic + 7 physics + 7 terrain rays
env = make_lunar_lander_env(variant="labeled", profile="easy", seed=42)

# "blind": 15D obs = 8 kinematic + 7 terrain rays (no physics params)
env = make_lunar_lander_env(variant="blind", profile="medium", seed=42)

# "history": K stacked blind frames for temporal context
env = make_lunar_lander_env(variant="history", profile="hard", seed=42, history_k=4)
```

All variants include domain randomization (new physics each reset) and terrain raycasting. The factory wires the correct stack:

- **DomainRandomizationWrapper** samples a new `LunarLanderPhysicsConfig` from the active profile on each `reset()`
- **PhysicsBlindWrapper** strips physics params from the observation (for blind/history variants)
- **RaycastWrapper** appends normalized terrain ray distances (7 rays, 120-degree arc, ego frame)
- **HistoryStackWrapper** concatenates the last K observations

## Calibration

Validates that Box2D simulation matches Newtonian predictions for each physics config. Runs canonical test maneuvers (hover, thrust, freefall) and compares against analytical ground truth.

```python
from parametric_lunar_lander.calibration import calibrate

results = calibrate(config)
```

## Heuristic baseline

PD controller that lands using only kinematic state (no physics params). Useful for sanity-checking environments and as a baseline.

```python
from parametric_lunar_lander.heuristic import heuristic_policy

action = heuristic_policy(obs[:8])
```

## Structure

```
src/parametric_lunar_lander/
  env.py                 Core environment (ParameterizedLunarLander)
  physics_config.py      LunarLanderPhysicsConfig dataclass
  wrappers.py            Observation wrappers + factory
  raycasting.py          Terrain ray sensing (pure numpy)
  sampling_profiles.py   YAML profile loader + curriculum
  calibration.py         Physics validation
  heuristic.py           PD controller baseline
  episode_io.py          Episode save/load (.npz format)
  physics_utils.py       Hover thrust computation
  profiles/              18 builtin YAML sampling profiles

tests/                   216 tests
```

## License

MIT
