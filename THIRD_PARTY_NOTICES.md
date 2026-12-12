# Third-party notices

SAFER builds on the projects below. This file says which files come from them, under which licence, and what was
changed. The licence of the repository itself is in [LICENSE](LICENSE).

## Roach (CC BY-NC 4.0)

*End-to-End Urban Driving by Imitating a Reinforcement Learning Coach*, Zhang et al., ICCV 2021.
Source: <https://github.com/zhejz/carla-roach>, commit `00d6f55` (2023-09-23).
Licence: Creative Commons Attribution-NonCommercial 4.0 International, [LICENSES/CC-BY-NC-4.0.txt](LICENSES/CC-BY-NC-4.0.txt).

The following files are taken or adapted from Roach and stay under its licence.

**`carla_gym/`** is Roach's CARLA gym environment. Files not listed here are unchanged.

| file | change |
|---|---|
| `__init__.py` | environments registered with `disable_env_checker=True` (gym 0.26) |
| `carla_multi_agent_env.py` | step timing, ego speed and the number of spawned actors (`spawn_counts`) added to `info`; a helper that moves the spectator |
| `core/obs_manager/birdview/chauffeurnet.py` | optional outputs next to Roach's masks: a per-pixel class map (`label_mask`), dilated walkers, static-obstacle boxes, building and vegetation layers. The pixel-overlap collision flag (`collision_px`), which Roach sets when the enlarged ego box overlaps a walker, is also set when the ego footprint overlaps a vehicle |
| `core/obs_manager/navigation/gnss.py`, `waypoint_plan.py` | array types fixed for current numpy and gym |
| `core/obs_manager/object_finder/ego.py`, `vehicle.py`, `pedestrian.py`, `stop_sign.py`, `traffic_light_new.py` | more fields per object (distances, counts, lane and speed-limit information, stop-sign and traffic-light state and timing) and an optional restriction to the bird's-eye-view window |
| `core/task_actor/common/task_vehicle.py` | reports whether the current route segment is completed |
| `core/task_actor/ego_vehicle/ego_vehicle_handler.py`, `core/task_actor/scenario_actor/scenario_actor_handler.py` | falls back between the blueprint names `vehicle.lincoln.mkz2017` and `vehicle.lincoln.mkz_2017` |
| `core/task_actor/ego_vehicle/reward/valeo_action.py` | the reward is unchanged; its terms, the desired speed and time-to-collision diagnostics are written to `reward_debug` |
| `core/task_actor/ego_vehicle/terminal/valeo_no_det_px.py` | the termination rule is unchanged (for its `collision_px` input see `chauffeurnet.py` above); the reason of a termination is written to `terminal_debug` |
| `core/zombie_vehicle/zombie_vehicle_handler.py` | counts requested and spawned vehicles |
| `core/zombie_walker/zombie_walker_handler.py`, `zombie_walker.py` | the number of spawn batches can be set with `CARLA_ZOMBIE_WALKER_MAX_TRIAL` (default 10, as in Roach); walkers whose controller could not be spawned are removed; controllers start after a simulation tick; walkers that died are skipped instead of crashing the client |
| `envs/suites/leaderboard_env.py` | optional number of background vehicles and walkers per suite |
| `utils/birdview_map.py` | optional building and vegetation layers, `--force_rebuild` |
| `utils/traffic_light.py` | `get_light_state_with_timing` |

**`config/`**. `test_suites/lb_data.yaml` and `train_envs/endless_all.yaml` are unchanged; `train_envs/endless_lb.yaml`
names its `weather_group`. `safer/obs_configs/birdview.yaml` extends Roach's PPO observation config (bounding boxes not
enlarged, more observation modules). `eval_carla.yaml` and `test_suites/lb_ablation.yaml` are written for SAFER in
Roach's format.

**`mixed_quality_roach/agents/rl_birdview/`** is Roach's PPO agent (`agents/rl_birdview/`). `distributions.py`,
`torch_layers.py` and `torch_util.py` are unchanged and `ppo_policy.py` differs by one import. `ppo.py` and
`ppo_buffer.py` keep Roach's update and rollout buffer and run without Roach's Hydra and W&B harness, with local
checkpoints; `wrapper.py` is Roach's `rl_birdview_wrapper.py` for gym 0.26.

**`utils/server_utils.py`** is unchanged.

**`RoachPpoFeatureEncoder`** in `safer/chunk_world_model.py` re-implements Roach's `XtMaCNN` feature extractor, so
that SAFER's observation encoder can start from the weights of Roach's expert.

Roach's trained expert is not part of this repository. The code downloads it from Roach's W&B project; it is
subject to Roach's licence.

## Dreamer 4 in PyTorch (MIT)

Source: <https://github.com/nicklashansen/dreamer4>.
`safer/model.py` (transformer blocks and prediction heads), `safer/wm_dataset.py` and `safer/task_set.py` started
from this implementation.

    Copyright (c) 2026 Nicklas Hansen

## SimDist (MIT)

*Simulation Distillation: Pretraining World Models in Simulation for Rapid Real-World Adaptation*, Levy et al., RSS 2026.
Source: <https://sim-dist.github.io>.
The chunked world model and the planner in `safer/chunk_world_model.py`, `safer/eval_carla.py` and
`safer/train_online_loop.py` follow SimDist's reference implementation.

    Copyright (c) 2026 Jacob Levy

## CAT (MIT)

*CAT: Closed-loop Adversarial Training for Safe End-to-End Driving*, Zhang et al., CoRL 2023.
Source: <https://github.com/metadriverse/cat>, commit `dcd9152` (2023-12-05).
`mixed_quality_md/train_td3.py` contains the training loop of CAT's `cat_RLtrain.py`; the other files of
`mixed_quality_md/` call CAT's environment, adversarial generator and TD3 implementation. CAT itself is not part of
this repository: it is cloned next to the code, and one line of it is patched for current numpy
(`mixed_quality_md/cat_setup/patches/adv_generator_numpy2.patch`, see `mixed_quality_md/cat_setup/README.md`).

    Copyright (c) 2023 MetaDriverse for Autonomy Research

## The MIT licence of the three projects above

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Used but not included

| what | terms |
|---|---|
| [CARLA](https://carla.org) 0.9.15 | code MIT, assets CC BY 4.0. The road-layout rasters in `carla_gym/core/obs_manager/birdview/maps/` are Roach's files, made from CARLA's town maps |
| CAT's modified MetaDrive, its 500 scenarios and the DenseTNT weights | downloaded from CAT's repository. The scenarios come from the Waymo Open Motion Dataset and are subject to the [Waymo Dataset License Agreement](https://waymo.com/open/terms) |
