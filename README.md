# SAFER

Code for **SAFER: Navigating the Exploration–Exploitation Dilemma in World-Model-Based Planning for Autonomous Driving**

Yansong Qu, Zilin Huang, Zihao Sheng, Sikai Chen, Samuel Labi

[Paper (arXiv:2611.20107)](https://arxiv.org/abs/2611.20107) · [Project page](https://ys-qu.github.io/safer-website) · [Data (Hugging Face)](https://huggingface.co/datasets/ys-qu/safer_dataset) · [Models (Hugging Face)](https://huggingface.co/ys-qu/safer_checkpoints)

![SAFER: (a) staged failures labeled by an expert, (b) chunked latent world model, (c) risk-aware MPPI planning, (d) online refinement from the planner's own driving](assets/framework.png)

A world model lets a driving agent foresee the consequences of its actions, but only within the coverage of its
training data. SAFER widens that coverage in two steps. Offline, partially trained agents and scripted, recoverable
perturbations stage failures in simulation, and an expert annotates every visited state with its action and value.
A chunked latent world model learns from these data, and a sampling-based planner scores candidate maneuvers by their
predicted return minus a bounded collision penalty. Online, the model keeps learning from the planner's own driving.

This repository holds what is needed to collect the data, train the model, adapt it online and evaluate it in closed
loop, on the CARLA Leaderboard routes and on the MetaDrive benchmark of CAT. The CARLA training data and the trained
models are on Hugging Face: [data](https://huggingface.co/datasets/ys-qu/safer_dataset),
[models](https://huggingface.co/ys-qu/safer_checkpoints).

## Closed-loop driving

Real-time excerpts of recorded closed-loop runs of SAFER; the full runs are on the
[project page](https://ys-qu.github.io/safer-website/#videos). Every candidate the planner scores is drawn as the path
it traces, colored by the reward that the world model predicts for each imagined step; the white path is the executed
plan, and the plot below tracks the predicted collision risk and the speed. In CARLA the planner sees only the
bird's-eye view on the right; the camera view is for display.

**CARLA, Town06, route 49:** a left turn at a junction, then the car slows while a pedestrian crosses ahead.

![CARLA, Town06, route 49](assets/carla_town06.gif)

**CARLA, Town02, route 1:** through a junction behind a truck, then a right turn.

![CARLA, Town02, route 1](assets/carla_town02.gif)

**MetaDrive, CAT scenario 416:** the logged traffic, then the same scenario against CAT's adversarial opponent.

![MetaDrive, CAT scenario 416](assets/metadrive_cat416.gif)

## Contents

| path | content |
|---|---|
| `safer/` | world model, risk head and planner; offline training (`train_chunk_bc.py`), online adaptation (`train_online_loop.py`), CARLA evaluation (`eval_carla.py`) |
| `scripts/` | launchers with the paper's settings |
| `config/` | evaluation config, observation config, CARLA suites |
| `mixed_quality_roach/` | CARLA data collection: expert, intermediate policies, action noise, scripted events and pedestrians |
| `coc_labels/` | rule-based scene labels, the auxiliary targets of stage 1 |
| `mixed_quality_md/` | MetaDrive: expert, data collection, training and evaluation on CAT's benchmark |
| `carla_gym/` | Roach's CARLA environment, with the changes listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

## Setup

```bash
conda env create -f environment.yaml
conda activate safer
wandb login                      # training and evaluation log to Weights & Biases (WANDB_MODE=offline to stay local)
```

Two things are not in the repository:

- **CARLA 0.9.15.** Install the [release](https://github.com/carla-simulator/carla/releases/tag/0.9.15) and point
  `CARLA_SH` at its `CarlaUE4.sh` (default `~/CARLA_0.9.15/CarlaUE4.sh`).
- **Roach's PPO expert.** It labels the data and initialises SAFER's observation encoder. Download it from Roach's
  W&B project into `pretrained/roach/`:

  ```bash
  python -c "from pathlib import Path; from mixed_quality_roach.agents.ppo_expert import download_roach_checkpoint as get; print(get('iccv21-roach/trained-models/1929isj0', Path('pretrained/roach'), step=11833344))"
  ```

All launchers read their paths from [`scripts/env.sh`](scripts/env.sh). Export a variable to override its default:

| variable | default | meaning |
|---|---|---|
| `DATA_ROOT` | `data/carla` | the CARLA corpus, one folder per dataset |
| `ROACH_PPO_CKPT` | `pretrained/roach/ckpt/ckpt_11833344.pth` | Roach's expert |
| `CARLA_SH` | `~/CARLA_0.9.15/CarlaUE4.sh` | CARLA server |
| `RUN_DIR` | `runs/safer` | one trained system: `stage1/`, `stage2/`, `online/` |
| `DATASETS` | `expert intermediate` | the datasets to train on, folders under `DATA_ROOT` |

With `DRY=1` the launchers in `scripts/` print their commands instead of running them. The paper's runs used two
GPUs with 24 GB each; the online stage holds about 40 GB of host memory and an evaluation about 30 GB.

## Data

SAFER is trained on 28.5 M transitions recorded in CARLA at 10 Hz, in Town01, Town03, Town04 and Town06. Every state
carries the expert's action and value, whoever drove. The data are on Hugging Face,
[ys-qu/safer_dataset](https://huggingface.co/datasets/ys-qu/safer_dataset), in two parts:

| part | driver | episodes | transitions | download | unpacked |
|---|---|---|---|---|---|
| `expert` | Roach's expert; in 7 % of the steps its action is perturbed by noise or a scripted event | 4,929 | 14.5 M | 21.4 GB | 1.76 TB |
| `intermediate` | 13 checkpoints of one PPO training run, with action noise in 22 % of the steps | 73,645 | 14.0 M | 22.8 GB | 1.71 TB |

```bash
pip install -U huggingface_hub
hf download ys-qu/safer_dataset --repo-type dataset --local-dir safer_dataset
mkdir -p data/carla
for f in safer_dataset/*/*.tar.gz; do tar -xzf "$f" -C data/carla; done
```

This gives `data/carla/expert` and `data/carla/intermediate`, the datasets that the launchers train on by default.
Each of them holds

```
<DATA_ROOT>/<dataset>/
    data/safer_roach_carla_semantic.pt        one row per transition: actions, expert labels, rewards, events
    frames/safer_roach_carla_semantic/        packed bird's-eye-view frames
    .episodes/                                statistics of every episode
    collection_manifest.json, tasks.json
    coc_labels/rule_coc_v11/                  scene labels (coc_labels/)
```

and the [dataset card](https://huggingface.co/datasets/ys-qu/safer_dataset) describes every field.

### Collecting data

To collect a dataset, start the collector with its config. It runs four CARLA servers, restarts after a simulator
crash and continues the dataset until the transition target of the config is reached:

```bash
bash mixed_quality_roach/scripts/collect.sh mixed_quality_roach/configs/lb_ppo_expert_features.yaml
```

The configs in `mixed_quality_roach/configs/` are those of the published data; the header of
[`collect.sh`](mixed_quality_roach/scripts/collect.sh) lists which of them make up each part.
`python -m mixed_quality_roach.merge_parts` joins a dataset that was collected in parts, and
`python -m mixed_quality_roach.validate_dataset <dataset folder>` checks a finished one.
The intermediate checkpoints come from one PPO training run with Roach's settings:

```bash
python -m mixed_quality_roach.train_ppo --config mixed_quality_roach/configs/train_ppo_lb.yaml
```

Stage 1 also needs the scene labels of every dataset. The published data come with them; for a dataset you collect,
[`coc_labels/README.md`](coc_labels/README.md) gives the commands that build them. Train on it by naming its
folder, e.g. `DATASETS="expert intermediate my_dataset" bash scripts/train_offline.sh`.

## Training

```bash
bash scripts/train_offline.sh      # stage 1 (1.0 M steps), then stage 2 (0.5 M steps) -> runs/safer/stage1, stage2
bash scripts/train_online.sh       # online adaptation, 1,000 cycles of 1,000 steps    -> runs/safer/online
```

Stage 1 trains the world model, the action prior and the reward, continuation and value heads, with the scene labels
as an auxiliary task. Stage 2 continues from it and trains the risk head jointly. Online, the planner drives in the
four training towns and the model learns from that driving, mixed half and half with the offline corpus. On the
paper's hardware offline training takes 66 h and online adaptation 41 h. An interrupted run continues when its
command is started again.

Variants used in the paper:

```bash
UPDATE_SCOPE=dynamics_only bash scripts/train_online.sh        # adapt the dynamics only -> runs/safer/online_dynamics_only
```

## Evaluation

```bash
bash scripts/run_eval.sh
```

runs every arm on all 76 routes of the Leaderboard test set (eight CARLA servers) for the seeds 2021, 2022 and 2023,
one W&B run per arm and seed. A planner arm takes about 8 hours per seed.

| arm | controller |
|---|---|
| `bc_prior` | the action prior of the stage-2 model, without planning |
| `mppi_W0` | the planner on the stage-2 model without the risk penalty |
| `mppi_W50` | the planner on the stage-2 model with risk weight 50 |
| `mppi_W50_online_c500`, `mppi_W50_online_c1000` | the planner on the online snapshot after 500 and 1,000 cycles |
| `expert` | Roach's expert |

`ARMS`, `SEEDS`, `RUN_DIR` and `ONLINE_DIR` select what is evaluated, for example

```bash
ARMS=mppi_W50_online_c1000 SEEDS=2021 bash scripts/run_eval.sh
ONLINE_DIR=runs/safer/online_dynamics_only ARMS=mppi_W50_online_c1000 bash scripts/run_eval.sh
```

Results go to `outputs/eval/<run>/`: a summary per arm and seed, its log, and a record of every step with the
planner's predictions and the simulator's events.

The trained models of the paper have the layout of `RUN_DIR`, so they are evaluated the same way:

```bash
hf download ys-qu/safer_checkpoints --local-dir runs/release
RUN_DIR=runs/release/carla ARMS=mppi_W50_online_c1000 bash scripts/run_eval.sh
```

## MetaDrive

The MetaDrive experiments run on CAT's benchmark, which is cloned next to this code.
[`mixed_quality_md/cat_setup/README.md`](mixed_quality_md/cat_setup/README.md) describes the setup. The pipeline
mirrors the CARLA one:

```bash
bash mixed_quality_md/scripts/train_td3_cat.sh         # expert and intermediate policies, with CAT's training
bash mixed_quality_md/scripts/collect_cat_mixed.sh     # about 4 M transitions
python -m mixed_quality_md.fqe_values                  # the expert's value labels
bash mixed_quality_md/scripts/train_wm_md.sh           # offline training, one stage
bash mixed_quality_md/scripts/online_md.sh             # online adaptation
ARM=mppi ONLINE_CKPT=runs/md/online_W50-ev111/online_loop_cycle_1000.pt bash mixed_quality_md/scripts/eval_md.sh
```

The trained MetaDrive model is in the same Hugging Face repository, under `metadrive/`:

```bash
ARM=mppi WM_CKPT=runs/release/metadrive/wm/latest.pt \
  ONLINE_CKPT=runs/release/metadrive/online/online_loop_cycle_1000.pt bash mixed_quality_md/scripts/eval_md.sh
```

## Reproduction notes

- **Seeds.** A seed starts the random streams of the traffic and of the planner, but CARLA's pedestrians are not
  seeded, so two runs with the same seed are not identical. The paper compares systems over the three seeds.
- **Planner compilation.** The planner is compiled with `torch.compile`, so the first decisions of a run are slow.

## Licence

The code written for SAFER is under the MIT licence. The parts taken from Roach (`carla_gym/`, `config/` and the PPO
agent) are under CC BY-NC 4.0, so the repository as a whole may be used for non-commercial purposes only. See
[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The trained models are licensed as their
[repository](https://huggingface.co/ys-qu/safer_checkpoints) states: CC BY-NC 4.0 for CARLA, the Waymo Dataset
License Agreement for Non-Commercial Use for MetaDrive.

## Citation

```bibtex
@article{qu2026safer,
  title   = {{SAFER}: Navigating the Exploration--Exploitation Dilemma in World-Model-Based Planning for Autonomous Driving},
  author  = {Qu, Yansong and Huang, Zilin and Sheng, Zihao and Chen, Sikai and Labi, Samuel},
  journal = {arXiv preprint arXiv:2611.20107},
  year    = {2026}
}
```

## Acknowledgements

SAFER builds on [Roach](https://github.com/zhejz/carla-roach) for the CARLA environment and the expert,
[Dreamer 4 in PyTorch](https://github.com/nicklashansen/dreamer4) for the transformer backbone,
[SimDist](https://sim-dist.github.io) for the chunked world model and its planner, and
[CAT](https://github.com/metadriverse/cat) for the MetaDrive benchmark. We thank their authors for releasing their
code.
