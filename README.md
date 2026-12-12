# SAFER

**SAFER: Navigating the Exploration–Exploitation Dilemma in World-Model-Based Planning for Autonomous Driving**

Yansong Qu, Zilin Huang, Zihao Sheng, Sikai Chen, Samuel Labi

[Paper (arXiv:2611.20107)](https://arxiv.org/abs/2611.20107) · [Project page](https://ys-qu.github.io/safer-website) · [Data (Hugging Face)](https://huggingface.co/datasets/ys-qu/safer_dataset)

![SAFER: (a) staged failures labeled by an expert, (b) chunked latent world model, (c) risk-aware MPPI planning, (d) online refinement from the planner's own driving](assets/framework.png)

A world model lets a driving agent foresee the consequences of its actions, but only within the coverage of its
training data. SAFER widens that coverage in two steps. Offline, partially trained agents and scripted, recoverable
perturbations stage failures in simulation, and an expert annotates every visited state with its action and value.
A chunked latent world model learns from these data, and a sampling-based planner scores candidate maneuvers by their
predicted return minus a bounded collision penalty. Online, the model keeps learning from the planner's own driving.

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

## Data

The CARLA driving data that SAFER is trained on are on Hugging Face:
[ys-qu/safer_dataset](https://huggingface.co/datasets/ys-qu/safer_dataset). 28.5 M transitions in two parts, one
driven by the expert and one by intermediate policies; every state carries the expert's action and value estimate
(44 GB to download, 3.5 TB unpacked). The dataset card describes the download, the layout and every field.

## Code

Coming soon. This repository will hold the code to collect the data, train the model, adapt it online and evaluate it
in closed loop, on the CARLA Leaderboard routes and on the MetaDrive benchmark of CAT, with links to the trained
models.

## Citation

```bibtex
@article{qu2026safer,
  title   = {{SAFER}: Navigating the Exploration--Exploitation Dilemma in
             World-Model-Based Planning for Autonomous Driving},
  author  = {Qu, Yansong and Huang, Zilin and Sheng, Zihao and Chen, Sikai and Labi, Samuel},
  journal = {arXiv preprint arXiv:2611.20107},
  year    = {2026}
}
```
