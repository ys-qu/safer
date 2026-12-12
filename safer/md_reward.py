"""Reward decomposition for CAT's MetaDrive benchmark (the counterpart of the ValeoAction reward factors).

CAT's reward (``ScenarioEnv.reward_function``) is the progress along the reference lane in metres, except on an
event step, where it is replaced, in this priority, by +10 (arrival), -10 (out of road), -1 (vehicle contact)
or -1 (object contact). The collector stores the five components the reward function itself uses,
``reward_components = (progress, success, out_of_road, crash_vehicle, crash_object)``, and checks the
reconstruction at every step.

The world model's reward-factor head predicts the same five quantities with ``reward_factor_kind="cat"``: a
normalised progress and four event logits. The decomposed reward is the expectation of CAT's rule under the
predicted event probabilities, the events taken as independent given the state; the event logits are trained
with plain (unweighted) cross-entropy so that the probabilities stay calibrated.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

COMPONENTS = ("progress", "success", "out_of_road", "crash_vehicle", "crash_object")
# CAT's reward constants (ScenarioEnv defaults, not overridden in cat_RLtrain.py)
SUCCESS_REWARD = 10.0
OUT_OF_ROAD_PENALTY = 10.0
CRASH_VEHICLE_PENALTY = 1.0
CRASH_OBJECT_PENALTY = 1.0
PROGRESS_SCALE = 2.0      # metres per 0.1 s step; ~20 m/s, so normalised progress lies in about [0, 1]


def expected_reward(raw: torch.Tensor) -> torch.Tensor:
    """Expected CAT reward (...,) from the head's raw outputs (..., 5): progress / scale and four event logits."""
    progress = raw[..., 0].float() * PROGRESS_SCALE
    p_success, p_out, p_vehicle, p_object = torch.sigmoid(raw[..., 1:5].float()).unbind(-1)
    no_success = 1.0 - p_success
    return (
        p_success * SUCCESS_REWARD
        + no_success * (
            p_out * (-OUT_OF_ROAD_PENALTY)
            + (1.0 - p_out) * (
                p_vehicle * (-CRASH_VEHICLE_PENALTY)
                + (1.0 - p_vehicle) * (p_object * (-CRASH_OBJECT_PENALTY) + (1.0 - p_object) * progress)
            )
        )
    )


def factor_loss(raw: torch.Tensor, components: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Smooth-L1 on the normalised progress plus mean cross-entropy of the four events, over valid steps."""
    valid_f = valid.float()
    denom = valid_f.sum().clamp(min=1.0)
    c = components.float()
    progress_per = F.smooth_l1_loss(raw[..., 0].float(), c[..., 0] / PROGRESS_SCALE, reduction="none")
    event_per = F.binary_cross_entropy_with_logits(
        raw[..., 1:5].float(), (c[..., 1:5] > 0.5).float(), reduction="none"
    ).mean(dim=-1)
    progress_loss = (progress_per * valid_f).sum() / denom
    event_loss = (event_per * valid_f).sum() / denom
    with torch.no_grad():
        progress_mae = ((raw[..., 0].float() * PROGRESS_SCALE - c[..., 0]).abs() * valid_f).sum() / denom
    return {"loss": progress_loss + event_loss, "progress_loss": progress_loss, "event_loss": event_loss,
            "progress_mae": progress_mae}
