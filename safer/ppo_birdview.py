"""Lossless palette packing for ROACH PPO birdview masks."""

from __future__ import annotations

import torch


PPO_BIRDVIEW_CHANNELS = 15
PPO_BIRDVIEW_PACKED_CHANNELS = 3
PPO_BIRDVIEW_BITPACK_ENCODING = "roach_palette_bitpack_v1"

_BINARY_CHANNELS = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10)
_BINARY_OFFSETS = (0, 1, 4, 5, 6, 7, 8, 9, 10, 11)
_TRAFFIC_CHANNELS = (11, 12, 13, 14)
_TRAFFIC_OFFSETS = (12, 14, 16, 18)


def is_packed_ppo_birdview(masks: torch.Tensor) -> bool:
    return masks.ndim >= 3 and int(masks.shape[-3]) == PPO_BIRDVIEW_PACKED_CHANNELS


def pack_ppo_birdview(masks: torch.Tensor) -> torch.Tensor:
    """Pack the exact 15-channel ROACH palette into three uint8 planes."""
    if masks.ndim < 3 or int(masks.shape[-3]) != PPO_BIRDVIEW_CHANNELS:
        raise ValueError(
            "PPO birdview must end in (15,H,W), got "
            f"{tuple(masks.shape)}"
        )
    masks = masks.to(dtype=torch.uint8).contiguous()
    bits_shape = (*masks.shape[:-3], *masks.shape[-2:])
    bitfield = torch.zeros(bits_shape, dtype=torch.int32, device=masks.device)

    for channel, offset in zip(_BINARY_CHANNELS, _BINARY_OFFSETS):
        values = masks[..., channel, :, :]
        if bool(((values != 0) & (values != 255)).any()):
            raise ValueError(
                f"ROACH PPO birdview channel {channel} expects values 0/255, "
                f"got {torch.unique(values).cpu().tolist()}"
            )
        bitfield |= (values != 0).to(torch.int32) << offset

    lane = masks[..., 2, :, :]
    if bool(((lane != 0) & (lane != 120) & (lane != 255)).any()):
        raise ValueError(
            "ROACH PPO lane channel expects values 0/120/255, got "
            f"{torch.unique(lane).cpu().tolist()}"
        )
    lane_code = torch.where(lane == 120, 1, torch.where(lane == 255, 2, 0))
    bitfield |= lane_code.to(torch.int32) << 2

    for channel, offset in zip(_TRAFFIC_CHANNELS, _TRAFFIC_OFFSETS):
        values = masks[..., channel, :, :]
        if bool(
            ((values != 0) & (values != 80) & (values != 170) & (values != 255)).any()
        ):
            raise ValueError(
                f"ROACH PPO traffic channel {channel} expects values "
                f"0/80/170/255, got {torch.unique(values).cpu().tolist()}"
            )
        code = torch.where(
            values == 80,
            1,
            torch.where(values == 170, 2, torch.where(values == 255, 3, 0)),
        )
        bitfield |= code.to(torch.int32) << offset

    packed = torch.stack(
        tuple(((bitfield >> offset) & 255).to(torch.uint8) for offset in (0, 8, 16)),
        dim=-3,
    )
    return packed.contiguous()


def unpack_ppo_birdview(packed: torch.Tensor) -> torch.Tensor:
    """Restore the exact 15-channel ROACH palette."""
    if not is_packed_ppo_birdview(packed):
        raise ValueError(
            "packed PPO birdview must end in (3,H,W), got "
            f"{tuple(packed.shape)}"
        )
    packed = packed.to(dtype=torch.uint8).contiguous()
    bitfield = (
        packed[..., 0, :, :].to(torch.int32)
        | (packed[..., 1, :, :].to(torch.int32) << 8)
        | (packed[..., 2, :, :].to(torch.int32) << 16)
    )
    output_shape = (*packed.shape[:-3], PPO_BIRDVIEW_CHANNELS, *packed.shape[-2:])
    masks = torch.zeros(output_shape, dtype=torch.uint8, device=packed.device)
    for channel, offset in zip(_BINARY_CHANNELS, _BINARY_OFFSETS):
        masks[..., channel, :, :] = ((bitfield >> offset) & 1).to(torch.uint8) * 255

    lane_code = (bitfield >> 2) & 3
    if bool((lane_code == 3).any()):
        raise ValueError("packed ROACH PPO birdview contains invalid lane code 3")
    lane_palette = torch.tensor((0, 120, 255), dtype=torch.uint8, device=packed.device)
    masks[..., 2, :, :] = lane_palette[lane_code.to(torch.long)]

    traffic_palette = torch.tensor(
        (0, 80, 170, 255), dtype=torch.uint8, device=packed.device
    )
    for channel, offset in zip(_TRAFFIC_CHANNELS, _TRAFFIC_OFFSETS):
        code = ((bitfield >> offset) & 3).to(torch.long)
        masks[..., channel, :, :] = traffic_palette[code]
    return masks.contiguous()
