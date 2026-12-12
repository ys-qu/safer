"""ROACH 15-channel birdview: geometry constants and frame I/O from the frame shards.

Channels: 0 road, 1 route, 2 lane, 3-6 vehicles (history -1.5/-1.0/-0.5 s, 6 = t), 7-10 walkers (same), 11-14 traffic
lights (14 = t; 80 green, 170 yellow, 255 red or stop). 192 px, 5 px/m, ego at row 151 / column 96.
"""
import numpy as np
import cv2
import torch

from safer.ppo_birdview import unpack_ppo_birdview

EGO_R, EGO_C, PPM = 151, 96, 5.0
H = W = 192
YY, XX = np.mgrid[0:H, 0:W]
XF = (EGO_R - YY) / PPM            # metres forward
YR = (XX - EGO_C) / PPM            # metres to the right
FOOT = (np.abs(YY - EGO_R) <= 12) & (np.abs(XX - EGO_C) <= 5)
KER = {px: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)) for px in (4, 5, 6, 12, 16)}
SIDE = {1: "right", -1: "left"}
FRAME_BYTES = 3 * H * W            # packed frame: (3, 192, 192) uint8


def row_to_x(row):
    """Forward distance of a BEV row; identical to XF[row, :] so cached rows reproduce the original floats exactly."""
    return (EGO_R - row) / PPM


def unpack(packed):
    """(..., 3, 192, 192) packed uint8 -> (..., 15, 192, 192) uint8."""
    return unpack_ppo_birdview(torch.from_numpy(np.ascontiguousarray(packed))).numpy()


class ShardReader:
    """Sequential reads of packed frames from one chunk's frame shard file."""

    def __init__(self, path, offset, num_frames):
        self.path, self.offset, self.num_frames = path, int(offset), int(num_frames)
        self.f = open(path, "rb", buffering=0)

    def read(self, start, count):
        buf = bytearray(count * FRAME_BYTES)
        self.f.seek(self.offset + start * FRAME_BYTES)
        n = self.f.readinto(buf)
        if n != len(buf):
            raise IOError(f"short read {n}/{len(buf)} from {self.path} frames {start}+{count}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(count, 3, H, W)

    def drop_page_cache(self):
        try:
            import os
            os.posix_fadvise(self.f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass

    def close(self):
        self.f.close()
