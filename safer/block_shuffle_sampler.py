"""Locality-aware shuffled batches for large memory-mapped trajectory data."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler


class BlockShuffleBatchSampler(Sampler[list[int]]):
    """Shuffle globally by blocks, then shuffle windows inside a block buffer.

    Every rank constructs the same global batches and takes a disjoint slice of
    each batch. This preserves DDP step counts without duplicating samples.
    """

    def __init__(
        self,
        blocks: Sequence[tuple[int, int]],
        batch_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        active_blocks: int = 128,
        drop_last: bool = True,
    ) -> None:
        self.blocks = [(int(start), int(count)) for start, count in blocks if count > 0]
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.active_blocks = max(1, int(active_blocks))
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"invalid DDP rank/world_size: rank={self.rank}, world_size={self.world_size}"
            )
        self.num_samples = sum(count for _, count in self.blocks)
        self.skip_batches = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_skip_batches(self, n: int) -> None:
        """Skip the first ``n`` batches of the next iteration (resume inside an epoch).

        The batch sequence of an epoch is a pure function of (seed, epoch), so skipping ``n``
        batches continues exactly where a run that stopped after ``n`` batches left off. The
        skip applies to one iteration only.
        """
        self.skip_batches = max(0, int(n))

    def __len__(self) -> int:
        global_batch = self.batch_size * self.world_size
        if self.drop_last:
            return self.num_samples // global_batch
        return (self.num_samples + global_batch - 1) // global_batch

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        block_order = torch.randperm(len(self.blocks), generator=generator).tolist()
        global_batch = self.batch_size * self.world_size
        carry = torch.empty(0, dtype=torch.long)
        to_skip, self.skip_batches = self.skip_batches, 0

        for offset in range(0, len(block_order), self.active_blocks):
            active = block_order[offset : offset + self.active_blocks]
            chunks = [
                torch.arange(self.blocks[i][0], self.blocks[i][0] + self.blocks[i][1])
                for i in active
            ]
            indices = torch.cat(([carry] if carry.numel() else []) + chunks)
            indices = indices[torch.randperm(indices.numel(), generator=generator)]
            usable = (indices.numel() // global_batch) * global_batch
            for start in range(0, usable, global_batch):
                if to_skip > 0:
                    to_skip -= 1
                    continue
                batch = indices[start : start + global_batch]
                rank_start = self.rank * self.batch_size
                yield batch[rank_start : rank_start + self.batch_size].tolist()
            carry = indices[usable:]

        if carry.numel() and not self.drop_last:
            # Equalize the last DDP batch by deterministic wraparound. Formal
            # training uses drop_last=True, so this path is mainly for tests.
            needed = global_batch - carry.numel()
            if needed > 0:
                all_indices = torch.cat(
                    [torch.arange(start, start + count) for start, count in self.blocks]
                )
                carry = torch.cat([carry, all_indices[:needed]])
            rank_start = self.rank * self.batch_size
            yield carry[rank_start : rank_start + self.batch_size].tolist()
