# SPDX-License-Identifier: Apache-2.0
"""L1 eviction takes whole chunks: every kv rank's and object group's share.

Each TP worker stores its own share of a chunk in its own batch, so the
eviction policy sees the shares rank-major. A lookup needs every share, so a
sweep that takes only some of them turns each such chunk into a miss while
the other shares keep using L1.
"""

# Standard
from collections.abc import Iterator
from time import monotonic, sleep
from typing import Literal

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ChunkId, MemoryLayoutDesc, ObjectKey, chunk_id
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
TP = 2

# One writer per share of a chunk, as (kv rank, object group, world size).
Writer = tuple[int, int, int]
RANK_WRITERS: list[Writer] = [(0, 0, TP), (1, 0, TP)]
SHARE_AXES: dict[str, list[Writer]] = {
    "kv_rank": RANK_WRITERS,
    "object_group": [(0, 0, 1), (0, 1, 1)],
}


def share(
    chunk: int,
    rank: int = 0,
    group: int = 0,
    world_size: int = TP,
    cache_salt: str = "",
) -> ObjectKey:
    """Build the key of one share of ``chunk``."""
    return ObjectKey(
        ObjectKey.IntHash2Bytes(chunk),
        "whole-chunk",
        ObjectKey.ComputeKVRank(world_size, rank, world_size, rank),
        group,
        cache_salt,
    )


@pytest.fixture
def l1_manager() -> Iterator[DramL1Manager]:
    manager = DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1024 * 1024, use_lazy=False, shm_name=""
            ),
            write_ttl_seconds=60,
            read_ttl_seconds=60,
        )
    )
    yield manager
    manager.close()


def bridge_with_lru(
    manager: DramL1Manager,
) -> tuple[LRUEvictionPolicy, L1EvictionPolicy]:
    """Feed an LRU policy from ``manager`` through the L1 bridge."""
    policy = LRUEvictionPolicy()
    bridge = L1EvictionPolicy(policy)
    manager.register_listener(bridge)
    return policy, bridge


def store_per_writer(
    manager: DramL1Manager, writers: list[Writer], chunks: range
) -> list[ObjectKey]:
    """Store ``chunks`` once per writer, each writer in its own batch."""
    stored: list[ObjectKey] = []
    for rank, group, world_size in writers:
        keys = [share(chunk, rank, group, world_size) for chunk in chunks]
        reserved = manager.reserve_write(
            keys, is_temporary=[False] * len(keys), layout_desc=LAYOUT
        )
        assert all(reserved[key][0] == L1Error.SUCCESS for key in keys)
        written = manager.finish_write(keys)
        assert all(result == L1Error.SUCCESS for result in written.values())
        stored.extend(keys)
    return stored


def resident(manager: DramL1Manager, keys: list[ObjectKey]) -> set[ObjectKey]:
    """Probe which ``keys`` L1 holds, releasing the probe's read locks."""
    results = manager.reserve_read(keys)
    present = [key for key in keys if results[key][0] == L1Error.SUCCESS]
    manager.finish_read(present)
    return set(present)


def shares_by_chunk(keys: list[ObjectKey]) -> dict[ChunkId, set[ObjectKey]]:
    """Group ``keys`` by the chunk they belong to."""
    grouped: dict[ChunkId, set[ObjectKey]] = {}
    for key in keys:
        grouped.setdefault(chunk_id(key), set()).add(key)
    return grouped


def split_chunks(
    keys: list[ObjectKey], present: set[ObjectKey]
) -> list[set[ObjectKey]]:
    """Return the shares L1 holds of each chunk of ``keys`` it holds partly."""
    return [
        shares & present
        for shares in shares_by_chunk(keys).values()
        if shares & present and not shares <= present
    ]


def sweep_until_something_goes(
    manager: DramL1Manager, controller: L1EvictionController, keys: list[ObjectKey]
) -> set[ObjectKey]:
    """Run ``controller`` until it deletes one of ``keys``; return what stays.

    Stopping the loop allows one more sweep, since it sleeps before it checks
    the stop flag.
    """
    controller.start()
    try:
        deadline = monotonic() + 10
        while len(resident(manager, keys)) == len(keys):
            assert monotonic() < deadline, "the eviction loop never evicted"
            sleep(0.05)
    finally:
        controller.stop()
    return resident(manager, keys)


def test_chunk_id_is_shared_by_every_share_of_a_chunk() -> None:
    shares = [share(7, rank, group) for rank in range(TP) for group in range(2)]

    assert len({chunk_id(key) for key in shares}) == 1


@pytest.mark.parametrize(
    "other",
    [share(8), share(7, world_size=4), share(7, cache_salt="tenant")],
    ids=["chunk-hash", "world-size", "cache-salt"],
)
def test_chunk_id_tells_chunks_apart(other: ObjectKey) -> None:
    assert chunk_id(other) != chunk_id(share(7))


@pytest.mark.parametrize("axis", list(SHARE_AXES))
def test_take_whole_chunks_takes_every_share_and_keeps_the_ratio(
    l1_manager: DramL1Manager, axis: str
) -> None:
    policy, bridge = bridge_with_lru(l1_manager)
    writers = SHARE_AXES[axis]
    store_per_writer(l1_manager, writers, range(4))
    (action,) = policy.get_eviction_actions(
        0.5, key_eligible_filter=l1_manager.is_key_evictable
    )

    taken = bridge.take_whole_chunks(action.keys, l1_manager.is_key_evictable)

    assert len(taken) == len(action.keys)
    chunks = shares_by_chunk(taken)
    assert all(len(shares) == len(writers) for shares in chunks.values())
    oldest_chunks = list(dict.fromkeys(chunk_id(key) for key in action.keys))
    assert list(chunks) == oldest_chunks[: len(chunks)]


def test_take_whole_chunks_skips_a_chunk_locked_after_the_pick(
    l1_manager: DramL1Manager,
) -> None:
    policy, bridge = bridge_with_lru(l1_manager)
    store_per_writer(l1_manager, RANK_WRITERS, range(4))
    (action,) = policy.get_eviction_actions(
        0.5, key_eligible_filter=l1_manager.is_key_evictable
    )
    locked = share(ObjectKey.Bytes2IntHash(action.keys[0].chunk_hash), rank=1)
    assert l1_manager.reserve_read([locked])[locked][0] == L1Error.SUCCESS

    taken = bridge.take_whole_chunks(action.keys, l1_manager.is_key_evictable)

    l1_manager.finish_read([locked])
    chunks = shares_by_chunk(taken)
    assert chunks
    assert chunk_id(locked) not in chunks
    assert all(len(shares) == TP for shares in chunks.values())


def test_whole_chunk_filter_rejects_every_share_of_a_chunk_with_a_locked_share(
    l1_manager: DramL1Manager,
) -> None:
    _, bridge = bridge_with_lru(l1_manager)
    store_per_writer(l1_manager, RANK_WRITERS, range(2))
    locked = share(0, rank=0)
    assert l1_manager.reserve_read([locked])[locked][0] == L1Error.SUCCESS

    try:
        is_evictable = bridge.whole_chunk_filter(l1_manager.is_key_evictable)

        assert not is_evictable(share(0, rank=1))
        assert not is_evictable(share(0, rank=0))
        assert is_evictable(share(1, rank=0))
        assert is_evictable(share(1, rank=1))
    finally:
        l1_manager.finish_read([locked])


@pytest.mark.parametrize("eviction_policy", ["LRU", "ARC"])
def test_eviction_loop_never_leaves_part_of_a_chunk(
    l1_manager: DramL1Manager, eviction_policy: Literal["LRU", "ARC"]
) -> None:
    controller = L1EvictionController(
        l1_manager,
        EvictionConfig(
            eviction_policy=eviction_policy,
            trigger_watermark=0.0,
            eviction_ratio=0.5,
        ),
    )
    keys = store_per_writer(l1_manager, RANK_WRITERS, range(8))

    present = sweep_until_something_goes(l1_manager, controller, keys)

    assert present
    assert not split_chunks(keys, present)


def test_eviction_loop_passes_over_chunks_with_a_locked_share(
    l1_manager: DramL1Manager,
) -> None:
    """Older chunks with one rank read-locked, as while that rank's shares are
    stored to L2, must not stall eviction: younger whole chunks go instead."""
    controller = L1EvictionController(
        l1_manager,
        EvictionConfig(
            eviction_policy="LRU", trigger_watermark=0.0, eviction_ratio=0.25
        ),
    )
    older = store_per_writer(l1_manager, RANK_WRITERS, range(4))
    younger = store_per_writer(l1_manager, RANK_WRITERS, range(4, 8))
    locked = [share(chunk, rank=0) for chunk in range(4)]
    reserved = l1_manager.reserve_read(locked)
    assert all(reserved[key][0] == L1Error.SUCCESS for key in locked)

    try:
        present = sweep_until_something_goes(l1_manager, controller, older + younger)
    finally:
        l1_manager.finish_read(locked)

    assert set(older) <= present
    assert not split_chunks(younger, present)
