# SPDX-License-Identifier: Apache-2.0
"""Tests for ``StorageManager.get_l2_usages``, the backing data of the
``lmcache_mp.l2_usage_bytes`` gauge.

An OTel observable gauge keeps one value per attribute set, so two adapters
that report identical attributes collapse into one series that holds only the
last adapter's bytes.  These tests pin the per-adapter attributes that keep
them apart.
"""

# Standard
from collections.abc import Iterator

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager


def _mock_adapter_config(shared: bool) -> MockL2AdapterConfig:
    config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    config.shared = shared
    return config


@pytest.fixture
def local_and_shared_mock() -> Iterator[StorageManager]:
    """A storage manager with a local and a shared adapter of one type,
    like a local NVMe tier in front of a shared filesystem pool."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=64 * 1024 * 1024,
                use_lazy=False,
                shm_name="",
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[
                _mock_adapter_config(shared=False),
                _mock_adapter_config(shared=True),
            ]
        ),
    )
    manager = StorageManager(config)
    yield manager
    manager.close()


def test_same_type_adapters_report_distinct_attributes(
    local_and_shared_mock: StorageManager,
) -> None:
    attrs = [attributes for _, attributes in local_and_shared_mock.get_l2_usages()]

    assert attrs == [
        {"l2_name": "mock", "adapter_index": 0, "shared": False},
        {"l2_name": "mock", "adapter_index": 1, "shared": True},
    ]
