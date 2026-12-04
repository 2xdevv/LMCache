# Whole-Chunk L1 Eviction

`lmcache/v1/distributed/storage_controllers/eviction_controller.py`
(`L1EvictionController`), `lmcache/v1/distributed/eviction.py`
(`L1EvictionPolicy.whole_chunk_filter`, `L1EvictionPolicy.take_whole_chunks`),
`lmcache/v1/distributed/api.py` (`chunk_id`)

## Why

A chunk is stored once per kv rank and, with separate object groups, once per
object group. Each of these *shares* is its own `ObjectKey`. A lookup hits a
chunk only while every share is present: the per-row presence bitmaps are
ANDed (`bitmap_ops/fold.py`).

Each TP worker stores its own share in its own store, so the shares reach the
eviction policy in separate batches. At TP=2 with chunks A, B, C, the LRU
reads:

```text
oldest                                      newest
[ C@r0  B@r0  A@r0 | C@r1  B@r1  A@r1 ]
  worker 0's store     worker 1's store
```

The policy sees keys, not chunks, so an `eviction_ratio = 0.5` sweep takes
`C@r0 B@r0 A@r0`. Every chunk is then a miss, while rank 1's half of the bytes
stays in L1 until a later sweep reaches it. ARC splits chunks the same way.

## Rule

Victims are whole chunks. Each sweep of `L1EvictionController` does two steps.

1. **Pick from chunks that can go whole.** The policy's `key_eligible_filter`
   is `whole_chunk_filter(is_key_evictable)`: it accepts a key only when every
   share of its chunk is evictable. A chunk with one share read-locked, e.g.
   rank 0's while the store controller writes rank 0's group to L2, then
   supplies no victim, and the policy fills the sweep from later chunks.
   Without this step the policy would pick that chunk's free shares, step 2
   would have to drop them, and a sweep could free nothing while L1 fills.
2. **Add the other shares.** `take_whole_chunks` gives each victim every share
   of its chunk and takes chunks in the order of their first victim, until at
   least as many keys as the policy picked are taken. A sweep therefore still
   frees about `eviction_ratio` of the keys, at most one chunk more; expanding
   every victim would double it at TP=2. It checks eligibility again and skips
   a chunk that got locked since step 1.

The sweep above becomes `C@r0 C@r1 B@r0 B@r1`: two whole chunks go, A stays
whole.

This is best effort. Eligibility is checked without the L1 manager's lock and
`delete` decides key by key, so a read lock taken between the check and the
delete can still leave one share behind. The window is a few calls wide,
where before every sweep split chunks.

## Chunk identity

`chunk_id(key)` is the key's identity without `kv_rank` and `object_group_id`:
`(chunk_hash, model_name, cache_salt, tags, world_size)`. A key of another
world size is another parallel setup's object, so it is a different chunk.
The coordinator's pins and `/cache/delete` group shares the same way.

`chunk_id` returns a `NamedTuple` rather than an `ObjectKey`, because it runs
for every key L1 admits or drops, under the L1 manager's lock. Building a
validated `ObjectKey` there cost about 2 µs per call.

## Where the shares are tracked

`L1EvictionPolicy`, the listener that feeds the policy, also keeps
`chunk_id -> shares`. It adds keys on `on_l1_keys_reserved_write`,
`on_l1_keys_write_finished` and `on_l1_keys_finish_write_and_reserve_read`,
and removes them on `on_l1_keys_deleted_by_manager`: the same events that add
and remove keys in the policy. No policy and no L1 manager API changes, so the
rule holds for every policy, including ones added later.

The map's lock is taken inside the L1 manager's lock (listener callbacks) and
inside the policy's lock (`whole_chunk_filter` during a sweep), and is never
held while calling out, so it adds no lock-order cycle.

## Limits

- **One map per L1 manager.** With the default write policy every engine
  store goes to the first L1, so a chunk's shares share one map. A prefetch
  from L2 lands in the adapter's affinity L1, so with several L1 managers a
  chunk's shares can span managers, and each manager's sweep sees only its
  part.
- **ARC history.** ARC moves only the keys it picked into its ghost lists.
  The other shares evicted with them are forgotten, and picked keys that
  `take_whole_chunks` leaves for a later sweep stay marked as pending until
  they are written again or removed, so a later removal by other means also
  enters them into ghost history. This weakens ARC's adaptation signal; it
  does not change which keys are resident.
- **L2.** `L2EvictionController` still picks keys. The store controller splits
  every L1-to-L2 store by `kv_rank`, so L2 sees the shares rank-major too.
