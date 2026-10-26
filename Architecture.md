# Architecture

VRAMER is a **demand pager** for GPU memory. You give it a byte-addressable
backing store and a fixed VRAM budget; it keeps a subset of pages resident on the
GPU and fetches the rest on demand, evicting under a policy you choose.

## Data path

```
                         acquire(offset, len)
                                  │
         ┌────────────────────────▼─────────────────────────┐
         │                  CudaPager                        │
         │  ┌───────────────┐   miss    ┌─────────────────┐  │
         │  │ page table /  ├──────────►│ reserve staging │  │
         │  │ LRU|MRU list  │           └────────┬────────┘  │
         │  └──────┬────────┘                    │           │
         │   hit   │                             ▼           │
         │         │               MemorySource::read(host)  │
         │         │                             │           │
         │         │                   cudaMemcpyAsync H2D    │
         │         ▼                             ▼           │
         │   lease (GPU ptr) ◄──── resident VRAM slots ◄─────┘
         └───────────────────────────────────────────────────┘
                                  │ dirty page?
                                  ▼
                   flush(): cudaMemcpy D2H → WritableMemorySource::write
```

A caller `acquire`s a byte range and gets a **lease** holding a GPU pointer valid
until released. Hits return immediately; misses read from the source into a
staging buffer and issue an async H2D copy, then hand back the device pointer.

## Core components

### `MemorySource` (the backing tier)
A byte-addressable interface — `read(offset, len, dst)` — that hides *where* the
bytes live. Implementations:

- **`AnonymousRamSource`** — host RAM (optionally `touch`ed and NUMA-bound via `mbind`).
- **`PinnedHostSource`** — page-locked host memory (`cudaHostAlloc`); enables the
  direct-DMA fast path.
- **`MmapFileSource`** — an mmap'd file (covers fsdax / file-backed PMEM).
- **`BorrowedMemorySource`** — a pointer you already own (`pinned=true` to DMA directly).

Writable tiers additionally implement **`WritableMemorySource::write`** for write-back.
The core makes **no assumption about the memory technology** — it's just bytes behind
a source, which is what makes CXL/PMEM/NVMe tiers drop-in.

### `CudaPager` (the engine)
- **Page table + residency list** under a cache lock.
- **Lock-free source reads**: `MemorySource::read` and the async H2D run *outside*
  the lock. Concurrent acquires of the same missing page **coalesce** on a condition
  variable and all wait on the *real* copy-completion event (never a stale one).
- **Eviction policy**: `Lru` or `Mru` (`--eviction`). MRU is the fix for cyclic
  layer scans, where LRU collapses to ~0% reuse — see [[Performance and Tuning]].
- **Prefetch worker pool**: `prefetch_async` enqueues pages on a capacity-bounded,
  deduplicated queue serviced by background threads.
- **Pinned direct-DMA fast path**: a pinned/borrowed source DMAs straight to the GPU,
  skipping the staging copy (`stats.direct_loads`).
- **Write-back**: `acquire_mutable()` marks pages dirty; `flush()` / eviction copies
  them D2H back to the source (`stats.bytes_d2h`).

### Leases
`acquire` returns a lease (GPU pointer + lifetime). The C ABI adds
`wait_on` / `release_on` so leases integrate with your own CUDA streams.

## Concurrency model

The pager is thread-safe. The concurrency test exercises **8 threads / 16,000
verified acquires with 0 byte mismatches**. Same-page misses are coalesced so a
page is read and copied exactly once even under contention.

## Multi-GPU

`bench --gpus 0,1` runs an independent `CudaPager` per GPU concurrently. On 2× A2
this reaches **~10.9 GiB/s aggregate H2D** (~2× single-GPU).

## Telemetry

`stats` exposes hit rate, prefetch/direct-load counts, `bytes_h2d` / `bytes_d2h`,
source-read and stall time, plus a sync-fallback warning when the async path can't
be used. This is what the [[Performance and Tuning]] workflow is built on —
measure, don't assume.

## Layering

```
   your engine (llama.cpp, a trainer, a server)
                 │  C++ API  or  C ABI  or  Python
                 ▼
              VRAMER pager
                 │  MemorySource
                 ▼
   host RAM │ pinned │ mmap file │ (CXL / PMEM / NVMe, by design)
```
