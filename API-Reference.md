# API Reference

Three surfaces over one core: **C++**, a **C ABI** (for FFI / other languages), and
a **Python package**. The authoritative, full reference is `docs/LIBRARY.md` in the
repo — this page is an orientation map.

## C++ API

Headers in `include/vramer/`.

- **`MemorySource`** — `read(offset, len, dst)`; optional `pinned_host_ptr()`.
  - `AnonymousRamSource(bytes, touch, numa_node)`
  - `PinnedHostSource(bytes)`
  - `MmapFileSource(path)`
  - `BorrowedMemorySource(ptr, bytes, pinned)`
- **`WritableMemorySource`** — adds `write(offset, len, src)` for write-back.
- **`CudaPager`**
  - `CudaPager(source, gpu, vram_budget, page_size, EvictionPolicy)`
  - `acquire(offset, len)` → lease; `acquire_mutable(offset, len)`
  - `flush()`, `flush_slot_data()`
  - `prefetch_async(offset, len)`, `drain_prefetch_queue()`
  - `synchronize()`, `page_count()`, `stats()`
- **`EvictionPolicy`** — `Lru`, `Mru`.

Wrap CUDA calls in the `VRAMER_CUDA(...)` macro (project convention).

## C ABI

Header `include/vramer/vramer_c.h`, implemented in `src/vramer_c.cpp`.
Opaque handles, an **error-code + message** convention, **no C++ exception ever
crosses the boundary**, and CUDA streams passed as `void*`.

- Sources: `vramer_source_ram`, `vramer_source_pinned`, `vramer_source_file`,
  `vramer_source_borrowed(..., int pinned)`
- Pager: `vramer_pager_create`, `_destroy`, `_page_count`, `_stats`,
  `_prefetch_async`, `_drain_prefetch_queue`, `_synchronize`
- Acquire / leases: `vramer_acquire`, `vramer_lease_wait_on`,
  `vramer_lease_release_on`, `vramer_lease_destroy`
- `vramer_stats` includes `bytes_h2d`, `bytes_d2h`, `direct_loads`, hit counts.

Build the shared library with `-DVRAMER_BUILD_SHARED=ON` → `libvramer.so`
(with SONAME), for ctypes/FFI consumers.

## Python package (`python/`)

`pip install -e python/`. The **planner works with no GPU**; the pager needs a
built `libvramer.so` (auto-discovered, or point `VRAMER_LIB` at it).

- Classes: `Pager`, `Lease`, `RamSource`, `PinnedSource`, `FileSource`,
  `BorrowedSource`, `EvictionPolicy`
- Planner: `from vramer import plan; plan.estimate(...)` → dict
  (throughput under key **`decode_tok_s`**)
- Console scripts: `vramer-plan`, `vramer-detect`, `vramer-score`

```python
from vramer import RamSource, Pager, EvictionPolicy

src = RamSource(256 << 20)
with Pager(src, gpu=0, vram_budget=64 << 20, eviction=EvictionPolicy.MRU) as p:
    with p.acquire(0, 1 << 20) as lease:
        gpu_ptr = lease.device_ptr
    print(p.stats())
```

## CLI

`vramer <command>`:

- `detect` — GPUs, VRAM, NUMA
- `probe [--emit-profile]` — real H2D/D2H bandwidth (schema `vramer-hw-profile/1`)
- `plan` — streaming-cost estimate (`--matrix`, `--pcie-sweep`, `--quant`,
  `--pinned/--pageable`, `--bandwidth`, `--gpus`)
- `bench [--gpus 0,1] [--eviction lru|mru] [--compute-reps N]
  [--prefetch-workers N] [--prefetch-ahead N] [--sync-per-page]`
  — `--sync-per-page` drains the compute stream before each acquire, modelling a
  naive blocking consumer; it defeats overlap, so it's the baseline you measure the
  prefetch/compute-overlap win *against* (see [[Performance and Tuning]]).
- `--version`, `--help`

## Install / packaging

`cmake --install` provides `find_package(vramer)` (targets `vramer::vramer`,
`vramer::vramer_shared`) and a pkg-config file (`vramer.pc`).
