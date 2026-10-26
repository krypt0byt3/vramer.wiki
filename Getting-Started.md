# Getting Started

## Prerequisites

- Linux, an NVIDIA GPU, and the CUDA Toolkit (12.8+ for SM120 / RTX 50-series)
- CMake ≥ 3.24 and a C++17 compiler
- Python 3.9+ (only for the planner / profile tooling — no PyTorch needed)

## Build, test, and run (C++ / CLI)

```bash
git clone https://github.com/krypt0byt3/vramer
cd vramer

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86  # 120 for RTX 50xx
cmake --build build -j
ctest --test-dir build                       # 5 GPU tests

./build/vramer --version
./build/vramer detect                        # GPUs, VRAM, NUMA topology
./build/vramer probe                         # real H2D/D2H bandwidth (pageable vs pinned)
./build/vramer plan --model-bytes 40GiB --vram-budget 16GiB   # will paging help, and how fast?

./scripts/smoke.sh 86                         # build + test + demos in one shot
```

`CMAKE_CUDA_ARCHITECTURES` must match your GPU (SM): `86` = A2/A10/A100-class
Ampere, `89` = Ada (RTX 40xx), `90` = Hopper, `120` = Blackwell (RTX 50xx).

## Quickstart (Python)

```bash
pip install -e python/          # the `vramer` package; the planner works with no GPU
```

```bash
# Planner — no GPU required:
vramer-plan --profile profiles/current-machine.json --model profiles/llama-70b.json --matrix
```

```python
# Driving the pager (needs a built libvramer.so — auto-found, or set VRAMER_LIB):
from vramer import RamSource, Pager

with Pager(RamSource(64 << 20), gpu=0, vram_budget=16 << 20) as p:
    print("pages:", p.page_count())
```

> On a PEP-668 ("externally managed") host, create a venv first:
> `python -m venv .venv && source .venv/bin/activate`.

## Install as a library

```bash
cmake --install build --prefix /usr/local     # headers, static+shared libs, CMake package, pkg-config
```

Then, from another CMake project:

```cmake
find_package(vramer REQUIRED)
target_link_libraries(app PRIVATE vramer::vramer)        # or vramer::vramer_shared
```

Or with pkg-config: `pkg-config --cflags --libs vramer`.

## First real workload

The fastest way to *see* paging work end-to-end is the llama.cpp adapter — it
pages FFN weights through a VRAM budget smaller than they are, and produces
byte-identical output. See **[[Integrations]]**.

## Next

- **[[Architecture]]** — how the pager is put together
- **[[Performance and Tuning]]** — whether (and how much) paging will help *your* model
