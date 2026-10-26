# VRAMER

**VRAMER** is an explicit **host-memory ↔ GPU-VRAM pager** for model/tensor data.
It holds a *fixed* VRAM budget and fills it on demand from a byte-addressable
`MemorySource` (host RAM, pinned host memory, an mmap'd file, or — by design —
CXL/PMEM), so a GPU can work on models **larger than its VRAM**.

It is a paging *primitive* meant to sit **under** an inference/fine-tuning engine,
not to replace one.

> **Status: experimental (0.2.0, pre-1.0).** The core pager, C ABI, Python package,
> tooling and tests are solid and GPU-verified. The engine adapters (llama.cpp,
> QLoRA) are working proofs of mechanism, not yet production-optimized. APIs may change.

## Start here

- **[[Getting Started]]** — build, test, and run in a few minutes (C++ / CLI / Python)
- **[[Architecture]]** — the data path and how the pager works
- **[[Performance and Tuning]]** — ⚠️ **read before you benchmark** — paging an oversized model is PCIe-bound; this explains exactly *when* VRAMER helps
- **[[Integrations]]** — ggml-cuda, the llama.cpp adapter, QLoRA, the planner
- **[[Benchmarks]]** — VRAMER vs `llama.cpp -ngl` / native CPU-offload (honest table)
- **[[API Reference]]** — C++ API, C ABI, and the Python package
- **[[Roadmap]]** — what's next and where the biggest leverage is
- **[[FAQ]]** — honest limits and common questions

## What works today

Measured on **2× NVIDIA A2 (SM86)** in a QEMU/KVM VM:

- Fixed-budget, page-granular residency with **scan-aware MRU eviction** (turns the
  LRU 0%-reuse sequential-scan collapse into hit-rate ≈ resident fraction).
- **Lock-free source reads**, a background **prefetch worker pool**, and a **pinned
  direct-DMA fast path** (skips the staging copy).
- **Write-back** of mutable pages (`acquire_mutable` + `flush`).
- **Multi-GPU** independent caches (~2× aggregate H2D across two A2s, ~10.9 GiB/s).
- A **C ABI** + shared `libvramer.so`, installable via CMake `find_package` /
  pkg-config, and a **Python package** on top.
- A **verified ggml-cuda path** and a **working end-to-end llama.cpp adapter**:
  byte-identical generation with a weight set paged through a VRAM budget smaller
  than it.

## Headline results

| Demo | Result |
|------|--------|
| `ggml_mul_mat` on CUDA, 138 MiB `output.weight` (q8_0) through a **72 MiB** budget | matches CPU reference to **max_abs_diff 1.49e-8** |
| Qwen2.5-0.5B-Instruct Q4_K_M, 206 MiB of FFN weights through a **32 MiB** budget | **byte-identical** generation vs full-offload baseline |
| Decode throughput, same model (resident vs paged) | **208 tok/s → 9.3 tok/s** (PCIe-bound — see [[Performance and Tuning]]) |
| **MoE**: Qwen1.5-MoE-A2.7B, ~90% of the model (7.9 GiB experts) paged through a **0.5 GiB** budget | **byte-identical**; only **7.4%** of experts stream per token (13.5× less than dense); transfer-overlap gives **+26–39%** decode at tight budgets (see [[Integrations]]) |

## License

MIT. Source: <https://github.com/krypt0byt3/vramer>
