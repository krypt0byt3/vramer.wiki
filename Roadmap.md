# Roadmap

Every item is judged by one question: *does it either raise effective PCIe
bandwidth, or target a workload where you don't re-stream everything every token?*
(See [[Performance and Tuning]] for why that's the right lens.)

## Tier 1 — biggest leverage

1. ✅ **Prefetch/compute overlap (double-buffering).** *Done / merged.* The pager's
   `acquire()` already returns an async lease and the bench loop already issues
   `prefetch_async` ahead of the demand cursor, so transfer overlaps compute. What
   was missing — now added — is a GPU regression test (`prefetch_overlap`) and an
   honest measurement harness (`bench --sync-per-page`, which models a blocking
   consumer). **Measured:** ~**2× vs a blocking consumer** (2.6 → 5.7 GiB/s on an
   8 GiB/4 GiB RAM scan); **neutral-but-free** for an already-pipelined scan because
   that path is PCIe-bandwidth-bound (prefetch still raises the demand hit rate
   0 → ~99%). See [[Performance and Tuning]]. *Remaining:* push the same
   layer-ahead overlap into the llama.cpp adapter itself (currently node-granular).

2. 🟢 **A real MoE demo (Qwen1.5-MoE-A2.7B).** *Selectivity + correctness done;
   speed improved, floor documented.* The hook pages **only the active experts** per
   token (from the `MUL_MAT_ID` routing ids): ~90% of the model on host through a
   0.5 GiB budget, **byte-identical**, ~7.4% streamed/token (13.5× less than dense),
   hit-rate 36→70% with budget. Overlapping the scattered expert-slice transfers then
   recovered **+26–39% decode at tight budgets**. **Floor:** ~510–590 MiB of active
   experts cross PCIe per token → ~20 tok/s hard ceiling for this 14 B model, set by
   the ~5.7 GiB/s PCIe uplink itself (not pager software — see 3a). Full detail in
   [[Integrations]].

3. 🔴 **Compression-on-wire (nvCOMP). RESOLVED — honest negative.** The premise
   (weights compress ~2× → ~2× effective bandwidth) does not survive measurement on
   real tensor bytes. **Q4_K_M is incompressible (~1.02×)** — already near entropy, so
   #3 is dead for the quantized production models — and **BF16 tops out ~1.23–1.28×**,
   below the 1.3× go/no-go bar. Worse, on the A2 the nvCOMP GPU decompressor (GDeflate
   ~3.4 GB/s) runs *slower* than the ~5.7 GiB/s link, so decode just becomes the new
   bottleneck: every codec is a wash or a net loss (`min(link×ratio, decode)` <
   baseline). Realistic ceiling ≈ 1.25×, fp16/bf16 only, and only on a GPU whose
   decode rate ≫ PCIe — strictly worse and narrower than #10's free ~2×. See
   `docs/COMPRESSION.md` and `benchmarks/compression/`. **Shelved for quantized VRAMER.**

3a. ✅ **Faster pager staging** *(surfaced by #2 — investigated, honest negative).*
    The hypothesis was that page-granular staging left the wire idle (a ~4 GiB/s
    symptom). Added a **concurrent transfer-stream pool** (`PagerConfig::transfer_streams`,
    `bench --transfer-streams`) so demand loads and prefetch workers issue H2D on
    distinct streams. **No win on this A2/VM:** a *single* async stream already
    saturates the ~5.7 GiB/s uplink once prefetch overlaps the source→pinned copy
    (~5.5–5.7 GiB/s at 1, 2, or 4 streams); the ~4 GiB/s was a cold first-launch
    outlier. Multiple same-direction H2D copies share one uplink and can't exceed it.
    The knob is correct, zero-cost at default (1), and pays off only where one stream
    can't fill the link (multi-rail / higher-bandwidth). **The bottleneck is the
    physical link, not staging software → item #10.**

## Tier 2 — credibility and reach

4. **A proper `ggml_backend_buffer_type` + scheduler hook** to replace the env-flag
   adapter — usable by others without patching llama.cpp; the path to upstream interest.
5. 🟢 **Honest comparative benchmarks.** *Done for llama.cpp* — see [[Benchmarks]].
   VRAMER vs `-ngl` vs native `-ot=CPU` vs resident on a dense and a MoE model:
   wins are correctness, a tunable VRAM ceiling, and MoE selectivity; it ties/loses
   the PCIe wall for single-stream decode (expected). The **batched-serving** regime
   is now measured too (see [[Benchmarks]] → "Batched serving"): per-step weight-load
   amortization is real (aggregate tok/s scales with batch size, bytes/token fall —
   dense ≈ 1/B, MoE sub-linearly as selectivity erodes), so batching *partially*
   rescues the case but never overtakes native CPU-offload on this VM. The
   **too-big-to-fit regime** is now measured too (see [[Benchmarks]] → "Too big to
   fit"): Qwen2.5-32B Q4_K_M (18.5 GiB) on a 15 GiB A2 — *full* offload OOMs, but
   native partial offload still runs it, so "impossible without VRAMER" is **false**.
   The honest win is narrower and real: VRAMER runs the over-card model at a peak VRAM
   **you name** (byte-identical) and, by caching hot pages, **beats blind CPU-offload
   by ~30%** at a fixed sub-card cap. *Remaining:* DeepSpeed/FSDP comparison, and a
   model too big for host **RAM** (→ #6, now demonstrated).
6. 🟢 **Larger-than-RAM disk tier.** *Correctness demonstrated; GPUDirect Storage
   still the open throughput step.* The existing `MmapFileSource` pages a **120 GiB**
   backing file — larger than this box's 78 GiB RAM, so it cannot be loaded natively
   at all — through a 4 GiB VRAM budget on a 15 GiB A2, byte-verified (checksum
   matches across every page-size/prefetch config; new ctest `file_source` does full
   every-byte verification incl. reload-after-eviction). Honest finding: this path
   (disk → page cache → pinned staging → GPU) is **disk-bound at SATA-SSD speed
   (~0.4 GiB/s cold)**, ~14× slower than the same store served warm from the page
   cache (~5.5 GiB/s); the pager extracts ~96% of the device's cold read bandwidth,
   so the win is **correctness + a bounded footprint for a >RAM working set**, not
   throughput. Numbers are a floor from a shared, contended SATA SSD. See
   [Benchmarks](Benchmarks) and `docs/LARGER_THAN_RAM.md`. Now also demonstrated
   end-to-end on a **real LLM**: Qwen2.5-72B-Instruct F16 (**135.9 GiB, 1.73× host
   RAM**) generates byte-identical text with its 131 GiB weight set paged through a
   4 GiB VRAM budget *and* the process confined to an enforced 24 GiB cgroup
   host-RAM cap (native mmap also runs a >RAM model via page-cache thrash — the win
   is the doubly-bounded, tunable footprint, not throughput; disk-bound ~0.0015
   tok/s on SATA). See `examples/llamacpp/README_LARGER_THAN_RAM.md`. *Remaining:*
   **GPUDirect Storage (cuFile)** to stream NVMe→GPU without the page-cache/staging bounce (needs
   bare metal + NVMe; a QEMU VM won't do true P2P DMA), and a `DevDaxSource` for the
   CXL/PMEM tier. `MemorySource` already abstracts the tier.

## Tier 3 — research bets

7. **QLoRA fine-tuning demo** — frozen 4-bit base is read-only and layer-ordered.
8. **vLLM KV-connector experiment** (`OffloadingConnector` / `KVConnectorBase_V1`) —
   page the KV cache for long-context serving.
9. **Auto-NUMA detection**; **TensorRT-LLM adapter**.
10. **Hardware investigation** *(the clearest bandwidth lever — both software levers
    are exhausted).* 3a (more transfer streams) and #3 (compression) both dead-ended at
    the same ~5.7 GiB/s wall: one stream already saturates it, and quantized weights
    don't compress. So the ceiling is the physical link, not the pager. The A2 rig
    measured ~5.7 vs nominal ~12 GiB/s H2D — likely VM/QEMU passthrough; bare metal (or
    PCIe ACS / relaxed-ordering tuning) may give a near-free ~2× to **every** paged
    workload at once, with no decode cost.

## If you do only three

**#1 (overlap)** to make the existing adapter respectable ✅, **#2 (MoE demo)** to
prove the differentiated value 🟢 (selectivity + correctness proven; transfer overlap
shipped, +26–39% at tight budgets; floor documented), and **#5 (benchmark table)** ✅ to
make the value legible. Those turn VRAMER from impressive plumbing into "here's
exactly when and why you'd use it."
