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
   experts cross PCIe per token → ~20 tok/s hard ceiling for this 14 B model, and the
   pager's staging hits only ~4/~12 GiB/s (→ item 3a). Full detail in [[Integrations]].

3. **Compression-on-wire (nvCOMP).** Since we're PCIe-bound, compressing weights
   ~2× before H2D and decompressing on-GPU is a near-direct 2× to effective
   bandwidth — hitting the exact bottleneck.

3a. **Faster pager staging** *(surfaced by #2).* The page-granular path
    (acquire→wait_on→D2D per page, single prefetch worker) achieves only ~4 GiB/s of
    the A2's ~12 GiB/s wall. Multi-worker async staging + a page size matched to the
    workload's natural unit (the ~1.8 MiB expert slice) should reclaim much of the
    gap — the highest-leverage *core* follow-up.

## Tier 2 — credibility and reach

4. **A proper `ggml_backend_buffer_type` + scheduler hook** to replace the env-flag
   adapter — usable by others without patching llama.cpp; the path to upstream interest.
5. 🟢 **Honest comparative benchmarks.** *Done for llama.cpp* — see [[Benchmarks]].
   VRAMER vs `-ngl` vs native `-ot=CPU` vs resident on a dense and a MoE model:
   wins are correctness, a tunable VRAM ceiling, and MoE selectivity; it ties/loses
   the PCIe wall for single-stream decode (expected). *Remaining:* DeepSpeed/FSDP
   comparison and the batched-serving regime where the throughput case lives.
6. **GPUDirect Storage (cuFile) / `DevDaxSource`.** Stream straight from NVMe
   (bypassing host RAM) → "models larger than *RAM*," and the forward-looking CXL/PMEM
   tier story. `MemorySource` already abstracts the tier.

## Tier 3 — research bets

7. **QLoRA fine-tuning demo** — frozen 4-bit base is read-only and layer-ordered.
8. **vLLM KV-connector experiment** (`OffloadingConnector` / `KVConnectorBase_V1`) —
   page the KV cache for long-context serving.
9. **Auto-NUMA detection**; **TensorRT-LLM adapter**.
10. **Hardware investigation** — the A2 rig measured ~5.7 vs nominal ~12 GiB/s H2D,
    likely VM passthrough; bare metal may give a free ~2×.

## If you do only three

**#1 (overlap)** to make the existing adapter respectable ✅, **#2 (MoE demo)** to
prove the differentiated value 🟢 (selectivity + correctness proven; transfer overlap
shipped, +26–39% at tight budgets; floor documented), and **#5 (benchmark table)** ✅ to
make the value legible. Those turn VRAMER from impressive plumbing into "here's
exactly when and why you'd use it."
