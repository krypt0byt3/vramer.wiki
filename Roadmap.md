# Roadmap

Every item is judged by one question: *does it either raise effective PCIe
bandwidth, or target a workload where you don't re-stream everything every token?*
(See [[Performance and Tuning]] for why that's the right lens.)

## Tier 1 — biggest leverage

1. **Prefetch/compute overlap (double-buffering) in the llama.cpp adapter.**
   Today the gather is a blocking sync — H2D and compute are serialized. Overlapping
   next-layer H2D with the current layer's matmul hides transfer latency behind
   compute you already pay for. Directly improves the measured 9.3 tok/s; changes no
   physics-level limit. *Start here.*

2. **A real MoE demo (Mixtral-8x7B / Qwen-MoE).** The differentiated story: only
   active experts stream per token, so the locality wall mostly doesn't apply. The
   planner already models `moe_active_fraction`. A demo showing most of the model on
   host at near-resident throughput is the headline result.

3. **Compression-on-wire (nvCOMP).** Since we're PCIe-bound, compressing weights
   ~2× before H2D and decompressing on-GPU is a near-direct 2× to effective
   bandwidth — hitting the exact bottleneck.

## Tier 2 — credibility and reach

4. **A proper `ggml_backend_buffer_type` + scheduler hook** to replace the env-flag
   adapter — usable by others without patching llama.cpp; the path to upstream interest.
5. **Honest comparative benchmarks** vs `llama.cpp -ngl`, DeepSpeed ZeRO-Infinity,
   and FSDP CPU-offload on identical hardware — a table showing where VRAMER wins and
   where it ties the wall.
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

**#1 (overlap)** to make the existing adapter respectable, **#2 (MoE demo)** to prove
the differentiated value, and **#5 (benchmark table)** to make the value legible.
Those turn VRAMER from impressive plumbing into "here's exactly when and why you'd use it."
