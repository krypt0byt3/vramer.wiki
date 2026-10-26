# Performance and Tuning

> **Read this before you benchmark.** Paging a model that doesn't fit in VRAM is
> **PCIe-bound**. VRAMER does not repeal that; it gives you control over it. This
> page tells you exactly when paging helps and when it hits a wall you can't code
> around.

## The one equation

```
decode_tok_s  ≈  H2D_bandwidth / bytes_streamed_per_token

bytes_streamed_per_token  =  spill_bytes × moe_active_fraction / batch
```

- `spill_bytes` — bytes of weights that don't fit in the VRAM budget.
- `moe_active_fraction` — 1.0 for a dense model; the active-expert fraction for MoE.
- `batch` — concurrent sequences sharing each weight load.

`vramer plan` evaluates this for you (and `--matrix` sweeps quant × batch).

## Why decode is the hard case

**LLM decode has no cross-token locality**: generating each token reads ~100% of
the dense weights. So any weight you spill to host is **re-streamed every single
token** at PCIe speed. This is physics, and it's the same wall that
DeepSpeed ZeRO-Infinity, FSDP CPU-offload, and `llama.cpp -ngl` hit. A model
2–3× your VRAM, decoded one stream at a time, will be slow no matter the pager.

Measured on 2× A2 (Qwen2.5-0.5B Q4_K_M, 206 MiB FFN paged through 32 MiB):
**208 tok/s resident → 9.3 tok/s paged.** Correct to the byte — but bandwidth-bound.

## When VRAMER *does* help

- **Model slightly exceeds VRAM.** Spill a small fraction → stream a small fraction.
  `decode_tok_s` degrades in proportion to what you spill, not catastrophically.
- **Batched / server inference.** Each weight load is amortized over `batch`
  sequences — divide `bytes_streamed_per_token` by the batch size.
- **MoE models.** Only active experts stream (`moe_active_fraction` ≪ 1). This is
  the strongest structural fit. **Measured** (Qwen1.5-MoE-A2.7B): ~90% of the model
  paged from host through a 0.5 GiB budget, byte-identical, only ~7.4% of the expert
  set streamed per token (13.5× less than paging it whole), with real cross-token
  reuse (hit-rate 36→70% as the budget grows). Overlapping the scattered expert
  transfers lifts decode **+26–39% at tight budgets** (byte-identical). *Floor:*
  ~510–590 MiB of active experts still cross PCIe per token, so even at the wire this
  14 B model caps near ~20 tok/s; see [[Integrations]] and [[Roadmap]].
- **Prefill / long-prompt processing.** Transfers amortize over many tokens at once.
- **QLoRA fine-tuning.** The frozen 4-bit base is read-only and layer-ordered — an
  ideal paging pattern.

## When it won't

- Interactive **single-stream chat** with a **dense** model **2–3× your VRAM**.
  There's no locality and no batch to amortize over. Use a smaller/more-quantized
  model instead.

## Levers, ranked by impact

1. **Quantize** — q4 moves ¼ the bytes of fp16. Biggest single lever.
2. **Batch** — divides streamed bytes per token directly.
3. **Shrink the spill / page only FFN** — keep attention + embeddings resident,
   page only the big FFN tensors.
4. **MRU eviction** (`--eviction mru`) — essential for cyclic layer scans; turns
   LRU's ~0% reuse into hit-rate ≈ resident fraction.
5. **Pinned source** — direct DMA, skips staging. *Small* gain when you're
   PCIe-bound rather than copy-bound (≈3% on the A2).
6. **Prefetch / compute overlap** — `--prefetch-workers N --prefetch-ahead K` keeps
   the next pages loading while the current page computes, so the demand `acquire`
   hits instead of stalling on a cold transfer. **Measured** (8 GiB source / 4 GiB
   budget, cyclic scan, 2× A2): against a *blocking* consumer (`--sync-per-page`)
   overlap is ~**2×** (2.6 → 5.7 GiB/s, 3.0 s → 1.41 s); against a consumer that
   *already* pipelines it's neutral on wall-clock because the scan is already at the
   PCIe wire ceiling (1.41 s = 8 GiB ÷ 5.7 GiB/s) — but it still raises the demand
   hit rate from **0% to ~99%**, moving source-read and H2D off the demand thread.
   *Takeaway:* overlap's wall-clock payoff is large exactly when your consumer
   serializes transfer and compute (the adapter's blocking-gather pathology), and
   free-but-neutral once you're bandwidth-bound.
7. **Multi-GPU / NVLink** — more aggregate bandwidth.

**Page size:** 64 MiB was the sweet spot on the A2 — large enough to amortize
per-transfer overhead, small enough to keep eviction granular.

## Measure, don't assume

The honest workflow:

1. `vramer detect` — know your GPUs, VRAM, NUMA.
2. `vramer probe` — measure *your* real H2D bandwidth (pageable vs pinned). On a VM
   this can be far below the nominal PCIe link rate.
3. `vramer plan --bandwidth <measured>` — get a tok/s ceiling and a
   "fits / PCIe-bound" verdict for your model + budget.
4. Run the real workload and compare against `stats` (hit rate, bytes_h2d, stalls).

## A hardware note

On the 2× A2 test rig (a QEMU/KVM VM) H2D measured **~5.7 GiB/s pinned per GPU** —
roughly half the nominal Gen3 x16 rate — which points to VM-passthrough / a
down-trained link, not a software limit. On bare metal the same code may see a
near-free ~2×. Always `probe` your own box before optimizing software around a
number that might be a hardware artifact.
