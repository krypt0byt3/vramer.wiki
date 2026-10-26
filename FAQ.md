# FAQ

### What is VRAMER, in one sentence?
An explicit host-memory ↔ GPU-VRAM pager: it keeps a fixed VRAM budget filled on
demand from a byte-addressable backing store, so a GPU can work on data larger than
its VRAM.

### Is this a replacement for llama.cpp / vLLM / DeepSpeed?
No. It's a **primitive** meant to sit *under* an engine. The adapters show it
driving those engines, not replacing them.

### Will it let me run a model 3× bigger than my VRAM at full speed?
For **single-stream decode of a dense model, no** — that's PCIe-bound and no pager
changes the physics (every token re-streams the spilled weights). It helps when the
model *slightly* exceeds VRAM, when you *batch*, for *MoE*, for *prefill*, and for
*QLoRA*. See [[Performance and Tuning]].

### Does the MoE case actually beat the dense wall?
On *traffic*, yes — decisively. Measured on Qwen1.5-MoE-A2.7B, only ~7.4% of the
expert set streams per token (13.5× less than paging it whole), so ~90% of the model
stays on host through a 0.5 GiB budget with byte-identical output. On *wall-clock*, **partly**:
overlapping the scattered expert transfers lifts decode +26–39% at tight budgets
(byte-identical), but a hard floor remains — ~510–590 MiB of active experts cross
PCIe per token, capping this 14 B model near ~20 tok/s vs 62.9 resident. Selectivity
and correctness are proven; closing more of the gap is the pager-staging lever on the
[[Roadmap]]. See [[Integrations]] for the tables.

### Why is my paged decode so much slower than resident?
Because spilled weights are re-streamed every token at PCIe bandwidth. The measured
reference point: 208 tok/s resident → 9.3 tok/s paged (Qwen2.5-0.5B, 206 MiB through
32 MiB on 2× A2). Correct to the byte — just bandwidth-bound. Use `vramer plan` to
predict this *before* you run.

### How do I know if it'll help *my* setup?
`vramer detect` → `vramer probe` (measure real bandwidth) → `vramer plan
--bandwidth <measured>`. The planner gives a tok/s ceiling and a "fits / PCIe-bound"
verdict. Don't guess — measure.

### LRU gave me ~0% cache hits. Bug?
No — that's LRU on a cyclic layer scan: by the time you loop back, LRU has evicted
exactly what you're about to need. Use `--eviction mru`, which turns it into
hit-rate ≈ resident fraction.

### Does it support writing weights back (training)?
Partially. Mutable pages (`acquire_mutable` + `flush`) write back dirty pages D2H,
and the demos verify byte-correct round-trips. **Full** fine-tuning isn't supported
as-is (no optimizer write-back path). QLoRA is the natural fit — the frozen 4-bit
base is read-only.

### Can it page from NVMe / CXL / PMEM, not just RAM?
By design, yes. `MemorySource` is just "bytes at an offset." `MmapFileSource`
already covers file-backed / fsdax. NVMe-direct (cuFile) and a dedicated
`DevDaxSource` for CXL/devdax are on the [[Roadmap]].

### What hardware was this measured on?
2× NVIDIA A2 (SM86), ~78.5 GiB host RAM, in a QEMU/KVM VM. H2D measured ~5.7 GiB/s
pinned per GPU (~10.9 aggregate dual-GPU) — about half nominal Gen3 x16, likely a
VM-passthrough artifact. Bare metal may do better; always `probe` your own box.

### What's the license?
MIT.

### How do I contribute?
See `CONTRIBUTING.md` in the repo. New backing tiers implement `MemorySource`;
new pager behavior needs a ctest that verifies bytes on-GPU against a known pattern.
This project lives and dies by honest numbers — describe what you measured.
