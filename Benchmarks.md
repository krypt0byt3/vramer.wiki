# Benchmarks

An honest, reproducible comparison of four ways to run the **same** model on the
**same** GPU with identical prompt / greedy decode / token count:

- **resident** — full GPU offload (100% baseline)
- **native `-ngl K`** — llama.cpp partial offload (K layers on GPU, rest on CPU)
- **cpu-offload** — the same `-ot …=CPU` tensor set, llama.cpp's own per-token H2D copy (no VRAMER)
- **vramer/⟨B⟩** — that same tensor set, served by the VRAMER pager through a fixed VRAM budget ⟨B⟩ **smaller** than the set

Full detail, exact commands, and raw logs:
[`docs/BENCHMARKS.md`](https://github.com/krypt0byt3/vramer/blob/master/docs/BENCHMARKS.md)
· driver `benchmarks/run_comparison.sh`. Hardware: 1× NVIDIA A2 (SM86), QEMU/KVM VM,
H2D ~5.7 GiB/s. All rows below are from a single run on `master`.

## Dense — Qwen2.5-0.5B-Instruct Q4_K_M (FFN paged, 206 MiB set; 63 tokens)

| config | decode tok/s | peak VRAM (MiB) | H2D (MiB) | hit-rate | byte-identical |
|---|--:|--:|--:|--:|:--:|
| resident | **208.3** | 1180 | — | — | baseline |
| native `-ngl 12` | 29.1 | 810 | — | — | — |
| native `-ngl 6` | 19.7 | 656 | — | — | — |
| cpu-offload | 15.9 | 980 | — | — | — |
| vramer / 16 MiB | 8.3 | 996 | 22244 | 49.3% | ✅ |
| vramer / 32 MiB | 9.2 | 1012 | 20940 | 50.4% | ✅ |
| vramer / 64 MiB | 11.0 | 1044 | 17824 | 55.1% | ✅ |

## MoE — Qwen1.5-MoE-A2.7B-Chat Q4_K_M (expert stacks paged, 7.9 GiB set; 22 tokens)

| config | decode tok/s | peak VRAM (MiB) | H2D (MiB) | hit-rate | byte-identical |
|---|--:|--:|--:|--:|:--:|
| resident | **62.4** | 13946 | — | — | baseline |
| native `-ngl 12` | 18.5 | 7598 | — | — | — |
| native `-ngl 6` | 10.2 | 3964 | — | — | — |
| cpu-offload | 7.0 | 7568 | — | — | — |
| vramer / 256 MiB | 2.7 | 7824 | 40312 | 34.9% | ✅ |
| vramer / 512 MiB | 2.9 | 8080 | 39156 | 36.1% | ✅ |
| vramer / 1024 MiB | 3.1 | 8592 | 36648 | 38.8% | ✅ |

VRAMER rows use the overlap-enabled adapter. MoE selectivity: **14263 MiB streamed =
7.5%** of a full expert-stack copy — only the routed 4-of-60 experts per layer.

## Honest interpretation

- **Correctness — unconditional win.** Every VRAMER row, dense and MoE, at every
  budget, is **byte-identical** to the resident baseline under greedy decode.
- **VRAM footprint — a tie with a twist.** Native `-ot=CPU` removes the same tensors
  and lands at the same peak; VRAMER then adds its budget on top (marginally *higher*
  peak). VRAMER's distinct property isn't a lower peak — it's that the peak is a
  number **you set** (the budget), decoupled from model size.
- **Throughput — a loss for single-stream decode, as expected.** Anything that puts
  weights on the host is bounded by the ~5.7 GiB/s PCIe wall; VRAMER also pays
  per-token pager bookkeeping + a device sync, so it trails llama's own offload
  (dense ~8–11 vs ~16 tok/s; MoE ~3 vs ~7). No throughput win is claimed here.
- **MoE selectivity — a genuine win in kind** (7.5% streamed), the mechanism that
  makes budget-bounded MoE paging viable at all.

**Bottom line:** VRAMER's value from this table is *correctness + an explicit,
tunable VRAM ceiling + MoE selectivity* — not single-stream decode tok/s. Its
throughput case lives in a regime these two small-enough-to-fit models don't reach: a
paged working set that can't be held resident at all under a hard, named budget, and
batched serving (where each weight load amortizes over the batch). See
[[Performance and Tuning]] and [[Roadmap]].

> **Run-to-run variance:** absolute tok/s moves ~10–30% between runs on this
> passthrough VM — compare rows *within* one run, not across runs.

## Batched serving — does amortization rescue throughput?

Single-stream decode re-streams every host-resident weight *per token*, so it is
PCIe-bound. Decoding a **batch of B sequences in parallel** amortizes each weight
load (one H2D) across all B sequences that use it that step — so this is where a
throughput win, if any, should appear. Measured with `llama-batched-bench`
(aggregate decode tok/s across B sequences); driver `benchmarks/run_batched.sh`,
full tables + raw logs in
[`docs/BENCHMARKS.md`](https://github.com/krypt0byt3/vramer/blob/master/docs/BENCHMARKS.md).

**MoE Qwen1.5-MoE-A2.7B (7.9 GiB experts paged), aggregate decode tok/s:**

| B | resident | cpu-offload | vramer / 512 MiB |
|--:|--:|--:|--:|
| 1 | 63.0 | 7.3 | 2.7 |
| 2 | 106.8 | 8.8 | 3.5 |
| 4 | 127.6 | 10.4 | 4.6 |
| 8 | 146.1 | 13.0 | 6.5 |
| 16 | 225.1 | 17.4 | 10.4 |

VRAMER scales **3.9×** from B=1→16 (vs native 2.4×); the gap to native narrows
2.8×→1.7× but never closes. **Bytes per generated token fall** with B — VRAMER/512
1592→442 MiB, native 522→259 MiB — confirming amortization is real. Dense
(Qwen2.5-0.5B) amortizes near-ideally: VRAMER bytes/token track **1/B** and at B=8
equal native's, leaving only ~1.6× pager-bookkeeping overhead.

**Verdict — partially.** Batching genuinely helps and VRAMER often scales faster in
*ratio* than native. But native CPU-offload amortizes the *same* selective expert
copy and moves ~1.7× fewer bytes, so it stays faster at every B and budget on this
VM, and a larger MoE budget stops helping once B≥2 (the per-step working set
overflows even 2 GiB). Output stays **byte-identical** to resident across the batch.
The single-stream verdict is softened, not overturned: VRAMER's unambiguous
throughput win still awaits a model that **cannot fit resident at all** — where
native offload simply isn't an option. See [[Roadmap]].
