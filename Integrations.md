# Integrations

VRAMER is a primitive; these show it driving real engines. All are in the
repository under `examples/` and `docs/`.

## ggml-cuda (verified)

`examples/llamacpp/vramer_ggml_mulmat.cpp` and `vramer_ggml_layer.cpp` run **real
`ggml_mul_mat` on CUDA** with weights paged by VRAMER:

- A **138 MiB** `output.weight` (q8_0) paged through a **72 MiB** budget
  (D2D-gather into a contiguous scratch buffer) — matches the CPU reference to
  **max_abs_diff 1.49e-8**.
- A full transformer block's 7 weights cycled through an **8 MiB / 2-slot** budget
  at **77.8% MRU reuse**, all verified byte-correct.

Build with the `examples/llamacpp/Makefile`.

## llama.cpp adapter (working, end-to-end)

`examples/llamacpp/adapter/` contains a ~7-line fork of `sched_copy_experts`
(`llama-context.cpp`) that routes host-weight H2D copies through a VRAMER pager.

- **Qwen2.5-0.5B-Instruct Q4_K_M** generates **byte-identical** text to the
  full-offload baseline while **206 MiB of FFN weights** are paged through a
  **32 MiB** budget (also demonstrated at 16 MiB).
- Select which tensors to page with
  `-ot "ffn_(down|gate|up)\.weight=CPU"` plus `GGML_OP_OFFLOAD_MIN_BATCH=1`.
- VRAM model buffer dropped **373.73 → 167.60 MiB**; 15.75 GiB of real H2D over 48 tokens.
- Measured decode: **208 tok/s resident → 9.3 tok/s paged** (PCIe-bound — see
  [[Performance and Tuning]]).

Files: `vramer_llama_hook.{h,cpp}`, `llama_cpp_fork.patch`, `build_fork.sh`,
`run_demo.sh`, `README.md`. See `docs/LLAMACPP_ADAPTER.md`.

> The adapter is a **proof of mechanism**: it's node-granular with a blocking gather
> sync, and holds FFN weights twice in host RAM. A production path (layer-granular
> prefetch overlap, a real `ggml_backend_buffer_type` + scheduler hook) is on the
> [[Roadmap]].

## MoE expert paging (Qwen1.5-MoE-A2.7B)

The differentiated case. The llama.cpp hook is **expert-aware**: for a 3-D expert
stack (`blk.N.ffn_*_exps.weight`) it reads the token's routing ids from the split
graph's `MUL_MAT_ID` node — exactly how llama.cpp selects experts — and pages
**only the active experts' slices** from the GGUF. 2-D weights still page whole, so
the dense demo is unchanged (re-verified byte-identical).

Run it (`examples/llamacpp/README_MOE.md`): `GPU=0 bash examples/llamacpp/adapter/run_demo_moe.sh`.

Measured on an A2 (greedy, 64 decode tokens); expert set on host = ~7.9 GiB (~90%
of the model):

| budget | peak VRAM | decode tok/s | % of resident | hit-rate | H2D traffic |
|---|---|---|---|---|---|
| resident (full offload) | 13946 MiB | 62.9 | 100% | — | — |
| paged, 0.5 GiB | 8080 MiB | 3.0 | 4.8% | 50% | 74.9 GiB |
| paged, 2 GiB | 9616 MiB | 3.8 | 6.1% | 60% | 54.2 GiB |
| paged, 4 GiB | 11664 MiB | 5.3 | 8.4% | 70% | 36.5 GiB |

**What's proven:** ~90% of the model kept on host through a 0.5 GiB budget,
**byte-identical** output, only **7.4% of the expert set streamed per token**
(13.5× less than paging the stack whole), and hit-rate climbing 36→70% with budget —
real MoE cross-token locality (a dense paged model has ~0 reuse).

**Speed — overlap shipped, floor documented.** The active experts of a token are a
few scattered slices → several short runs. Originally each run paged with its own
blocking sync; the hook now queues all runs on the paging stream back-to-back and
blocks once, so the transfers pipeline. Byte-identical, same `bytes_h2d`:

| budget | synchronous tok/s | overlapped tok/s | change |
|---|---|---|---|
| 512 MiB | 2.89 | **4.01** | **+39%** |
| 2048 MiB | 3.85 | **4.86** | **+26%** |
| 4096 MiB | ~6.7 | ~6.9 | ~0 (little left to hide) |

The gain is largest at tight budgets (H2D-dominated) and vanishes at high hit-rate.
**Two limits remain, honestly:** (1) ~510–590 MiB of active experts must cross PCIe
per token → even at the ~12 GiB/s wall that's a **~20 tok/s absolute ceiling** for
this 14 B model (~3× below the 62.9 resident path); (2) the pager's page-granular
staging currently achieves only ~4 GiB/s of that wall — multi-worker async staging +
expert-sized pages is the next core lever ([[Roadmap]] 3a). Intra-layer overlap with
the same layer's compute isn't available here (recovering routing ids needs a backend
sync that drains that layer first), and cross-layer prefetch is impossible by data
dependency.

## QLoRA fine-tuning (skeleton)

`docs/QLORA_ADAPTER.md` describes the natural fit: a frozen 4-bit base is read-only
and layer-ordered, so it pages cleanly, while the small LoRA adapters stay resident
and trainable. Full fine-tuning is **not** supported as-is (no optimizer write-back
path yet).

## Planner & profiles

`vramer plan` is a streaming-cost estimator you can run **without a GPU**:

- `--matrix` — sweep quant × batch
- `--pcie-sweep` — sensitivity to bandwidth
- `--quant {fp16,q8,q4,q4_k}`, `--pinned/--pageable`, `--gpus`, `--bandwidth`

Profiles live in `profiles/` under two schemas (`vramer-hw-profile/1`,
`vramer-model-profile/1`): `current-machine`, `qwen14b`, `llama-70b`,
`mixtral-8x7b`. Example: 70B q4 on the A2 rig ≈ **1.95 tok/s** at batch 1,
≈ **62.6 tok/s** aggregate at batch 32.

The same planner is exposed in Python: `from vramer import plan;
plan.estimate(...)` returns a dict (throughput under key `decode_tok_s`).
