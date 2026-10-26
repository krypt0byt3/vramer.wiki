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
