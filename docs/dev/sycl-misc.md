# SYCL misc kernels and the GPU stub

`kernels_misc.cpp` holds the rest of the device side: rmsnorm and fused quant, the elementwise ops, the conv, the DeltaNet update, rope, routing, combine and Qwen4's hyper-connections. The matrix kernels are in [sycl-kernels.md](sycl-kernels.md), attention in [sycl-attention.md](sycl-attention.md), and the backend that calls these is [gpu-backend.md](gpu-backend.md).

## Norms, elementwise, conv, DeltaNet, rope, routing (kernels_misc)

`kernels_misc.cpp` (Y3a, the `sycl_kernels.h` header): rmsnorm (`sk_rmsnorm`, layouts by row length; `sk_rmsnorm_quant` fused with Q8_0/Q8_K quantization, 256 threads a row, except Q8_0 rows of up to 256 values, which run `rms_wg<16>` (one sub-group a row; includes 128-value rows with `add` or misaligned pointers), and Q8_0 rows of 128 values (the DeltaNet gated norm) which `rms_row128_q8` does with one sub-group a row, 8 values a lane, 4 lanes a block, no local memory (190 -> 22 ms a prompt; `sk_rmsnorm_quant_pick` is the one rule that picks the kernel (row128 only without `add`, aligned, x stride 128), `sk_rmsnorm_quant_last` the kernel the launch switch called (set inside each launcher); the harness case `check_gated_quant` pins both and the CPU-exact bytes, sum and scales); `mul_silu` fuses the gated DeltaNet norm's silu(z)), elementwise ops (`sk_ew` ops 0-4, `sk_ew_ssm`, `sk_ew_quant`), DeltaNet conv fused with silu and the q/k L2 norm (`sk_conv`), the gated DeltaNet update (`sk_gdn`: a sub-group of 16 owns 4 state rows, lane holds 8 contiguous columns; the 4-row strided-column layout spilled (`spill=576` in the IGC dump), the 8- and 16-row contiguous layouts were slow from register pressure, the 8-row strided port of the earlier gdn2 shader is `spill=0` but 10x slower), rope with the F16 KV stores (`sk_rope`), routing (`sk_route`, a sub-group a token) and `sk_combine`.

All share the in-order queue `sk_queue()` of kernels.cpp.

## Hyper-connections (Q4.9a, qwen4exp)

The parts of `model_q4_hc_mix` and `model_q4_hc_combine` (`src/model_qwen4.c`) that are not matrix products; the two products between them are `sk_mm`. No forward pass uses them yet (the GPU still refuses Qwen4).

- `sk_hc_norm`: the RMS norm of each stream with the stream's own weight, one `sk_rmsnorm` launch a stream.
- `sk_hc_split`: the down product's rows to the bottleneck (`silu(row / hc)`) and the inject logits (`row / hc`); bit-exact with the CPU.
- `sk_hc_gate_mix`: mean over the streams of `xn * sigmoid(gate)`, summed stream by stream as the CPU does.
- `sk_hc_combine`: `res[s] += block * 2 * sigmoid(inject[s])`.

The last two are one thread a value (`exp_acc` for the sigmoid). Their test and the rule for the whole mixer: [sycl-kernels.md](sycl-kernels.md#the-composite-mixer-rule-q49a-qwen4exps-hyper-connections).

## Harness and mutations (check_y3a)

Harness cases for every kernel and layout in `check_y3a` (`SYCL_CHECK_Y3A_ONLY=1` skips Y1/Y2, `SYCL_CHECK_CASE=text` filters by kernel name); time with `tools/sycl/y3a_clock_timing.py` (per clock state), mutate with `tools/sycl/y3a_mutate.py`.

## GPU stub for CPU-only builds

`gpu_stub.c` is the GPU backend of a CPU-only build (`-DSLUICE_SYCL=OFF`; the GPU falls back to the CPU with a stderr line); a SYCL build uses `gpu_sycl.cpp` instead.

The SYCL backend it replaces is [gpu-backend.md](gpu-backend.md).
