// Phase 0 Lunar Lake Intel NPU 4 Go/No-Go benchmark tool.
//
// Subcommands (flags may be combined, or use --all):
//   --info        : Level Zero driver/device/extension/compiler/options/telemetry report
//   --zero-copy   : GPU -> NPU -> GPU bit-exact FP16 round-trip via shared mmap VA
//   --prefill     : Qwen4-35B-A3B dense GEMM & shared-expert MLP shapes (NPU vs Arc 140V)
//   --contention  : Sustained 12-15 s PL1/LPDDR5X contention (Arms A/B/C/D, early/steady)
//   --vision      : Static ViT/SigLIP 24L/27L encoder benchmark (NPU vs Arc 140V + desktop proxy)
//   --all         : Run all five suites
//
// Options:
//   --turbo               : Enable NPU_TURBO="YES" compiler flag and turbo command queue
//   --hint <l|t|none>     : PERFORMANCE_HINT (latency, throughput, or none)
//   --shexp-prec <p>      : Contention NPU shared-expert precision (fp16|w8|w4|w8a8; default fp16)
//   --rounds N            : Alternating rounds for --contention (default 3)
//   --duration S          : Seconds per arm for --contention (default 15)
//   --vision-chunk K      : Force chunk size (layers/graph) for --vision (0 = auto)
//   --cache-dir DIR       : Optional native blob cache directory
//
// IMPORTANT: Always calls zeInit(0) BEFORE sy_available() so SYCL does not hide VPU.

#include "npu_ctx.hpp"
#include "ov_ir_builder.hpp"

#include "sycl/kernels_xe2.h"
#include "sycl/sycl_dev.hpp"
#include "sycl/sycl_kernels.h"
extern "C" {
#include "gguf.h"
#include "sycl/sycl_mem.h"
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct CliArgs {
    bool do_info = false;
    bool do_zerocopy = false;
    bool do_prefill = false;
    bool do_contention = false;
    bool do_vision = false;
    bool turbo = false;
    bool skip_gpu_prefill = false;
    std::string hint;
    npu_ir::Prec shexp_prec = npu_ir::Prec::FP16;
    int rounds = 3;
    double duration_s = 15.0;
    int vision_chunk = 0; // 0 = auto
    std::string cache_dir;
};

struct LatencyStats {
    double min_v = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double max_v = 0.0;
};

LatencyStats calc_stats(std::vector<double> v) {
    if (v.empty()) return {};
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    const size_t i95 = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
    return {v.front(), v[n / 2], v[i95], v.back()};
}

static void fill_bf16_rand(uint16_t *dst, size_t n, uint32_t seed) {
    npu_ir::Rng rng(seed);
    for (size_t i = 0; i < n; ++i) {
        const float f = rng.uniform(-0.08f, 0.08f);
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        dst[i] = static_cast<uint16_t>(u >> 16);
    }
}

static void fill_f32_rand(float *dst, size_t n, uint32_t seed, float range = 0.2f) {
    npu_ir::Rng rng(seed);
    for (size_t i = 0; i < n; ++i) dst[i] = rng.uniform(-range, range);
}

static void fill_xe2_rand(uint32_t type, uint8_t *p0, uint16_t *p1, int n_in, int n_rows, uint32_t seed) {
    npu_ir::Rng rng(seed);
    const size_t b0 = static_cast<size_t>(n_rows) * xe2_plane_row_bytes(type, 0, n_in);
    for (size_t i = 0; i < b0; ++i) {
        rng.s = rng.s * 1664525u + 1013904223u;
        p0[i] = static_cast<uint8_t>((rng.s >> 16) & 0xffu);
    }
    const size_t sc_cnt = static_cast<size_t>(n_rows) * static_cast<size_t>(n_in / 32);
    for (size_t i = 0; i < sc_cnt; ++i) p1[i] = npu_ir::f32_to_f16(rng.uniform(0.0005f, 0.004f));
}

static void gpu_f32_to_f16(sycl::queue &q, const float *src, sycl::half *dst, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        dst[i] = static_cast<sycl::half>(src[i]);
    });
}

static void gpu_f16_add_to_f32(sycl::queue &q, const sycl::half *src, float *dst, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        dst[i] += static_cast<float>(src[i]);
    });
}

static void gpu_layernorm(sycl::queue &q, const float *x, float *y, int S, int D, float eps = 1e-5f) {
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(S) * 128, 128), [=](sycl::nd_item<1> it) {
        const int s = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(s) * static_cast<size_t>(D);
        float *yr = y + static_cast<size_t>(s) * static_cast<size_t>(D);
        float sum = 0.0f;
        for (int d = tid; d < D; d += 128) sum += xr[d];
        const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(D);
        float vs = 0.0f;
        for (int d = tid; d < D; d += 128) {
            const float diff = xr[d] - mean;
            vs += diff * diff;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), vs, sycl::plus<float>()) / static_cast<float>(D) + eps);
        for (int d = tid; d < D; d += 128) yr[d] = (xr[d] - mean) * inv;
    });
}

static void gpu_gelu_erf(sycl::queue &q, float *x, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865475f));
    });
}

static void gpu_add_inplace(sycl::queue &q, float *dst, const float *src, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        dst[i] += src[i];
    });
}

// Straightforward bidirectional multi-head attention on SYCL (for ViT/SigLIP GPU baseline).
static void gpu_vit_attn(sycl::queue &q, const float *Q, const float *K, const float *V,
                         float *out, int S, int D, int H, int HD) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    constexpr int WG = 64;
    sycl::range<2> global(static_cast<size_t>(H) * static_cast<size_t>(S), WG);
    sycl::range<2> local(1, WG);
    q.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> it) {
        const int hs = static_cast<int>(it.get_group(0));
        const int h = hs / S;
        const int i = hs % S;
        const int tid = static_cast<int>(it.get_local_id(1));
        const float *qi = Q + static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
        float *oi = out + static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);

        // Two-pass stable softmax over keys j=0..S-1 (uses small local q cache in registers).
        float mx = -1e30f;
        for (int j = 0; j < S; ++j) {
            const float *kj = K + static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
            float part = 0.0f;
            for (int d = tid; d < HD; d += WG) part += qi[d] * kj[d];
            const float dot = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>()) * scale;
            if (dot > mx) mx = dot;
        }
        float lsum = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int j = 0; j < S; ++j) {
            const float *kj = K + static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
            const float *vj = V + static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(h) * static_cast<size_t>(HD);
            float part = 0.0f;
            for (int d = tid; d < HD; d += WG) part += qi[d] * kj[d];
            const float dot = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>()) * scale;
            const float w = sycl::exp(dot - mx);
            lsum += w;
            if (tid < HD) acc0 += w * vj[tid];
            if (tid + WG < HD) acc1 += w * vj[tid + WG];
        }
        const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        if (tid < HD) oi[tid] = acc0 * inv;
        if (tid + WG < HD) oi[tid + WG] = acc1 * inv;
    });
}

// ---------------- --info ----------------
static void run_info(const npu_rt::NpuCtx &npu) {
    printf("=== NPU / GPU / Telemetry Info ===\n");
    printf("GPU Device   : %s\n", sy_device_name());
    npu.print_info();
    auto snap = npu_rt::take_sys_snapshot();
    auto pr = npu_rt::probe_power_info();
    printf("Clocks       : NPU cur=%d MHz max=%d MHz busy=%" PRIu64 " us | GPU act=%d cur=%d rp0=%d MHz idle=%" PRIu64 " ms\n",
           snap.npu_freq_mhz, snap.npu_max_freq_mhz, snap.npu_busy_us,
           snap.gpu_act_mhz, snap.gpu_cur_mhz, snap.gpu_rp0_mhz, snap.gpu_idle_ms);
    printf("NPU MemUtil  : %d bytes\n", snap.npu_mem_util_bytes);
    printf("Thermal      : coretemp=%.1f C (%s)\n", snap.coretemp_c, pr.coretemp_path.c_str());
    printf("Power Probe  : rapl0_pl1=%d uW (%.1f W) | rapl1_pl1=%d uW | rapl0_energy_readable=%s | BAT0=%s (%d uW)\n",
           pr.rapl0_pl1_uw, pr.rapl0_pl1_uw > 0 ? pr.rapl0_pl1_uw * 1e-6 : -1.0,
           pr.rapl1_pl1_uw,
           pr.rapl0_energy_readable ? "yes" : "no (permission denied)",
           pr.bat0_status.empty() ? "unknown" : pr.bat0_status.c_str(),
           pr.bat0_power_uw);
    printf("CPU Note     : /proc/stat foreign load threshold: <5.0 s/min = quiet, >=5.0 s/min = desktop drawing\n");
}

// ---------------- --zero-copy ----------------
static bool run_zerocopy_case(npu_rt::NpuCtx &npu, const CliArgs &args,
                              const char *label, int64_t rows, int64_t cols,
                              int warmup, int iters) {
    sycl::queue &gq = sy_queue();
    ze_context_handle_t gctx = sy_ze_context();

    const size_t n_elem = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t tensor_bytes = n_elem * sizeof(sycl::half);
    const size_t page = 4096;
    const size_t slot_bytes = (tensor_bytes + page - 1) & ~(page - 1);
    const size_t total_bytes = 2 * slot_bytes + page;

    npu_rt::SharedBuf sb;
    if (!sb.init(gctx, npu.ctx, total_bytes)) {
        printf("  [%s] FAIL shared mmap import (grc=0x%x nrc=0x%x)\n",
               label, static_cast<unsigned>(sb.gpu_rc), static_cast<unsigned>(sb.npu_rc));
        return false;
    }

    auto *x_ptr = static_cast<sycl::half *>(sb.ptr);
    auto *y_ptr = reinterpret_cast<sycl::half *>(static_cast<uint8_t *>(sb.ptr) + slot_bytes);
    auto *status = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(sb.ptr) + 2 * slot_bytes);

    npu_rt::BuildOpts bopts;
    bopts.turbo = args.turbo;
    bopts.hint = args.hint;
    bopts.cache_dir = args.cache_dir;
    auto ir = npu_ir::build_scale_add(rows, cols);
    auto g = npu.compile_or_load(std::string("zc_") + std::to_string(rows) + "x" + std::to_string(cols), ir, bopts);
    if (!g.valid()) {
        printf("  [%s] COMPILE FAIL: %s\n", label, g.error.c_str());
        return false;
    }
    if (!npu.prepare_exec(g, {x_ptr, y_ptr}, npu.cmdl_exec)) {
        printf("  [%s] PREPARE FAIL: %s\n", label, npu.last_error.c_str());
        return false;
    }

    ze_command_queue_handle_t nq = npu.queue(args.turbo);
    std::vector<double> t_gpu_w, t_npu, t_gpu_r, t_tot;
    uint32_t mismatches = 0;

    for (int it = -warmup; it < iters; ++it) {
        const float bias = static_cast<float>(it & 7) * 0.125f;
        status[0] = 0;
        const double t0 = npu_rt::now_us();
        gq.parallel_for(sycl::range<1>(n_elem), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const float v = static_cast<float>(static_cast<int>(i & 255) - 128) * 0.03125f + bias;
            x_ptr[i] = static_cast<sycl::half>(v);
        }).wait();
        const double t1 = npu_rt::now_us();
        if (!npu.exec_sync(nq, npu.cmdl_exec)) {
            printf("  [%s] NPU exec failed!\n", label);
            return false;
        }
        const double t2 = npu_rt::now_us();
        gq.parallel_for(sycl::range<1>(n_elem), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const float v = static_cast<float>(static_cast<int>(i & 255) - 128) * 0.03125f + bias;
            const sycl::half hx = static_cast<sycl::half>(v);
            const sycl::half exp_h = static_cast<sycl::half>(static_cast<sycl::half>(hx * sycl::half(2.0f)) + sycl::half(1.0f));
            if (sycl::bit_cast<uint16_t>(y_ptr[i]) != sycl::bit_cast<uint16_t>(exp_h)) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> cnt(status[0]);
                cnt.fetch_add(1u);
            }
        }).wait();
        const double t3 = npu_rt::now_us();
        mismatches += status[0];
        if (it >= 0) {
            t_gpu_w.push_back(t1 - t0);
            t_npu.push_back(t2 - t1);
            t_gpu_r.push_back(t3 - t2);
            t_tot.push_back(t3 - t0);
        }
    }

    auto sw = calc_stats(t_gpu_w), sn = calc_stats(t_npu), sr = calc_stats(t_gpu_r), st = calc_stats(t_tot);
    printf("\n[%s] tensor=%zu KiB ([%ld,%ld] FP16) | same_va=PASS | bit_exact=%s (mismatches=%u)\n",
           label, tensor_bytes >> 10, static_cast<long>(rows), static_cast<long>(cols),
           mismatches == 0 ? "PASS" : "FAIL", mismatches);
    printf("  compile=%.1f ms reload=%.2f ms init=%.2f ms blob=%.1f KiB\n",
           g.compile_ms, g.reload_ms, g.init_ms, static_cast<double>(g.blob_bytes) / 1024.0);
    printf("  GPU write+wait (us): min=%7.1f p50=%7.1f p95=%7.1f max=%7.1f\n", sw.min_v, sw.p50, sw.p95, sw.max_v);
    printf("  NPU exec +wait (us): min=%7.1f p50=%7.1f p95=%7.1f max=%7.1f\n", sn.min_v, sn.p50, sn.p95, sn.max_v);
    printf("  GPU verif+wait (us): min=%7.1f p50=%7.1f p95=%7.1f max=%7.1f\n", sr.min_v, sr.p50, sr.p95, sr.max_v);
    printf("  Total RT       (us): min=%7.1f p50=%7.1f p95=%7.1f max=%7.1f\n", st.min_v, st.p50, st.p95, st.max_v);
    // Destruction order: g destroyed before sb (local stack reverse order).
    return mismatches == 0;
}

static bool run_zero_copy(npu_rt::NpuCtx &npu, const CliArgs &args) {
    printf("\n=== Zero-Copy Round-Trip (turbo=%s hint=%s) ===\n",
           args.turbo ? "YES" : "NO", args.hint.empty() ? "default" : args.hint.c_str());
    bool ok = true;
    ok &= run_zerocopy_case(npu, args, "64 KiB", 128, 256, 10, 100);
    ok &= run_zerocopy_case(npu, args, "8 MiB", 2048, 2048, 10, 100);
    ok &= run_zerocopy_case(npu, args, "16 MiB", 2048, 4096, 10, 100);
    return ok;
}

// ---------------- Numerical self-check ----------------
static void run_accuracy_check(npu_rt::NpuCtx &npu, const CliArgs &args) {
    printf("\n--- Numerical Self-Check vs CPU FP32 Ref ---\n");
    npu_rt::BuildOpts bopts;
    bopts.turbo = args.turbo;
    bopts.hint = args.hint;
    bopts.cache_dir = args.cache_dir;
    ze_command_queue_handle_t nq = npu.queue(args.turbo);

    const int M = 64, K = 512, N = 512;
    npu_ir::Rng rng(42u);
    std::vector<float> X(static_cast<size_t>(M) * static_cast<size_t>(K));
    for (float &v : X) v = npu_ir::f16_to_f32(npu_ir::f32_to_f16(rng.uniform(-0.2f, 0.2f)));

    auto *xh = static_cast<uint16_t *>(npu.alloc_host(X.size() * 2));
    auto *yh = static_cast<uint16_t *>(npu.alloc_host(static_cast<size_t>(M) * static_cast<size_t>(N) * 2));
    for (size_t i = 0; i < X.size(); ++i) xh[i] = npu_ir::f32_to_f16(X[i]);

    for (npu_ir::Prec p : {npu_ir::Prec::FP16, npu_ir::Prec::W8, npu_ir::Prec::W4, npu_ir::Prec::W8A8}) {
        std::vector<float> W;
        auto ir = npu_ir::build_matmul(M, K, N, p, 101u, &W);
        auto ref = npu_ir::ref_matmul(X, W, M, K, N);
        auto g = npu.compile_or_load(std::string("acc_mm_") + npu_ir::prec_name(p), ir, bopts);
        if (!g.valid()) {
            printf("  MatMul %-4s [64,512]x[512,512]^T: COMPILE FAIL (%s)\n", npu_ir::prec_name(p), g.error.c_str());
            continue;
        }
        memset(yh, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * 2);
        if (npu.prepare_exec(g, {xh, yh}, npu.cmdl_exec) && npu.exec_sync(nq, npu.cmdl_exec)) {
            auto e = npu_ir::compare_f16(yh, ref);
            printf("  MatMul %-4s [64,512]x[512,512]^T: max_abs=%.5f rmse=%.5f rel_l2=%.5f\n",
                   npu_ir::prec_name(p), e.max_abs, e.rmse, e.rel_l2);
        } else {
            printf("  MatMul %-4s: EXEC FAIL\n", npu_ir::prec_name(p));
        }
    }

    const int SM = 64, SH = 512, SI = 1024;
    auto *syh = static_cast<uint16_t *>(npu.alloc_host(static_cast<size_t>(SM) * static_cast<size_t>(SH) * 2));
    for (npu_ir::Prec p : {npu_ir::Prec::FP16, npu_ir::Prec::W8, npu_ir::Prec::W4}) {
        std::vector<float> Wg, Wu, Wd;
        auto ir = npu_ir::build_swiglu_mlp(SM, SH, SI, p, 202u, &Wg, &Wu, &Wd);
        auto ref = npu_ir::ref_swiglu(X, Wg, Wu, Wd, SM, SH, SI);
        auto g = npu.compile_or_load(std::string("acc_swi_") + npu_ir::prec_name(p), ir, bopts);
        if (!g.valid()) {
            printf("  SwiGLU %-4s [64,512->1024->512]: COMPILE FAIL (%s)\n", npu_ir::prec_name(p), g.error.c_str());
            continue;
        }
        memset(syh, 0, static_cast<size_t>(SM) * static_cast<size_t>(SH) * 2);
        if (npu.prepare_exec(g, {xh, syh}, npu.cmdl_exec) && npu.exec_sync(nq, npu.cmdl_exec)) {
            auto e = npu_ir::compare_f16(syh, ref);
            printf("  SwiGLU %-4s [64,512->1024->512]: max_abs=%.5f rmse=%.5f rel_l2=%.5f\n",
                   npu_ir::prec_name(p), e.max_abs, e.rmse, e.rel_l2);
        } else {
            printf("  SwiGLU %-4s: EXEC FAIL\n", npu_ir::prec_name(p));
        }
    }
    npu.free_host(syh);
    npu.free_host(yh);
    npu.free_host(xh);
}

// ---------------- --prefill ----------------
struct PrefillShape {
    const char *name;
    bool is_swiglu;
    int K; // H for swiglu
    int N; // I for swiglu
};

static const PrefillShape PREFILL_SHAPES[] = {
    {"shexp_gate", false, 2048, 512},
    {"shexp_up",   false, 2048, 512},
    {"shexp_down", false, 512,  2048},
    {"shexp_mlp",  true,  2048, 512},
    {"dn_wqkv",    false, 2048, 8192},
    {"ssm_out",    false, 4096, 2048},
};

static double time_npu_graph(npu_rt::NpuCtx &npu, ze_command_queue_handle_t nq,
                             int warmup, int min_iters, double min_sample_ms,
                             npu_rt::TelemetrySummary &tsum) {
    for (int i = 0; i < warmup; ++i) {
        if (!npu.exec_sync(nq, npu.cmdl_exec)) return -1.0;
    }
    npu_rt::TelemetryPoller poller(40);
    poller.start();
    std::vector<double> ts;
    const double t_begin = npu_rt::now_ms();
    while (static_cast<int>(ts.size()) < min_iters || (npu_rt::now_ms() - t_begin) < min_sample_ms) {
        const double t0 = npu_rt::now_ms();
        if (!npu.exec_sync(nq, npu.cmdl_exec)) { poller.stop(); return -1.0; }
        ts.push_back(npu_rt::now_ms() - t0);
        if (ts.size() >= 200) break;
    }
    poller.stop();
    tsum = poller.summarize_all();
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

template <class F>
static double time_gpu_fn(F fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; ++i) { fn(); sk_wait(); }
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const double t0 = npu_rt::now_ms();
        fn();
        sk_wait();
        ts.push_back(npu_rt::now_ms() - t0);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static void run_prefill(npu_rt::NpuCtx &npu, const CliArgs &args) {
    printf("\n=== Qwen4-35B-A3B Prefill Shapes (turbo=%s hint=%s) ===\n",
           args.turbo ? "YES" : "NO", args.hint.empty() ? "default" : args.hint.c_str());
    run_accuracy_check(npu, args);

    npu_rt::BuildOpts bopts;
    bopts.turbo = args.turbo;
    bopts.hint = args.hint;
    bopts.cache_dir = args.cache_dir;
    ze_command_queue_handle_t nq = npu.queue(args.turbo);

    printf("\n--- NPU Results ---\n");
    printf("%-11s %4s %4s | %8s %7s %7s %7s | %8s %7s | %7s %6s\n",
           "shape", "M", "prec", "comp_ms", "rld_ms", "init_ms", "blob_MB",
           "exec_ms", "TFL/OPS", "npu_MHz", "busy%");

    for (const auto &sh : PREFILL_SHAPES) {
        for (int M : {512, 1024, 2048}) {
            const size_t in_elems = static_cast<size_t>(M) * static_cast<size_t>(sh.K);
            const size_t out_elems = static_cast<size_t>(M) * static_cast<size_t>(sh.is_swiglu ? sh.K : sh.N);
            auto *xh = static_cast<uint16_t *>(npu.alloc_host(in_elems * 2));
            auto *yh = static_cast<uint16_t *>(npu.alloc_host(out_elems * 2));
            for (size_t i = 0; i < std::min<size_t>(in_elems, 4096); ++i) xh[i] = npu_ir::f32_to_f16(0.05f);

            const double flops = sh.is_swiglu ? npu_ir::swiglu_flops(M, sh.K, sh.N)
                                              : npu_ir::matmul_flops(M, sh.K, sh.N);
            for (npu_ir::Prec p : {npu_ir::Prec::FP16, npu_ir::Prec::W8, npu_ir::Prec::W4, npu_ir::Prec::W8A8}) {
                std::string label = std::string("pf_") + sh.name + "_M" + std::to_string(M) + "_" + npu_ir::prec_name(p);
                npu_ir::IRBuilder ir = sh.is_swiglu
                                           ? npu_ir::build_swiglu_mlp(M, sh.K, sh.N, p, 300u + static_cast<uint32_t>(M))
                                           : npu_ir::build_matmul(M, sh.K, sh.N, p, 400u + static_cast<uint32_t>(M));
                auto g = npu.compile_or_load(label, ir, bopts);
                if (!g.valid()) {
                    printf("%-11s %4d %4s | FAIL: %s\n", sh.name, M, npu_ir::prec_name(p), g.error.c_str());
                    continue;
                }
                if (!npu.prepare_exec(g, {xh, yh}, npu.cmdl_exec)) {
                    printf("%-11s %4d %4s | PREPARE FAIL: %s\n", sh.name, M, npu_ir::prec_name(p), npu.last_error.c_str());
                    continue;
                }
                npu_rt::TelemetrySummary tsum;
                const double exec_ms = time_npu_graph(npu, nq, 4, 15, 250.0, tsum);
                const double tflops = (exec_ms > 0.0) ? (flops / (exec_ms * 1e-3) * 1e-12) : 0.0;
                printf("%-11s %4d %4s | %8.1f %7.2f %7.2f %7.2f | %8.3f %7.2f | %7.0f %5.1f%%\n",
                       sh.name, M, npu_ir::prec_name(p),
                       g.compile_ms, g.reload_ms, g.init_ms, static_cast<double>(g.blob_bytes) / (1024.0 * 1024.0),
                       exec_ms, tflops, tsum.npu_freq_mean, tsum.npu_busy_pct);
                fflush(stdout);
            }
            npu.free_host(yh);
            npu.free_host(xh);
        }
    }

    if (args.skip_gpu_prefill) return;

    printf("\n--- Arc 140V GPU Baseline (sluice own SYCL kernels: sk_mm BF16, sk_xe2_mm XE2_Q8/Q4) ---\n");
    printf("%-11s %4s %6s | %8s %7s\n", "shape", "M", "kernel", "exec_ms", "TFL/OPS");

    for (const auto &sh : PREFILL_SHAPES) {
        const int maxM = 2048;
        if (!sh.is_swiglu) {
            const size_t w_bf16_n = static_cast<size_t>(sh.N) * static_cast<size_t>(sh.K);
            auto *w_bf16 = static_cast<uint16_t *>(sy_alloc_shared(w_bf16_n * 2));
            auto *x_f32 = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(sh.K) * 4));
            auto *y_f32 = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(sh.N) * 4));
            auto *q_i8 = static_cast<int8_t *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(sh.K)));
            auto *d_f32 = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(sh.K / 32) * 4));
            fill_bf16_rand(w_bf16, w_bf16_n, 17u);
            fill_f32_rand(x_f32, static_cast<size_t>(maxM) * static_cast<size_t>(sh.K), 23u);
            sk_quant_q8_0(x_f32, q_i8, d_f32, maxM * sh.K);
            sk_wait();

            auto *q8_p0 = static_cast<uint8_t *>(sy_alloc_shared(static_cast<size_t>(sh.N) * xe2_plane_row_bytes(T_XE2_Q8, 0, sh.K)));
            auto *q8_p1 = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(sh.N) * xe2_plane_row_bytes(T_XE2_Q8, 1, sh.K)));
            auto *q4_p0 = static_cast<uint8_t *>(sy_alloc_shared(static_cast<size_t>(sh.N) * xe2_plane_row_bytes(T_XE2_Q4, 0, sh.K)));
            auto *q4_p1 = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(sh.N) * xe2_plane_row_bytes(T_XE2_Q4, 1, sh.K)));
            fill_xe2_rand(T_XE2_Q8, q8_p0, q8_p1, sh.K, sh.N, 31u);
            fill_xe2_rand(T_XE2_Q4, q4_p0, q4_p1, sh.K, sh.N, 37u);

            for (int M : {512, 1024, 2048}) {
                const double flops = npu_ir::matmul_flops(M, sh.K, sh.N);
                const size_t rb = static_cast<size_t>(sh.K) * 2;
                double ms_bf = time_gpu_fn([&] { sk_mm(T_BF16, w_bf16, rb, x_f32, nullptr, nullptr, y_f32, sh.K, sh.N, M); });
                printf("%-11s %4d %6s | %8.3f %7.2f\n", sh.name, M, "BF16", ms_bf, flops / (ms_bf * 1e-3) * 1e-12);
                double ms_q8 = time_gpu_fn([&] { sk_xe2_mm(T_XE2_Q8, q8_p0, q8_p1, nullptr, q_i8, d_f32, y_f32, sh.K, sh.N, M); });
                printf("%-11s %4d %6s | %8.3f %7.2f\n", sh.name, M, "XE2_Q8", ms_q8, flops / (ms_q8 * 1e-3) * 1e-12);
                double ms_q4 = time_gpu_fn([&] { sk_xe2_mm(T_XE2_Q4, q4_p0, q4_p1, nullptr, q_i8, d_f32, y_f32, sh.K, sh.N, M); });
                printf("%-11s %4d %6s | %8.3f %7.2f\n", sh.name, M, "XE2_Q4", ms_q4, flops / (ms_q4 * 1e-3) * 1e-12);
                fflush(stdout);
            }
            sy_free(q4_p1); sy_free(q4_p0); sy_free(q8_p1); sy_free(q8_p0);
            sy_free(d_f32); sy_free(q_i8); sy_free(y_f32); sy_free(x_f32); sy_free(w_bf16);
        } else {
            const int H = sh.K, I = sh.N;
            auto *wg = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(I) * static_cast<size_t>(H) * 2));
            auto *wu = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(I) * static_cast<size_t>(H) * 2));
            auto *wd = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(H) * static_cast<size_t>(I) * 2));
            auto *x = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(H) * 4));
            auto *gbuf = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(I) * 4));
            auto *ubuf = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(I) * 4));
            auto *abuf = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(I) * 4));
            auto *y = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(maxM) * static_cast<size_t>(H) * 4));
            fill_bf16_rand(wg, static_cast<size_t>(I) * static_cast<size_t>(H), 41u);
            fill_bf16_rand(wu, static_cast<size_t>(I) * static_cast<size_t>(H), 43u);
            fill_bf16_rand(wd, static_cast<size_t>(H) * static_cast<size_t>(I), 47u);
            fill_f32_rand(x, static_cast<size_t>(maxM) * static_cast<size_t>(H), 53u);

            for (int M : {512, 1024, 2048}) {
                const double flops = npu_ir::swiglu_flops(M, H, I);
                double ms = time_gpu_fn([&] {
                    sk_mm(T_BF16, wg, static_cast<size_t>(H) * 2, x, nullptr, nullptr, gbuf, H, I, M);
                    sk_mm(T_BF16, wu, static_cast<size_t>(H) * 2, x, nullptr, nullptr, ubuf, H, I, M);
                    sk_ew(1, gbuf, abuf, ubuf, nullptr, static_cast<size_t>(M) * static_cast<size_t>(I), 0);
                    sk_mm(T_BF16, wd, static_cast<size_t>(I) * 2, abuf, nullptr, nullptr, y, I, H, M);
                });
                printf("%-11s %4d %6s | %8.3f %7.2f\n", sh.name, M, "BF16", ms, flops / (ms * 1e-3) * 1e-12);
                fflush(stdout);
            }
            sy_free(y); sy_free(abuf); sy_free(ubuf); sy_free(gbuf); sy_free(x);
            sy_free(wd); sy_free(wu); sy_free(wg);
        }
    }
}

// ---------------- --contention ----------------
struct GpuLayerSim {
    static constexpr int M = 2048;
    static constexpr int H = 2048;
    static constexpr int I_SH = 512;
    static constexpr int N_SLOTS = 8; // rotate routed MoE proxy weights (~192 MiB) for real LPDDR5X traffic

    // Dense BF16 weights
    uint16_t *w_wqkv = nullptr;   // 8192 x 2048
    uint16_t *w_wgate = nullptr;  // 4096 x 2048
    uint16_t *w_ssmo = nullptr;   // 2048 x 4096
    uint16_t *w_hcdn = nullptr;   // 260 x 8192
    uint16_t *w_hcup = nullptr;   // 8192 x 256
    // Shared expert BF16 weights
    uint16_t *w_shg = nullptr;    // 512 x 2048
    uint16_t *w_shu = nullptr;    // 512 x 2048
    uint16_t *w_shd = nullptr;    // 2048 x 512
    // Routed MoE proxy pool (XE2_Q4): N_SLOTS sets of 8 experts worth (8*512=4096 rows)
    uint8_t *moe_gu_p0[N_SLOTS] = {};
    uint16_t *moe_gu_p1[N_SLOTS] = {};
    uint8_t *moe_d_p0[N_SLOTS] = {};
    uint16_t *moe_d_p1[N_SLOTS] = {};
    // Activations
    float *x_cur = nullptr;       // [2048, 2048]
    float *x_hc = nullptr;        // [2048, 8192]
    float *y_8k = nullptr;        // [2048, 8192]
    float *y_4k = nullptr;        // [2048, 4096]
    float *y_2k = nullptr;        // [2048, 2048]
    float *sh_g = nullptr;        // [2048, 512]
    float *sh_u = nullptr;        // [2048, 512]
    float *sh_a = nullptr;        // [2048, 512]
    float *sh_out = nullptr;      // [2048, 2048]
    int8_t *q_in = nullptr;       // [2048, 2048]
    float *d_in = nullptr;        // [2048, 64]
    int8_t *q_mid = nullptr;      // [2048, 4096]
    float *d_mid = nullptr;       // [2048, 128]
    int slot = 0;

    bool init() {
        auto alloc_bf = [](size_t n, uint32_t seed) -> uint16_t * {
            auto *p = static_cast<uint16_t *>(sy_alloc_shared(n * 2));
            if (p) fill_bf16_rand(p, n, seed);
            return p;
        };
        w_wqkv = alloc_bf(8192ull * 2048, 11u);
        w_wgate = alloc_bf(4096ull * 2048, 13u);
        w_ssmo = alloc_bf(2048ull * 4096, 17u);
        w_hcdn = alloc_bf(260ull * 8192, 19u);
        w_hcup = alloc_bf(8192ull * 256, 23u);
        w_shg = alloc_bf(512ull * 2048, 29u);
        w_shu = alloc_bf(512ull * 2048, 31u);
        w_shd = alloc_bf(2048ull * 512, 37u);

        const size_t gu_r0 = xe2_plane_row_bytes(T_XE2_Q4, 0, 2048);
        const size_t gu_r1 = xe2_plane_row_bytes(T_XE2_Q4, 1, 2048);
        const size_t d_r0 = xe2_plane_row_bytes(T_XE2_Q4, 0, 4096);
        const size_t d_r1 = xe2_plane_row_bytes(T_XE2_Q4, 1, 4096);
        for (int s = 0; s < N_SLOTS; ++s) {
            moe_gu_p0[s] = static_cast<uint8_t *>(sy_alloc_shared(4096ull * gu_r0));
            moe_gu_p1[s] = static_cast<uint16_t *>(sy_alloc_shared(4096ull * gu_r1));
            moe_d_p0[s] = static_cast<uint8_t *>(sy_alloc_shared(2048ull * d_r0));
            moe_d_p1[s] = static_cast<uint16_t *>(sy_alloc_shared(2048ull * d_r1));
            if (!moe_gu_p0[s] || !moe_gu_p1[s] || !moe_d_p0[s] || !moe_d_p1[s]) return false;
            fill_xe2_rand(T_XE2_Q4, moe_gu_p0[s], moe_gu_p1[s], 2048, 4096, 100u + static_cast<uint32_t>(s));
            fill_xe2_rand(T_XE2_Q4, moe_d_p0[s], moe_d_p1[s], 4096, 2048, 200u + static_cast<uint32_t>(s));
        }

        x_cur = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 2048 * 4));
        x_hc = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 8192 * 4));
        y_8k = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 8192 * 4));
        y_4k = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 4096 * 4));
        y_2k = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 2048 * 4));
        sh_g = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 512 * 4));
        sh_u = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 512 * 4));
        sh_a = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 512 * 4));
        sh_out = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 2048 * 4));
        q_in = static_cast<int8_t *>(sy_alloc_shared(static_cast<size_t>(M) * 2048));
        d_in = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 64 * 4));
        q_mid = static_cast<int8_t *>(sy_alloc_shared(static_cast<size_t>(M) * 4096));
        d_mid = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(M) * 128 * 4));
        if (!x_cur || !x_hc || !y_8k || !y_4k || !y_2k || !sh_g || !sh_u || !sh_a || !sh_out ||
            !q_in || !d_in || !q_mid || !d_mid) return false;
        fill_f32_rand(x_cur, static_cast<size_t>(M) * 2048, 59u);
        fill_f32_rand(x_hc, static_cast<size_t>(M) * 8192, 61u);
        sk_quant_q8_0(x_cur, q_in, d_in, M * 2048);
        sk_quant_q8_0(y_4k, q_mid, d_mid, M * 4096);
        sk_wait();
        return true;
    }

    void enqueue_remaining() {
        const int s = slot;
        slot = (slot + 1) % N_SLOTS;
        sk_mm(T_BF16, w_hcdn, 8192 * 2, x_hc, nullptr, nullptr, y_4k, 8192, 260, M);
        sk_mm(T_BF16, w_hcup, 256 * 2, y_4k, nullptr, nullptr, y_8k, 256, 8192, M);
        sk_mm(T_BF16, w_wqkv, 2048 * 2, x_cur, nullptr, nullptr, y_8k, 2048, 8192, M);
        sk_mm(T_BF16, w_wgate, 2048 * 2, x_cur, nullptr, nullptr, y_4k, 2048, 4096, M);
        sk_mm(T_BF16, w_ssmo, 4096 * 2, y_4k, nullptr, nullptr, y_2k, 4096, 2048, M);
        // Routed MoE proxy (XE2_Q4 rotating across N_SLOTS distinct weight pools)
        sk_xe2_mm(T_XE2_Q4, moe_gu_p0[s], moe_gu_p1[s], nullptr, q_in, d_in, y_4k, 2048, 4096, M);
        sk_xe2_mm(T_XE2_Q4, moe_d_p0[s], moe_d_p1[s], nullptr, q_mid, d_mid, y_2k, 4096, 2048, M);
    }

    void enqueue_shexp() {
        sk_mm(T_BF16, w_shg, 2048 * 2, x_cur, nullptr, nullptr, sh_g, 2048, 512, M);
        sk_mm(T_BF16, w_shu, 2048 * 2, x_cur, nullptr, nullptr, sh_u, 2048, 512, M);
        sk_ew(1, sh_g, sh_a, sh_u, nullptr, static_cast<size_t>(M) * 512, 0);
        sk_mm(T_BF16, w_shd, 512 * 2, sh_a, nullptr, nullptr, sh_out, 512, 2048, M);
    }

    ~GpuLayerSim() {
        sy_free(d_mid); sy_free(q_mid); sy_free(d_in); sy_free(q_in);
        sy_free(sh_out); sy_free(sh_a); sy_free(sh_u); sy_free(sh_g);
        sy_free(y_2k); sy_free(y_4k); sy_free(y_8k); sy_free(x_hc); sy_free(x_cur);
        for (int s = 0; s < N_SLOTS; ++s) {
            sy_free(moe_d_p1[s]); sy_free(moe_d_p0[s]);
            sy_free(moe_gu_p1[s]); sy_free(moe_gu_p0[s]);
        }
        sy_free(w_shd); sy_free(w_shu); sy_free(w_shg);
        sy_free(w_hcup); sy_free(w_hcdn); sy_free(w_ssmo); sy_free(w_wgate); sy_free(w_wqkv);
    }
};

struct ArmResult {
    double gpu_early_lps = 0.0;
    double gpu_steady_lps = 0.0;
    double gpu_all_lps = 0.0;
    double npu_early_sps = 0.0;
    double npu_steady_sps = 0.0;
    double npu_all_sps = 0.0;
    double gpu_act_before = 0.0;
    npu_rt::TelemetrySummary t_early;
    npu_rt::TelemetrySummary t_steady;
    npu_rt::TelemetrySummary t_all;
};

static double window_rate(const std::vector<double> &t_done_s, double w0, double w1) {
    if (w1 <= w0) return 0.0;
    int cnt = 0;
    for (double t : t_done_s) {
        if (t >= w0 && t <= w1) cnt++;
    }
    return static_cast<double>(cnt) / (w1 - w0);
}

static double vec_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void run_contention(npu_rt::NpuCtx &npu, const CliArgs &args) {
    const double dur = std::max(6.0, args.duration_s);
    const int rounds = std::max(1, args.rounds);
    printf("\n=== Sustained Contention Suite (Qwen4-35B-A3B n_ubatch=2048, dur=%.1fs, rounds=%d, turbo=%s, hint=%s, npu_shexp=%s) ===\n",
           dur, rounds, args.turbo ? "YES" : "NO",
           args.hint.empty() ? "default" : args.hint.c_str(),
           npu_ir::prec_name(args.shexp_prec));

    GpuLayerSim gpu;
    if (!gpu.init()) {
        printf("ERROR: failed to allocate GPU layer simulation buffers\n");
        return;
    }

    // Shared zero-copy mmap for shared-expert MLP [2048, 2048->512->2048] FP16
    const size_t tensor_bytes = static_cast<size_t>(GpuLayerSim::M) * GpuLayerSim::H * sizeof(sycl::half); // 8 MiB
    npu_rt::SharedBuf sb;
    if (!sb.init(sy_ze_context(), npu.ctx, 2 * tensor_bytes)) {
        printf("ERROR: failed to init shared mmap buffer for contention\n");
        return;
    }
    auto *nx = static_cast<sycl::half *>(sb.ptr);
    auto *ny = reinterpret_cast<sycl::half *>(static_cast<uint8_t *>(sb.ptr) + tensor_bytes);

    npu_rt::BuildOpts bopts;
    bopts.turbo = args.turbo;
    bopts.hint = args.hint;
    bopts.cache_dir = args.cache_dir;
    auto ir = npu_ir::build_swiglu_mlp(GpuLayerSim::M, GpuLayerSim::H, GpuLayerSim::I_SH, args.shexp_prec, 777u);
    auto g_sh = npu.compile_or_load(std::string("cont_shexp_") + npu_ir::prec_name(args.shexp_prec), ir, bopts);
    if (!g_sh.valid()) {
        printf("ERROR: NPU shexp compile failed: %s\n", g_sh.error.c_str());
        return;
    }
    if (!npu.prepare_exec(g_sh, {nx, ny}, npu.cmdl_exec)) {
        printf("ERROR: NPU shexp prepare failed: %s\n", npu.last_error.c_str());
        return;
    }
    printf("NPU shexp graph: compile=%.1f ms reload=%.2f ms init=%.2f ms blob=%.2f MB\n",
           g_sh.compile_ms, g_sh.reload_ms, g_sh.init_ms,
           static_cast<double>(g_sh.blob_bytes) / (1024.0 * 1024.0));
    fflush(stdout);

    ze_command_queue_handle_t nq = npu.queue(args.turbo);
    sycl::queue &gq = sk_queue();
    const size_t n_sh_elem = static_cast<size_t>(GpuLayerSim::M) * GpuLayerSim::H;

    // Warmup both devices once
    gpu.enqueue_remaining(); gpu.enqueue_shexp(); sk_wait();
    gpu_f32_to_f16(gq, gpu.x_cur, nx, n_sh_elem); sk_wait();
    npu.exec_sync(nq, npu.cmdl_exec);

    std::vector<ArmResult> resA, resB, resC, resD;
    const double tok_per_layer = static_cast<double>(GpuLayerSim::M) / 40.0;

    auto run_arm = [&](char arm, ArmResult &out) {
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        out.gpu_act_before = static_cast<double>(npu_rt::take_sys_snapshot().gpu_act_mhz);
        std::vector<double> gpu_done, npu_done;
        gpu_done.reserve(2000);
        npu_done.reserve(5000);

        npu_rt::TelemetryPoller poller(50);
        poller.start();
        const double t0 = npu_rt::now_ms();
        const double t_end = t0 + dur * 1000.0;

        if (arm == 'A') {
            while (npu_rt::now_ms() < t_end) {
                gpu.enqueue_remaining();
                gpu.enqueue_shexp();
                sk_wait();
                gpu_done.push_back((npu_rt::now_ms() - t0) * 0.001);
            }
        } else if (arm == 'B') {
            while (npu_rt::now_ms() < t_end) {
                if (!npu.exec_sync(nq, npu.cmdl_exec)) break;
                npu_done.push_back((npu_rt::now_ms() - t0) * 0.001);
            }
        } else if (arm == 'C') {
            // Honest per-layer zero-copy overlap: GPU packs x_f32 -> nx(f16), submits NPU shexp,
            // runs GPU-remaining in parallel, waits BOTH, adds ny(f16) -> sh_out(f32).
            while (npu_rt::now_ms() < t_end) {
                gpu_f32_to_f16(gq, gpu.x_cur, nx, n_sh_elem);
                sk_wait();
                zeCommandQueueExecuteCommandLists(nq, 1, &npu.cmdl_exec, nullptr);
                gpu.enqueue_remaining();
                sk_wait();
                zeCommandQueueSynchronize(nq, UINT64_MAX);
                gpu_f16_add_to_f32(gq, ny, gpu.sh_out, n_sh_elem);
                sk_wait();
                const double ts = (npu_rt::now_ms() - t0) * 0.001;
                gpu_done.push_back(ts);
                npu_done.push_back(ts);
            }
        } else if (arm == 'D') {
            std::atomic<bool> stop{false};
            std::thread npu_thr([&] {
                while (!stop.load(std::memory_order_relaxed) && npu_rt::now_ms() < t_end) {
                    if (!npu.exec_sync(nq, npu.cmdl_exec)) break;
                    npu_done.push_back((npu_rt::now_ms() - t0) * 0.001);
                }
            });
            while (npu_rt::now_ms() < t_end) {
                gpu.enqueue_remaining();
                gpu.enqueue_shexp();
                sk_wait();
                gpu_done.push_back((npu_rt::now_ms() - t0) * 0.001);
            }
            stop.store(true);
            npu_thr.join();
        }
        poller.stop();
        const double wall_s = (npu_rt::now_ms() - t0) * 0.001;
        out.t_early = poller.summarize_window(0.0, 5.0);
        out.t_steady = poller.summarize_window(5.0, wall_s);
        out.t_all = poller.summarize_all();
        out.gpu_early_lps = window_rate(gpu_done, 0.0, 5.0);
        out.gpu_steady_lps = window_rate(gpu_done, 5.0, wall_s);
        out.gpu_all_lps = wall_s > 0 ? static_cast<double>(gpu_done.size()) / wall_s : 0.0;
        out.npu_early_sps = window_rate(npu_done, 0.0, 5.0);
        out.npu_steady_sps = window_rate(npu_done, 5.0, wall_s);
        out.npu_all_sps = wall_s > 0 ? static_cast<double>(npu_done.size()) / wall_s : 0.0;
    };

    const char orders[2][4] = {{'A', 'B', 'C', 'D'}, {'D', 'C', 'B', 'A'}};
    for (int r = 0; r < rounds; ++r) {
        const char *ord = orders[r & 1];
        for (int k = 0; k < 4; ++k) {
            ArmResult ar;
            run_arm(ord[k], ar);
            printf("R%d Arm %c | gpu_lps: early=%6.2f steady=%6.2f all=%6.2f | npu_sps: early=%6.2f steady=%6.2f all=%6.2f | "
                   "gpu_MHz: pre=%3.0f dur=%4.0f | npu_MHz=%4.0f busy=%5.1f%% | temp=%.1fC | thr(pl1/pl2/th)=%d/%d/%d | load=%.1fs/m(%s)\n",
                   r + 1, ord[k],
                   ar.gpu_early_lps, ar.gpu_steady_lps, ar.gpu_all_lps,
                   ar.npu_early_sps, ar.npu_steady_sps, ar.npu_all_sps,
                   ar.gpu_act_before, ar.t_steady.gpu_act_mean,
                   ar.t_steady.npu_freq_mean, ar.t_steady.npu_busy_pct,
                   ar.t_steady.coretemp_max_c,
                   ar.t_all.gpu_throttle_pl1_hits, ar.t_all.gpu_throttle_pl2_hits, ar.t_all.gpu_throttle_thermal_hits,
                   ar.t_all.foreign_cpu_s_per_min, ar.t_all.load_label());
            fflush(stdout);
            if (ord[k] == 'A') resA.push_back(ar);
            else if (ord[k] == 'B') resB.push_back(ar);
            else if (ord[k] == 'C') resC.push_back(ar);
            else resD.push_back(ar);
        }
    }

    auto med_field = [](const std::vector<ArmResult> &v, auto fn) {
        std::vector<double> x;
        for (const auto &a : v) x.push_back(fn(a));
        return vec_median(x);
    };
    const double a_all = med_field(resA, [](const ArmResult &a) { return a.gpu_all_lps; });
    const double a_st  = med_field(resA, [](const ArmResult &a) { return a.gpu_steady_lps; });
    const double b_all = med_field(resB, [](const ArmResult &a) { return a.npu_all_sps; });
    const double c_all = med_field(resC, [](const ArmResult &a) { return a.gpu_all_lps; });
    const double c_st  = med_field(resC, [](const ArmResult &a) { return a.gpu_steady_lps; });
    const double d_g_all = med_field(resD, [](const ArmResult &a) { return a.gpu_all_lps; });
    const double d_n_all = med_field(resD, [](const ArmResult &a) { return a.npu_all_sps; });
    const double speedup_all = a_all > 0 ? (c_all / a_all - 1.0) * 100.0 : 0.0;
    const double speedup_st  = a_st  > 0 ? (c_st  / a_st  - 1.0) * 100.0 : 0.0;

    printf("\n--- Contention Summary (medians across %d rounds) ---\n", rounds);
    printf("  Arm A (GPU-full solo)      : %.2f layers/s (%.0f sim tok/s) | steady=%.2f layers/s\n",
           a_all, a_all * tok_per_layer, a_st);
    printf("  Arm B (NPU shexp solo)     : %.2f shexp/s\n", b_all);
    printf("  Arm C (GPU-rem + NPU sync) : %.2f layers/s (%.0f sim tok/s) | steady=%.2f layers/s | net vs A: %+.2f%% overall, %+.2f%% steady (Go/No-Go >10%%)\n",
           c_all, c_all * tok_per_layer, c_st, speedup_all, speedup_st);
    printf("  Arm D (GPU-full + NPU sat) : GPU_conc/solo=%.3f (%.2f lps) | NPU_conc/solo=%.3f (%.2f sps)\n",
           a_all > 0 ? d_g_all / a_all : 0.0, d_g_all,
           b_all > 0 ? d_n_all / b_all : 0.0, d_n_all);
}

// ---------------- --vision ----------------
static void run_vision(npu_rt::NpuCtx &npu, const CliArgs &args) {
    printf("\n=== Vision Encoder (ViT/SigLIP D=1152 MLP=4304 H=16 HD=72, turbo=%s hint=%s) ===\n",
           args.turbo ? "YES" : "NO", args.hint.empty() ? "default" : args.hint.c_str());

    constexpr int D = 1152, MLP = 4304, H = 16, HD = 72;
    npu_rt::BuildOpts bopts;
    bopts.turbo = args.turbo;
    bopts.hint = args.hint;
    bopts.cache_dir = args.cache_dir;
    bopts.io_layout = "CHW";
    ze_command_queue_handle_t nq = npu.queue(args.turbo);
    sycl::queue &gq = sy_queue();

    // Lightweight GPU blit probe buffers (1 MiB) for desktop responsiveness proxy
    constexpr size_t BLIT_N = (1u << 20) / sizeof(uint32_t);
    auto *blit_a = static_cast<uint32_t *>(sy_alloc_shared(BLIT_N * 4));
    auto *blit_b = static_cast<uint32_t *>(sy_alloc_shared(BLIT_N * 4));
    for (size_t i = 0; i < BLIT_N; ++i) blit_a[i] = static_cast<uint32_t>(i);

    for (int S : {576, 1024}) {
        const size_t act_elems = static_cast<size_t>(S) * D;
        auto *xh = static_cast<uint16_t *>(npu.alloc_host(act_elems * 2));
        auto *yh = static_cast<uint16_t *>(npu.alloc_host(act_elems * 2));
        for (size_t i = 0; i < act_elems; ++i) xh[i] = npu_ir::f32_to_f16(0.02f);

        printf("\n--- S=%d patches ---\n", S);
        printf("%-18s %4s %5s | %8s %7s %7s %7s | %8s %7s | %6s %5s %5s | %7s\n",
               "config", "prec", "rssMB", "comp_ms", "rld_ms", "init_ms", "blob_MB",
               "ms/img", "TFL/OPS", "npuMHz", "busy%", "gIdle%", "blit_us");

        for (npu_ir::Prec p : {npu_ir::Prec::FP16, npu_ir::Prec::W8, npu_ir::Prec::W4}) {
            // Chunked multi-layer graphs keep compile time well-bounded and memory clean.
            // Use 4L chunks for 24L (6 execs) and 3L chunks for 27L (9 execs), unless overridden.
            for (int depth : {24, 27}) {
                int chunk = args.vision_chunk > 0 ? args.vision_chunk : (depth == 24 ? 4 : 3);
                if (depth % chunk != 0) chunk = 1;
                const int n_chunks = depth / chunk;
                const std::string label = "vit_" + std::to_string(chunk) + "L_S" + std::to_string(S) + "_" + npu_ir::prec_name(p);
                auto ir = npu_ir::build_vit_stack(chunk, S, D, H, HD, MLP, p, true, 500u + static_cast<uint32_t>(S));
                auto g = npu.compile_or_load(label, ir, bopts);
                if (!g.valid()) {
                    printf("%-18s %4s FAIL: %s\n", (std::to_string(depth) + "L(c" + std::to_string(chunk) + ")").c_str(),
                           npu_ir::prec_name(p), g.error.c_str());
                    continue;
                }
                if (!npu.prepare_exec(g, {xh, yh}, npu.cmdl_exec)) {
                    printf("%-18s %4s PREPARE FAIL\n", (std::to_string(depth) + "L(c" + std::to_string(chunk) + ")").c_str(),
                           npu_ir::prec_name(p));
                    continue;
                }

                // Warmup one full image pass
                for (int c = 0; c < n_chunks; ++c) npu.exec_sync(nq, npu.cmdl_exec);

                // Pass 1: pure NPU encode timing + idle GPU telemetry (no blit probe interfering with gIdle%)
                npu_rt::TelemetryPoller poller(40);
                poller.start();
                std::vector<double> img_ms;
                for (int r = 0; r < 5; ++r) {
                    const double t0 = npu_rt::now_ms();
                    for (int c = 0; c < n_chunks; ++c) {
                        if (!npu.exec_sync(nq, npu.cmdl_exec)) break;
                    }
                    img_ms.push_back(npu_rt::now_ms() - t0);
                }
                poller.stop();

                // Pass 2: desktop responsiveness proxy (concurrent 1 MiB GPU blit during 1 NPU image pass)
                std::atomic<bool> stop_probe{false};
                std::vector<double> blit_us;
                std::thread probe_thr([&] {
                    while (!stop_probe.load(std::memory_order_relaxed)) {
                        const double t0 = npu_rt::now_us();
                        gq.parallel_for(sycl::range<1>(BLIT_N), [=](sycl::id<1> idx) {
                            blit_b[idx[0]] = blit_a[idx[0]] ^ 0xa5a5u;
                        }).wait();
                        blit_us.push_back(npu_rt::now_us() - t0);
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                });
                for (int r = 0; r < 2; ++r) {
                    for (int c = 0; c < n_chunks; ++c) {
                        if (!npu.exec_sync(nq, npu.cmdl_exec)) break;
                    }
                }
                stop_probe.store(true);
                probe_thr.join();

                auto tsum = poller.summarize_all();
                const double med_ms = vec_median(img_ms);
                const double total_flops = static_cast<double>(depth) * npu_ir::vit_layer_flops(S, D, MLP);
                const double tflops = med_ms > 0 ? total_flops / (med_ms * 1e-3) * 1e-12 : 0.0;
                const double blit_med = blit_us.empty() ? 0.0 : calc_stats(blit_us).p50;
                const size_t rss_mb = npu_rt::peak_rss_kib() >> 10;
                char cfg[32];
                snprintf(cfg, sizeof(cfg), "%dL(%dx%dL)", depth, n_chunks, chunk);
                printf("%-18s %4s %5zu | %8.1f %7.2f %7.2f %7.2f | %8.2f %7.2f | %6.0f %4.1f%% %4.1f%% | %7.1f\n",
                       cfg, npu_ir::prec_name(p), rss_mb,
                       g.compile_ms, g.reload_ms, g.init_ms,
                       static_cast<double>(g.blob_bytes) / (1024.0 * 1024.0),
                       med_ms, tflops, tsum.npu_freq_mean, tsum.npu_busy_pct, tsum.gpu_idle_pct, blit_med);
                fflush(stdout);
            }
        }
        npu.free_host(yh);
        npu.free_host(xh);

        // Arc 140V GPU-only ViT/SigLIP baseline (1 layer timed, scaled to 24L and 27L; real QKV+Attn+Proj+LN+GELU+FC1+FC2)
        // sk_mm(T_BF16) requires n_in to be a multiple of 64; round MLP=4304 up to 4352 (+1.1% FLOPs) for GPU baseline only.
        constexpr int MLP_GPU = (MLP + 63) & ~63;
        auto *wq = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(D) * D * 2));
        auto *wk = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(D) * D * 2));
        auto *wv = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(D) * D * 2));
        auto *wo = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(D) * D * 2));
        auto *wf1 = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(MLP_GPU) * D * 2));
        auto *wf2 = static_cast<uint16_t *>(sy_alloc_shared(static_cast<size_t>(D) * MLP_GPU * 2));
        auto *x = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *n = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *q = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *k = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *v = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *ao = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *po = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * D * 4));
        auto *h1 = static_cast<float *>(sy_alloc_shared(static_cast<size_t>(S) * MLP_GPU * 4));
        fill_bf16_rand(wq, static_cast<size_t>(D) * D, 1u);
        fill_bf16_rand(wk, static_cast<size_t>(D) * D, 2u);
        fill_bf16_rand(wv, static_cast<size_t>(D) * D, 3u);
        fill_bf16_rand(wo, static_cast<size_t>(D) * D, 4u);
        fill_bf16_rand(wf1, static_cast<size_t>(MLP_GPU) * D, 5u);
        fill_bf16_rand(wf2, static_cast<size_t>(D) * MLP_GPU, 6u);
        fill_f32_rand(x, static_cast<size_t>(S) * D, 7u);

        auto run_gpu_layer = [&] {
            gpu_layernorm(sk_queue(), x, n, S, D);
            sk_mm(T_BF16, wq, static_cast<size_t>(D) * 2, n, nullptr, nullptr, q, D, D, S);
            sk_mm(T_BF16, wk, static_cast<size_t>(D) * 2, n, nullptr, nullptr, k, D, D, S);
            sk_mm(T_BF16, wv, static_cast<size_t>(D) * 2, n, nullptr, nullptr, v, D, D, S);
            gpu_vit_attn(sk_queue(), q, k, v, ao, S, D, H, HD);
            sk_mm(T_BF16, wo, static_cast<size_t>(D) * 2, ao, nullptr, nullptr, po, D, D, S);
            gpu_add_inplace(sk_queue(), x, po, static_cast<size_t>(S) * D);
            gpu_layernorm(sk_queue(), x, n, S, D);
            sk_mm(T_BF16, wf1, static_cast<size_t>(D) * 2, n, nullptr, nullptr, h1, D, MLP_GPU, S);
            gpu_gelu_erf(sk_queue(), h1, static_cast<size_t>(S) * MLP_GPU);
            sk_mm(T_BF16, wf2, static_cast<size_t>(MLP_GPU) * 2, h1, nullptr, nullptr, po, MLP_GPU, D, S);
            gpu_add_inplace(sk_queue(), x, po, static_cast<size_t>(S) * D);
        };
        run_gpu_layer(); sk_wait();

        npu_rt::TelemetryPoller gpol(40);
        gpol.start();
        std::vector<double> l_ms;
        for (int r = 0; r < 6; ++r) {
            const double t0 = npu_rt::now_ms();
            for (int l = 0; l < 4; ++l) run_gpu_layer();
            sk_wait();
            l_ms.push_back((npu_rt::now_ms() - t0) / 4.0);
        }
        gpol.stop();
        auto gts = gpol.summarize_all();
        const double one_l = vec_median(l_ms);
        const double tfl_1l = npu_ir::vit_layer_flops(S, D, MLP_GPU) / (one_l * 1e-3) * 1e-12;
        printf("  GPU Arc 140V BF16 (MLP=%d pad, 24L est): %.2f ms/img | (27L est): %.2f ms/img | 1L=%.2f ms (%.2f TFLOPS) | gpu_MHz=%.0f gIdle=%.1f%% rss=%zu MB\n",
               MLP_GPU, one_l * 24.0, one_l * 27.0, one_l, tfl_1l, gts.gpu_act_mean, gts.gpu_idle_pct, npu_rt::peak_rss_kib() >> 10);

        sy_free(h1); sy_free(po); sy_free(ao); sy_free(v); sy_free(k); sy_free(q); sy_free(n); sy_free(x);
        sy_free(wf2); sy_free(wf1); sy_free(wo); sy_free(wv); sy_free(wk); sy_free(wq);
    }

    sy_free(blit_b);
    sy_free(blit_a);
}

void print_usage(const char *prog) {
    printf("Usage: %s [flags]\n"
           "  --info              Driver/device/extension/compiler/telemetry report\n"
           "  --zero-copy         GPU->NPU->GPU bit-exact FP16 round-trip (64K/8M/16M)\n"
           "  --prefill           Qwen4-35B-A3B dense & shared-expert shapes (NPU vs GPU)\n"
           "  --contention        Sustained PL1/LPDDR5X contention (Arms A/B/C/D)\n"
           "  --vision            ViT/SigLIP 24L/27L encoder benchmark (NPU vs GPU)\n"
           "  --all               Run all suites\n"
           "  --turbo             Enable NPU_TURBO=\"YES\" + turbo command queue\n"
           "  --hint <l|t|none>   PERFORMANCE_HINT (latency|throughput|none)\n"
           "  --shexp-prec <p>    Contention NPU shexp prec (fp16|w8|w4|w8a8; default fp16)\n"
           "  --skip-gpu-prefill  Skip GPU baseline table in --prefill\n"
           "  --rounds N          Alternating rounds in --contention (default 3)\n"
           "  --duration S        Seconds per arm in --contention (default 15)\n"
           "  --vision-chunk K    Override layers-per-graph chunk in --vision (0=auto)\n"
           "  --cache-dir DIR     Native blob cache directory\n", prog);
}

} // namespace

int main(int argc, char **argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--info")) args.do_info = true;
        else if (!strcmp(argv[i], "--zero-copy")) args.do_zerocopy = true;
        else if (!strcmp(argv[i], "--prefill")) args.do_prefill = true;
        else if (!strcmp(argv[i], "--contention")) args.do_contention = true;
        else if (!strcmp(argv[i], "--vision")) args.do_vision = true;
        else if (!strcmp(argv[i], "--all")) {
            args.do_info = args.do_zerocopy = args.do_prefill = args.do_contention = args.do_vision = true;
        }
        else if (!strcmp(argv[i], "--turbo")) args.turbo = true;
        else if (!strcmp(argv[i], "--skip-gpu-prefill")) args.skip_gpu_prefill = true;
        else if (!strcmp(argv[i], "--hint") && i + 1 < argc) {
            const char *h = argv[++i];
            if (!strcmp(h, "l") || !strcmp(h, "latency") || !strcmp(h, "LATENCY")) args.hint = "LATENCY";
            else if (!strcmp(h, "t") || !strcmp(h, "throughput") || !strcmp(h, "THROUGHPUT")) args.hint = "THROUGHPUT";
            else if (!strcmp(h, "none")) args.hint.clear();
            else { fprintf(stderr, "invalid --hint %s\n", h); return 2; }
        }
        else if (!strcmp(argv[i], "--shexp-prec") && i + 1 < argc) {
            if (!npu_ir::parse_prec(argv[++i], args.shexp_prec)) {
                fprintf(stderr, "invalid --shexp-prec\n"); return 2;
            }
        }
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) args.rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--duration") && i + 1 < argc) args.duration_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--vision-chunk") && i + 1 < argc) args.vision_chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cache-dir") && i + 1 < argc) args.cache_dir = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); print_usage(argv[0]); return 2; }
    }
    if (!args.do_info && !args.do_zerocopy && !args.do_prefill && !args.do_contention && !args.do_vision) {
        print_usage(argv[0]);
        return 2;
    }

    // CRITICAL: zeInit(0) MUST run before SYCL initializes Level Zero, otherwise
    // ZE_DEVICE_TYPE_VPU is hidden from zeDriverGet().
    if (!npu_rt::ensure_ze_init()) {
        fprintf(stderr, "npu_bench: zeInit(0) failed\n");
        return 1;
    }
    if (!sy_available()) {
        fprintf(stderr, "npu_bench: no Level Zero GPU (%s)\n", sy_error());
        return 77;
    }
    npu_rt::NpuCtx npu;
    if (!npu.init()) {
        fprintf(stderr, "npu_bench: NPU init failed: %s\n", npu.last_error.c_str());
        return 77;
    }

    int rc = 0;
    if (args.do_info) run_info(npu);
    if (args.do_zerocopy && !run_zero_copy(npu, args)) rc = 1;
    if (args.do_prefill) run_prefill(npu, args);
    if (args.do_contention) run_contention(npu, args);
    if (args.do_vision) run_vision(npu, args);
    return rc;
}
