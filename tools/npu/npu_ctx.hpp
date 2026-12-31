// Level Zero NPU 4 context, zero-copy shared mmap wrapper, graph cache/compile/exec,
// and non-root sysfs telemetry sampler for tools/npu/npu_bench.
#pragma once

#include "ov_ir_builder.hpp"
#include "ze_graph_ext_min.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace npu_rt {

double now_ms();
double now_us();

// MUST be called BEFORE sy_available() or any SYCL call; otherwise the SYCL
// runtime initializes Level Zero for GPU only and hides ZE_DEVICE_TYPE_VPU.
bool ensure_ze_init();

struct BuildOpts {
    bool turbo = false;          // --config NPU_TURBO="YES" + turbo command queue
    std::string hint;            // "", "THROUGHPUT", or "LATENCY"
    std::string cache_dir;       // optional directory for native blob cache
    bool use_driver_cache = false;
    std::string io_layout = "NC"; // "NC" for 2D, "CHW" for 3D [1, S, D]

    std::string format_flags() const;
    std::string cache_key(const std::string &label, ze_graph_compiler_version_info_t cver) const;
};

struct NpuInfo {
    std::string npu_name;
    uint32_t npu_vendor = 0;
    uint32_t npu_device = 0;
    uint32_t driver_ver = 0;
    uint32_t api_major = 0, api_minor = 0;
    uint32_t graph_ext_major = 0, graph_ext_minor = 0;
    ze_graph_compiler_version_info_t compiler_ver = {};
    ze_graph_version_info_t elf_ver = {};
    ze_graph_version_info_t runtime_ver = {};
    uint32_t max_opset = 0;
    uint32_t formats = 0;
    bool has_cmdq_npu_ext = false;
    uint32_t cmdq_npu_ext_major = 0, cmdq_npu_ext_minor = 0;
    bool has_profiling_ext = false;
    bool has_sysmem_ext = false;
    std::string compiler_opts;
    std::string driver_opts;
    std::vector<std::string> extensions;
};

struct CompiledGraph {
    ze_graph_handle_t handle = nullptr;
    ze_graph_dditable_ext_t *gtbl = nullptr;
    double compile_ms = 0.0;
    double reload_ms = 0.0;
    double init_ms = 0.0;
    size_t blob_bytes = 0;
    bool loaded_from_cache = false;
    std::string cache_path;
    std::string error;

    CompiledGraph() = default;
    ~CompiledGraph();
    CompiledGraph(const CompiledGraph &) = delete;
    CompiledGraph &operator=(const CompiledGraph &) = delete;
    CompiledGraph(CompiledGraph &&o) noexcept;
    CompiledGraph &operator=(CompiledGraph &&o) noexcept;

    bool valid() const { return handle != nullptr; }
};

struct NpuCtx {
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t cmdq_norm = nullptr;
    ze_command_queue_handle_t cmdq_turbo = nullptr;
    ze_command_list_handle_t cmdl_exec = nullptr;
    ze_command_list_handle_t cmdl_init = nullptr;
    ze_graph_dditable_ext_t *gtbl = nullptr;
    NpuInfo info;
    std::string last_error;

    ~NpuCtx();
    bool init();
    ze_command_queue_handle_t queue(bool turbo) const {
        return (turbo && cmdq_turbo) ? cmdq_turbo : cmdq_norm;
    }

    // Allocates page-aligned NPU host memory (zeroed). Free with free_host().
    void *alloc_host(size_t bytes);
    void free_host(void *p);

    // Compiles IR v11 graph (or reloads cached native blob if opts.cache_dir is set),
    // measures compile vs reload vs init separately, and returns CompiledGraph.
    CompiledGraph compile_or_load(const std::string &label,
                                  const npu_ir::IRBuilder &ir,
                                  const BuildOpts &opts);

    // Serializes native binary, reloads it once from memory to measure native reload+init ms.
    bool measure_native_reload(const CompiledGraph &src, double &reload_ms, double &init_ms,
                               size_t &blob_bytes, std::string *save_path = nullptr);

    // Records args and Execute into cmdl (reusable across iterations).
    bool prepare_exec(CompiledGraph &g, const std::vector<void *> &args, ze_command_list_handle_t cmdl);
    bool exec_sync(ze_command_queue_handle_t cmdq, ze_command_list_handle_t cmdl);

    void print_info() const;

private:
    bool init_graph_handle(ze_graph_handle_t g, double &init_ms);
    std::string read_build_log(ze_graph_build_log_handle_t log);
};

// Shared anonymous page-aligned mmap imported at the SAME virtual address into
// both GPU (ze_context_handle_t from SYCL) and NPU (ze_context_handle_t).
// Cleanup order enforced by destructor: zeMemFree(npu) -> zeMemFree(gpu) -> munmap.
struct SharedBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    void *gpu_import = nullptr;
    void *npu_import = nullptr;
    ze_context_handle_t gctx = nullptr;
    ze_context_handle_t nctx = nullptr;
    ze_result_t gpu_rc = ZE_RESULT_SUCCESS;
    ze_result_t npu_rc = ZE_RESULT_SUCCESS;

    SharedBuf() = default;
    ~SharedBuf();
    SharedBuf(const SharedBuf &) = delete;
    SharedBuf &operator=(const SharedBuf &) = delete;

    bool init(ze_context_handle_t gpu_ctx, ze_context_handle_t npu_ctx, size_t nbytes);
    void release();
};

// ---------------- Telemetry Sampler (non-root sysfs + /proc/stat) ----------------

struct SysSnapshot {
    double t_ms = 0.0;
    int npu_freq_mhz = -1;
    int npu_max_freq_mhz = -1;
    uint64_t npu_busy_us = 0;
    int npu_mem_util_bytes = -1; // -1 if unreadable
    int gpu_act_mhz = -1;
    int gpu_cur_mhz = -1;
    int gpu_rp0_mhz = -1;
    uint64_t gpu_idle_ms = 0;
    int gpu_throttle_status = -1;
    int gpu_throttle_pl1 = 0;
    int gpu_throttle_pl2 = 0;
    int gpu_throttle_thermal = 0;
    float coretemp_c = -1.0f;
    uint64_t total_cpu_jiffies = 0;
    uint64_t idle_cpu_jiffies = 0;
    uint64_t self_cpu_jiffies = 0;
};

struct TelemetrySummary {
    double wall_s = 0.0;
    double npu_freq_mean = 0.0;
    int npu_freq_max = 0;
    double npu_busy_pct = 0.0;
    double gpu_act_mean = 0.0;
    int gpu_act_max = 0;
    double gpu_cur_mean = 0.0;
    double gpu_idle_pct = 0.0;
    int gpu_throttle_any = 0;
    int gpu_throttle_pl1_hits = 0;
    int gpu_throttle_pl2_hits = 0;
    int gpu_throttle_thermal_hits = 0;
    float coretemp_start_c = -1.0f;
    float coretemp_max_c = -1.0f;
    float coretemp_end_c = -1.0f;
    double foreign_cpu_s_per_min = 0.0;
    const char *load_label() const { return foreign_cpu_s_per_min < 5.0 ? "quiet" : "desktop drawing"; }
};

struct PowerReadability {
    int rapl0_pl1_uw = -1;
    int rapl1_pl1_uw = -1;
    bool rapl0_energy_readable = false;
    std::string bat0_status;
    int bat0_power_uw = -1;
    std::string coretemp_path;
};

PowerReadability probe_power_info();
SysSnapshot take_sys_snapshot();
TelemetrySummary summarize_snapshots(const std::vector<SysSnapshot> &snaps, double t_start_ms, double t_end_ms);
size_t peak_rss_kib();

class TelemetryPoller {
public:
    explicit TelemetryPoller(int interval_ms = 50);
    ~TelemetryPoller();
    void start();
    void stop();
    const std::vector<SysSnapshot> &samples() const { return snaps_; }
    TelemetrySummary summarize_window(double rel_start_s, double rel_end_s) const;
    TelemetrySummary summarize_all() const;

private:
    int interval_ms_;
    std::atomic<bool> running_{false};
    std::thread thr_;
    std::vector<SysSnapshot> snaps_;
    double t0_ms_ = 0.0;
    double t1_ms_ = 0.0;
};

} // namespace npu_rt
