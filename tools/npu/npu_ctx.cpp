#include "npu_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

namespace npu_rt {

namespace {

static const char *NPU_SYS = "/sys/bus/pci/devices/0000:00:0b.0";
static const char *GPU_SYS = "/sys/bus/pci/devices/0000:00:02.0/tile0/gt0";

bool read_file_str(const std::string &path, std::string &out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::getline(f, out);
    return !out.empty();
}

bool read_file_i64(const std::string &path, int64_t &out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> out;
    return !f.fail();
}

bool read_file_u64(const std::string &path, uint64_t &out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> out;
    return !f.fail();
}

std::string find_coretemp_path() {
    static std::string cached;
    static bool searched = false;
    if (searched) return cached;
    searched = true;
    DIR *d = opendir("/sys/class/hwmon");
    if (!d) return cached;
    while (struct dirent *de = readdir(d)) {
        if (de->d_name[0] == '.') continue;
        std::string base = std::string("/sys/class/hwmon/") + de->d_name;
        std::string name;
        if (read_file_str(base + "/name", name) && name == "coretemp") {
            cached = base + "/temp1_input";
            break;
        }
    }
    closedir(d);
    return cached;
}

uint64_t fnv1a_64(const std::string &s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string sanitize_name(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

void read_proc_cpu(uint64_t &total_j, uint64_t &idle_j, uint64_t &self_j) {
    total_j = idle_j = self_j = 0;
    {
        std::ifstream f("/proc/stat");
        std::string tag;
        if (f >> tag && tag == "cpu") {
            uint64_t v[10] = {};
            for (int i = 0; i < 10; ++i) {
                if (!(f >> v[i])) break;
                total_j += v[i];
            }
            idle_j = v[3] + v[4]; // idle + iowait
        }
    }
    {
        std::ifstream f("/proc/self/stat");
        std::string line;
        if (std::getline(f, line)) {
            const size_t rp = line.rfind(')');
            if (rp != std::string::npos && rp + 2 < line.size()) {
                std::istringstream ss(line.substr(rp + 2));
                std::string tok;
                uint64_t ut = 0, st = 0;
                // Field 3 is state (index 0 here); utime is field 14 (idx 11), stime is field 15 (idx 12).
                for (int i = 0; i <= 12; ++i) {
                    if (!(ss >> tok)) break;
                    if (i == 11) ut = strtoull(tok.c_str(), nullptr, 10);
                    if (i == 12) st = strtoull(tok.c_str(), nullptr, 10);
                }
                self_j = ut + st;
            }
        }
    }
}

void *import_sysmem_ptr(ze_context_handle_t ctx, void *p, size_t nbytes, ze_result_t *out_rc) {
    ze_external_memmap_sysmem_ext_desc_t sd = {};
    sd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC;
    sd.pNext = nullptr;
    sd.pSystemMemory = p;
    sd.size = nbytes;

    ze_host_mem_alloc_desc_t hd = {};
    hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    hd.pNext = &sd;
    hd.flags = 0;

    void *out = nullptr;
    const ze_result_t rc = zeMemAllocHost(ctx, &hd, nbytes, 4096, &out);
    if (out_rc) *out_rc = rc;
    return out;
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

bool write_file_bytes(const std::string &path, const uint8_t *data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
    return f.good();
}

} // namespace

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double now_us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool ensure_ze_init() {
    static int state = -1;
    if (state >= 0) return state == 1;
    const ze_result_t rc = zeInit(0);
    state = (rc == ZE_RESULT_SUCCESS) ? 1 : 0;
    return state == 1;
}

std::string BuildOpts::format_flags() const {
    std::ostringstream ss;
    ss << "--inputs_precisions=\"0:FP16\" --inputs_layouts=\"0:" << io_layout
       << "\" --outputs_precisions=\"0:FP16\" --outputs_layouts=\"0:" << io_layout << "\"";
    std::string cfg;
    if (turbo) cfg += " NPU_TURBO=\"YES\"";
    if (!hint.empty()) cfg += " PERFORMANCE_HINT=\"" + hint + "\"";
    if (!cfg.empty()) ss << " --config" << cfg;
    return ss.str();
}

std::string BuildOpts::cache_key(const std::string &label, ze_graph_compiler_version_info_t cver) const {
    std::ostringstream raw;
    raw << label << "|c" << cver.major << "." << cver.minor << "|" << format_flags();
    char hex[20];
    snprintf(hex, sizeof(hex), "%016" PRIx64, fnv1a_64(raw.str()));
    return sanitize_name(label) + "_" + hex + ".blob";
}

CompiledGraph::~CompiledGraph() {
    if (handle && gtbl && gtbl->pfnDestroy) gtbl->pfnDestroy(handle);
}

CompiledGraph::CompiledGraph(CompiledGraph &&o) noexcept
    : handle(o.handle), gtbl(o.gtbl), compile_ms(o.compile_ms), reload_ms(o.reload_ms),
      init_ms(o.init_ms), blob_bytes(o.blob_bytes), loaded_from_cache(o.loaded_from_cache),
      cache_path(std::move(o.cache_path)), error(std::move(o.error)) {
    o.handle = nullptr;
    o.gtbl = nullptr;
}

CompiledGraph &CompiledGraph::operator=(CompiledGraph &&o) noexcept {
    if (this != &o) {
        if (handle && gtbl && gtbl->pfnDestroy) gtbl->pfnDestroy(handle);
        handle = o.handle;
        gtbl = o.gtbl;
        compile_ms = o.compile_ms;
        reload_ms = o.reload_ms;
        init_ms = o.init_ms;
        blob_bytes = o.blob_bytes;
        loaded_from_cache = o.loaded_from_cache;
        cache_path = std::move(o.cache_path);
        error = std::move(o.error);
        o.handle = nullptr;
        o.gtbl = nullptr;
    }
    return *this;
}

NpuCtx::~NpuCtx() {
    if (cmdl_init) zeCommandListDestroy(cmdl_init);
    if (cmdl_exec) zeCommandListDestroy(cmdl_exec);
    if (cmdq_turbo) zeCommandQueueDestroy(cmdq_turbo);
    if (cmdq_norm) zeCommandQueueDestroy(cmdq_norm);
    if (ctx) zeContextDestroy(ctx);
}

bool NpuCtx::init() {
    if (!ensure_ze_init()) {
        last_error = "zeInit(0) failed";
        return false;
    }

    uint32_t dc = 0;
    if (zeDriverGet(&dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) {
        last_error = "zeDriverGet returned 0 drivers";
        return false;
    }
    std::vector<ze_driver_handle_t> drvs(dc);
    zeDriverGet(&dc, drvs.data());

    for (ze_driver_handle_t d : drvs) {
        uint32_t nc = 0;
        if (zeDeviceGet(d, &nc, nullptr) != ZE_RESULT_SUCCESS || nc == 0) continue;
        std::vector<ze_device_handle_t> devs(nc);
        zeDeviceGet(d, &nc, devs.data());
        for (ze_device_handle_t dv : devs) {
            ze_device_properties_t p = {};
            p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (zeDeviceGetProperties(dv, &p) != ZE_RESULT_SUCCESS) continue;
            if (p.type == ZE_DEVICE_TYPE_VPU) {
                drv = d;
                dev = dv;
                info.npu_name = p.name;
                info.npu_vendor = p.vendorId;
                info.npu_device = p.deviceId;
                break;
            }
        }
        if (dev) break;
    }
    if (!dev) {
        last_error = "no ZE_DEVICE_TYPE_VPU device found (ensure zeInit(0) runs before SYCL)";
        return false;
    }

    ze_driver_properties_t dprops = {};
    dprops.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    if (zeDriverGetProperties(drv, &dprops) == ZE_RESULT_SUCCESS) info.driver_ver = dprops.driverVersion;
    ze_api_version_t api_ver = {};
    if (zeDriverGetApiVersion(drv, &api_ver) == ZE_RESULT_SUCCESS) {
        info.api_major = ZE_MAJOR_VERSION(api_ver);
        info.api_minor = ZE_MINOR_VERSION(api_ver);
    }

    uint32_t ext_cnt = 0;
    if (zeDriverGetExtensionProperties(drv, &ext_cnt, nullptr) == ZE_RESULT_SUCCESS && ext_cnt > 0) {
        std::vector<ze_driver_extension_properties_t> exts(ext_cnt);
        zeDriverGetExtensionProperties(drv, &ext_cnt, exts.data());
        for (const auto &e : exts) {
            char line[160];
            snprintf(line, sizeof(line), "%s v%u.%u", e.name,
                     ZE_MAJOR_VERSION(e.version), ZE_MINOR_VERSION(e.version));
            info.extensions.emplace_back(line);
            if (!strcmp(e.name, ZE_COMMAND_QUEUE_NPU_EXT_NAME)) {
                info.has_cmdq_npu_ext = true;
                info.cmdq_npu_ext_major = ZE_MAJOR_VERSION(e.version);
                info.cmdq_npu_ext_minor = ZE_MINOR_VERSION(e.version);
            } else if (!strcmp(e.name, ZE_PROFILING_DATA_EXT_NAME)) {
                info.has_profiling_ext = true;
            } else if (!strcmp(e.name, "ZE_extension_external_memmap_sysmem")) {
                info.has_sysmem_ext = true;
            }
        }
    }

    ze_context_desc_t cdesc = {};
    cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    if (zeContextCreate(drv, &cdesc, &ctx) != ZE_RESULT_SUCCESS) {
        last_error = "zeContextCreate failed for NPU";
        return false;
    }

    ze_command_queue_desc_t qdesc = {};
    qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (zeCommandQueueCreate(ctx, dev, &qdesc, &cmdq_norm) != ZE_RESULT_SUCCESS) {
        last_error = "zeCommandQueueCreate (normal) failed for NPU";
        return false;
    }

    if (info.has_cmdq_npu_ext) {
        if (info.cmdq_npu_ext_major > 1 || info.cmdq_npu_ext_minor >= 1) {
            ze_command_queue_desc_npu_ext_2_t qext2 = {};
            qext2.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2;
            qext2.options = ZE_NPU_COMMAND_QUEUE_OPTION_TURBO;
            ze_command_queue_desc_t qt = qdesc;
            qt.pNext = &qext2;
            if (zeCommandQueueCreate(ctx, dev, &qt, &cmdq_turbo) != ZE_RESULT_SUCCESS) cmdq_turbo = nullptr;
        }
        if (!cmdq_turbo) {
            ze_command_queue_desc_npu_ext_t qext = {};
            qext.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT;
            qext.turbo = true;
            ze_command_queue_desc_t qt = qdesc;
            qt.pNext = &qext;
            if (zeCommandQueueCreate(ctx, dev, &qt, &cmdq_turbo) != ZE_RESULT_SUCCESS) cmdq_turbo = nullptr;
        }
    }

    ze_command_list_desc_t ldesc = {};
    ldesc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    if (zeCommandListCreate(ctx, dev, &ldesc, &cmdl_exec) != ZE_RESULT_SUCCESS ||
        zeCommandListCreate(ctx, dev, &ldesc, &cmdl_init) != ZE_RESULT_SUCCESS) {
        last_error = "zeCommandListCreate failed for NPU";
        return false;
    }

    if (zeDriverGetExtensionFunctionAddress(drv, ZE_GRAPH_EXT_NAME,
                                            reinterpret_cast<void **>(&gtbl)) != ZE_RESULT_SUCCESS ||
        !gtbl) {
        last_error = "zeDriverGetExtensionFunctionAddress(ZE_extension_graph) failed";
        return false;
    }

    ze_device_graph_properties_2_t gp2 = {};
    gp2.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2;
    if (gtbl->pfnDeviceGetGraphProperties2 &&
        gtbl->pfnDeviceGetGraphProperties2(dev, &gp2) == ZE_RESULT_SUCCESS) {
        info.graph_ext_major = ZE_MAJOR_VERSION(gp2.graphExtensionVersion);
        info.graph_ext_minor = ZE_MINOR_VERSION(gp2.graphExtensionVersion);
        info.compiler_ver = gp2.compilerVersion;
        info.elf_ver = gp2.elfVersion;
        info.runtime_ver = gp2.runtimeVersion;
        info.max_opset = gp2.maxOVOpsetVersionSupported;
        info.formats = static_cast<uint32_t>(gp2.graphFormatsSupported);
    } else {
        ze_device_graph_properties_t gp = {};
        gp.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES;
        if (gtbl->pfnDeviceGetGraphProperties(dev, &gp) != ZE_RESULT_SUCCESS) {
            last_error = "pfnDeviceGetGraphProperties failed";
            return false;
        }
        info.graph_ext_major = ZE_MAJOR_VERSION(gp.graphExtensionVersion);
        info.graph_ext_minor = ZE_MINOR_VERSION(gp.graphExtensionVersion);
        info.compiler_ver = gp.compilerVersion;
        info.max_opset = gp.maxOVOpsetVersionSupported;
        info.formats = static_cast<uint32_t>(gp.graphFormatsSupported);
    }

    if (gtbl->pfnCompilerGetSupportedOptions) {
        size_t sz = 0;
        if (gtbl->pfnCompilerGetSupportedOptions(dev, ZE_NPU_COMPILER_OPTIONS, &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
            info.compiler_opts.assign(sz, '\0');
            gtbl->pfnCompilerGetSupportedOptions(dev, ZE_NPU_COMPILER_OPTIONS, &sz, info.compiler_opts.data());
            while (!info.compiler_opts.empty() && info.compiler_opts.back() == '\0') info.compiler_opts.pop_back();
        }
        sz = 0;
        if (gtbl->pfnCompilerGetSupportedOptions(dev, ZE_NPU_DRIVER_OPTIONS, &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
            info.driver_opts.assign(sz, '\0');
            gtbl->pfnCompilerGetSupportedOptions(dev, ZE_NPU_DRIVER_OPTIONS, &sz, info.driver_opts.data());
            while (!info.driver_opts.empty() && info.driver_opts.back() == '\0') info.driver_opts.pop_back();
        }
    }
    return true;
}

std::string NpuCtx::read_build_log(ze_graph_build_log_handle_t log) {
    std::string out;
    if (!log) return out;
    if (gtbl && gtbl->pfnBuildLogGetString2) {
        uint32_t sz = 0;
        if (gtbl->pfnBuildLogGetString2(log, &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
            out.assign(sz, '\0');
            gtbl->pfnBuildLogGetString2(log, &sz, out.data());
            while (!out.empty() && out.back() == '\0') out.pop_back();
        }
    }
    if (gtbl && gtbl->pfnBuildLogDestroy) gtbl->pfnBuildLogDestroy(log);
    return out;
}

void *NpuCtx::alloc_host(size_t bytes) {
    ze_host_mem_alloc_desc_t hd = {};
    hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    const size_t aligned = (bytes + 4095u) & ~size_t(4095);
    void *p = nullptr;
    if (zeMemAllocHost(ctx, &hd, aligned ? aligned : 4096, 4096, &p) != ZE_RESULT_SUCCESS) return nullptr;
    memset(p, 0, aligned ? aligned : 4096);
    return p;
}

void NpuCtx::free_host(void *p) {
    if (p && ctx) zeMemFree(ctx, p);
}

bool NpuCtx::init_graph_handle(ze_graph_handle_t g, double &init_ms) {
    const double t0 = now_ms();
    ze_graph_properties_2_t gp2 = {};
    gp2.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2;
    if (gtbl->pfnGetProperties2 && gtbl->pfnGetProperties2(g, &gp2) == ZE_RESULT_SUCCESS &&
        gp2.initStageRequired == ZE_GRAPH_STAGE_INITIALIZE) {
        const ze_result_t rc = gtbl->pfnGraphInitialize(g);
        init_ms = now_ms() - t0;
        return rc == ZE_RESULT_SUCCESS;
    }
    zeCommandListReset(cmdl_init);
    ze_result_t rc = gtbl->pfnAppendGraphInitialize(cmdl_init, g, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) { init_ms = now_ms() - t0; return false; }
    zeCommandListClose(cmdl_init);
    rc = zeCommandQueueExecuteCommandLists(cmdq_norm, 1, &cmdl_init, nullptr);
    if (rc != ZE_RESULT_SUCCESS) { init_ms = now_ms() - t0; return false; }
    rc = zeCommandQueueSynchronize(cmdq_norm, UINT64_MAX);
    init_ms = now_ms() - t0;
    return rc == ZE_RESULT_SUCCESS;
}

CompiledGraph NpuCtx::compile_or_load(const std::string &label,
                                      const npu_ir::IRBuilder &ir,
                                      const BuildOpts &opts) {
    CompiledGraph cg;
    cg.gtbl = gtbl;
    const uint32_t gflags = opts.use_driver_cache ? ZE_GRAPH_FLAG_NONE : ZE_GRAPH_FLAG_DISABLE_CACHING;

    if (!opts.cache_dir.empty()) {
        mkdir(opts.cache_dir.c_str(), 0755);
        cg.cache_path = opts.cache_dir + "/" + opts.cache_key(label, info.compiler_ver);
        std::vector<uint8_t> blob;
        if (read_file_bytes(cg.cache_path, blob)) {
            ze_graph_desc_2_t nd = {};
            nd.stype = ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
            nd.format = ZE_GRAPH_FORMAT_NATIVE;
            nd.inputSize = blob.size();
            nd.pInput = blob.data();
            nd.flags = gflags;
            ze_graph_build_log_handle_t log = nullptr;
            const double t0 = now_ms();
            const ze_result_t rc = gtbl->pfnCreate3(ctx, dev, &nd, &cg.handle, &log);
            cg.reload_ms = now_ms() - t0;
            if (rc == ZE_RESULT_SUCCESS) {
                if (log && gtbl->pfnBuildLogDestroy) gtbl->pfnBuildLogDestroy(log);
                cg.blob_bytes = blob.size();
                cg.loaded_from_cache = true;
                if (!init_graph_handle(cg.handle, cg.init_ms)) {
                    cg.error = "init failed after cache load";
                    gtbl->pfnDestroy(cg.handle);
                    cg.handle = nullptr;
                }
                return cg;
            }
            read_build_log(log);
        }
    }

    const std::string bflags = opts.format_flags();
    std::vector<uint8_t> buf = ir.pack_ngraph_lite(info.compiler_ver);
    ze_graph_desc_2_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
    desc.format = ZE_GRAPH_FORMAT_NGRAPH_LITE;
    desc.inputSize = buf.size();
    desc.pInput = buf.data();
    desc.pBuildFlags = bflags.c_str();
    desc.flags = gflags;

    ze_graph_build_log_handle_t log = nullptr;
    const double t0 = now_ms();
    const ze_result_t rc = gtbl->pfnCreate3(ctx, dev, &desc, &cg.handle, &log);
    cg.compile_ms = now_ms() - t0;
    if (rc != ZE_RESULT_SUCCESS) {
        std::string blog = read_build_log(log);
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "pfnCreate3 failed rc=0x%x", static_cast<unsigned>(rc));
        cg.error = blog.empty() ? std::string(hdr) : (std::string(hdr) + ": " + blog);
        cg.handle = nullptr;
        return cg;
    }
    if (log && gtbl->pfnBuildLogDestroy) gtbl->pfnBuildLogDestroy(log);

    // Query blob size & optionally save to cache_dir, plus measure native reload separately.
    double r_ms = 0.0, ri_ms = 0.0;
    size_t bsz = 0;
    if (measure_native_reload(cg, r_ms, ri_ms, bsz, cg.cache_path.empty() ? nullptr : &cg.cache_path)) {
        cg.reload_ms = r_ms;
        cg.blob_bytes = bsz;
    }
    double init_ms = 0.0;
    if (!init_graph_handle(cg.handle, init_ms)) {
        cg.error = "graph initialize failed";
        gtbl->pfnDestroy(cg.handle);
        cg.handle = nullptr;
        return cg;
    }
    cg.init_ms = (ri_ms > 0.0) ? ri_ms : init_ms;
    return cg;
}

bool NpuCtx::measure_native_reload(const CompiledGraph &src, double &reload_ms, double &init_ms,
                                   size_t &blob_bytes, std::string *save_path) {
    reload_ms = 0.0;
    init_ms = 0.0;
    blob_bytes = 0;
    if (!src.handle) return false;

    size_t sz = 0;
    const uint8_t *view = nullptr;
    std::vector<uint8_t> copy;
    if (gtbl->pfnGetNativeBinary2 &&
        gtbl->pfnGetNativeBinary2(src.handle, &sz, &view) == ZE_RESULT_SUCCESS && view && sz > 0) {
        copy.assign(view, view + sz);
    } else if (gtbl->pfnGetNativeBinary &&
               gtbl->pfnGetNativeBinary(src.handle, &sz, nullptr) == ZE_RESULT_SUCCESS && sz > 0) {
        copy.resize(sz);
        if (gtbl->pfnGetNativeBinary(src.handle, &sz, copy.data()) != ZE_RESULT_SUCCESS) return false;
    } else {
        return false;
    }
    blob_bytes = copy.size();
    if (save_path && !save_path->empty()) write_file_bytes(*save_path, copy.data(), copy.size());

    ze_graph_desc_2_t nd = {};
    nd.stype = ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
    nd.format = ZE_GRAPH_FORMAT_NATIVE;
    nd.inputSize = copy.size();
    nd.pInput = copy.data();
    nd.flags = ZE_GRAPH_FLAG_DISABLE_CACHING;

    ze_graph_handle_t gn = nullptr;
    ze_graph_build_log_handle_t log = nullptr;
    const double t0 = now_ms();
    const ze_result_t rc = gtbl->pfnCreate3(ctx, dev, &nd, &gn, &log);
    reload_ms = now_ms() - t0;
    if (rc != ZE_RESULT_SUCCESS) {
        read_build_log(log);
        return false;
    }
    if (log && gtbl->pfnBuildLogDestroy) gtbl->pfnBuildLogDestroy(log);
    const bool ok = init_graph_handle(gn, init_ms);
    gtbl->pfnDestroy(gn);
    return ok;
}

bool NpuCtx::prepare_exec(CompiledGraph &g, const std::vector<void *> &args, ze_command_list_handle_t cmdl) {
    if (!g.handle) return false;
    for (uint32_t i = 0; i < static_cast<uint32_t>(args.size()); ++i) {
        const ze_result_t rc = gtbl->pfnSetArgumentValue(g.handle, i, args[i]);
        if (rc != ZE_RESULT_SUCCESS) {
            char b[96];
            snprintf(b, sizeof(b), "pfnSetArgumentValue(%u) failed rc=0x%x", i, static_cast<unsigned>(rc));
            last_error = b;
            return false;
        }
    }
    if (zeCommandListReset(cmdl) != ZE_RESULT_SUCCESS) return false;
    const ze_result_t rc = gtbl->pfnAppendGraphExecute(cmdl, g.handle, nullptr, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
        char b[96];
        snprintf(b, sizeof(b), "pfnAppendGraphExecute failed rc=0x%x", static_cast<unsigned>(rc));
        last_error = b;
        return false;
    }
    return zeCommandListClose(cmdl) == ZE_RESULT_SUCCESS;
}

bool NpuCtx::exec_sync(ze_command_queue_handle_t cmdq, ze_command_list_handle_t cmdl) {
    ze_result_t rc = zeCommandQueueExecuteCommandLists(cmdq, 1, &cmdl, nullptr);
    if (rc != ZE_RESULT_SUCCESS) return false;
    rc = zeCommandQueueSynchronize(cmdq, UINT64_MAX);
    return rc == ZE_RESULT_SUCCESS;
}

void NpuCtx::print_info() const {
    printf("NPU Device   : %s (vendor=0x%04x device=0x%04x)\n",
           info.npu_name.c_str(), info.npu_vendor, info.npu_device);
    printf("NPU Driver   : version=0x%x, L0 API=%u.%u\n",
           info.driver_ver, info.api_major, info.api_minor);
    printf("Graph Ext    : v%u.%u, compiler=%u.%u, maxOpset=%u, formats=0x%x\n",
           info.graph_ext_major, info.graph_ext_minor,
           info.compiler_ver.major, info.compiler_ver.minor,
           info.max_opset, info.formats);
    printf("ELF / RT     : elf=%u.%u.%u, runtime=%u.%u.%u\n",
           info.elf_ver.major, info.elf_ver.minor, info.elf_ver.patch,
           info.runtime_ver.major, info.runtime_ver.minor, info.runtime_ver.patch);
    printf("Key Exts     : cmdq_npu=%s(v%u.%u, turbo_q=%s) profiling=%s external_memmap_sysmem=%s\n",
           info.has_cmdq_npu_ext ? "yes" : "no", info.cmdq_npu_ext_major, info.cmdq_npu_ext_minor,
           cmdq_turbo ? "ready" : "no",
           info.has_profiling_ext ? "yes" : "no",
           info.has_sysmem_ext ? "yes" : "no");
    printf("NPU Exts (%zu):\n", info.extensions.size());
    for (const auto &e : info.extensions) printf("  - %s\n", e.c_str());
    if (!info.compiler_opts.empty()) printf("Compiler Opts: %s\n", info.compiler_opts.c_str());
    if (!info.driver_opts.empty()) printf("Driver Opts  : %s\n", info.driver_opts.c_str());
}

// ---------------- SharedBuf ----------------

SharedBuf::~SharedBuf() {
    release();
}

bool SharedBuf::init(ze_context_handle_t gpu_ctx, ze_context_handle_t npu_ctx, size_t nbytes) {
    release();
    gctx = gpu_ctx;
    nctx = npu_ctx;
    const size_t page = 4096;
    bytes = (nbytes + page - 1) & ~(page - 1);
    if (bytes == 0) bytes = page;
    ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        ptr = nullptr;
        bytes = 0;
        return false;
    }
    memset(ptr, 0, bytes);
    gpu_import = import_sysmem_ptr(gctx, ptr, bytes, &gpu_rc);
    npu_import = import_sysmem_ptr(nctx, ptr, bytes, &npu_rc);
    if (gpu_rc != ZE_RESULT_SUCCESS || npu_rc != ZE_RESULT_SUCCESS ||
        gpu_import != ptr || npu_import != ptr) {
        release();
        return false;
    }
    return true;
}

void SharedBuf::release() {
    // Required order: free NPU import, free GPU import, THEN munmap.
    if (npu_import && nctx) { zeMemFree(nctx, npu_import); npu_import = nullptr; }
    if (gpu_import && gctx) { zeMemFree(gctx, gpu_import); gpu_import = nullptr; }
    if (ptr) { munmap(ptr, bytes); ptr = nullptr; bytes = 0; }
}

// ---------------- Telemetry ----------------

PowerReadability probe_power_info() {
    PowerReadability pr;
    int64_t v = -1;
    if (read_file_i64("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw", v)) pr.rapl0_pl1_uw = static_cast<int>(v);
    if (read_file_i64("/sys/class/powercap/intel-rapl:1/constraint_0_power_limit_uw", v)) pr.rapl1_pl1_uw = static_cast<int>(v);
    uint64_t e = 0;
    pr.rapl0_energy_readable = read_file_u64("/sys/class/powercap/intel-rapl:0/energy_uj", e);
    read_file_str("/sys/class/power_supply/BAT0/status", pr.bat0_status);
    if (read_file_i64("/sys/class/hwmon/hwmon3/power1_input", v)) pr.bat0_power_uw = static_cast<int>(v);
    pr.coretemp_path = find_coretemp_path();
    return pr;
}

SysSnapshot take_sys_snapshot() {
    SysSnapshot s;
    s.t_ms = now_ms();
    int64_t v = -1;
    uint64_t u = 0;
    if (read_file_i64(std::string(NPU_SYS) + "/npu_current_frequency_mhz", v)) s.npu_freq_mhz = static_cast<int>(v);
    if (read_file_i64(std::string(NPU_SYS) + "/npu_max_frequency_mhz", v)) s.npu_max_freq_mhz = static_cast<int>(v);
    if (read_file_u64(std::string(NPU_SYS) + "/npu_busy_time_us", u)) s.npu_busy_us = u;
    if (read_file_i64(std::string(NPU_SYS) + "/npu_memory_utilization", v)) s.npu_mem_util_bytes = static_cast<int>(v);

    if (read_file_i64(std::string(GPU_SYS) + "/freq0/act_freq", v)) s.gpu_act_mhz = static_cast<int>(v);
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/cur_freq", v)) s.gpu_cur_mhz = static_cast<int>(v);
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/rp0_freq", v)) s.gpu_rp0_mhz = static_cast<int>(v);
    if (read_file_u64(std::string(GPU_SYS) + "/gtidle/idle_residency_ms", u)) s.gpu_idle_ms = u;
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/throttle/status", v)) s.gpu_throttle_status = static_cast<int>(v);
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/throttle/reason_pl1", v)) s.gpu_throttle_pl1 = static_cast<int>(v);
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/throttle/reason_pl2", v)) s.gpu_throttle_pl2 = static_cast<int>(v);
    if (read_file_i64(std::string(GPU_SYS) + "/freq0/throttle/reason_thermal", v)) s.gpu_throttle_thermal = static_cast<int>(v);

    const std::string ct = find_coretemp_path();
    if (!ct.empty() && read_file_i64(ct, v)) s.coretemp_c = static_cast<float>(v) * 0.001f;

    read_proc_cpu(s.total_cpu_jiffies, s.idle_cpu_jiffies, s.self_cpu_jiffies);
    return s;
}

TelemetrySummary summarize_snapshots(const std::vector<SysSnapshot> &snaps, double t_start_ms, double t_end_ms) {
    TelemetrySummary out;
    std::vector<const SysSnapshot *> w;
    for (const auto &s : snaps) {
        if (s.t_ms >= t_start_ms && s.t_ms <= t_end_ms) w.push_back(&s);
    }
    if (w.size() < 2) {
        if (!snaps.empty()) {
            const SysSnapshot *a = &snaps.front();
            const SysSnapshot *b = &snaps.back();
            w.clear();
            w.push_back(a);
            if (b != a) w.push_back(b);
        } else {
            return out;
        }
    }
    const SysSnapshot *first = w.front();
    const SysSnapshot *last = w.back();
    out.wall_s = std::max(0.0, (last->t_ms - first->t_ms) * 0.001);

    double npu_f_sum = 0.0;
    int npu_f_cnt = 0;
    double gpu_act_sum = 0.0, gpu_cur_sum = 0.0;
    int gpu_cnt = 0;
    out.coretemp_start_c = first->coretemp_c;
    out.coretemp_end_c = last->coretemp_c;
    out.coretemp_max_c = first->coretemp_c;
    for (const SysSnapshot *s : w) {
        if (s->npu_freq_mhz > 0) {
            npu_f_sum += s->npu_freq_mhz;
            npu_f_cnt++;
            if (s->npu_freq_mhz > out.npu_freq_max) out.npu_freq_max = s->npu_freq_mhz;
        }
        if (s->gpu_act_mhz >= 0) {
            gpu_act_sum += s->gpu_act_mhz;
            gpu_cur_sum += (s->gpu_cur_mhz >= 0 ? s->gpu_cur_mhz : 0);
            gpu_cnt++;
            if (s->gpu_act_mhz > out.gpu_act_max) out.gpu_act_max = s->gpu_act_mhz;
        }
        if (s->gpu_throttle_status > 0) out.gpu_throttle_any++;
        if (s->gpu_throttle_pl1 > 0) out.gpu_throttle_pl1_hits++;
        if (s->gpu_throttle_pl2 > 0) out.gpu_throttle_pl2_hits++;
        if (s->gpu_throttle_thermal > 0) out.gpu_throttle_thermal_hits++;
        if (s->coretemp_c > out.coretemp_max_c) out.coretemp_max_c = s->coretemp_c;
    }
    if (npu_f_cnt > 0) out.npu_freq_mean = npu_f_sum / npu_f_cnt;
    if (gpu_cnt > 0) {
        out.gpu_act_mean = gpu_act_sum / gpu_cnt;
        out.gpu_cur_mean = gpu_cur_sum / gpu_cnt;
    }
    if (out.wall_s > 0.0) {
        if (last->npu_busy_us >= first->npu_busy_us) {
            out.npu_busy_pct = (static_cast<double>(last->npu_busy_us - first->npu_busy_us) / (out.wall_s * 1e6)) * 100.0;
        }
        if (last->gpu_idle_ms >= first->gpu_idle_ms) {
            out.gpu_idle_pct = (static_cast<double>(last->gpu_idle_ms - first->gpu_idle_ms) / (out.wall_s * 1e3)) * 100.0;
        }
        const double clk = static_cast<double>(sysconf(_SC_CLK_TCK));
        if (clk > 0.0 && last->total_cpu_jiffies >= first->total_cpu_jiffies) {
            const uint64_t dtot = last->total_cpu_jiffies - first->total_cpu_jiffies;
            const uint64_t didle = last->idle_cpu_jiffies >= first->idle_cpu_jiffies
                                       ? (last->idle_cpu_jiffies - first->idle_cpu_jiffies) : 0;
            const uint64_t dself = last->self_cpu_jiffies >= first->self_cpu_jiffies
                                       ? (last->self_cpu_jiffies - first->self_cpu_jiffies) : 0;
            const uint64_t busy_j = (dtot > didle) ? (dtot - didle) : 0;
            const uint64_t foreign_j = (busy_j > dself) ? (busy_j - dself) : 0;
            out.foreign_cpu_s_per_min = (static_cast<double>(foreign_j) / clk) * (60.0 / out.wall_s);
        }
    }
    return out;
}

size_t peak_rss_kib() {
    struct rusage ru = {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) return static_cast<size_t>(ru.ru_maxrss);
    return 0;
}

TelemetryPoller::TelemetryPoller(int interval_ms) : interval_ms_(interval_ms) {}
TelemetryPoller::~TelemetryPoller() { stop(); }

void TelemetryPoller::start() {
    stop();
    snaps_.clear();
    t0_ms_ = now_ms();
    snaps_.push_back(take_sys_snapshot());
    running_.store(true);
    thr_ = std::thread([this] {
        while (running_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
            if (!running_.load()) break;
            snaps_.push_back(take_sys_snapshot());
        }
    });
}

void TelemetryPoller::stop() {
    if (!running_.exchange(false)) return;
    if (thr_.joinable()) thr_.join();
    snaps_.push_back(take_sys_snapshot());
    t1_ms_ = now_ms();
}

TelemetrySummary TelemetryPoller::summarize_window(double rel_start_s, double rel_end_s) const {
    return summarize_snapshots(snaps_, t0_ms_ + rel_start_s * 1000.0, t0_ms_ + rel_end_s * 1000.0);
}

TelemetrySummary TelemetryPoller::summarize_all() const {
    return summarize_snapshots(snaps_, t0_ms_, t1_ms_);
}

} // namespace npu_rt
