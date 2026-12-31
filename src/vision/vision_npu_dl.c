#define _POSIX_C_SOURCE 200809L
#include "mmproj_internal.h"
#include "ov_ir_vision.h"
#include "util.h"
#include "ze_graph_ext_min.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define NPU_CHUNK_LAYERS 3
#define NPU_MAX_BUCKETS  5

static const int64_t k_npu_buckets[NPU_MAX_BUCKETS] = { 256, 576, 1024, 1600, 2304 };

/* ---- Dynamically loaded libze_loader.so.1 symbol table ---- */

typedef struct {
    void *lib;
    int ze_inited;
    char init_err[256];

    mp_ze_pfnInit_t                                zeInit;
    mp_ze_pfnDriverGet_t                           zeDriverGet;
    mp_ze_pfnDriverGetProperties_t                 zeDriverGetProperties;
    mp_ze_pfnDriverGetApiVersion_t                 zeDriverGetApiVersion;
    mp_ze_pfnDriverGetExtensionProperties_t        zeDriverGetExtensionProperties;
    mp_ze_pfnDriverGetExtensionFunctionAddress_t   zeDriverGetExtensionFunctionAddress;
    mp_ze_pfnDeviceGet_t                           zeDeviceGet;
    mp_ze_pfnDeviceGetProperties_t                 zeDeviceGetProperties;
    mp_ze_pfnContextCreate_t                       zeContextCreate;
    mp_ze_pfnContextDestroy_t                      zeContextDestroy;
    mp_ze_pfnCommandQueueCreate_t                  zeCommandQueueCreate;
    mp_ze_pfnCommandQueueDestroy_t                 zeCommandQueueDestroy;
    mp_ze_pfnCommandQueueExecuteCommandLists_t     zeCommandQueueExecuteCommandLists;
    mp_ze_pfnCommandQueueSynchronize_t             zeCommandQueueSynchronize;
    mp_ze_pfnCommandListCreate_t                   zeCommandListCreate;
    mp_ze_pfnCommandListDestroy_t                  zeCommandListDestroy;
    mp_ze_pfnCommandListClose_t                    zeCommandListClose;
    mp_ze_pfnCommandListReset_t                    zeCommandListReset;
    mp_ze_pfnMemAllocHost_t                        zeMemAllocHost;
    mp_ze_pfnMemFree_t                             zeMemFree;
} ze_loader_api;

static pthread_once_t g_ze_once = PTHREAD_ONCE_INIT;
static ze_loader_api g_ze;

static int load_sym(void *lib, const char *name, void *fn_out) {
    void *sym = dlsym(lib, name);
    if (!sym) return -1;
    memcpy(fn_out, &sym, sizeof(sym));
    return 0;
}

static void ze_preinit_once(void) {
    memset(&g_ze, 0, sizeof(g_ze));
    void *lib = dlopen("libze_loader.so.1", RTLD_LAZY);
    if (!lib) {
        const char *de = dlerror();
        snprintf(g_ze.init_err, sizeof(g_ze.init_err),
                 "dlopen(libze_loader.so.1) failed: %s", de ? de : "unknown error");
        return;
    }

    int ok = 1;
    ok = ok && load_sym(lib, "zeInit", &g_ze.zeInit) == 0;
    ok = ok && load_sym(lib, "zeDriverGet", &g_ze.zeDriverGet) == 0;
    ok = ok && load_sym(lib, "zeDriverGetProperties", &g_ze.zeDriverGetProperties) == 0;
    ok = ok && load_sym(lib, "zeDriverGetApiVersion", &g_ze.zeDriverGetApiVersion) == 0;
    ok = ok && load_sym(lib, "zeDriverGetExtensionProperties", &g_ze.zeDriverGetExtensionProperties) == 0;
    ok = ok && load_sym(lib, "zeDriverGetExtensionFunctionAddress", &g_ze.zeDriverGetExtensionFunctionAddress) == 0;
    ok = ok && load_sym(lib, "zeDeviceGet", &g_ze.zeDeviceGet) == 0;
    ok = ok && load_sym(lib, "zeDeviceGetProperties", &g_ze.zeDeviceGetProperties) == 0;
    ok = ok && load_sym(lib, "zeContextCreate", &g_ze.zeContextCreate) == 0;
    ok = ok && load_sym(lib, "zeContextDestroy", &g_ze.zeContextDestroy) == 0;
    ok = ok && load_sym(lib, "zeCommandQueueCreate", &g_ze.zeCommandQueueCreate) == 0;
    ok = ok && load_sym(lib, "zeCommandQueueDestroy", &g_ze.zeCommandQueueDestroy) == 0;
    ok = ok && load_sym(lib, "zeCommandQueueExecuteCommandLists", &g_ze.zeCommandQueueExecuteCommandLists) == 0;
    ok = ok && load_sym(lib, "zeCommandQueueSynchronize", &g_ze.zeCommandQueueSynchronize) == 0;
    ok = ok && load_sym(lib, "zeCommandListCreate", &g_ze.zeCommandListCreate) == 0;
    ok = ok && load_sym(lib, "zeCommandListDestroy", &g_ze.zeCommandListDestroy) == 0;
    ok = ok && load_sym(lib, "zeCommandListClose", &g_ze.zeCommandListClose) == 0;
    ok = ok && load_sym(lib, "zeCommandListReset", &g_ze.zeCommandListReset) == 0;
    ok = ok && load_sym(lib, "zeMemAllocHost", &g_ze.zeMemAllocHost) == 0;
    ok = ok && load_sym(lib, "zeMemFree", &g_ze.zeMemFree) == 0;
    if (!ok) {
        snprintf(g_ze.init_err, sizeof(g_ze.init_err),
                 "libze_loader.so.1 missing required Level Zero symbols");
        dlclose(lib);
        return;
    }

    mp_ze_result_t rc = g_ze.zeInit(0);
    if (rc != MP_ZE_RESULT_SUCCESS) {
        snprintf(g_ze.init_err, sizeof(g_ze.init_err), "zeInit(0) failed (rc=0x%x)", rc);
        dlclose(lib);
        return;
    }

    g_ze.lib = lib;
    g_ze.ze_inited = 1;
}

int mmproj_npu_preinit(void) {
    pthread_once(&g_ze_once, ze_preinit_once);
    return g_ze.ze_inited;
}

static int find_vpu_device(mp_ze_driver_handle_t *out_drv,
                           mp_ze_device_handle_t *out_dev,
                           char *dev_name, size_t dev_name_sz,
                           char *err, size_t errsz) {
    if (!mmproj_npu_preinit()) {
        mmproj_set_err(err, errsz, "%s", g_ze.init_err[0] ? g_ze.init_err : "Level Zero unavailable");
        return -1;
    }

    uint32_t dc = 0;
    if (g_ze.zeDriverGet(&dc, NULL) != MP_ZE_RESULT_SUCCESS || dc == 0) {
        mmproj_set_err(err, errsz, "zeDriverGet returned 0 drivers");
        return -1;
    }
    mp_ze_driver_handle_t *drvs = (mp_ze_driver_handle_t *)calloc(dc, sizeof(*drvs));
    if (!drvs) {
        mmproj_set_err(err, errsz, "out of memory enumerating Level Zero drivers");
        return -1;
    }
    if (g_ze.zeDriverGet(&dc, drvs) != MP_ZE_RESULT_SUCCESS) {
        free(drvs);
        mmproj_set_err(err, errsz, "zeDriverGet failed");
        return -1;
    }

    int found = 0;
    for (uint32_t di = 0; di < dc && !found; di++) {
        uint32_t nc = 0;
        if (g_ze.zeDeviceGet(drvs[di], &nc, NULL) != MP_ZE_RESULT_SUCCESS || nc == 0) continue;
        mp_ze_device_handle_t *devs = (mp_ze_device_handle_t *)calloc(nc, sizeof(*devs));
        if (!devs) continue;
        if (g_ze.zeDeviceGet(drvs[di], &nc, devs) == MP_ZE_RESULT_SUCCESS) {
            for (uint32_t vi = 0; vi < nc; vi++) {
                mp_ze_device_properties_t props;
                memset(&props, 0, sizeof(props));
                props.stype = MP_ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                if (g_ze.zeDeviceGetProperties(devs[vi], &props) != MP_ZE_RESULT_SUCCESS) continue;
                if (props.type == MP_ZE_DEVICE_TYPE_VPU) {
                    if (out_drv) *out_drv = drvs[di];
                    if (out_dev) *out_dev = devs[vi];
                    if (dev_name && dev_name_sz > 0) {
                        snprintf(dev_name, dev_name_sz, "%s", props.name);
                    }
                    found = 1;
                    break;
                }
            }
        }
        free(devs);
    }
    free(drvs);

    if (!found) {
        mmproj_set_err(err, errsz,
                       "no ZE_DEVICE_TYPE_VPU device found (ensure mmproj_npu_preinit runs before SYCL)");
        return -1;
    }
    return 0;
}

int mmproj_npu_available(void) {
    char err[128];
    return find_vpu_device(NULL, NULL, NULL, 0, err, sizeof(err)) == 0 ? 1 : 0;
}

/* ---- Compiled bucket cache ---- */

typedef struct {
    mp_ze_graph_handle_t handle;
    int loaded_from_cache;
    size_t blob_bytes;
    double compile_ms;
    double reload_ms;
    double init_ms;
} npu_chunk_graph;

typedef struct {
    int64_t S_bucket;
    int n_chunks;
    npu_chunk_graph *chunks;
} npu_bucket_entry;

struct mmproj_npu_ctx {
    mp_ze_driver_handle_t drv;
    mp_ze_device_handle_t dev;
    mp_ze_context_handle_t ctx;
    mp_ze_command_queue_handle_t cmdq_norm;
    mp_ze_command_queue_handle_t cmdq_turbo;
    mp_ze_command_list_handle_t cmdl_init;
    mp_ze_command_list_handle_t cmdl_exec;
    mp_ze_graph_dditable_ext_t *gtbl;

    uint32_t driver_ver;
    mp_ze_graph_compiler_version_info_t compiler_ver;
    int has_cmdq_npu_ext;
    uint32_t cmdq_npu_ext_major;
    uint32_t cmdq_npu_ext_minor;
    int use_sdpa;
    int use_turbo;
    int cache_warned;
    char npu_name[MP_ZE_MAX_DEVICE_NAME];
    char cache_dir[PATH_MAX];

    /* Persistent DMA-coherent host buffers sized to scratch_S. */
    int64_t scratch_S;
    int64_t scratch_D;
    int64_t scratch_HD2;
    uint16_t *ping;
    uint16_t *pong;
    uint16_t *rope_cos;
    uint16_t *rope_sin;
    uint16_t *attn_mask;

    /* Loaded/compiled graphs per static bucket. */
    npu_bucket_entry buckets[NPU_MAX_BUCKETS];

    /* Last encode telemetry (for parity diagnostics). */
    double last_compile_ms;
    double last_reload_ms;
    double last_init_ms;
    size_t last_blob_bytes;
    int last_cache_hits;
    int last_cache_misses;
    int64_t last_bucket;
};

static int64_t pick_bucket(int n_pos) {
    for (int i = 0; i < NPU_MAX_BUCKETS; i++) {
        if ((int64_t)n_pos <= k_npu_buckets[i]) return k_npu_buckets[i];
    }
    return -1;
}

static int bucket_index(int64_t S) {
    for (int i = 0; i < NPU_MAX_BUCKETS; i++) {
        if (k_npu_buckets[i] == S) return i;
    }
    return -1;
}

static int mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof(tmp), "%s", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return -1;
    while (n > 1 && tmp[n - 1] == '/') tmp[--n] = '\0';

    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    return 0;
}

static void resolve_cache_dir(const char *override_dir, char *out, size_t outsz) {
    out[0] = '\0';
    if (override_dir && override_dir[0]) {
        snprintf(out, outsz, "%s", override_dir);
        return;
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0]) {
        snprintf(out, outsz, "%s/sluice/npu", xdg);
        return;
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(out, outsz, "%s/.cache/sluice/npu", home);
    }
}

static int read_entire_file(const char *path, uint8_t **out_data, size_t *out_len) {
    *out_data = NULL;
    *out_len = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out_data = buf;
    *out_len = (size_t)sz;
    return 0;
}

static int write_file_atomic(const char *path, const uint8_t *data, size_t len) {
    char tmp[PATH_MAX + 32];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return -1;
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    size_t wrote = fwrite(data, 1, len, fp);
    int ferr = ferror(fp);
    int crc = fclose(fp);
    if (wrote != len || ferr || crc != 0) {
        unlink(tmp);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return -1;
    }
    return 0;
}

static void read_build_log(mmproj_npu_ctx *nc, mp_ze_graph_build_log_handle_t log,
                           char *out, size_t outsz) {
    if (out && outsz > 0) out[0] = '\0';
    if (!log) return;
    if (nc->gtbl && nc->gtbl->pfnBuildLogGetString2 && out && outsz > 1) {
        uint32_t sz = 0;
        if (nc->gtbl->pfnBuildLogGetString2(log, &sz, NULL) == MP_ZE_RESULT_SUCCESS && sz > 0) {
            uint32_t cap = sz < (uint32_t)outsz ? sz : (uint32_t)(outsz - 1);
            char *tmp = (char *)malloc(sz);
            if (tmp) {
                if (nc->gtbl->pfnBuildLogGetString2(log, &sz, tmp) == MP_ZE_RESULT_SUCCESS) {
                    memcpy(out, tmp, cap);
                    out[cap] = '\0';
                }
                free(tmp);
            }
        }
    }
    if (nc->gtbl && nc->gtbl->pfnBuildLogDestroy) {
        nc->gtbl->pfnBuildLogDestroy(log);
    }
}

static int init_graph_handle(mmproj_npu_ctx *nc, mp_ze_graph_handle_t g, double *init_ms_out) {
    double t0 = now_sec();
    mp_ze_graph_properties_2_t gp2;
    memset(&gp2, 0, sizeof(gp2));
    gp2.stype = MP_ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2;
    if (nc->gtbl->pfnGetProperties2 &&
        nc->gtbl->pfnGetProperties2(g, &gp2) == MP_ZE_RESULT_SUCCESS &&
        gp2.initStageRequired == MP_ZE_GRAPH_STAGE_INITIALIZE) {
        mp_ze_result_t rc = nc->gtbl->pfnGraphInitialize(g);
        if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
        return rc == MP_ZE_RESULT_SUCCESS ? 0 : -1;
    }

    if (g_ze.zeCommandListReset(nc->cmdl_init) != MP_ZE_RESULT_SUCCESS) {
        if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
        return -1;
    }
    mp_ze_result_t rc = nc->gtbl->pfnAppendGraphInitialize(nc->cmdl_init, g, NULL, 0, NULL);
    if (rc != MP_ZE_RESULT_SUCCESS) {
        if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
        return -1;
    }
    if (g_ze.zeCommandListClose(nc->cmdl_init) != MP_ZE_RESULT_SUCCESS) {
        if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
        return -1;
    }
    rc = g_ze.zeCommandQueueExecuteCommandLists(nc->cmdq_norm, 1, &nc->cmdl_init, NULL);
    if (rc != MP_ZE_RESULT_SUCCESS) {
        if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
        return -1;
    }
    rc = g_ze.zeCommandQueueSynchronize(nc->cmdq_norm, UINT64_MAX);
    if (init_ms_out) *init_ms_out = (now_sec() - t0) * 1000.0;
    return rc == MP_ZE_RESULT_SUCCESS ? 0 : -1;
}

static void free_scratch(mmproj_npu_ctx *nc) {
    if (nc->ping)      { g_ze.zeMemFree(nc->ctx, nc->ping);      nc->ping = NULL; }
    if (nc->pong)      { g_ze.zeMemFree(nc->ctx, nc->pong);      nc->pong = NULL; }
    if (nc->rope_cos)  { g_ze.zeMemFree(nc->ctx, nc->rope_cos);  nc->rope_cos = NULL; }
    if (nc->rope_sin)  { g_ze.zeMemFree(nc->ctx, nc->rope_sin);  nc->rope_sin = NULL; }
    if (nc->attn_mask) { g_ze.zeMemFree(nc->ctx, nc->attn_mask); nc->attn_mask = NULL; }
    nc->scratch_S = 0;
    nc->scratch_D = 0;
    nc->scratch_HD2 = 0;
}

static uint16_t *alloc_npu_host(mmproj_npu_ctx *nc, size_t n_elems) {
    size_t raw = n_elems * sizeof(uint16_t);
    size_t aligned = (raw + 4095u) & ~(size_t)4095u;
    if (aligned == 0) aligned = 4096u;
    mp_ze_host_mem_alloc_desc_t hd;
    memset(&hd, 0, sizeof(hd));
    hd.stype = MP_ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void *p = NULL;
    if (g_ze.zeMemAllocHost(nc->ctx, &hd, aligned, 4096u, &p) != MP_ZE_RESULT_SUCCESS || !p) {
        return NULL;
    }
    memset(p, 0, aligned);
    return (uint16_t *)p;
}

static int ensure_scratch(mmproj_npu_ctx *nc, int64_t S, int64_t D, int64_t HD2,
                          char *err, size_t errsz) {
    if (nc->scratch_S >= S && nc->scratch_D == D && nc->scratch_HD2 == HD2 &&
        nc->ping && nc->pong && nc->rope_cos && nc->rope_sin && nc->attn_mask) {
        return 0;
    }
    free_scratch(nc);
    nc->ping      = alloc_npu_host(nc, (size_t)S * (size_t)D);
    nc->pong      = alloc_npu_host(nc, (size_t)S * (size_t)D);
    nc->rope_cos  = alloc_npu_host(nc, (size_t)S * (size_t)HD2);
    nc->rope_sin  = alloc_npu_host(nc, (size_t)S * (size_t)HD2);
    nc->attn_mask = alloc_npu_host(nc, (size_t)S * (size_t)S);
    if (!nc->ping || !nc->pong || !nc->rope_cos || !nc->rope_sin || !nc->attn_mask) {
        free_scratch(nc);
        mmproj_set_err(err, errsz, "zeMemAllocHost failed for NPU vision scratch (S=%lld)", (long long)S);
        return -1;
    }
    nc->scratch_S = S;
    nc->scratch_D = D;
    nc->scratch_HD2 = HD2;
    return 0;
}

static void save_native_blob(mmproj_npu_ctx *nc, mp_ze_graph_handle_t g,
                             const char *cache_path, size_t *blob_bytes_out) {
    size_t sz = 0;
    const uint8_t *view = NULL;
    uint8_t *copy = NULL;
    if (nc->gtbl->pfnGetNativeBinary2 &&
        nc->gtbl->pfnGetNativeBinary2(g, &sz, &view) == MP_ZE_RESULT_SUCCESS &&
        view && sz > 0) {
        if (blob_bytes_out) *blob_bytes_out = sz;
        if (cache_path && cache_path[0]) {
            if (write_file_atomic(cache_path, view, sz) != 0 && !nc->cache_warned) {
                nc->cache_warned = 1;
                fprintf(stderr, "[mmproj] warning: cannot write NPU blob cache '%s': %s\n",
                        cache_path, strerror(errno));
            }
        }
        return;
    }
    if (nc->gtbl->pfnGetNativeBinary &&
        nc->gtbl->pfnGetNativeBinary(g, &sz, NULL) == MP_ZE_RESULT_SUCCESS && sz > 0) {
        copy = (uint8_t *)malloc(sz);
        if (!copy) return;
        if (nc->gtbl->pfnGetNativeBinary(g, &sz, copy) == MP_ZE_RESULT_SUCCESS) {
            if (blob_bytes_out) *blob_bytes_out = sz;
            if (cache_path && cache_path[0]) {
                if (write_file_atomic(cache_path, copy, sz) != 0 && !nc->cache_warned) {
                    nc->cache_warned = 1;
                    fprintf(stderr, "[mmproj] warning: cannot write NPU blob cache '%s': %s\n",
                            cache_path, strerror(errno));
                }
            }
        }
        free(copy);
    }
}

static int compile_or_load_chunk(mmproj_npu_ctx *nc, const mmproj *mp,
                                 int64_t S, int chunk_idx, int n_chunks,
                                 int layer_start, int n_layers,
                                 npu_chunk_graph *out, char *err, size_t errsz) {
    memset(out, 0, sizeof(*out));

    char cache_path[PATH_MAX + 256];
    cache_path[0] = '\0';
    if (nc->cache_dir[0]) {
        if (mkdir_p(nc->cache_dir) == 0) {
            char sha16[17];
            memcpy(sha16, mp->sha256_hex, 16);
            sha16[16] = '\0';
            const char *mode_sfx = nc->use_sdpa ? "" : "_nosdpa";
            snprintf(cache_path, sizeof(cache_path),
                     "%s/%s_q3vl_S%lld_c%d_L%d_fp16%s_drv%u_cmp%u.%u.blob",
                     nc->cache_dir, sha16, (long long)S, chunk_idx, n_layers,
                     mode_sfx, nc->driver_ver,
                     (unsigned)nc->compiler_ver.major, (unsigned)nc->compiler_ver.minor);
        } else if (!nc->cache_warned) {
            nc->cache_warned = 1;
            fprintf(stderr, "[mmproj] warning: NPU cache dir '%s' unavailable (%s); continuing without disk cache\n",
                    nc->cache_dir, strerror(errno));
        }
    }

    /* 1. Try loading precompiled native blob from disk. */
    if (cache_path[0]) {
        uint8_t *blob = NULL;
        size_t blob_len = 0;
        if (read_entire_file(cache_path, &blob, &blob_len) == 0) {
            mp_ze_graph_desc_2_t nd;
            memset(&nd, 0, sizeof(nd));
            nd.stype = MP_ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
            nd.format = MP_ZE_GRAPH_FORMAT_NATIVE;
            nd.inputSize = blob_len;
            nd.pInput = blob;
            nd.flags = MP_ZE_GRAPH_FLAG_DISABLE_CACHING;

            mp_ze_graph_handle_t gh = NULL;
            mp_ze_graph_build_log_handle_t log = NULL;
            double t0 = now_sec();
            mp_ze_result_t rc = nc->gtbl->pfnCreate3(nc->ctx, nc->dev, &nd, &gh, &log);
            double r_ms = (now_sec() - t0) * 1000.0;

            if (rc == MP_ZE_RESULT_SUCCESS && gh) {
                if (log && nc->gtbl->pfnBuildLogDestroy) nc->gtbl->pfnBuildLogDestroy(log);
                double i_ms = 0.0;
                /* Keep blob alive until init_graph_handle completes (driver reads pInput lazily). */
                int init_rc = init_graph_handle(nc, gh, &i_ms);
                free(blob);
                if (init_rc == 0) {
                    out->handle = gh;
                    out->loaded_from_cache = 1;
                    out->blob_bytes = blob_len;
                    out->reload_ms = r_ms;
                    out->init_ms = i_ms;
                    return 0;
                }
                nc->gtbl->pfnDestroy(gh);
            } else {
                char blog[256];
                read_build_log(nc, log, blog, sizeof(blog));
                free(blob);
            }
            /* Corrupt or stale blob: delete and recompile once. */
            fprintf(stderr, "[mmproj] warning: stale/corrupt NPU blob '%s'; recompiling\n", cache_path);
            unlink(cache_path);
        }
    }

    /* 2. Build OpenVINO IR v11 NGRAPH_LITE buffer and compile on NPU. */
    uint8_t *ir_buf = NULL;
    size_t ir_len = 0;
    if (mmproj_ov_build_vit_chunk(mp, layer_start, n_layers, S, nc->use_sdpa,
                                  nc->compiler_ver, &ir_buf, &ir_len, err, errsz) != 0) {
        return -1;
    }

    const char *bflags = nc->use_turbo
        ? "--inputs_precisions=\"0:FP16 1:FP16 2:FP16 3:FP16\" --outputs_precisions=\"0:FP16\" --config NPU_TURBO=\"YES\" PERFORMANCE_HINT=\"LATENCY\""
        : "--inputs_precisions=\"0:FP16 1:FP16 2:FP16 3:FP16\" --outputs_precisions=\"0:FP16\" --config PERFORMANCE_HINT=\"LATENCY\"";

    mp_ze_graph_desc_2_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.stype = MP_ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
    desc.format = MP_ZE_GRAPH_FORMAT_NGRAPH_LITE;
    desc.inputSize = ir_len;
    desc.pInput = ir_buf;
    desc.pBuildFlags = bflags;
    desc.flags = MP_ZE_GRAPH_FLAG_DISABLE_CACHING;

    mp_ze_graph_handle_t gh = NULL;
    mp_ze_graph_build_log_handle_t log = NULL;
    if (mp->log_out) {
        fprintf(mp->log_out, "sluice: compiling NPU vision bucket S=%lld chunk %d/%d (layers %d-%d)...\n",
                (long long)S, chunk_idx + 1, n_chunks, layer_start, layer_start + n_layers - 1);
        fflush(mp->log_out);
    }
    double t0 = now_sec();
    mp_ze_result_t rc = nc->gtbl->pfnCreate3(nc->ctx, nc->dev, &desc, &gh, &log);
    double c_ms = (now_sec() - t0) * 1000.0;
    free(ir_buf);

    if (rc != MP_ZE_RESULT_SUCCESS || !gh) {
        char blog[512];
        read_build_log(nc, log, blog, sizeof(blog));
        mmproj_set_err(err, errsz, "NPU compile failed for S=%lld chunk=%d (rc=0x%x)%s%s",
                       (long long)S, chunk_idx, rc, blog[0] ? ": " : "", blog);
        return -1;
    }
    if (log && nc->gtbl->pfnBuildLogDestroy) nc->gtbl->pfnBuildLogDestroy(log);

    size_t blob_bytes = 0;
    save_native_blob(nc, gh, cache_path, &blob_bytes);

    double i_ms = 0.0;
    if (init_graph_handle(nc, gh, &i_ms) != 0) {
        nc->gtbl->pfnDestroy(gh);
        mmproj_set_err(err, errsz, "NPU graph initialize failed for S=%lld chunk=%d",
                       (long long)S, chunk_idx);
        return -1;
    }

    if (mp->log_out) {
        fprintf(mp->log_out, "sluice: compiled NPU vision bucket S=%lld chunk %d/%d in %.1f s (%.1f MiB%s)\n",
                (long long)S, chunk_idx + 1, n_chunks, c_ms / 1000.0,
                (double)blob_bytes / (1024.0 * 1024.0), cache_path[0] ? ", cached" : "");
        fflush(mp->log_out);
    }

    out->handle = gh;
    out->loaded_from_cache = 0;
    out->blob_bytes = blob_bytes;
    out->compile_ms = c_ms;
    out->init_ms = i_ms;
    return 0;
}

static npu_bucket_entry *ensure_bucket(mmproj_npu_ctx *nc, const mmproj *mp,
                                       int64_t S, char *err, size_t errsz) {
    int bi = bucket_index(S);
    if (bi < 0) {
        mmproj_set_err(err, errsz, "invalid NPU bucket size %lld", (long long)S);
        return NULL;
    }
    npu_bucket_entry *be = &nc->buckets[bi];
    if (be->chunks && be->n_chunks > 0) return be;

    const int n_total = mp->hp.n_layer;
    const int n_chunks = (n_total + NPU_CHUNK_LAYERS - 1) / NPU_CHUNK_LAYERS;
    npu_chunk_graph *chunks = (npu_chunk_graph *)calloc((size_t)n_chunks, sizeof(*chunks));
    if (!chunks) {
        mmproj_set_err(err, errsz, "out of memory allocating NPU chunk table");
        return NULL;
    }

    double t_bucket0 = now_sec();
    int n_hits = 0;
    int n_misses = 0;
    size_t total_blob_bytes = 0;
    for (int ci = 0; ci < n_chunks; ci++) {
        int l0 = ci * NPU_CHUNK_LAYERS;
        int nl = n_total - l0;
        if (nl > NPU_CHUNK_LAYERS) nl = NPU_CHUNK_LAYERS;
        if (compile_or_load_chunk(nc, mp, S, ci, n_chunks, l0, nl, &chunks[ci], err, errsz) != 0) {
            for (int j = 0; j < ci; j++) {
                if (chunks[j].handle) nc->gtbl->pfnDestroy(chunks[j].handle);
            }
            free(chunks);
            return NULL;
        }
        if (chunks[ci].loaded_from_cache) n_hits++;
        else n_misses++;
        total_blob_bytes += chunks[ci].blob_bytes;
    }
    double total_s = now_sec() - t_bucket0;
    if (mp->log_out) {
        if (n_misses > 0) {
            fprintf(mp->log_out,
                    "sluice: NPU vision bucket S=%lld ready (compiled %d/%d chunks in %.1f s, %d from cache, %.1f MiB)\n",
                    (long long)S, n_misses, n_chunks, total_s, n_hits,
                    (double)total_blob_bytes / (1024.0 * 1024.0));
        } else {
            fprintf(mp->log_out,
                    "sluice: loaded NPU vision bucket S=%lld from cache (%d chunks, %.1f MiB in %.2f s)\n",
                    (long long)S, n_chunks, (double)total_blob_bytes / (1024.0 * 1024.0), total_s);
        }
        fflush(mp->log_out);
    }

    be->S_bucket = S;
    be->n_chunks = n_chunks;
    be->chunks = chunks;
    return be;
}

mmproj_npu_ctx *mmproj_npu_create(const char *cache_dir_override, char *err, size_t errsz) {
    mp_ze_driver_handle_t drv = NULL;
    mp_ze_device_handle_t dev = NULL;
    char dev_name[MP_ZE_MAX_DEVICE_NAME];
    if (find_vpu_device(&drv, &dev, dev_name, sizeof(dev_name), err, errsz) != 0) {
        return NULL;
    }

    mmproj_npu_ctx *nc = (mmproj_npu_ctx *)calloc(1, sizeof(*nc));
    if (!nc) {
        mmproj_set_err(err, errsz, "out of memory allocating mmproj_npu_ctx");
        return NULL;
    }
    nc->drv = drv;
    nc->dev = dev;
    nc->use_sdpa = 1;
    nc->use_turbo = 1;
    snprintf(nc->npu_name, sizeof(nc->npu_name), "%s", dev_name);
    resolve_cache_dir(cache_dir_override, nc->cache_dir, sizeof(nc->cache_dir));

    /* Optional internal env override for attention fallback diagnostics. */
    const char *no_sdpa = getenv("SLUICE_NPU_NO_SDPA");
    if (no_sdpa && strcmp(no_sdpa, "1") == 0) nc->use_sdpa = 0;

    mp_ze_driver_properties_t dprops;
    memset(&dprops, 0, sizeof(dprops));
    dprops.stype = MP_ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    if (g_ze.zeDriverGetProperties(drv, &dprops) == MP_ZE_RESULT_SUCCESS) {
        nc->driver_ver = dprops.driverVersion;
    }

    uint32_t ext_cnt = 0;
    if (g_ze.zeDriverGetExtensionProperties(drv, &ext_cnt, NULL) == MP_ZE_RESULT_SUCCESS && ext_cnt > 0) {
        mp_ze_driver_extension_properties_t *exts =
            (mp_ze_driver_extension_properties_t *)calloc(ext_cnt, sizeof(*exts));
        if (exts) {
            if (g_ze.zeDriverGetExtensionProperties(drv, &ext_cnt, exts) == MP_ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < ext_cnt; i++) {
                    if (strcmp(exts[i].name, MP_ZE_COMMAND_QUEUE_NPU_EXT_NAME) == 0) {
                        nc->has_cmdq_npu_ext = 1;
                        nc->cmdq_npu_ext_major = MP_ZE_MAJOR_VERSION(exts[i].version);
                        nc->cmdq_npu_ext_minor = MP_ZE_MINOR_VERSION(exts[i].version);
                    }
                }
            }
            free(exts);
        }
    }

    mp_ze_context_desc_t cdesc;
    memset(&cdesc, 0, sizeof(cdesc));
    cdesc.stype = MP_ZE_STRUCTURE_TYPE_CONTEXT_DESC;
    if (g_ze.zeContextCreate(drv, &cdesc, &nc->ctx) != MP_ZE_RESULT_SUCCESS) {
        mmproj_set_err(err, errsz, "zeContextCreate failed for NPU");
        mmproj_npu_destroy(nc);
        return NULL;
    }

    mp_ze_command_queue_desc_t qdesc;
    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.stype = MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    if (g_ze.zeCommandQueueCreate(nc->ctx, dev, &qdesc, &nc->cmdq_norm) != MP_ZE_RESULT_SUCCESS) {
        mmproj_set_err(err, errsz, "zeCommandQueueCreate failed for NPU");
        mmproj_npu_destroy(nc);
        return NULL;
    }

    if (nc->has_cmdq_npu_ext) {
        if (nc->cmdq_npu_ext_major > 1u || nc->cmdq_npu_ext_minor >= 1u) {
            mp_ze_command_queue_desc_npu_ext_2_t qext2;
            memset(&qext2, 0, sizeof(qext2));
            qext2.stype = MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2;
            qext2.options = MP_ZE_NPU_COMMAND_QUEUE_OPTION_TURBO;
            mp_ze_command_queue_desc_t qt = qdesc;
            qt.pNext = &qext2;
            if (g_ze.zeCommandQueueCreate(nc->ctx, dev, &qt, &nc->cmdq_turbo) != MP_ZE_RESULT_SUCCESS) {
                nc->cmdq_turbo = NULL;
            }
        }
        if (!nc->cmdq_turbo) {
            mp_ze_command_queue_desc_npu_ext_t qext;
            memset(&qext, 0, sizeof(qext));
            qext.stype = MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT;
            qext.turbo = true;
            mp_ze_command_queue_desc_t qt = qdesc;
            qt.pNext = &qext;
            if (g_ze.zeCommandQueueCreate(nc->ctx, dev, &qt, &nc->cmdq_turbo) != MP_ZE_RESULT_SUCCESS) {
                nc->cmdq_turbo = NULL;
            }
        }
    }

    mp_ze_command_list_desc_t ldesc;
    memset(&ldesc, 0, sizeof(ldesc));
    ldesc.stype = MP_ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    if (g_ze.zeCommandListCreate(nc->ctx, dev, &ldesc, &nc->cmdl_init) != MP_ZE_RESULT_SUCCESS ||
        g_ze.zeCommandListCreate(nc->ctx, dev, &ldesc, &nc->cmdl_exec) != MP_ZE_RESULT_SUCCESS) {
        mmproj_set_err(err, errsz, "zeCommandListCreate failed for NPU");
        mmproj_npu_destroy(nc);
        return NULL;
    }

    void *tbl_ptr = NULL;
    if (g_ze.zeDriverGetExtensionFunctionAddress(drv, MP_ZE_GRAPH_EXT_NAME, &tbl_ptr) != MP_ZE_RESULT_SUCCESS ||
        !tbl_ptr) {
        mmproj_set_err(err, errsz, "ZE_extension_graph unavailable on NPU driver");
        mmproj_npu_destroy(nc);
        return NULL;
    }
    nc->gtbl = (mp_ze_graph_dditable_ext_t *)tbl_ptr;
    if (!nc->gtbl->pfnCreate3 || !nc->gtbl->pfnDestroy || !nc->gtbl->pfnSetArgumentValue ||
        !nc->gtbl->pfnAppendGraphExecute) {
        mmproj_set_err(err, errsz, "NPU ZE_extension_graph table missing required v1.12 functions");
        mmproj_npu_destroy(nc);
        return NULL;
    }

    mp_ze_device_graph_properties_2_t gp2;
    memset(&gp2, 0, sizeof(gp2));
    gp2.stype = MP_ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2;
    if (nc->gtbl->pfnDeviceGetGraphProperties2 &&
        nc->gtbl->pfnDeviceGetGraphProperties2(dev, &gp2) == MP_ZE_RESULT_SUCCESS) {
        nc->compiler_ver = gp2.compilerVersion;
    } else if (nc->gtbl->pfnDeviceGetGraphProperties) {
        mp_ze_device_graph_properties_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.stype = MP_ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES;
        if (nc->gtbl->pfnDeviceGetGraphProperties(dev, &gp) != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "pfnDeviceGetGraphProperties failed on NPU");
            mmproj_npu_destroy(nc);
            return NULL;
        }
        nc->compiler_ver = gp.compilerVersion;
    } else {
        mmproj_set_err(err, errsz, "NPU graph extension missing DeviceGetGraphProperties");
        mmproj_npu_destroy(nc);
        return NULL;
    }

    return nc;
}

void mmproj_npu_destroy(mmproj_npu_ctx *nc) {
    if (!nc) return;
    for (int i = 0; i < NPU_MAX_BUCKETS; i++) {
        if (nc->buckets[i].chunks) {
            for (int c = 0; c < nc->buckets[i].n_chunks; c++) {
                if (nc->buckets[i].chunks[c].handle && nc->gtbl && nc->gtbl->pfnDestroy) {
                    nc->gtbl->pfnDestroy(nc->buckets[i].chunks[c].handle);
                }
            }
            free(nc->buckets[i].chunks);
        }
    }
    if (nc->ctx) free_scratch(nc);
    if (nc->cmdl_init)  g_ze.zeCommandListDestroy(nc->cmdl_init);
    if (nc->cmdl_exec)  g_ze.zeCommandListDestroy(nc->cmdl_exec);
    if (nc->cmdq_turbo) g_ze.zeCommandQueueDestroy(nc->cmdq_turbo);
    if (nc->cmdq_norm)  g_ze.zeCommandQueueDestroy(nc->cmdq_norm);
    if (nc->ctx)        g_ze.zeContextDestroy(nc->ctx);
    free(nc);
}

int mmproj_npu_encode(mmproj *mp, const mmproj_preproc *pp,
                      mmproj_img_emb *out, char *err, size_t errsz) {
    if (!mp || !mp->npu || !pp || !out) {
        mmproj_set_err(err, errsz, "invalid mmproj_npu_encode arguments");
        return -1;
    }
    mmproj_npu_ctx *nc = mp->npu;
    const mmproj_hparams *hp = &mp->hp;
    const int n_pos = pp->n_pos;
    const int D = hp->n_embd;
    const int HD2 = hp->d_head / 2;

    const int64_t S = pick_bucket(n_pos);
    if (S < 0) {
        mmproj_set_err(err, errsz, "patch count %d exceeds max NPU bucket %lld",
                       n_pos, (long long)k_npu_buckets[NPU_MAX_BUCKETS - 1]);
        return -1;
    }

    if (ensure_scratch(nc, S, D, HD2, err, errsz) != 0) {
        return -1;
    }

    npu_bucket_entry *be = ensure_bucket(nc, mp, S, err, errsz);
    if (!be) return -1;

    nc->last_compile_ms = 0.0;
    nc->last_reload_ms = 0.0;
    nc->last_init_ms = 0.0;
    nc->last_blob_bytes = 0;
    nc->last_cache_hits = 0;
    nc->last_cache_misses = 0;
    nc->last_bucket = S;
    for (int ci = 0; ci < be->n_chunks; ci++) {
        nc->last_compile_ms += be->chunks[ci].compile_ms;
        nc->last_reload_ms += be->chunks[ci].reload_ms;
        nc->last_init_ms += be->chunks[ci].init_ms;
        nc->last_blob_bytes += be->chunks[ci].blob_bytes;
        if (be->chunks[ci].loaded_from_cache) nc->last_cache_hits++;
        else nc->last_cache_misses++;
    }

    /* Pack real rows + padding into DMA-coherent NPU host buffers. */
    const uint16_t h_zero = 0u;
    const uint16_t h_one = mmproj_f32_to_f16(1.0f);
    const uint16_t h_mask_pad = mmproj_f32_to_f16(-10000.0f);

    const size_t real_xd = (size_t)n_pos * (size_t)D;
    for (size_t i = 0; i < real_xd; i++) {
        nc->ping[i] = mmproj_f32_to_f16(pp->patch_inp[i]);
    }
    if ((int64_t)n_pos < S) {
        memset(nc->ping + real_xd, 0, (size_t)(S - n_pos) * (size_t)D * sizeof(uint16_t));
    }

    const size_t real_cs = (size_t)n_pos * (size_t)HD2;
    for (size_t i = 0; i < real_cs; i++) {
        nc->rope_cos[i] = mmproj_f32_to_f16(pp->rope_cos[i]);
        nc->rope_sin[i] = mmproj_f32_to_f16(pp->rope_sin[i]);
    }
    for (int64_t r = n_pos; r < S; r++) {
        uint16_t *cr = nc->rope_cos + (size_t)r * (size_t)HD2;
        uint16_t *sr = nc->rope_sin + (size_t)r * (size_t)HD2;
        for (int k = 0; k < HD2; k++) {
            cr[k] = h_one;
            sr[k] = h_zero;
        }
    }

    /* Additive mask [1, 1, S, S]: 0 for real keys (< n_pos), -10000 for padded keys. */
    for (int64_t q = 0; q < S; q++) {
        uint16_t *mr = nc->attn_mask + (size_t)q * (size_t)S;
        for (int64_t k = 0; k < n_pos; k++) mr[k] = h_zero;
        for (int64_t k = n_pos; k < S; k++) mr[k] = h_mask_pad;
    }

    mp_ze_command_queue_handle_t nq = nc->cmdq_turbo ? nc->cmdq_turbo : nc->cmdq_norm;
    uint16_t *cur_in = nc->ping;
    uint16_t *cur_out = nc->pong;

    double t0 = now_sec();
    for (int ci = 0; ci < be->n_chunks; ci++) {
        mp_ze_graph_handle_t gh = be->chunks[ci].handle;
        mp_ze_result_t rc = MP_ZE_RESULT_SUCCESS;
        rc |= nc->gtbl->pfnSetArgumentValue(gh, 0, cur_in);
        rc |= nc->gtbl->pfnSetArgumentValue(gh, 1, nc->rope_cos);
        rc |= nc->gtbl->pfnSetArgumentValue(gh, 2, nc->rope_sin);
        rc |= nc->gtbl->pfnSetArgumentValue(gh, 3, nc->attn_mask);
        rc |= nc->gtbl->pfnSetArgumentValue(gh, 4, cur_out);
        if (rc != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "pfnSetArgumentValue failed for chunk %d (rc=0x%x)", ci, rc);
            return -1;
        }
        if (g_ze.zeCommandListReset(nc->cmdl_exec) != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "zeCommandListReset failed for chunk %d", ci);
            return -1;
        }
        rc = nc->gtbl->pfnAppendGraphExecute(nc->cmdl_exec, gh, NULL, NULL, 0, NULL);
        if (rc != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "pfnAppendGraphExecute failed for chunk %d (rc=0x%x)", ci, rc);
            return -1;
        }
        if (g_ze.zeCommandListClose(nc->cmdl_exec) != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "zeCommandListClose failed for chunk %d", ci);
            return -1;
        }
        rc = g_ze.zeCommandQueueExecuteCommandLists(nq, 1, &nc->cmdl_exec, NULL);
        if (rc != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "zeCommandQueueExecuteCommandLists failed for chunk %d (rc=0x%x)", ci, rc);
            return -1;
        }
        rc = g_ze.zeCommandQueueSynchronize(nq, UINT64_MAX);
        if (rc != MP_ZE_RESULT_SUCCESS) {
            mmproj_set_err(err, errsz, "zeCommandQueueSynchronize failed for chunk %d (rc=0x%x)", ci, rc);
            return -1;
        }

        uint16_t *tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
    }
    double t1 = now_sec();

    /* Unpack real n_pos rows from cur_in (FP16) -> FP32, run post_ln + merger on CPU. */
    float *vit_raw = (float *)malloc(real_xd * sizeof(float));
    float *vit_ln  = (float *)malloc(real_xd * sizeof(float));
    if (!vit_raw || !vit_ln) {
        free(vit_raw);
        free(vit_ln);
        mmproj_set_err(err, errsz, "out of memory unpacking NPU vision output");
        return -1;
    }
    for (size_t i = 0; i < real_xd; i++) {
        vit_raw[i] = mmproj_f16_to_f32(cur_in[i]);
    }

    const int n_tokens = pp->grid_h * pp->grid_w;
    if (mmproj_emb_alloc_mmap(out, n_tokens, hp->projection_dim, err, errsz) != 0) {
        free(vit_raw);
        free(vit_ln);
        return -1;
    }

    mmproj_layernorm_cpu(mp->work_pool, vit_raw, mp->post_ln_w, mp->post_ln_b,
                         vit_ln, n_pos, D, hp->eps);
    free(vit_raw);

    int mrc = mmproj_merger_cpu(mp, vit_ln, n_pos, out->data, err, errsz);
    free(vit_ln);
    if (mrc != 0) {
        mmproj_img_emb_free(out);
        return -1;
    }
    double t2 = now_sec();

    out->grid_h = pp->grid_h;
    out->grid_w = pp->grid_w;
    out->patch_h = pp->patch_h;
    out->patch_w = pp->patch_w;
    snprintf(out->dev_used, sizeof(out->dev_used), "npu");
    out->encode_ms = (t1 - t0) * 1000.0;
    out->merge_ms = (t2 - t1) * 1000.0;
    return 0;
}

void mmproj_npu_last_stats(const mmproj *mp, int64_t *bucket_out,
                           double *compile_ms_out, double *reload_ms_out,
                           double *init_ms_out, size_t *blob_bytes_out,
                           int *cache_hits_out, int *cache_misses_out) {
    if (!mp || !mp->npu) return;
    const mmproj_npu_ctx *nc = mp->npu;
    if (bucket_out)       *bucket_out = nc->last_bucket;
    if (compile_ms_out)   *compile_ms_out = nc->last_compile_ms;
    if (reload_ms_out)    *reload_ms_out = nc->last_reload_ms;
    if (init_ms_out)      *init_ms_out = nc->last_init_ms;
    if (blob_bytes_out)   *blob_bytes_out = nc->last_blob_bytes;
    if (cache_hits_out)   *cache_hits_out = nc->last_cache_hits;
    if (cache_misses_out) *cache_misses_out = nc->last_cache_misses;
}
