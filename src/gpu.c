// GPU backend. See gpu.h. The steps and their order follow model_decode_rows, attn_linear,
// attn_full and ffn in src/model.c, and each shader in src/shaders/ names the CPU code it
// follows. Inputs are quantized as the CPU quantizes them, so dot products are the same
// integer math; float sums are added in a different order, and the GPU's exp and division
// are within an ulp or so of the CPU's. tests/verify_reference.sh checks the result.
#define _GNU_SOURCE
#include "gpu.h"
#include "model_impl.h"
#include "tables.h"
#include "util.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <vulkan/vulkan.h>

#define NT 8            // input rows per tile, as in mm.comp
#define MV_ROWS 4       // weight rows per thread, as MAXR in mm.comp
#define MM_TPR 16       // threads per weight row, as TPR in mm.comp
#define MT_BM 64        // weight rows per group in mt.comp and mx.comp (BM there)
#define MT_BN 64        // input rows per tile in mt.comp and mx.comp (BN there)
#define MT_MIN 64       // batches of at least this many rows use the tiled kernel
#define GDN2_MIN 4      // batches of at least this many tokens use gdn2.comp, shorter ones gdn.comp (measured with GPU_CHECK_TIME)
#define GDN2_SGS 4      // subgroups a group has in gdn2.comp (SGS there)
#define GDN2_RPS 8      // state rows a subgroup owns in gdn2.comp (RPS there)
#define SCAN_CELLS 256  // as CELLS in attn.glsl
#define SCAN_SCRATCH_MAX ((size_t)256 << 20)
#define CHUNK_TARGET ((size_t)64 << 20) // expert cache memory is imported in pieces this big
#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) die("%s failed: %d", #call, (int)r_); } while (0)

typedef struct { const char *name; const unsigned char *data; unsigned size; } spv_blob;
extern const spv_blob gpu_spv[];
extern const int gpu_spv_count;

enum {
    P_QUANT, P_RMS, P_EW, P_CONV, P_GDN, P_ROPE, P_SCORE, P_REDUCE, P_SOFTMAX, P_MIX, P_ROUTE, P_COMBINE, P_GDN2,
    P_MM_F32, P_MM_Q8_0, P_MM_IQ3_S, P_MM_IQ4_XS, P_MM_Q6_K, P_MV_F32, P_MV_Q8_0, P_MV_IQ3_S, P_MV_IQ4_XS, P_MV_Q6_K,
    P_MT_Q8_0, P_MT_IQ3_S, P_MT_IQ4_XS, P_MT_Q6_K, P_MX_Q8_0, P_MX_IQ3_S, P_MX_IQ4_XS, N_PIPES
};
static const char *const pipe_names[N_PIPES] = {"quant", "rmsnorm", "ew", "conv", "gdn", "rope", "attn_score", "attn_reduce", "attn_softmax",
                                                "attn_mix", "route", "combine", "gdn2", "mm_f32", "mm_q8_0", "mm_iq3_s", "mm_iq4_xs", "mm_q6_k",
                                                "mv_f32", "mv_q8_0", "mv_iq3_s", "mv_iq4_xs", "mv_q6_k", "mt_q8_0", "mt_iq3_s", "mt_iq4_xs", "mt_q6_k",
                                                "mx_q8_0", "mx_iq3_s", "mx_iq4_xs"};

typedef struct {
    uint8_t *host;
    size_t bytes;
    VkBuffer buf;
    VkDeviceMemory mem;
    uint64_t addr;
} region;

// An expert cache's memory, imported piece by piece as slots in each piece come into use.
typedef struct {
    uint8_t *base;
    size_t bytes, piece;
    region *pieces;
    int n_pieces;
} cache_map;

// Activation buffers, as device addresses in the act region. Sized for n_ubatch tokens.
typedef struct {
    uint64_t cur, sa, norm, attn, post, big1, big2, big3, big4, k, v, alpha, beta, gamma;
    uint64_t logits_r, ids, weights, gate, up, hid, down, sh_gate, sh_up, sh_hid, sh_down, sh_g;
    uint64_t rope, hout, logits;
    uint64_t qx, qxd, qx0, qx0d, qbig, qbigd, qhid, qhidd, qshid, qshidd, qh, qhd;
    uint64_t tab_gate, tab_up, tab_down, tiles, mem_tok, mem_row, indirect;
} acts;

struct gpu {
    model *m;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties memp;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props;
    VkPipelineLayout layout;
    VkPipeline pipes[N_PIPES];
    int coopmat; // the device has the int8 8 x 16 x 32 cooperative matrix, and the mx_* pipelines exist
    VkCommandPool pool;
    VkCommandBuffer *cmds;
    VkFence fence;
    VkSemaphore sem_gpu, sem_host; // timelines: layer routed, layer's experts in place
    uint64_t timeline;
    region res, act, scan, grid;
    region *kv; // [n_layer][2], keys then values, unused for recurrent layers
    cache_map *caches;
    acts a;
    int scan_tokens; // tokens per scan dispatch, limited by the scratch size

    // ENGINE_GPU_PROFILE=1: a timestamp after every dispatch, totals per kernel at exit.
    // Each dispatch then waits for the one before, so totals are a little high.
    int profile;
    // ENGINE_GPU_TIMING=1: a timestamp pair per command buffer, no barriers added, and a CPU/GPU time
    // split printed after every batch of 1024 rows or more.
    int timing;
    VkQueryPool tq;
    VkQueryPool queries;
    uint32_t n_queries, max_queries;
    int *query_pipe;
    double pipe_ms[N_PIPES], record_ms, decodes;
    uint64_t pipe_runs[N_PIPES];
};

//
// Vulkan setup
//

static region import(gpu *g, void *host, size_t bytes, const char *what) {
    region r = {.host = host, .bytes = (bytes + 4095) & ~(size_t)4095};
    if ((uintptr_t)host & 4095) die("%s: not page aligned", what);
    VkExternalMemoryBufferCreateInfo ext = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &ext, .size = r.bytes,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
    VK(vkCreateBuffer(g->dev, &bci, NULL, &r.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g->dev, r.buf, &req);
    VkMemoryHostPointerPropertiesEXT hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VK(g->host_props(g->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host, &hp));
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < g->memp.memoryTypeCount && type == UINT32_MAX; i++)
        if (req.memoryTypeBits & hp.memoryTypeBits & (1u << i)) type = i;
    if (type == UINT32_MAX) die("%s: no GPU memory type imports host memory", what);
    VkImportMemoryHostPointerInfoEXT imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
                                            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, .pHostPointer = host};
    VkMemoryAllocateFlagsInfo fl = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = &imp, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &fl, .allocationSize = r.bytes, .memoryTypeIndex = type};
    VK(vkAllocateMemory(g->dev, &mai, NULL, &r.mem));
    VK(vkBindBufferMemory(g->dev, r.buf, r.mem, 0));
    VkBufferDeviceAddressInfo ai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = r.buf};
    r.addr = vkGetBufferDeviceAddress(g->dev, &ai);
    return r;
}

static region import_new(gpu *g, size_t bytes, const char *what) {
    bytes = (bytes + 4095) & ~(size_t)4095;
    return import(g, map_locked(bytes), bytes, what);
}

static void release(gpu *g, region *r, int unmap) {
    if (!r->buf) return;
    vkDestroyBuffer(g->dev, r->buf, NULL);
    vkFreeMemory(g->dev, r->mem, NULL);
    if (unmap) munmap(r->host, r->bytes);
    r->buf = VK_NULL_HANDLE;
}

static void open_device(gpu *g) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK(vkCreateInstance(&ici, NULL, &g->inst));
    uint32_t n = 16;
    VkPhysicalDevice devs[16];
    VK(vkEnumeratePhysicalDevices(g->inst, &n, devs));
    VkPhysicalDeviceProperties pr = {0};
    for (uint32_t i = 0; i < n && !g->phys; i++) {
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        // llvmpipe is listed too, and would run on the CPU.
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) g->phys = devs[i];
    }
    if (!g->phys) die("no integrated GPU found: run with --cpu");
    if (pr.apiVersion < VK_API_VERSION_1_3) die("--gpu: %s supports Vulkan %u.%u, 1.3 is needed", pr.deviceName, VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion));
    fprintf(stderr, "gpu         %s\n", pr.deviceName);
    VkPhysicalDeviceVulkan13Properties p13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p13};
    vkGetPhysicalDeviceProperties2(g->phys, &p2);
    // mm.comp adds 16 lanes in a subgroup of exactly 16.
    if (p13.minSubgroupSize > MM_TPR || p13.maxSubgroupSize < MM_TPR || !(p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
        die("--gpu: compute subgroups of %u lanes are not available", MM_TPR);
    vkGetPhysicalDeviceMemoryProperties(g->phys, &g->memp);
    uint32_t nq = 16;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &nq, qf);
    g->family = UINT32_MAX;
    for (uint32_t i = 0; i < nq && g->family == UINT32_MAX; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) g->family = i;
    if (g->family == UINT32_MAX) die("--gpu: no compute queue");

    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct = VK_TRUE,
                                            .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderInt8 = VK_TRUE,
                                            .storageBuffer8BitAccess = VK_TRUE, .bufferDeviceAddress = VK_TRUE, .timelineSemaphore = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11, .features = {.shaderInt64 = VK_TRUE, .shaderInt16 = VK_TRUE}};
    // The cooperative-matrix kernels (mx.comp) need the extension, its feature, and the int8
    // 8 x 16 x 32 subgroup-scope shape. Without them the device is created as before.
    g->coopmat = 0;
    if (!getenv("ENGINE_GPU_NO_COOPMAT")) {
        uint32_t ne = 0;
        VK(vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, NULL));
        VkExtensionProperties *ep = xmalloc(ne * sizeof *ep);
        VK(vkEnumerateDeviceExtensionProperties(g->phys, NULL, &ne, ep));
        int has_ext = 0;
        for (uint32_t i = 0; i < ne; i++) if (!strcmp(ep[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_ext = 1;
        free(ep);
        if (has_ext) {
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            VkPhysicalDeviceFeatures2 qf2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &cf};
            vkGetPhysicalDeviceFeatures2(g->phys, &qf2);
            PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getp =
                (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(g->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            if (cf.cooperativeMatrix && getp) {
                uint32_t np = 0;
                VK(getp(g->phys, &np, NULL));
                VkCooperativeMatrixPropertiesKHR *cp = xmalloc(np * sizeof *cp);
                for (uint32_t i = 0; i < np; i++) cp[i] = (VkCooperativeMatrixPropertiesKHR){.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
                VK(getp(g->phys, &np, cp));
                for (uint32_t i = 0; i < np; i++)
                    if (cp[i].MSize == 8 && cp[i].NSize == 16 && cp[i].KSize == 32 && cp[i].AType == VK_COMPONENT_TYPE_SINT8_KHR && cp[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                        cp[i].CType == VK_COMPONENT_TYPE_SINT32_KHR && cp[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR && cp[i].scope == VK_SCOPE_SUBGROUP_KHR)
                        g->coopmat = 1;
                free(cp);
            }
        }
    }
    fprintf(stderr, "coopmat int8 8x16x32 %s\n", g->coopmat ? "on" : "off");
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g->family, .queueCount = 1, .pQueuePriorities = &prio};
    const char *exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE};
    if (g->coopmat) f13.pNext = &cmf;
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = g->coopmat ? 2 : 1, .ppEnabledExtensionNames = exts};
    VK(vkCreateDevice(g->phys, &dci, NULL, &g->dev));
    vkGetDeviceQueue(g->dev, g->family, 0, &g->queue);
    g->host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(g->dev, "vkGetMemoryHostPointerPropertiesEXT");
    if (!g->host_props) die("--gpu: VK_EXT_external_memory_host is missing");

    VkPushConstantRange pc = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    VK(vkCreatePipelineLayout(g->dev, &pl, NULL, &g->layout));
    for (int p = 0; p < N_PIPES; p++) {
        if (p >= P_MX_Q8_0 && !g->coopmat) continue;
        const spv_blob *b = NULL;
        for (int i = 0; i < gpu_spv_count && !b; i++) if (!strcmp(gpu_spv[i].name, pipe_names[p])) b = &gpu_spv[i];
        if (!b) die("shader %s is not built in", pipe_names[p]);
        uint32_t *code = xaligned(b->size);
        memcpy(code, b->data, b->size);
        VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = b->size, .pCode = code};
        VkShaderModule mod;
        VK(vkCreateShaderModule(g->dev, &sm, NULL, &mod));
        VkComputePipelineCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g->layout,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}};
        // Matrix kernels add 16 lanes per row in one subgroup, and run fastest with subgroups of
        // exactly 16 (measured with GPU_CHECK_TIME, see docs/results.md).
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = MM_TPR};
        if (p >= P_MM_F32 || p == P_GDN2) cp.stage.pNext = &rs;
        VK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cp, NULL, &g->pipes[p]));
        vkDestroyShaderModule(g->dev, mod, NULL);
        free(code);
    }
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = g->family};
    VK(vkCreateCommandPool(g->dev, &cpi, NULL, &g->pool));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(g->dev, &fci, NULL, &g->fence));
    VkSemaphoreTypeCreateInfo st = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &st};
    VK(vkCreateSemaphore(g->dev, &sci, NULL, &g->sem_gpu));
    VK(vkCreateSemaphore(g->dev, &sci, NULL, &g->sem_host));
}

//
// Addresses
//

static uint64_t res_addr(const gpu *g, const void *p) {
    const uint8_t *b = p;
    if (b < g->res.host || b >= g->res.host + g->res.bytes) die("gpu: pointer outside the resident region");
    return g->res.addr + (uint64_t)(b - g->res.host);
}

static void *act_host(const gpu *g, uint64_t addr) { return g->act.host + (addr - g->act.addr); }

// Device address of a pointer into an expert cache, importing its piece on first use.
static uint64_t cache_addr(gpu *g, int ci, const uint8_t *p) {
    cache_map *c = &g->caches[ci];
    const size_t off = (size_t)(p - c->base), i = off / c->piece;
    if (off >= c->bytes) die("gpu: pointer outside the expert cache");
    region *r = &c->pieces[i];
    if (!r->buf) {
        const size_t bytes = c->bytes - i * c->piece < c->piece ? c->bytes - i * c->piece : c->piece;
        *r = import(g, c->base + i * c->piece, bytes, "expert cache");
    }
    return r->addr + (off - i * c->piece);
}

//
// Recording
//

static void barrier(VkCommandBuffer c) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
}

static void to_host(VkCommandBuffer c) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, NULL, 0, NULL);
}

static void from_host(VkCommandBuffer c) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
                         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, NULL, 0, NULL);
}

static void stamp(gpu *g, VkCommandBuffer c, int pipe) {
    if (!g->profile) return;
    if (g->n_queries == g->max_queries) die("gpu: profile query pool full");
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
    vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->queries, g->n_queries);
    g->query_pipe[g->n_queries++] = pipe;
}

static void run(gpu *g, VkCommandBuffer c, int pipe, const void *push, uint32_t bytes, uint32_t x, uint32_t y, uint32_t z) {
    if (x > 65535 || y > 65535 || z > 65535) die("gpu: dispatch of %u x %u x %u groups", x, y, z);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipes[pipe]);
    vkCmdPushConstants(c, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, push);
    if (x && y && z) vkCmdDispatch(c, x, y, z);
    stamp(g, c, pipe);
}

static uint32_t groups(size_t n, size_t size) { return (uint32_t)((n + size - 1) / size); }

// The Gated DeltaNet update (gdn.comp): group x is the head, group y a block of 16 state rows.
typedef struct { uint64_t state, conv, gamma, beta, out; uint32_t n, groups, heads, channels; } gdn_push;
static const int gdn_pipes[] = {P_GDN, P_GDN2};
static const char *const gdn_names[] = {"gdn", "gdn2"};
#define N_GDN ((int)(sizeof gdn_pipes / sizeof gdn_pipes[0]))

static void gdn_dispatch(gpu *g, VkCommandBuffer c, int pipe, const gdn_push *gp) {
    run(g, c, pipe, gp, sizeof *gp, gp->heads, pipe == P_GDN2 ? 128 / (GDN2_SGS * GDN2_RPS) : 128 / 16, 1);
}

// Input quantization for a weight type: Q8_0, or Q8_K for the K and IQ types.
static void quant(gpu *g, VkCommandBuffer c, uint32_t wtype, uint64_t x, int rows, int dim, int x_stride, uint64_t qs, uint64_t d) {
    struct { uint64_t x, qs, d; uint32_t dim, x_stride, op, rows; } p = {x, qs, d, (uint32_t)dim, (uint32_t)x_stride, wtype == T_Q8_0, (uint32_t)rows};
    if (dim % 256) die("gpu: quantized input of %d values", dim);
    run(g, c, P_QUANT, &p, sizeof p, (uint32_t)(dim / 256), rows < 65535 ? (uint32_t)rows : 65535u, groups((size_t)rows, 65535));
}

typedef struct {
    uint64_t w, table, x, xd, y, tiles, in_idx, out_idx, grid;
    uint32_t n_in, n_rows, row_bytes, n, y_stride, rows, x_stride, xblk;
} mm_push;

static int mm_pipe(uint32_t type) {
    switch (type) {
        case T_F32: return P_MM_F32;
        case T_Q8_0: return P_MM_Q8_0;
        case T_IQ3_S: return P_MM_IQ3_S;
        case T_IQ4_XS: return P_MM_IQ4_XS;
        case T_Q6_K: return P_MM_Q6_K;
    }
    return -1;
}

static uint32_t mm_rows_per_thread(int n_in) { (void)n_in; return MV_ROWS; }

static uint32_t mm_row_groups(int n_in, int n_rows) { return groups((size_t)n_rows, (64 / MM_TPR) * (size_t)mm_rows_per_thread(n_in)); }

static mm_push mm_args(const gpu *g, uint32_t type, int n_in, int n_rows, uint64_t x, uint64_t xd, uint64_t y, int y_stride) {
    return (mm_push){.x = x, .xd = xd, .y = y, .grid = g->grid.addr, .n_in = (uint32_t)n_in, .n_rows = (uint32_t)n_rows,
                     .row_bytes = (uint32_t)gguf_row_bytes(type, n_in), .y_stride = (uint32_t)y_stride, .rows = mm_rows_per_thread(n_in),
                     .x_stride = (uint32_t)n_in, .xblk = type == T_Q8_0 ? 32u : 256u};
}

// The tile of one input row, for single tokens.
static int mv_pipe(uint32_t type) { return mm_pipe(type) - P_MM_F32 + P_MV_F32; }

// Input rows per tile, and the kernel, for a batch of n rows: one for a single token, 8 for
// small batches, MT_BN for batches of MT_MIN rows or more (not F32, which has no tiled kernel).
static int tile_rows(uint32_t type, int n) {
    if (n == 1) return 1;
    return type != T_F32 && n >= MT_MIN ? MT_BN : NT;
}

// How many groups run along the weight rows for a kernel with that tile.
static uint32_t batch_row_groups(int tile, int n_in, int n_rows) { return tile == MT_BN ? groups((size_t)n_rows, MT_BM) : mm_row_groups(n_in, n_rows); }

// The tiled kernels have no F32 variant; tile_rows never picks MT_BN for F32.
// With the cooperative matrix, Q8_0, IQ3_S and IQ4_XS use mx.comp (same tile as mt.comp); Q6_K
// and everything else keep mt.comp.
static int mt_pipe(const gpu *g, uint32_t type) {
    const int k = mm_pipe(type) - P_MM_Q8_0;
    return g->coopmat && type != T_Q6_K ? P_MX_Q8_0 + k : P_MT_Q8_0 + k;
}

static int batch_pipe(const gpu *g, uint32_t type, int tile) { return tile == 1 ? mv_pipe(type) : tile == MT_BN ? mt_pipe(g, type) : mm_pipe(type); }

// out[t][row] = matrix row . input row t, for n rows of input.
static void mm_dense(gpu *g, VkCommandBuffer c, const matrix *w, uint64_t x, uint64_t xd, uint64_t y, int n) {
    mm_push p = mm_args(g, w->t->type, w->n_in, w->n_out, x, xd, y, w->n_out);
    p.w = res_addr(g, w->data);
    p.n = (uint32_t)n;
    const int nt = tile_rows(w->t->type, n);
    run(g, c, batch_pipe(g, w->t->type, nt), &p, sizeof p, groups((size_t)n, (size_t)nt), batch_row_groups(nt, w->n_in, w->n_out), 1);
}

// Splits each expert's members start[i] .. start[i + 1] into tiles of nt, as the kernels read
// them: tiles[k] = (expert group, first member, members, 0). Returns the number of tiles.
static uint32_t build_tiles(uint32_t *tiles, const int *start, int n_groups, int nt) {
    uint32_t n_tiles = 0;
    for (int i = 0; i < n_groups; i++)
        for (int m0 = start[i]; m0 < start[i + 1]; m0 += nt, n_tiles++) {
            tiles[4 * n_tiles] = (uint32_t)i;
            tiles[4 * n_tiles + 1] = (uint32_t)m0;
            tiles[4 * n_tiles + 2] = (uint32_t)(start[i + 1] - m0 < nt ? start[i + 1] - m0 : nt);
            tiles[4 * n_tiles + 3] = 0;
        }
    return n_tiles;
}

// Routed experts: tiles and tables are written by the CPU at the layer's handoff, and so is
// the dispatch size, read from indirect.
static void run_indirect(gpu *g, VkCommandBuffer c, int pipe, const mm_push *p, VkBuffer buf, VkDeviceSize offset) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipes[pipe]);
    vkCmdPushConstants(c, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *p, p);
    vkCmdDispatchIndirect(c, buf, offset);
    stamp(g, c, pipe);
}

// nr is the number of routed rows of the batch: it picks the tile, which handoff must build too.
static void mm_experts(gpu *g, VkCommandBuffer c, uint32_t type, int n_in, int n_rows, uint64_t table, uint64_t in_idx, uint64_t x, uint64_t xd,
                       uint64_t y, size_t indirect, int nr) {
    mm_push p = mm_args(g, type, n_in, n_rows, x, xd, y, n_rows);
    p.table = table;
    p.tiles = g->a.tiles;
    p.in_idx = in_idx;
    p.out_idx = g->a.mem_row;
    run_indirect(g, c, batch_pipe(g, type, tile_rows(type, nr)), &p, g->act.buf, (g->a.indirect - g->act.addr) + indirect);
}

typedef struct {
    uint64_t x, y, w, add, sum, mul;
    uint32_t n, inner, x_outer, x_inner, y_outer, y_inner;
    float eps, post;
    uint32_t rows;
} rms_push;

static void rmsnorm(gpu *g, VkCommandBuffer c, rms_push p, int rows) {
    if (!p.inner) p.inner = 1;
    if (p.post == 0) p.post = 1.0f;
    p.rows = (uint32_t)rows;
    // Rows past 65535 go to group y, as r = x + y * 65535 in the shader.
    run(g, c, P_RMS, &p, sizeof p, rows < 65535 ? (uint32_t)rows : 65535u, groups((size_t)rows, 65535), 1);
}

// Rows of n values, each normed with w.
static rms_push rms_rows(uint64_t x, uint64_t y, const float *w_host, const gpu *g, int n, float eps) {
    return (rms_push){.x = x, .y = y, .w = w_host ? res_addr(g, w_host) : 0, .n = (uint32_t)n, .inner = 1, .x_outer = (uint32_t)n, .y_outer = (uint32_t)n, .eps = eps};
}

static void ew(gpu *g, VkCommandBuffer c, int op, uint64_t x, uint64_t y, uint64_t b, uint64_t cc, size_t n, int d) {
    struct { uint64_t x, y, b, c; uint32_t n, d, op; } p = {x, y, b, cc, (uint32_t)n, (uint32_t)d, (uint32_t)op};
    const uint32_t gx = groups(n, 256);
    run(g, c, P_EW, &p, sizeof p, gx < 65535 ? gx : 65535u, groups(gx, 65535), 1);
}

static size_t scan_floats(int max_kv, int dim) {
    const size_t r = groups((size_t)max_kv, SCAN_CELLS);
    return (size_t)max_kv * 8 + r * 16 + 16 + r * 8 * (size_t)dim;
}

typedef struct {
    uint64_t kv_k, kv_v, q, scr, out;
    uint32_t n_ctx, pos0, t0, heads, kv_heads, dim, scan_floats, max_kv, op;
} scan_push;

static void attention_scan(gpu *g, VkCommandBuffer c, int il, int n, int pos0) {
    const model *m = g->m;
    const int HK = m->n_head_kv, D = m->head_dim;
    for (int t0 = 0; t0 < n; t0 += g->scan_tokens) {
        const int nt = n - t0 < g->scan_tokens ? n - t0 : g->scan_tokens;
        const int max_kv = pos0 + t0 + nt;
        const uint32_t R = groups((size_t)max_kv, SCAN_CELLS), z = (uint32_t)(nt * HK);
        scan_push p = {g->kv[2 * il].addr, g->kv[2 * il + 1].addr, g->a.big2, g->scan.addr, g->a.big3, (uint32_t)m->n_ctx, (uint32_t)pos0, (uint32_t)t0,
                       (uint32_t)m->n_head, (uint32_t)HK, (uint32_t)D, (uint32_t)scan_floats(max_kv, D), (uint32_t)max_kv, 0};
        run(g, c, P_SCORE, &p, sizeof p, groups((size_t)max_kv, 256), 1, z);
        barrier(c);
        for (uint32_t op = 0; op < 4; op++) {
            if (op == 2) {
                run(g, c, P_SOFTMAX, &p, sizeof p, groups((size_t)max_kv, 256), 1, z);
                barrier(c);
            }
            p.op = op;
            run(g, c, P_REDUCE, &p, sizeof p, op % 2 ? 1 : R, 1, z);
            barrier(c);
        }
        p.op = 0;
        run(g, c, P_MIX, &p, sizeof p, R, 1, z);
        barrier(c);
        p.op = 1;
        run(g, c, P_MIX, &p, sizeof p, (uint32_t)(D / 32), 8, z);
        barrier(c);
    }
}

// Attention or DeltaNet, the residual and post norm, routing, and the shared expert.
static void record_a(gpu *g, VkCommandBuffer c, int il, int n, int pos0) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    acts *a = &g->a;
    const int D = m->n_embd;
    rmsnorm(g, c, rms_rows(a->cur, a->norm, l->attn_norm, g, D, m->rms_eps), n);
    barrier(c);
    quant(g, c, T_Q8_0, a->norm, n, D, D, a->qx0, a->qx0d);
    barrier(c);
    if (l->recurrent) {
        const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
        mm_dense(g, c, &l->wqkv, a->qx0, a->qx0d, a->big1, n);
        mm_dense(g, c, &l->wqkv_gate, a->qx0, a->qx0d, a->big2, n);
        mm_dense(g, c, &l->ssm_alpha, a->norm, 0, a->alpha, n);
        mm_dense(g, c, &l->ssm_beta, a->norm, 0, a->beta, n);
        barrier(c);
        ew(g, c, 2, a->beta, a->beta, 0, 0, (size_t)n * V, V);
        ew(g, c, 3, a->alpha, a->gamma, res_addr(g, l->ssm_dt), res_addr(g, l->ssm_a), (size_t)n * V, V);
        ew(g, c, 4, a->big2, a->big2, 0, 0, (size_t)n * m->ssm_inner, 1);
        struct { uint64_t qkv, state, w, out; uint32_t n, channels, k; } cp = {a->big1, res_addr(g, l->conv_state), res_addr(g, l->ssm_conv1d), a->big4,
                                                                              (uint32_t)n, (uint32_t)ch, (uint32_t)m->ssm_kernel};
        if (m->ssm_kernel > 8) die("gpu: conv kernel of %d", m->ssm_kernel);
        run(g, c, P_CONV, &cp, sizeof cp, groups((size_t)ch, 64), 1, 1);
        barrier(c);
        // L2 norm of each q and k head: rms_norm with eps / S, then 1 / sqrt(S).
        rmsnorm(g, c, (rms_push){.x = a->big4, .y = a->big4, .n = (uint32_t)S, .inner = (uint32_t)(2 * G), .x_outer = (uint32_t)ch, .x_inner = (uint32_t)S,
                                 .y_outer = (uint32_t)ch, .y_inner = (uint32_t)S, .eps = m->rms_eps / (float)S, .post = 1.0f / sqrtf((float)S)},
                n * 2 * G);
        barrier(c);
        gdn_push gp = {res_addr(g, l->dn_state), a->big4, a->gamma, a->beta, a->big3, (uint32_t)n, (uint32_t)G, (uint32_t)V, (uint32_t)ch};
        if (S != 128) die("gpu: DeltaNet state of %d", S);
        gdn_dispatch(g, c, n >= GDN2_MIN ? P_GDN2 : P_GDN, &gp);
        barrier(c);
        rmsnorm(g, c, (rms_push){.x = a->big3, .y = a->big3, .w = res_addr(g, l->ssm_norm), .mul = a->big2, .n = (uint32_t)S, .inner = 1, .x_outer = (uint32_t)S,
                                 .y_outer = (uint32_t)S, .eps = m->rms_eps},
                n * V);
        barrier(c);
        quant(g, c, T_Q8_0, a->big3, n, m->ssm_inner, m->ssm_inner, a->qbig, a->qbigd);
        barrier(c);
        mm_dense(g, c, &l->ssm_out, a->qbig, a->qbigd, a->attn, n);
    } else {
        const int H = m->n_head, HK = m->n_head_kv, HD = m->head_dim;
        mm_dense(g, c, &l->wq, a->qx0, a->qx0d, a->big1, n);
        mm_dense(g, c, &l->wk, a->qx0, a->qx0d, a->k, n);
        mm_dense(g, c, &l->wv, a->qx0, a->qx0d, a->v, n);
        barrier(c);
        rmsnorm(g, c, (rms_push){.x = a->big1, .y = a->big2, .w = res_addr(g, l->q_norm), .n = (uint32_t)HD, .inner = (uint32_t)H, .x_outer = (uint32_t)(H * 2 * HD),
                                 .x_inner = (uint32_t)(2 * HD), .y_outer = (uint32_t)(H * HD), .y_inner = (uint32_t)HD, .eps = m->rms_eps},
                n * H);
        rmsnorm(g, c, rms_rows(a->k, a->k, l->k_norm, g, HD, m->rms_eps), n * HK);
        barrier(c);
        struct { uint64_t q, k, v, rope, kv_k, kv_v; uint32_t heads, kv_heads, dim, n_rot, n_ctx, pos0; } rp = {
            a->big2, a->k, a->v, a->rope, g->kv[2 * il].addr, g->kv[2 * il + 1].addr, (uint32_t)H, (uint32_t)HK, (uint32_t)HD, (uint32_t)m->n_rot, (uint32_t)m->n_ctx, (uint32_t)pos0};
        run(g, c, P_ROPE, &rp, sizeof rp, (uint32_t)n, 1, 1);
        barrier(c);
        attention_scan(g, c, il, n, pos0);
        ew(g, c, 0, a->big3, a->big3, a->big1, 0, (size_t)n * H * HD, HD);
        barrier(c);
        quant(g, c, T_Q8_0, a->big3, n, H * HD, H * HD, a->qbig, a->qbigd);
        barrier(c);
        mm_dense(g, c, &l->wo, a->qbig, a->qbigd, a->attn, n);
    }
    barrier(c);
    rms_push pn = rms_rows(a->attn, a->post, l->post_norm, g, D, m->rms_eps);
    pn.add = a->cur;
    pn.sum = a->sa;
    rmsnorm(g, c, pn, n);
    barrier(c);
    mm_dense(g, c, &l->gate_inp, a->post, 0, a->logits_r, n);
    quant(g, c, l->type_up, a->post, n, D, D, a->qx, a->qxd);
    quant(g, c, T_Q8_0, a->post, n, D, D, a->qx0, a->qx0d);
    mm_dense(g, c, &l->gate_inp_shexp, a->post, 0, a->sh_g, n);
    barrier(c);
    struct { uint64_t logits, ids, weights; uint32_t n_expert; } rt = {a->logits_r, a->ids, a->weights, (uint32_t)m->n_expert};
    run(g, c, P_ROUTE, &rt, sizeof rt, (uint32_t)n, 1, 1);
    mm_dense(g, c, &l->gate_shexp, a->qx0, a->qx0d, a->sh_gate, n);
    mm_dense(g, c, &l->up_shexp, a->qx0, a->qx0d, a->sh_up, n);
    barrier(c);
    const int FS = l->up_shexp.n_out;
    ew(g, c, 1, a->sh_gate, a->sh_hid, a->sh_up, 0, (size_t)n * FS, 1);
    barrier(c);
    quant(g, c, T_Q8_0, a->sh_hid, n, FS, FS, a->qshid, a->qshidd);
    barrier(c);
    mm_dense(g, c, &l->down_shexp, a->qshid, a->qshidd, a->sh_down, n);
    to_host(c);
    stamp(g, c, -2);
}

// Routed experts, then the layer's output into cur.
// The tile of each expert is tile_rows of the routed rows: one token, or one output row of the
// last layer, gets single-token tiles. handoff makes its tiles the same way.
static void record_b(gpu *g, VkCommandBuffer c, int il, int n, int n_output) {
    model *m = g->m;
    const layer *l = &m->layers[il];
    acts *a = &g->a;
    const int D = m->n_embd, F = m->n_ff;
    const int nr = il == m->n_layer - 1 ? n_output : n;
    from_host(c);
    stamp(g, c, -1);
    mm_experts(g, c, l->type_gate, D, F, a->tab_gate, a->mem_tok, a->qx, a->qxd, a->gate, 0, nr);
    mm_experts(g, c, l->type_up, D, F, a->tab_up, a->mem_tok, a->qx, a->qxd, a->up, 0, nr);
    barrier(c);
    ew(g, c, 1, a->gate, a->hid, a->up, 0, (size_t)n * N_ROUTED * F, 1);
    barrier(c);
    quant(g, c, l->type_down, a->hid, n * N_ROUTED, F, F, a->qhid, a->qhidd);
    barrier(c);
    mm_experts(g, c, l->type_down, F, D, a->tab_down, a->mem_row, a->qhid, a->qhidd, a->down, sizeof(VkDispatchIndirectCommand), nr);
    barrier(c);
    struct { uint64_t down, weights, shared_down, shared_gate, sa, out; uint32_t n; } cp = {a->down, a->weights, a->sh_down, a->sh_g, a->sa, a->cur, (uint32_t)D};
    run(g, c, P_COMBINE, &cp, sizeof cp, groups((size_t)D, 256), (uint32_t)n, 1);
    barrier(c);
}

// Output norm of the last n_output rows, and their logits when there are few.
static void record_head(gpu *g, VkCommandBuffer c, int n, int n_output) {
    model *m = g->m;
    acts *a = &g->a;
    const int D = m->n_embd;
    rmsnorm(g, c, rms_rows(a->cur + (uint64_t)(n - n_output) * (uint64_t)D * 4, a->hout, m->output_norm, g, D, m->rms_eps), n_output);
    if (n_output <= GPU_LOGIT_ROWS) {
        barrier(c);
        quant(g, c, m->output.t->type, a->hout, n_output, D, D, a->qh, a->qhd);
        barrier(c);
        mm_dense(g, c, &m->output, a->qh, a->qhd, a->logits, n_output);
    }
    to_host(c);
}

static VkCommandBuffer begin(gpu *g, int i) {
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK(vkBeginCommandBuffer(g->cmds[i], &bi));
    if (g->timing) {
        if (i == 0) vkCmdResetQueryPool(g->cmds[i], g->tq, 0, 2 * (2 * (uint32_t)g->m->n_layer + 1));
        vkCmdWriteTimestamp(g->cmds[i], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g->tq, 2 * (uint32_t)i);
    }
    if (g->profile && i == 0) {
        vkCmdResetQueryPool(g->cmds[i], g->queries, 0, g->max_queries);
        g->n_queries = 0;
        stamp(g, g->cmds[i], -1);
    }
    return g->cmds[i];
}

static void finish(gpu *g, int i) {
    if (g->timing) vkCmdWriteTimestamp(g->cmds[i], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->tq, 2 * (uint32_t)i + 1);
    VK(vkEndCommandBuffer(g->cmds[i]));
}

// Where the time of a big batch goes: the GPU's busy time (timestamp pairs of the command buffers,
// which hold every kernel and the barriers between them) against the gaps between buffers, where
// it waits for the CPU, and the CPU's side of the handoffs.
static void timing_report(gpu *g, int n, double t0, double t_embed, double t_sub, double t_loop, double t_fence, double t_cpu, double t_wait, double t_pf) {
    const uint32_t nb = 2 * (uint32_t)g->m->n_layer + 1;
    uint64_t *ts = xmalloc((size_t)nb * 2 * sizeof *ts);
    VK(vkGetQueryPoolResults(g->dev, g->tq, 0, 2 * nb, (size_t)nb * 2 * sizeof *ts, ts, sizeof *ts, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(g->phys, &pr);
    const double per = (double)pr.limits.timestampPeriod * 1e-9;
    double busy = 0, busy_a = 0, busy_b = 0;
    for (uint32_t i = 0; i < nb; i++) {
        const double d = (double)(ts[2 * i + 1] - ts[2 * i]) * per;
        busy += d;
        if (i < nb - 1) (i % 2 ? &busy_b : &busy_a)[0] += d;
    }
    const double span = (double)(ts[2 * nb - 1] - ts[0]) * per;
    fprintf(stderr, "gpu timing n=%d: decode %.3f s = embed %.3f + record %.3f + run %.3f; run: GPU busy %.3f s (part A %.3f, part B %.3f, head %.3f), "
            "GPU idle between buffers %.3f s (span %.3f s); CPU: waiting for the GPU %.3f s, handoffs %.3f s, prefetch calls %.3f s, after the last handoff %.3f s\n",
            n, t_fence - t0, t_embed - t0, t_sub - t_embed, t_fence - t_sub, busy, busy_a, busy_b, busy - busy_a - busy_b, span - busy, span, t_wait, t_cpu, t_pf, t_fence - t_loop);
    free(ts);
}

static void profile_collect(gpu *g) {
    if (!g->profile || g->n_queries < 2) return;
    uint64_t *ts = xmalloc((size_t)g->n_queries * sizeof *ts);
    VK(vkGetQueryPoolResults(g->dev, g->queries, 0, g->n_queries, (size_t)g->n_queries * sizeof *ts, ts, sizeof *ts, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(g->phys, &pr);
    for (uint32_t i = 1; i < g->n_queries; i++) {
        const int p = g->query_pipe[i];
        // A gap across the CPU's handoff is not a kernel's time.
        if (p < 0) continue;
        g->pipe_ms[p] += (double)(ts[i] - ts[i - 1]) * pr.limits.timestampPeriod * 1e-6;
        g->pipe_runs[p]++;
    }
    free(ts);
    g->decodes++;
}

//
// Creation
//

static size_t act_take(size_t *at, size_t bytes) {
    const size_t r = *at;
    *at = (*at + bytes + 255) & ~(size_t)255;
    return r;
}

static void check_type(uint32_t type, const char *what) {
    if (mm_pipe(type) < 0) die("--gpu: no GPU kernel for the weight type of %s (%u)", what, type);
}

gpu *gpu_create(model *m) {
    gpu *g = xcalloc(1, sizeof *g);
    g->m = m;
    open_device(g);
    const int N = m->n_ubatch, D = m->n_embd, F = m->n_ff, E = m->n_expert, H = m->n_head, HK = m->n_head_kv, HD = m->head_dim;
    const int ch = m->ssm_inner + 2 * m->ssm_groups * m->ssm_state, V = m->ssm_vheads;
    int FS = 0;
    for (int il = 0; il < m->n_layer; il++) {
        const layer *l = &m->layers[il];
        check_type(l->type_gate, "expert gate");
        check_type(l->type_up, "expert up");
        check_type(l->type_down, "expert down");
        check_type(l->gate_inp.t->type, "router");
        check_type(l->gate_inp_shexp.t->type, "shared expert gate");
        if (l->up_shexp.n_out > FS) FS = l->up_shexp.n_out;
        if (l->type_gate == T_Q8_0 || l->type_up == T_Q8_0 || l->type_down == T_Q8_0 || l->type_gate != l->type_up) die("--gpu: unexpected expert types in layer %d", il);
    }
    // The attention shaders use one thread per dim of a head, and 8 query heads per KV head.
    if (HD != 256 || H != 8 * HK) die("--gpu: attention heads of %d dims, %d per KV head", HD, H / HK);
    check_type(m->output.t->type, "output");

    g->res = import(g, m->res, m->res_cap, "resident tensors");
    g->grid = import_new(g, sizeof iq3s_grid, "iq3s grid");
    memcpy(g->grid.host, iq3s_grid, sizeof iq3s_grid);
    g->kv = xcalloc((size_t)m->n_layer * 2, sizeof *g->kv);
    const size_t kv_bytes = (size_t)m->n_ctx * (size_t)(HK * HD) * sizeof(uint16_t);
    for (int il = 0; il < m->n_layer; il++) {
        if (m->layers[il].recurrent) continue;
        g->kv[2 * il] = import(g, m->layers[il].kv_k, kv_bytes, "KV keys");
        g->kv[2 * il + 1] = import(g, m->layers[il].kv_v, kv_bytes, "KV values");
    }
    g->caches = xcalloc((size_t)m->n_caches, sizeof *g->caches);
    for (int i = 0; i < m->n_caches; i++) {
        cache_map *c = &g->caches[i];
        size_t slot;
        ec_memory(m->caches[i], &c->base, &c->bytes, &slot);
        c->piece = (CHUNK_TARGET / slot + 1) * slot;
        c->n_pieces = (int)((c->bytes + c->piece - 1) / c->piece);
        c->pieces = xcalloc((size_t)c->n_pieces, sizeof *c->pieces);
    }

    // Scratch for attention scans: as many tokens per dispatch as fit, at full context.
    const size_t per_token = (size_t)HK * scan_floats(m->n_ctx, HD) * 4;
    g->scan_tokens = (int)(SCAN_SCRATCH_MAX / per_token);
    if (g->scan_tokens < 1) g->scan_tokens = 1;
    if (g->scan_tokens > N) g->scan_tokens = N;
    g->scan = import_new(g, (size_t)g->scan_tokens * per_token, "attention scratch");

    size_t at = 0;
    acts o;
#define F32(field, count) o.field = act_take(&at, (size_t)(count) * 4)
#define BYTES(field, count) o.field = act_take(&at, (size_t)(count))
    F32(cur, N * D); F32(sa, N * D); F32(norm, N * D); F32(attn, N * D); F32(post, N * D);
    const int big = H * 2 * HD > ch ? H * 2 * HD : ch;
    F32(big1, N * big); F32(big2, N * big); F32(big3, N * big); F32(big4, N * big);
    F32(k, N * HK * HD); F32(v, N * HK * HD); F32(alpha, N * V); F32(beta, N * V); F32(gamma, N * V);
    F32(logits_r, N * E); F32(ids, N * N_ROUTED); F32(weights, N * N_ROUTED);
    F32(gate, N * N_ROUTED * F); F32(up, N * N_ROUTED * F); F32(hid, N * N_ROUTED * F); F32(down, N * N_ROUTED * D);
    F32(sh_gate, N * FS); F32(sh_up, N * FS); F32(sh_hid, N * FS); F32(sh_down, N * D); F32(sh_g, N);
    F32(rope, N * m->n_rot); F32(hout, N * D); F32(logits, GPU_LOGIT_ROWS * m->n_vocab);
    BYTES(qx, N * D); F32(qxd, N * D / 32); BYTES(qx0, N * D); F32(qx0d, N * D / 32);
    BYTES(qbig, N * big); F32(qbigd, N * big / 32); BYTES(qhid, N * N_ROUTED * F); F32(qhidd, N * N_ROUTED * F / 32);
    BYTES(qshid, N * FS); F32(qshidd, N * FS / 32); BYTES(qh, GPU_LOGIT_ROWS * D); F32(qhd, GPU_LOGIT_ROWS * D / 32);
    BYTES(tab_gate, E * 8); BYTES(tab_up, E * 8); BYTES(tab_down, E * 8);
    BYTES(tiles, (N * N_ROUTED + E) * 16); F32(mem_tok, N * N_ROUTED); F32(mem_row, N * N_ROUTED);
    BYTES(indirect, 2 * sizeof(VkDispatchIndirectCommand));
#undef F32
#undef BYTES
    g->act = import_new(g, at, "activations");
    uint64_t *fields = (uint64_t *)&o;
    for (size_t i = 0; i < sizeof o / sizeof(uint64_t); i++) fields[i] += g->act.addr;
    g->a = o;

    g->timing = getenv("ENGINE_GPU_TIMING") && atoi(getenv("ENGINE_GPU_TIMING"));
    if (g->timing) {
        VkQueryPoolCreateInfo qp = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 * (2 * (uint32_t)m->n_layer + 1)};
        VK(vkCreateQueryPool(g->dev, &qp, NULL, &g->tq));
    }
    g->profile = getenv("ENGINE_GPU_PROFILE") && atoi(getenv("ENGINE_GPU_PROFILE"));
    if (g->profile) {
        g->max_queries = 16384;
        g->query_pipe = xmalloc(g->max_queries * sizeof(int));
        VkQueryPoolCreateInfo qp = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = g->max_queries};
        VK(vkCreateQueryPool(g->dev, &qp, NULL, &g->queries));
    }
    g->cmds = xcalloc((size_t)(2 * m->n_layer + 1), sizeof *g->cmds);
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = (uint32_t)(2 * m->n_layer + 1)};
    VK(vkAllocateCommandBuffers(g->dev, &cai, g->cmds));
    fprintf(stderr, "gpu         %.2f GiB activations and scratch, %d tokens per attention dispatch\n", (double)(g->act.bytes + g->scan.bytes) / (1 << 30), g->scan_tokens);
    return g;
}

void gpu_destroy(gpu *g) {
    if (!g) return;
    VK(vkDeviceWaitIdle(g->dev));
    if (g->profile) {
        double total = 0;
        for (int p = 0; p < N_PIPES; p++) total += g->pipe_ms[p];
        fprintf(stderr, "gpu profile over %.0f decodes, ms per decode (recording %.2f):\n", g->decodes, g->record_ms / g->decodes);
        for (int p = 0; p < N_PIPES; p++)
            if (g->pipe_runs[p])
                fprintf(stderr, "  %-13s %9.3f ms %5.1f%%  %6.1f runs\n", pipe_names[p], g->pipe_ms[p] / g->decodes, 100 * g->pipe_ms[p] / total, (double)g->pipe_runs[p] / g->decodes);
        vkDestroyQueryPool(g->dev, g->queries, NULL);
        free(g->query_pipe);
    }
    model *m = g->m;
    for (int i = 0; i < m->n_caches; i++) {
        for (int j = 0; j < g->caches[i].n_pieces; j++) release(g, &g->caches[i].pieces[j], 0);
        free(g->caches[i].pieces);
    }
    free(g->caches);
    for (int i = 0; i < 2 * m->n_layer; i++) release(g, &g->kv[i], 0);
    free(g->kv);
    release(g, &g->res, 0);
    release(g, &g->act, 1);
    release(g, &g->scan, 1);
    release(g, &g->grid, 1);
    vkFreeCommandBuffers(g->dev, g->pool, (uint32_t)(2 * m->n_layer + 1), g->cmds);
    free(g->cmds);
    vkDestroyCommandPool(g->dev, g->pool, NULL);
    for (int p = 0; p < N_PIPES; p++) vkDestroyPipeline(g->dev, g->pipes[p], NULL);
    vkDestroyPipelineLayout(g->dev, g->layout, NULL);
    vkDestroySemaphore(g->dev, g->sem_gpu, NULL);
    vkDestroySemaphore(g->dev, g->sem_host, NULL);
    vkDestroyFence(g->dev, g->fence, NULL);
    vkDestroyDevice(g->dev, NULL);
    vkDestroyInstance(g->inst, NULL);
    free(g);
}

const float *gpu_row_logits(const gpu *g, int row) {
    return (const float *)act_host(g, g->a.logits) + (size_t)row * (size_t)g->m->n_vocab;
}

//
// Decoding
//

// The CPU's part of a layer: find the routed experts of rows from crop on, pin and load them,
// and write their addresses, the member lists and the dispatch sizes for record_b.
static void handoff(gpu *g, int il, int n, int crop) {
    model *m = g->m;
    acts *a = &g->a;
    const int E = m->n_expert, D = m->n_embd, F = m->n_ff;
    const uint32_t *ids = act_host(g, a->ids);
    if (m->dbg_experts) {
        int *out = xmalloc((size_t)(n - crop) * N_ROUTED * sizeof(int));
        for (int i = 0; i < (n - crop) * N_ROUTED; i++) out[i] = (int)ids[(size_t)crop * N_ROUTED + (size_t)i];
        fwrite(out, sizeof(int), (size_t)(n - crop) * N_ROUTED, m->dbg_experts);
        free(out);
    }
    int count[256] = {0}, group_of[256], uniq[256], start[257], fill[256];
    for (int i = crop * N_ROUTED; i < n * N_ROUTED; i++) {
        if (ids[i] >= (uint32_t)E) die("gpu: layer %d routed to expert %u", il, ids[i]);
        count[ids[i]]++;
    }
    int n_groups = 0, total = 0;
    for (int e = 0; e < E; e++) {
        if (!count[e]) continue;
        group_of[e] = n_groups;
        uniq[n_groups] = e;
        start[n_groups++] = total;
        total += count[e];
    }
    start[n_groups] = total;
    memcpy(fill, start, (size_t)n_groups * sizeof(int));
    uint32_t *tok = act_host(g, a->mem_tok), *row = act_host(g, a->mem_row);
    for (int t = crop; t < n; t++)
        for (int s = 0; s < N_ROUTED; s++) {
            const int i = fill[group_of[ids[t * N_ROUTED + s]]]++;
            tok[i] = (uint32_t)t;
            row[i] = (uint32_t)(t * N_ROUTED + s);
        }
    for (int i = 0; i < n_groups; i++) {
        uint32_t *ce = &m->expert_counts[(size_t)il * (size_t)E + (size_t)uniq[i]];
        if (*ce != UINT32_MAX) (*ce)++;
    }
    const int ci = m->layer_cache[il];
    expert_ptrs ptrs[256];
    ec_acquire(m->caches[ci], m->layer_local[il], uniq, n_groups, n - crop >= SCAN_MIN_TOKENS, ptrs);
    uint64_t *tg = act_host(g, a->tab_gate), *tu = act_host(g, a->tab_up), *td = act_host(g, a->tab_down);
    uint32_t *tiles = act_host(g, a->tiles);
    // All three matrices share the tiles: their types are never F32, so tile_rows agrees.
    const layer *ly = &m->layers[il];
    const int nt = tile_rows(ly->type_gate, n - crop);
    if (nt != tile_rows(ly->type_up, n - crop) || nt != tile_rows(ly->type_down, n - crop)) die("gpu: layer %d expert types differ in tile size", il);
    for (int i = 0; i < n_groups; i++) {
        tg[i] = cache_addr(g, ci, ptrs[i].gate);
        tu[i] = cache_addr(g, ci, ptrs[i].up);
        td[i] = cache_addr(g, ci, ptrs[i].down);
    }
    const uint32_t n_tiles = build_tiles(tiles, start, n_groups, nt);
    VkDispatchIndirectCommand *ind = act_host(g, a->indirect);
    ind[0] = (VkDispatchIndirectCommand){n_tiles, batch_row_groups(nt, D, F), 1};
    ind[1] = (VkDispatchIndirectCommand){n_tiles, batch_row_groups(nt, F, D), 1};
}

// Batches under this many tokens do not prefetch: measured (docs/results.md, Phase 10 Step 2),
// smaller ones read experts they do not route and finish later than without it.
#define PREFETCH_MIN_TOKENS 1024

// Reads the next layer's experts while the GPU runs: candidates are all of the layer's
// experts, hottest (expert_counts, fed by every handoff) first, ties by id. The acquire
// frees the ones it does not use. Slots already present move to the MRU end; the rest
// are read up to the room left by the pinned layer, and a later ec_acquire hits them.
static void gpu_prefetch_layer(model *m, int j, int tokens) {
    if (m->tick) return; // the governor is on: prefetch raises PSI full stall time and the governor shrinks on PSI (review-2)
    if (tokens < PREFETCH_MIN_TOKENS) return;
    const int E = m->n_expert;
    int cand[256];
    if (E > 256) die("prefetch candidates hold at most 256 experts, the model has %d", E);
    const uint32_t *cnt = &m->expert_counts[(size_t)j * (size_t)E];
    for (int e = 0; e < E; e++) cand[e] = e;
    for (int e = 0; e < E; e++) { // insertion sort: count descending, id ascending
        const int v = cand[e];
        int k = e - 1;
        while (k >= 0) {
            const uint32_t a = cnt[cand[k]];
            if (a > cnt[v] || (a == cnt[v] && cand[k] < v)) break;
            cand[k + 1] = cand[k];
            k--;
        }
        cand[k + 1] = v;
    }
    ec_prefetch(m->caches[m->layer_cache[j]], m->layer_local[j], cand, E);
}

void gpu_decode_rows(model *m, const int *tokens, int n, int n_output) {
    gpu *g = m->gpu;
    const int D = m->n_embd, L = m->n_layer, pos0 = m->n_past;
    acts *a = &g->a;
    const double t0 = now_sec();
    m->n_kept = 0;
    m->n_h = 0;
    m->gpu_logits = 0;

    float *cur = act_host(g, a->cur);
    uint8_t *row_buf = xaligned(m->embd_row);
    for (int t = 0; t < n; t++) {
        m->kv_tokens[pos0 + t] = tokens[t];
        read_full(m->embd_fd, row_buf, m->embd_row, m->embd_off + (uint64_t)tokens[t] * m->embd_row);
        q8_0_decode_row(row_buf, cur + (size_t)t * (size_t)D, D);
        model_rope_table(m, pos0 + t, (float *)act_host(g, a->rope) + (size_t)t * (size_t)m->n_rot);
    }
    free(row_buf);
    const double t_embed = now_sec();
    m->t.embed += t_embed - t0;

    VK(vkResetCommandPool(g->dev, g->pool, 0));
    const double t_record = now_sec();
    for (int il = 0; il < L; il++) {
        VkCommandBuffer c = begin(g, 2 * il);
        record_a(g, c, il, n, pos0);
        finish(g, 2 * il);
        c = begin(g, 2 * il + 1);
        record_b(g, c, il, n, n_output);
        finish(g, 2 * il + 1);
    }
    VkCommandBuffer head = begin(g, 2 * L);
    record_head(g, head, n, n_output);
    finish(g, 2 * L);
    g->record_ms += (now_sec() - t_record) * 1000;

    const uint64_t base = g->timeline;
    VkSubmitInfo *si = xcalloc((size_t)(2 * L + 1), sizeof *si);
    VkTimelineSemaphoreSubmitInfo *ti = xcalloc((size_t)(2 * L), sizeof *ti);
    uint64_t *val = xmalloc((size_t)L * sizeof *val);
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    for (int il = 0; il < L; il++) {
        val[il] = base + (uint64_t)il + 1;
        ti[2 * il] = (VkTimelineSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &val[il]};
        si[2 * il] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti[2 * il], .commandBufferCount = 1, .pCommandBuffers = &g->cmds[2 * il],
                                    .signalSemaphoreCount = 1, .pSignalSemaphores = &g->sem_gpu};
        ti[2 * il + 1] = (VkTimelineSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &val[il]};
        si[2 * il + 1] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti[2 * il + 1], .waitSemaphoreCount = 1, .pWaitSemaphores = &g->sem_host,
                                        .pWaitDstStageMask = &wait_stage, .commandBufferCount = 1, .pCommandBuffers = &g->cmds[2 * il + 1]};
    }
    si[2 * L] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g->cmds[2 * L]};
    VK(vkQueueSubmit(g->queue, (uint32_t)(2 * L + 1), si, g->fence));
    gpu_prefetch_layer(m, 0, n);

    double t_cpu = 0, t_wait = 0, t_pf = 0, io0 = model_expert_stats(m).io_seconds;
    const double t_sub = now_sec();
    expert_cache *pinned = NULL;
    for (int il = 0; il < L; il++) {
        // Poll first: a blocking wait adds the thread's wake-up time to every layer, and the CPU
        // has nothing else to do. After 20 ms it blocks, so a long prefill layer does not spin.
        const double tw = now_sec();
        uint64_t done = 0;
        do VK(vkGetSemaphoreCounterValue(g->dev, g->sem_gpu, &done));
        while (done < val[il] && now_sec() - tw < 0.02);
        if (done < val[il]) {
            VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &g->sem_gpu, .pValues = &val[il]};
            VK(vkWaitSemaphores(g->dev, &wi, UINT64_MAX));
        }
        const double tc = now_sec();
        t_wait += tc - tw;
        // Layer il - 1 is finished, so its experts can go and its output is in cur.
        if (pinned) ec_release(pinned);
        pinned = m->caches[m->layer_cache[il]];
        if (m->dbg_layer && il > 0) fwrite(cur, 4, (size_t)n * (size_t)D, m->dbg_layer);
        if (m->tick) m->tick(m->tick_ctx);
        handoff(g, il, n, il == L - 1 ? n - n_output : 0);
        VkSemaphoreSignalInfo sg = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = g->sem_host, .value = val[il]};
        VK(vkSignalSemaphore(g->dev, &sg));
        t_cpu += now_sec() - tc;
        // The GPU runs layer il's experts and layer il + 1's attention now; read that
        // layer's misses from NVMe in this window. Its time is not handoff time.
        const double tp = now_sec();
        if (il + 1 < L) gpu_prefetch_layer(m, il + 1, il + 1 == L - 1 ? n_output : n);
        t_pf += now_sec() - tp;
    }
    const double t_loop = now_sec();
    VK(vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(g->dev, 1, &g->fence));
    const double t_fence = now_sec();
    if (g->timing && n >= 1024) timing_report(g, n, t0, t_embed, t_sub, t_loop, t_fence, t_cpu, t_wait, t_pf);
    profile_collect(g);
    if (pinned) ec_release(pinned);
    g->timeline = base + (uint64_t)L;
    if (m->dbg_layer) fwrite(cur + (size_t)(n - n_output) * (size_t)D, 4, (size_t)n_output * (size_t)D, m->dbg_layer);
    free(si);
    free(ti);
    free(val);

    m->h = act_host(g, a->hout);
    m->n_h = n_output;
    m->gpu_logits = n_output <= GPU_LOGIT_ROWS ? n_output : 0;
    m->n_past += n;
    m->n_kv_valid = m->n_past;

    const double io = model_expert_stats(m).io_seconds - io0, t_end = now_sec();
    m->t.routing += t_cpu - io;
    m->t.gpu += (t_end - t_embed) - t_cpu;
}

//
// Kernel check, for tests/test_gpu.c
//

typedef struct { double max_abs, max_ref; } check_diff;

// The check's buffer: x and y hold up to CHECK_ROW floats per input row, then comes room for
// the tables, tiles, member lists and dispatch size of the expert case.
#define CHECK_ROW 16384
#define CHECK_AUX ((size_t)1 << 20)
#define AUX_IND 128     // offsets in the aux part: expert table, dispatch size, tiles, member lists
#define AUX_TILES 256
#define AUX_IN 8192
#define AUX_OUT (AUX_IN + 4096 * 4)

static size_t check_bytes(int nmax) { return (size_t)nmax * CHECK_ROW * 4 * 2 + CHECK_AUX; }

// Big batches compare only their first and last rows with the CPU, whose dot products are slow.
static int compared(int t, int n) { return n <= 128 || t < 16 || t >= n - 16; }

static void fill_inputs(float *x, int n, int n_in, unsigned seed) {
    for (int i = 0; i < n * n_in; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * (i % 97 == 0 ? 8.0f : 1.0f);
}

static void submit_wait(gpu *g, VkCommandBuffer c, int times, double *last) {
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c};
    // Timed runs go last, after the GPU clock has had time to rise.
    for (int k = 0; k < times; k++) {
        const double t0 = now_sec();
        VK(vkQueueSubmit(g->queue, 1, &si, g->fence));
        VK(vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE, UINT64_MAX));
        VK(vkResetFences(g->dev, 1, &g->fence));
        *last = now_sec() - t0;
    }
}

static void begin_check(VkCommandBuffer c) {
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkResetCommandBuffer(c, 0));
    VK(vkBeginCommandBuffer(c, &bi));
}

static int report(const char *what, int n, const check_diff *d, long bad_q) {
    const double rel = d->max_ref > 0 ? d->max_abs / d->max_ref : d->max_abs;
    const int ok = rel <= 1e-5 && bad_q == 0;
    fprintf(stderr, "%-34s n=%d  max diff / max value %.2e  quantized values differing %ld  %s\n", what, n, rel, bad_q, ok ? "ok" : "FAIL");
    return ok;
}

// The CPU quantizes the n input rows x into cq (qb bytes a row). Returns how many of the GPU's
// values and scales, at q and qd, differ from the CPU's.
static long check_quant(gpu *g, uint32_t type, const float *x, int n, int n_in, uint64_t q, uint64_t qd, uint8_t *cq, size_t qb) {
    long bad_q = 0;
    for (int t = 0; t < n; t++) {
        quant_input(type, x + (size_t)t * (size_t)n_in, cq + (size_t)t * qb, n_in);
        if (type == T_F32) continue;
        const int blk = type == T_Q8_0 ? 32 : 256;
        const int8_t *gq = (const int8_t *)act_host(g, q) + (size_t)t * (size_t)n_in;
        const float *gd = (const float *)act_host(g, qd) + (size_t)t * (size_t)(n_in / blk);
        for (int b = 0; b < n_in / blk; b++) {
            const uint8_t *cb = cq + (size_t)t * qb + (size_t)b * (type == T_Q8_0 ? 34 : 292);
            float d;
            int8_t vals[256];
            if (type == T_Q8_0) {
                uint16_t h;
                memcpy(&h, cb, 2);
                d = _cvtsh_ss(h);
                memcpy(vals, cb + 2, 32);
            } else {
                memcpy(&d, cb, 4);
                memcpy(vals, cb + 4, 256);
            }
            if (memcmp(&d, &gd[b], 4)) {
                if (getenv("GPU_CHECK_VERBOSE") && bad_q < 3) {
                    const float *xb = x + (size_t)t * (size_t)n_in + (size_t)b * (size_t)blk;
                    float mx = 0, amax = 0;
                    for (int i = 0; i < blk; i++) if (fabsf(xb[i]) > amax) { amax = fabsf(xb[i]); mx = xb[i]; }
                    fprintf(stderr, "  row %d block %d scale cpu %a gpu %a mx %a\n", t, b, (double)d, (double)gd[b], (double)mx);
                }
                bad_q++;
            }
            for (int i = 0; i < blk; i++) {
                if (vals[i] != gq[b * blk + i] && getenv("GPU_CHECK_VERBOSE") && bad_q < 3)
                    fprintf(stderr, "  row %d value %d cpu %d gpu %d x %.9g\n", t, b * blk + i, vals[i], gq[b * blk + i], x[(size_t)t * (size_t)n_in + (size_t)(b * blk + i)]);
                bad_q += vals[i] != gq[b * blk + i];
            }
        }
    }
    return bad_q;
}

static int check_case(gpu *g, VkCommandBuffer c, region *io, const char *what, uint32_t type, uint64_t w_addr, const uint8_t *w_host, int n_in, int n_rows, int n) {
    const int nmax = g->m->n_ubatch;
    if (n > nmax || n_in > CHECK_ROW || n_rows > CHECK_ROW) die("gpu check: %d rows of %d x %d", n, n_in, n_rows);
    float *x = (float *)io->host, *y = x + (size_t)nmax * CHECK_ROW;
    fill_inputs(x, n, n_in, (unsigned)(n_in * 31 + n_rows + n));
    const uint64_t xa = io->addr, ya = io->addr + (uint64_t)nmax * CHECK_ROW * 4;
    begin_check(c);
    uint64_t q = xa, qd = 0;
    if (type != T_F32) {
        q = g->a.qbig;
        qd = g->a.qbigd;
        quant(g, c, type, xa, n, n_in, n_in, q, qd);
        barrier(c);
    }
    mm_push p = mm_args(g, type, n_in, n_rows, q, qd, ya, n_rows);
    p.w = w_addr;
    p.n = (uint32_t)n;
    // GPU_CHECK_TIME=1 repeats the kernel, for its time alone. GPU_CHECK_OLD=1 runs mm.comp
    // where the tiled kernel would run.
    // Fewer repeats for big batches: a long command buffer hangs the GPU.
    const int reps = getenv("GPU_CHECK_TIME") ? (n < 256 ? 100 : 25600 / n) : 1;
    const int tile = getenv("GPU_CHECK_OLD") && n > 1 ? NT : tile_rows(type, n);
    for (int i = 0; i < reps; i++) {
        run(g, c, batch_pipe(g, type, tile), &p, sizeof p, groups((size_t)n, (size_t)tile), batch_row_groups(tile, n_in, n_rows), 1);
        barrier(c);
    }
    to_host(c);
    VK(vkEndCommandBuffer(c));
    double last = 0;
    submit_wait(g, c, reps > 1 ? 6 : 1, &last);
    if (reps > 1) {
        const double us = last / reps * 1e6;
        fprintf(stderr, "  %.1f us, %.1f GB/s of weights\n", us, (double)gguf_row_bytes(type, n_in) * n_rows / us * 1e-3);
    }

    // The CPU's quantization and dot products, and the GPU's quantized bytes against them.
    const size_t qb = quant_input_bytes(type, n_in);
    uint8_t *cq = xaligned(qb * (size_t)n + 64);
    const long bad_q = check_quant(g, type, x, n, n_in, q, qd, cq, qb);
    quant_dot_fn dot = quant_dot_for(type);
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    check_diff d = {0};
    for (int t = 0; t < n; t++) {
        if (!compared(t, n)) continue;
        for (int r = 0; r < n_rows; r++) {
            const double ref = dot(n_in, w_host + (size_t)r * row_bytes, cq + (size_t)t * qb);
            const double got = y[(size_t)t * (size_t)n_rows + (size_t)r];
            if (fabs(got - ref) > d.max_abs || !isfinite(got)) d.max_abs = isfinite(got) ? fabs(got - ref) : INFINITY;
            if (fabs(ref) > d.max_ref) d.max_ref = fabs(ref);
        }
    }
    free(cq);
    return report(what, n, &d, bad_q);
}

// Routed experts as record_b runs them: ne experts with cnt[e] members each, in one dispatch of
// tiles read through table, in_idx and out_idx, and an indirect dispatch size. Member m takes
// input row in_idx[m] of n_inputs and writes output row out_idx[m], a permutation.
static int check_experts(gpu *g, VkCommandBuffer c, region *io, const char *what, uint32_t type, int n_in, int n_rows, int ne, const uint64_t *w_addr,
                         const uint8_t *const *w_host, const int *cnt, int n_inputs) {
    const int nmax = g->m->n_ubatch;
    int start[17] = {0}, total = 0;
    for (int e = 0; e < ne; e++) start[e + 1] = total += cnt[e];
    if (ne > 16 || n_inputs > nmax || total > 4096 || total * n_rows > nmax * CHECK_ROW || n_inputs * n_in > nmax * CHECK_ROW) die("gpu check: experts too big");
    float *x = (float *)io->host, *y = x + (size_t)nmax * CHECK_ROW;
    fill_inputs(x, n_inputs, n_in, (unsigned)(n_in * 37 + n_rows + total));
    const uint64_t xa = io->addr, ya = io->addr + (uint64_t)nmax * CHECK_ROW * 4, aux = ya + (uint64_t)nmax * CHECK_ROW * 4;
    uint8_t *aux_host = io->host + (size_t)nmax * CHECK_ROW * 8;
    uint64_t *table = (uint64_t *)aux_host;
    VkDispatchIndirectCommand *ind = (VkDispatchIndirectCommand *)(aux_host + AUX_IND);
    uint32_t *tiles = (uint32_t *)(aux_host + AUX_TILES), *in_idx = (uint32_t *)(aux_host + AUX_IN), *out_idx = (uint32_t *)(aux_host + AUX_OUT);
    for (int e = 0; e < ne; e++) table[e] = w_addr[e];
    for (int mb = 0; mb < total; mb++) {
        in_idx[mb] = (uint32_t)((mb * 7 + 3) % n_inputs);
        out_idx[mb] = (uint32_t)((mb * 5 + 1) % total);
    }
    for (size_t i = 0; i < (size_t)total * (size_t)n_rows; i++) y[i] = NAN;
    const int tile = tile_rows(type, total);
    const uint32_t n_tiles = build_tiles(tiles, start, ne, tile);
    if (n_tiles > 256) die("gpu check: %u tiles", n_tiles);
    *ind = (VkDispatchIndirectCommand){n_tiles, batch_row_groups(tile, n_in, n_rows), 1};

    begin_check(c);
    quant(g, c, type, xa, n_inputs, n_in, n_in, g->a.qbig, g->a.qbigd);
    barrier(c);
    mm_push p = mm_args(g, type, n_in, n_rows, g->a.qbig, g->a.qbigd, ya, n_rows);
    p.table = aux;
    p.tiles = aux + AUX_TILES;
    p.in_idx = aux + AUX_IN;
    p.out_idx = aux + AUX_OUT;
    p.n = (uint32_t)total;
    run_indirect(g, c, batch_pipe(g, type, tile), &p, io->buf, (VkDeviceSize)(aux_host + AUX_IND - io->host));
    to_host(c);
    VK(vkEndCommandBuffer(c));
    double last = 0;
    submit_wait(g, c, 1, &last);

    const size_t qb = quant_input_bytes(type, n_in), row_bytes = gguf_row_bytes(type, n_in);
    uint8_t *cq = xaligned(qb * (size_t)n_inputs + 64);
    const long bad_q = check_quant(g, type, x, n_inputs, n_in, g->a.qbig, g->a.qbigd, cq, qb);
    quant_dot_fn dot = quant_dot_for(type);
    check_diff d = {0};
    for (int e = 0; e < ne; e++)
        for (int mb = start[e]; mb < start[e + 1]; mb++)
            for (int r = 0; r < n_rows; r++) {
                const double ref = dot(n_in, w_host[e] + (size_t)r * row_bytes, cq + (size_t)in_idx[mb] * qb);
                const double got = y[(size_t)out_idx[mb] * (size_t)n_rows + (size_t)r];
                if (fabs(got - ref) > d.max_abs || !isfinite(got)) d.max_abs = isfinite(got) ? fabs(got - ref) : INFINITY;
                if (fabs(ref) > d.max_ref) d.max_ref = fabs(ref);
            }
    free(cq);
    return report(what, total, &d, bad_q);
}

// Gated DeltaNet kernels against a copy of gdn_task's math (src/model.c) in plain float loops,
// on real-shaped inputs: the model's heads and groups, q and k of unit length per group, random
// v, gamma <= 0, beta in [0, 1) and a random initial state. Compares every output and the final
// state. n = 1, 13, 97 and 512 tokens; GPU_CHECK_TIME=1 adds 2, 4, 8 and 2048 and times every size.
static void gdn_cpu(const model *m, const float *conv, const float *gamma, const float *beta, float *state, float *out, int n) {
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    const float scale = 1.0f / sqrtf((float)S);
    float delta[128];
    for (int h = 0; h < V; h++) {
        float *st = state + (size_t)h * S * S;
        for (int t = 0; t < n; t++) {
            const float *base = conv + (size_t)t * (size_t)ch;
            const float *q = base + (h % G) * S, *k = base + G * S + (h % G) * S, *v = base + 2 * G * S + h * S;
            const float decay = expf(gamma[(size_t)t * (size_t)V + (size_t)h]), b = beta[(size_t)t * (size_t)V + (size_t)h];
            for (int i = 0; i < S * S; i++) st[i] *= decay;
            for (int j = 0; j < S; j++) {
                float d = 0;
                for (int i = 0; i < S; i++) d += st[j * S + i] * k[i];
                delta[j] = (v[j] - d) * b;
            }
            for (int j = 0; j < S; j++)
                for (int i = 0; i < S; i++) st[j * S + i] = fmaf(k[i], delta[j], st[j * S + i]);
            float *o = out + ((size_t)t * (size_t)V + (size_t)h) * (size_t)S;
            for (int j = 0; j < S; j++) {
                float d = 0;
                for (int i = 0; i < S; i++) d += st[j * S + i] * q[i];
                o[j] = d * scale;
            }
        }
    }
}

static int check_gdn_pipe(gpu *g, VkCommandBuffer c, int pipe, const char *name, int n, const float *state0, const float *ref_out, const float *ref_state,
                          region *io, size_t off_conv, size_t off_gamma, size_t off_beta, size_t off_out, size_t off_state) {
    const model *m = g->m;
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    float *out = (float *)(io->host + off_out), *state = (float *)(io->host + off_state);
    memcpy(state, state0, (size_t)V * S * S * 4);
    for (size_t i = 0; i < (size_t)n * V * S; i++) out[i] = NAN;
    gdn_push gp = {io->addr + off_state, io->addr + off_conv, io->addr + off_gamma, io->addr + off_beta, io->addr + off_out, (uint32_t)n, (uint32_t)G, (uint32_t)V, (uint32_t)ch};
    begin_check(c);
    gdn_dispatch(g, c, pipe, &gp);
    barrier(c);
    to_host(c);
    VK(vkEndCommandBuffer(c));
    double last = 0;
    submit_wait(g, c, 1, &last);
    check_diff d = {0};
    for (size_t i = 0; i < (size_t)n * V * S; i++) {
        const double got = out[i], ref = ref_out[i];
        if (getenv("GPU_CHECK_VERBOSE") && fabs(got - ref) > 1e-3 && d.max_abs < 1e-3)
            fprintf(stderr, "  first bad output: token %zu head %zu row %zu gpu %g cpu %g\n", i / ((size_t)V * S), i / S % (size_t)V, i % S, got, ref);
        if (fabs(got - ref) > d.max_abs || !isfinite(got)) d.max_abs = isfinite(got) ? fabs(got - ref) : INFINITY;
        if (fabs(ref) > d.max_ref) d.max_ref = fabs(ref);
    }
    check_diff ds = {0};
    for (size_t i = 0; i < (size_t)V * S * S; i++) {
        const double got = state[i], ref = ref_state[i];
        if (fabs(got - ref) > ds.max_abs || !isfinite(got)) ds.max_abs = isfinite(got) ? fabs(got - ref) : INFINITY;
        if (fabs(ref) > ds.max_ref) ds.max_ref = fabs(ref);
    }
    char what[64];
    snprintf(what, sizeof what, "%s outputs", name);
    int ok = report(what, n, &d, 0);
    snprintf(what, sizeof what, "%s final state", name);
    ok &= report(what, n, &ds, 0);
    if (getenv("GPU_CHECK_TIME")) {
        const int reps = n < 256 ? 100 : 25600 / n;
        begin_check(c);
        for (int i = 0; i < reps; i++) {
            gdn_dispatch(g, c, pipe, &gp);
            barrier(c);
        }
        VK(vkEndCommandBuffer(c));
        submit_wait(g, c, 6, &last);
        fprintf(stderr, "  %s: %.1f us a layer at n=%d (%.2f us a token)\n", name, last / reps * 1e6, n, last / reps * 1e6 / n);
    }
    return ok;
}

static int check_gdn(gpu *g, VkCommandBuffer c) {
    const model *m = g->m;
    const int S = m->ssm_state, G = m->ssm_groups, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S;
    if (S != 128) die("gpu check: DeltaNet state of %d", S);
    const int timing = getenv("GPU_CHECK_TIME") != NULL;
    const int ns[8] = {1, 2, 4, 8, 13, 97, 512, 2048};
    const size_t nmax = timing ? 2048 : 512;
    const size_t off_conv = 0, off_gamma = off_conv + nmax * (size_t)ch * 4, off_beta = off_gamma + nmax * (size_t)V * 4, off_out = off_beta + nmax * (size_t)V * 4,
                 off_state = off_out + nmax * (size_t)V * S * 4, bytes = off_state + (size_t)V * S * S * 4;
    region io = import_new(g, bytes, "gdn check");
    float *conv = (float *)(io.host + off_conv), *gamma = (float *)(io.host + off_gamma), *beta = (float *)(io.host + off_beta);
    float *state0 = xaligned((size_t)V * S * S * 4), *ref_state = xaligned((size_t)V * S * S * 4), *ref_out = xaligned(nmax * (size_t)V * S * 4);
    unsigned seed = 12345;
    const float inv = 1.0f / (float)RAND_MAX;
    for (size_t t = 0; t < nmax; t++) {
        float *row = conv + t * (size_t)ch;
        for (int i = 0; i < ch; i++) row[i] = ((float)rand_r(&seed) * inv - 0.5f) * 2.0f;
        for (int part = 0; part < 2 * G; part++) { // unit length q and k per group
            float *p = row + part * S, sum = 0;
            for (int i = 0; i < S; i++) sum += p[i] * p[i];
            const float s = 1.0f / sqrtf(sum);
            for (int i = 0; i < S; i++) p[i] *= s;
        }
        for (int h = 0; h < V; h++) {
            gamma[t * (size_t)V + (size_t)h] = -((float)rand_r(&seed) * inv) * 0.3f;
            beta[t * (size_t)V + (size_t)h] = (float)rand_r(&seed) * inv;
        }
    }
    for (size_t i = 0; i < (size_t)V * S * S; i++) state0[i] = ((float)rand_r(&seed) * inv - 0.5f) * 0.2f;
    int ok = 1;
    for (int k = 0; k < 8; k++) {
        const int n = ns[k];
        if (!timing && (n > 512 || (n > 1 && n < 13))) continue; // 2 to 8 and 2048 only for timing
        memcpy(ref_state, state0, (size_t)V * S * S * 4);
        gdn_cpu(m, conv, gamma, beta, ref_state, ref_out, n);
        for (int v = 0; v < N_GDN; v++)
            ok &= check_gdn_pipe(g, c, gdn_pipes[v], gdn_names[v], n, state0, ref_out, ref_state, &io, off_conv, off_gamma, off_beta, off_out, off_state);
    }
    free(state0);
    free(ref_state);
    free(ref_out);
    release(g, &io, 1);
    return ok;
}

int gpu_check_kernels(model *m) {
    gpu *g = m->gpu;
    const int nmax = m->n_ubatch;
    region io = import_new(g, check_bytes(nmax), "check");
    VkCommandBuffer c;
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g->family};
    VkCommandPool cmd_pool;
    VK(vkCreateCommandPool(g->dev, &cpi, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VK(vkAllocateCommandBuffers(g->dev, &cai, &c));
    int ok = 1;
    // 1: the single-token kernel; 13: mm.comp with a partial tile; 64 and 97: the tiled kernel
    // (MT_BN rows a tile), a whole tile and a partial second one; 512 and 2048 only with
    // GPU_CHECK_TIME=1, which times them.
    const int ns[6] = {1, 13, 64, 97, 512, 2048};
    for (int k = 0; k < 6; k++) {
        const int n = ns[k];
        if (n > nmax || (n > 97) != (getenv("GPU_CHECK_TIME") != NULL)) continue; // the big sizes are for timing
        const layer *l0 = &m->layers[0], *l3 = &m->layers[3];
#define DENSE(what, mat, rows) ok &= check_case(g, c, &io, what, (mat).t->type, res_addr(g, (mat).data), (mat).data, (mat).n_in, rows, n)
        DENSE("q8_0 attn_qkv, layer 0", l0->wqkv, l0->wqkv.n_out);
        DENSE("q8_0 ssm_out, layer 0", l0->ssm_out, l0->ssm_out.n_out);
        DENSE("q8_0 ffn_down_shexp, layer 0", l0->down_shexp, l0->down_shexp.n_out);
        DENSE("q8_0 attn_k, layer 3", l3->wk, l3->wk.n_out);
        DENSE("f32 router, layer 0", l0->gate_inp, l0->gate_inp.n_out);
        DENSE("f32 ssm_alpha, layer 0", l0->ssm_alpha, l0->ssm_alpha.n_out);
        DENSE("f32 shared expert gate, layer 0", l0->gate_inp_shexp, l0->gate_inp_shexp.n_out);
        DENSE("q6_k output, first 4099 rows", m->output, 4099);
#undef DENSE
        // Routed experts, read into the cache as decoding reads them.
        const int layers[3] = {0, 34, 39};
        for (int i = 0; i < 3; i++) {
            const int il = layers[i], e = 5 + i;
            const layer *l = &m->layers[il];
            expert_cache *cache = m->caches[m->layer_cache[il]];
            expert_ptrs ptr;
            ec_acquire(cache, m->layer_local[il], &e, 1, 0, &ptr);
            const int ci = m->layer_cache[il];
            char what[64];
            snprintf(what, sizeof what, "expert gate type %u, layer %d", l->type_gate, il);
            ok &= check_case(g, c, &io, what, l->type_gate, cache_addr(g, ci, ptr.gate), ptr.gate, m->n_embd, m->n_ff, n);
            snprintf(what, sizeof what, "expert down type %u, layer %d", l->type_down, il);
            ok &= check_case(g, c, &io, what, l->type_down, cache_addr(g, ci, ptr.down), ptr.down, m->n_ff, m->n_embd, n);
            ec_release(cache);
        }
    }
    // Expert tiles, built as the handoff builds them: four experts with 1, 40, 7 and 70 members
    // (70 is a whole tile and a partial one), at 118 routed rows, which the tiled kernel takes.
    const int ids[4] = {5, 17, 60, 101}, cnt[4] = {1, 40, 7, 70};
    if (nmax >= 118 && !getenv("GPU_CHECK_TIME")) {
        const int layers[3] = {0, 34, 39};
        for (int i = 0; i < 3; i++) {
            const int il = layers[i];
            const layer *l = &m->layers[il];
            expert_cache *cache = m->caches[m->layer_cache[il]];
            expert_ptrs ptr[4];
            ec_acquire(cache, m->layer_local[il], ids, 4, 0, ptr);
            const int ci = m->layer_cache[il];
            uint64_t ga[4], da[4];
            const uint8_t *gh[4], *dh[4];
            for (int e = 0; e < 4; e++) {
                ga[e] = cache_addr(g, ci, ptr[e].gate);
                da[e] = cache_addr(g, ci, ptr[e].down);
                gh[e] = ptr[e].gate;
                dh[e] = ptr[e].down;
            }
            char what[64];
            snprintf(what, sizeof what, "experts gate type %u, layer %d", l->type_gate, il);
            ok &= check_experts(g, c, &io, what, l->type_gate, m->n_embd, m->n_ff, 4, ga, gh, cnt, 97);
            snprintf(what, sizeof what, "experts down type %u, layer %d", l->type_down, il);
            ok &= check_experts(g, c, &io, what, l->type_down, m->n_ff, m->n_embd, 4, da, dh, cnt, 97);
            ec_release(cache);
        }
    }
    ok &= check_gdn(g, c);
    vkDestroyCommandPool(g->dev, cmd_pool, NULL);
    release(g, &io, 1);
    return ok;
}
