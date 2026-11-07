// GPU-only trial: a whole generated token on the integrated GPU, with the CPU idle except
// for expert cache bookkeeping and NVMe reads. Standalone, like tools/igpu_attn.c: the
// engine does not link this. See docs/results.md, "GPU-only trial".
//
// Real tensors come from the model file. Routed experts sit in cache slots laid out as in
// src/expert_cache.c and read with O_DIRECT, in RAM imported by the GPU without copies.
//
//   igpu_gpu --model M --verify-kernels             each weight type against the engine's dot
//   igpu_gpu --model M --verify-gdn                 DeltaNet step against the engine's math
//   igpu_gpu --model M --verify-moe [--layer L]     one real MoE layer against the CPU path
//   igpu_gpu --model M --verify-handoff --cells N   one token, handoffs on and off, compared
//   igpu_gpu --model M --bench MODE --cells N --seconds S
//   igpu_gpu --model M --profile --cells N            each kernel alone, time and bandwidth
//
// MODE: none (one submission per token), handoff (the CPU checks each layer's experts
// between two submissions), miss (as handoff, with one expert read from NVMe every
// --miss-every layers). Expert ids and hidden states come from build/igpu/gen.*, written by
// `engine --dump-experts --dump-layers` (see tools/igpu_bench.py).
//
// The small elementwise steps (conv and silu, L2 norm, gamma and beta, gated norm, RoPE
// and KV store, attention gate, argmax) are timing stand-ins: touch.comp reads and writes
// the same number of values. Layers with Q3_K or Q4_K experts run the IQ3_S or IQ4_XS
// kernel on their bytes, as a stand-in of nearly the same size. Timing only.
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "gguf.h"
#include "pool.h"
#include "quant.h"
#include "tables.h"
#include "util.h"

#define SECTOR 4096u // as in src/expert_cache.c
#define N_ROUTED 8
#define MV_ROWS 4 // rows per thread in tools/igpu/mv.comp
#define MAX_LAYERS 64
#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) die("%s failed: %d", #call, (int)r_); } while (0)

//
// Vulkan
//

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t *host;
    VkDeviceAddress addr;
    size_t bytes, used;
} region;

enum {
    P_MV_F32, P_MV_Q8_0, P_MV_IQ3_S, P_MV_IQ4_XS, P_MV_Q6_K, P_ROUTE, P_ACT, P_COMBINE, P_GDN, P_RMSNORM, P_TOUCH,
    P_SCORE, P_REDUCE, P_SOFTMAX, P_MIX, P_MIX_SUM, N_PIPES
};
static const char *const pipe_names[N_PIPES] = {"mv_f32", "mv_q8_0", "mv_iq3_s", "mv_iq4_xs", "mv_q6_k", "route", "act", "combine",
                                                "gdn", "rmsnorm", "touch", "score", "reduce", "softmax", "mix", "mix_sum"};
#define FIRST_SCAN_PIPE P_SCORE

static struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem;
    VkCommandPool cmd_pool;
    VkPipelineLayout bda_layout, scan_layout;
    VkDescriptorSetLayout scan_dsl;
    VkDescriptorPool desc_pool;
    VkDescriptorSet scan_set;
    VkPipeline pipes[N_PIPES];
    VkFence fence;
    VkSemaphore gpu_sem, host_sem; // timelines: layer routed, layer's experts in place
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props;
} vk;

static int vk_open(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK(vkCreateInstance(&ici, NULL, &vk.instance));
    uint32_t n = 16;
    VkPhysicalDevice devs[16];
    VK(vkEnumeratePhysicalDevices(vk.instance, &n, devs));
    for (uint32_t i = 0; i < n && !vk.phys; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        // llvmpipe is listed too, and would silently measure the CPU.
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            vk.phys = devs[i];
            printf("DEVICE name=\"%s\" type=integrated driver=%u.%u.%u\n", pr.deviceName, VK_VERSION_MAJOR(pr.driverVersion), VK_VERSION_MINOR(pr.driverVersion),
                   VK_VERSION_PATCH(pr.driverVersion));
        }
    }
    if (!vk.phys) {
        printf("no integrated GPU\n");
        return 77;
    }
    vkGetPhysicalDeviceMemoryProperties(vk.phys, &vk.mem);
    uint32_t nq = 16;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(vk.phys, &nq, qf);
    vk.family = UINT32_MAX;
    for (uint32_t i = 0; i < nq && vk.family == UINT32_MAX; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) vk.family = i;
    if (vk.family == UINT32_MAX) die("no compute queue");

    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .shaderFloat16 = VK_TRUE, .shaderInt8 = VK_TRUE,
                                            .storageBuffer8BitAccess = VK_TRUE, .bufferDeviceAddress = VK_TRUE, .timelineSemaphore = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11, .features = {.shaderInt64 = VK_TRUE}};
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = vk.family, .queueCount = 1, .pQueuePriorities = &prio};
    const char *exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = 1, .ppEnabledExtensionNames = exts};
    VK(vkCreateDevice(vk.phys, &dci, NULL, &vk.dev));
    vkGetDeviceQueue(vk.dev, vk.family, 0, &vk.queue);
    vk.host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(vk.dev, "vkGetMemoryHostPointerPropertiesEXT");
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = vk.family};
    VK(vkCreateCommandPool(vk.dev, &cpi, NULL, &vk.cmd_pool));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(vk.dev, &fci, NULL, &vk.fence));
    VkSemaphoreTypeCreateInfo st = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &st};
    VK(vkCreateSemaphore(vk.dev, &sci, NULL, &vk.gpu_sem));
    VK(vkCreateSemaphore(vk.dev, &sci, NULL, &vk.host_sem));
    return 0;
}

// Anonymous RAM imported as GPU memory: the GPU reads what the CPU writes, with no copy.
static region region_new(size_t bytes, const char *what) {
    region r = {.bytes = (bytes + 65535) & ~(size_t)65535};
    r.host = mmap(NULL, r.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (r.host == MAP_FAILED) die_errno("mmap %s", what);
    VkExternalMemoryBufferCreateInfo ext = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &ext, .size = r.bytes,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VK(vkCreateBuffer(vk.dev, &bci, NULL, &r.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk.dev, r.buffer, &req);
    VkMemoryHostPointerPropertiesEXT hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VK(vk.host_props(vk.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, r.host, &hp));
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < vk.mem.memoryTypeCount && type == UINT32_MAX; i++) if (req.memoryTypeBits & hp.memoryTypeBits & (1u << i)) type = i;
    if (type == UINT32_MAX) die("%s: no memory type imports a host pointer", what);
    VkImportMemoryHostPointerInfoEXT imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, .pHostPointer = r.host};
    VkMemoryAllocateFlagsInfo flags = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = &imp, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags, .allocationSize = r.bytes, .memoryTypeIndex = type};
    VK(vkAllocateMemory(vk.dev, &mai, NULL, &r.memory));
    VK(vkBindBufferMemory(vk.dev, r.buffer, r.memory, 0));
    VkBufferDeviceAddressInfo ai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = r.buffer};
    r.addr = vkGetBufferDeviceAddress(vk.dev, &ai);
    printf("MEMORY %s %.1f MiB imported, type %u\n", what, (double)r.bytes / (1 << 20), type);
    return r;
}

static size_t region_take(region *r, size_t bytes, size_t align) {
    const size_t at = (r->used + align - 1) & ~(align - 1);
    if (at + bytes > r->bytes) die("region full");
    r->used = at + bytes;
    return at;
}

static uint32_t *read_spv(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *code = xmalloc(*size);
    if (fread(code, 1, *size, f) != *size) die("%s: short read", path);
    fclose(f);
    return code;
}

static void vk_pipelines(const char *spv_dir) {
    VkPushConstantRange bda_pc = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &bda_pc};
    VK(vkCreatePipelineLayout(vk.dev, &pl, NULL, &vk.bda_layout));
    VkDescriptorSetLayoutBinding bind[3];
    for (uint32_t i = 0; i < 3; i++)
        bind[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bind};
    VK(vkCreateDescriptorSetLayout(vk.dev, &dl, NULL, &vk.scan_dsl));
    VkPushConstantRange scan_pc = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 14 * 4};
    VkPipelineLayoutCreateInfo spl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &vk.scan_dsl,
                                      .pushConstantRangeCount = 1, .pPushConstantRanges = &scan_pc};
    VK(vkCreatePipelineLayout(vk.dev, &spl, NULL, &vk.scan_layout));
    for (int i = 0; i < N_PIPES; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s.spv", spv_dir, pipe_names[i]);
        size_t size;
        uint32_t *code = read_spv(path, &size);
        VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
        VkShaderModule mod;
        VK(vkCreateShaderModule(vk.dev, &sm, NULL, &mod));
        VkComputePipelineCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = i >= FIRST_SCAN_PIPE ? vk.scan_layout : vk.bda_layout,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}};
        VK(vkCreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1, &cp, NULL, &vk.pipes[i]));
        vkDestroyShaderModule(vk.dev, mod, NULL);
        free(code);
    }
}

static VkCommandBuffer cmd_new(void) {
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = vk.cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer c;
    VK(vkAllocateCommandBuffers(vk.dev, &cai, &c));
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(c, &bi));
    return c;
}

static int n_dispatches, n_barriers; // per recorded token, for the record

static void barrier(VkCommandBuffer c, VkPipelineStageFlags src, VkAccessFlags src_access, VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access, .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(c, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
    n_barriers++;
}

// Between stages that depend on each other.
static void stage_end(VkCommandBuffer c) {
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void dispatch(VkCommandBuffer c, int pipe, const void *push, uint32_t push_bytes, uint32_t gx, uint32_t gy) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipes[pipe]);
    vkCmdPushConstants(c, pipe >= FIRST_SCAN_PIPE ? vk.scan_layout : vk.bda_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(c, gx, gy, 1);
    n_dispatches++;
}

static void submit_wait(VkCommandBuffer c) {
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c};
    VK(vkQueueSubmit(vk.queue, 1, &si, vk.fence));
    VK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(vk.dev, 1, &vk.fence));
}

//
// Kernel arguments, matching the push constants of the shaders
//

typedef struct {
    uint64_t w, x, y, table, w_stride, grid;
    uint32_t n_in, n_rows, row_bytes, x_stride, y_stride, rows;
} mv_push;
typedef struct { uint64_t logits, out; uint32_t n; } route_push;
typedef struct { uint64_t gate, up, h; uint32_t n; } act_push;
typedef struct { uint64_t down, route, shared_down, shared_gate, resid, out; uint32_t n; } combine_push;
typedef struct { uint64_t state, qkv, gamma, beta, out; uint32_t groups; } gdn_push;
typedef struct { uint64_t x, add, sum, w, y; uint32_t n; float eps; } rms_push;
typedef struct { uint64_t x, y; uint32_t n; } touch_push;

static uint64_t grid_addr; // iq3s_grid on the GPU

static int mv_pipe(uint32_t type) {
    switch (type) {
        case T_F32: return P_MV_F32;
        case T_Q8_0: return P_MV_Q8_0;
        case T_IQ3_S: case T_Q3_K: return P_MV_IQ3_S;
        case T_IQ4_XS: case T_Q4_K: return P_MV_IQ4_XS;
        case T_Q6_K: return P_MV_Q6_K;
    }
    die("no GPU kernel for type %u", type);
}

// out[inst][row] for n_rows rows of n_in inputs. table, when set, holds each instance's
// weight address.
static void mv(VkCommandBuffer c, uint32_t type, uint64_t w, uint64_t table, uint64_t x, uint32_t x_stride, uint64_t y, uint32_t y_stride, int n_in, int n_rows, int inst) {
    mv_push p = {.w = w, .x = x, .y = y, .table = table, .grid = grid_addr, .n_in = (uint32_t)n_in, .n_rows = (uint32_t)n_rows,
                 .row_bytes = (uint32_t)gguf_row_bytes(type, n_in), .x_stride = x_stride, .y_stride = y_stride};
    // Short rows leave too few threads in flight with several rows per thread.
    p.rows = n_in <= 512 ? 1 : MV_ROWS;
    const int tpr = n_in / 32 < 64 ? n_in / 32 : 64;
    const int rows_per_group = 64 / tpr * (int)p.rows;
    dispatch(c, mv_pipe(type), &p, sizeof p, (uint32_t)((n_rows + rows_per_group - 1) / rows_per_group), (uint32_t)inst);
}

static void touch(VkCommandBuffer c, uint64_t x, uint64_t y, int n) {
    touch_push p = {x, y, (uint32_t)n};
    dispatch(c, P_TOUCH, &p, sizeof p, (uint32_t)((n + 63) / 64), 1);
}

static void rmsnorm(VkCommandBuffer c, uint64_t x, uint64_t add, uint64_t sum, uint64_t w, uint64_t y, int n, float eps) {
    rms_push p = {x, add, sum, w, y, (uint32_t)n, eps};
    dispatch(c, P_RMSNORM, &p, sizeof p, 1, 1);
}

//
// Model
//

typedef struct {
    const gguf_tensor *t;
    uint64_t addr; // on the GPU, 0 when not loaded
    void *host;
    int n_in, n_out;
} tensor;

typedef struct {
    int recurrent;
    tensor attn_norm, post_norm, router, shared_gate_inp, up_sh, gate_sh, down_sh;
    tensor qkv, gate_z, alpha, beta, ssm_out;    // DeltaNet
    tensor wq, wk, wv, wo;                       // attention
    const gguf_tensor *exp_gate, *exp_up, *exp_down;
    uint32_t type_gate, type_up, type_down;
    uint64_t gate_bytes, up_bytes, down_bytes;   // one expert
    int attn_index;                              // among attention layers
} layer;

static struct {
    gguf *g;
    int fd, fd_direct;
    int n_layer, n_embd, n_ff, n_expert, n_vocab, n_head, n_head_kv, head_dim;
    int ssm_inner, ssm_state, ssm_groups, ssm_vheads, n_attn;
    float eps;
    layer layers[MAX_LAYERS];
    tensor output_norm, output;
    region weights;
} M;

static const gguf_tensor *need(const char *name) {
    const gguf_tensor *t = gguf_find_tensor(M.g, name);
    if (!t) die("tensor %s missing", name);
    return t;
}

static tensor layer_tensor(int il, const char *suffix, int load) {
    char name[256];
    snprintf(name, sizeof name, "blk.%d.%s", il, suffix);
    const gguf_tensor *t = need(name);
    tensor r = {.t = t, .n_in = (int)t->ne[0], .n_out = t->n_dims > 1 ? (int)t->ne[1] : 1};
    if (load) {
        const size_t at = region_take(&M.weights, t->size, 256);
        r.host = M.weights.host + at;
        r.addr = M.weights.addr + at;
        size_t done = 0;
        while (done < t->size) {
            const ssize_t got = pread(M.fd, (uint8_t *)r.host + done, t->size - done, (off_t)(t->offset + done));
            if (got <= 0) die_errno("read %s", name);
            done += (size_t)got;
        }
    }
    return r;
}

static size_t dense_bytes(void) {
    size_t total = 0;
    for (int i = 0; i < M.g->n_tensors; i++) {
        const gguf_tensor *t = &M.g->tensors[i];
        int il;
        if (strstr(t->name, "_exps.") || !strcmp(t->name, "token_embd.weight")) continue;
        if (sscanf(t->name, "blk.%d.", &il) == 1 && il >= M.n_layer) continue;
        total += (t->size + 255) & ~(size_t)255;
    }
    return total;
}

static void model_open(const char *path) {
    M.g = gguf_open(path);
    M.fd = open(path, O_RDONLY);
    M.fd_direct = open(path, O_RDONLY | O_DIRECT);
    if (M.fd < 0 || M.fd_direct < 0) die_errno("open %s", path);
    const uint32_t n_block = gguf_u32(M.g, "qwen35moe.block_count");
    const uint32_t n_mtp = gguf_find_kv(M.g, "qwen35moe.nextn_predict_layers") ? gguf_u32(M.g, "qwen35moe.nextn_predict_layers") : 0;
    M.n_layer = (int)(n_block - n_mtp);
    if (M.n_layer > MAX_LAYERS) die("too many layers");
    M.n_embd = (int)gguf_u32(M.g, "qwen35moe.embedding_length");
    M.n_ff = (int)gguf_u32(M.g, "qwen35moe.expert_feed_forward_length");
    M.n_expert = (int)gguf_u32(M.g, "qwen35moe.expert_count");
    M.n_head = (int)gguf_u32(M.g, "qwen35moe.attention.head_count");
    M.n_head_kv = (int)gguf_u32(M.g, "qwen35moe.attention.head_count_kv");
    M.head_dim = (int)gguf_u32(M.g, "qwen35moe.attention.key_length");
    M.ssm_inner = (int)gguf_u32(M.g, "qwen35moe.ssm.inner_size");
    M.ssm_state = (int)gguf_u32(M.g, "qwen35moe.ssm.state_size");
    M.ssm_groups = (int)gguf_u32(M.g, "qwen35moe.ssm.group_count");
    M.ssm_vheads = (int)gguf_u32(M.g, "qwen35moe.ssm.time_step_rank");
    M.eps = gguf_f32(M.g, "qwen35moe.attention.layer_norm_rms_epsilon");
    const uint32_t attn_every = gguf_u32(M.g, "qwen35moe.full_attention_interval");
    if (M.ssm_state != 128 || M.n_head != M.n_head_kv * 8 || M.n_expert > 256) die("unexpected model shape");

    M.weights = region_new(dense_bytes() + (1 << 20), "dense weights");
    const size_t g_at = region_take(&M.weights, sizeof iq3s_grid, 256);
    memcpy(M.weights.host + g_at, iq3s_grid, sizeof iq3s_grid);
    grid_addr = M.weights.addr + g_at;

    const double t0 = now_sec();
    for (int il = 0; il < M.n_layer; il++) {
        layer *l = &M.layers[il];
        l->recurrent = (uint32_t)(il + 1) % attn_every != 0;
        l->attn_norm = layer_tensor(il, "attn_norm.weight", 1);
        l->post_norm = layer_tensor(il, "post_attention_norm.weight", 1);
        l->router = layer_tensor(il, "ffn_gate_inp.weight", 1);
        l->shared_gate_inp = layer_tensor(il, "ffn_gate_inp_shexp.weight", 1);
        l->up_sh = layer_tensor(il, "ffn_up_shexp.weight", 1);
        l->gate_sh = layer_tensor(il, "ffn_gate_shexp.weight", 1);
        l->down_sh = layer_tensor(il, "ffn_down_shexp.weight", 1);
        if (l->router.t->type != T_F32 || l->shared_gate_inp.t->type != T_F32) die("layer %d: router is not F32", il);
        if (l->recurrent) {
            l->qkv = layer_tensor(il, "attn_qkv.weight", 1);
            l->gate_z = layer_tensor(il, "attn_gate.weight", 1);
            l->alpha = layer_tensor(il, "ssm_alpha.weight", 1);
            l->beta = layer_tensor(il, "ssm_beta.weight", 1);
            l->ssm_out = layer_tensor(il, "ssm_out.weight", 1);
        } else {
            l->attn_index = M.n_attn++;
            l->wq = layer_tensor(il, "attn_q.weight", 1);
            l->wk = layer_tensor(il, "attn_k.weight", 1);
            l->wv = layer_tensor(il, "attn_v.weight", 1);
            l->wo = layer_tensor(il, "attn_output.weight", 1);
        }
        char name[256];
        snprintf(name, sizeof name, "blk.%d.ffn_gate_exps.weight", il);
        l->exp_gate = need(name);
        snprintf(name, sizeof name, "blk.%d.ffn_up_exps.weight", il);
        l->exp_up = need(name);
        snprintf(name, sizeof name, "blk.%d.ffn_down_exps.weight", il);
        l->exp_down = need(name);
        l->type_gate = l->exp_gate->type;
        l->type_up = l->exp_up->type;
        l->type_down = l->exp_down->type;
        l->gate_bytes = l->exp_gate->size / (uint64_t)M.n_expert;
        l->up_bytes = l->exp_up->size / (uint64_t)M.n_expert;
        l->down_bytes = l->exp_down->size / (uint64_t)M.n_expert;
    }
    M.output_norm = (tensor){.t = need("output_norm.weight")};
    {
        const size_t at = region_take(&M.weights, M.output_norm.t->size, 256);
        M.output_norm.host = M.weights.host + at;
        M.output_norm.addr = M.weights.addr + at;
        if (pread(M.fd, M.output_norm.host, M.output_norm.t->size, (off_t)M.output_norm.t->offset) != (ssize_t)M.output_norm.t->size) die_errno("read output_norm");
    }
    const gguf_tensor *out = need("output.weight");
    M.output = (tensor){.t = out, .n_in = (int)out->ne[0], .n_out = (int)out->ne[1]};
    {
        const size_t at = region_take(&M.weights, out->size, 256);
        M.output.host = M.weights.host + at;
        M.output.addr = M.weights.addr + at;
        size_t done = 0;
        while (done < out->size) {
            const ssize_t got = pread(M.fd, (uint8_t *)M.output.host + done, out->size - done, (off_t)(out->offset + done));
            if (got <= 0) die_errno("read output.weight");
            done += (size_t)got;
        }
    }
    M.n_vocab = M.output.n_out;
    printf("MODEL layers=%d attention=%d embd=%d ff=%d experts=%d vocab=%d dense=%.2f GiB loaded in %.1f s\n", M.n_layer, M.n_attn, M.n_embd, M.n_ff, M.n_expert,
           M.n_vocab, (double)M.weights.used / (1 << 30), now_sec() - t0);
}

//
// Expert cache slots: the layout of src/expert_cache.c, filled the same way
//

static inline uint64_t align_down(uint64_t v) { return v & ~(uint64_t)(SECTOR - 1); }
static inline uint64_t align_up(uint64_t v) { return (v + SECTOR - 1) & ~(uint64_t)(SECTOR - 1); }

static region cache_mem;
static size_t slot_bytes;
static int slots_per_layer; // per layer, plus one for misses
static int16_t slot_of[MAX_LAYERS][256]; // expert -> slot within its layer, -1 if absent
static int16_t expert_in[MAX_LAYERS][257];

static uint8_t *slot_host(int il, int s) { return cache_mem.host + ((size_t)il * (size_t)(slots_per_layer + 1) + (size_t)s) * slot_bytes; }
static uint64_t slot_addr(int il, int s) { return cache_mem.addr + ((size_t)il * (size_t)(slots_per_layer + 1) + (size_t)s) * slot_bytes; }

// Offsets of an expert's three parts within its slot, as ec_acquire computes them.
static void part_offsets(const layer *l, int e, size_t off[3]) {
    const uint64_t g = l->exp_gate->offset + (uint64_t)e * l->gate_bytes;
    const uint64_t u = l->exp_up->offset + (uint64_t)e * l->up_bytes;
    const uint64_t d = l->exp_down->offset + (uint64_t)e * l->down_bytes;
    const size_t up_start = align_up(l->gate_bytes) + SECTOR, down_start = up_start + align_up(l->up_bytes) + SECTOR;
    off[0] = g - align_down(g);
    off[1] = up_start + (u - align_down(u));
    off[2] = down_start + (d - align_down(d));
}

typedef struct {
    int il, e;
    uint8_t *dst;
} load_job;

static void load_part(void *arg, int part, int thread) {
    (void)thread;
    const load_job *j = arg;
    const layer *l = &M.layers[j->il];
    const uint64_t bytes[3] = {l->gate_bytes, l->up_bytes, l->down_bytes};
    const uint64_t base[3] = {l->exp_gate->offset, l->exp_up->offset, l->exp_down->offset};
    const size_t start[3] = {0, align_up(l->gate_bytes) + SECTOR, align_up(l->gate_bytes) + SECTOR + align_up(l->up_bytes) + SECTOR};
    const uint64_t off = base[part] + (uint64_t)j->e * bytes[part];
    const uint64_t span = align_up(off + bytes[part]) - align_down(off);
    read_full(M.fd_direct, j->dst + start[part], (size_t)span, align_down(off));
}

static pool *io_pool;

// Reads expert e of layer il into slot s with O_DIRECT, the three parts in parallel.
static void load_expert(int il, int e, int s) {
    load_job j = {il, e, slot_host(il, s)};
    pool_run(io_pool, load_part, &j, 3);
}

static void cache_create(int per_layer) {
    slot_bytes = 0;
    for (int il = 0; il < M.n_layer; il++) {
        const layer *l = &M.layers[il];
        const size_t b = align_up(l->gate_bytes) + SECTOR + align_up(l->up_bytes) + SECTOR + align_up(l->down_bytes) + SECTOR;
        if (b > slot_bytes) slot_bytes = b;
    }
    slots_per_layer = per_layer;
    cache_mem = region_new((size_t)M.n_layer * (size_t)(per_layer + 1) * slot_bytes, "expert cache slots");
    memset(slot_of, -1, sizeof slot_of);
    memset(expert_in, -1, sizeof expert_in);
}

static void cache_put(int il, int e, int s) {
    load_expert(il, e, s);
    if (expert_in[il][s] >= 0) slot_of[il][expert_in[il][s]] = -1;
    expert_in[il][s] = (int16_t)e;
    slot_of[il][e] = (int16_t)s;
}

// Device addresses of expert e's gate, up and down in slot s.
static void expert_addrs(int il, int e, int s, uint64_t out[3]) {
    size_t off[3];
    part_offsets(&M.layers[il], e, off);
    for (int i = 0; i < 3; i++) out[i] = slot_addr(il, s) + off[i];
}

//
// Engine dumps
//

static int *gen_ids;    // [tokens][layers][8]
static float *gen_h;    // [tokens][layers][embd]
static int gen_tokens;

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = xmalloc(*size);
    if (fread(p, 1, *size, f) != *size) die("%s: short read", path);
    fclose(f);
    return p;
}

// The last `tokens` records of generation, one decode per token.
static void load_dumps(const char *prefix, int tokens) {
    char path[4096];
    size_t size;
    snprintf(path, sizeof path, "%s.experts", prefix);
    int *ids = read_file(path, &size);
    const size_t per = (size_t)M.n_layer * N_ROUTED;
    if (size / 4 < per * (size_t)tokens) die("%s: fewer than %d tokens", path, tokens);
    gen_ids = ids + size / 4 - per * (size_t)tokens;
    snprintf(path, sizeof path, "%s.layers", prefix);
    float *h = read_file(path, &size);
    const size_t hper = (size_t)M.n_layer * (size_t)M.n_embd;
    if (size / 4 < hper * (size_t)tokens) die("%s: fewer than %d tokens", path, tokens);
    gen_h = h + size / 4 - hper * (size_t)tokens;
    gen_tokens = tokens;
}

//
// Checks against the CPU
//

typedef struct { double max_abs, max_ref, dot, nx, nr; size_t n; } diff;

static void diff_add(diff *d, const float *x, const float *ref, int n) {
    for (int i = 0; i < n; i++) {
        const double a = x[i], b = ref[i];
        if (fabs(a - b) > d->max_abs) d->max_abs = fabs(a - b);
        if (fabs(b) > d->max_ref) d->max_ref = fabs(b);
        d->dot += a * b;
        d->nx += a * a;
        d->nr += b * b;
    }
    d->n += (size_t)n;
}

static int diff_report(const char *what, const diff *d, double max_rel) {
    const double rel = d->max_ref > 0 ? d->max_abs / d->max_ref : d->max_abs;
    const double cosine = d->nx > 0 && d->nr > 0 ? d->dot / sqrt(d->nx * d->nr) : 1.0;
    const int ok = rel <= max_rel;
    printf("DIFF %s n=%zu max_abs=%.3e max_rel=%.3e cos=%.9f bound=%.0e %s\n", what, d->n, d->max_abs, rel, cosine, max_rel, ok ? "ok" : "OUT_OF_BOUNDS");
    return ok;
}

// x = s * k with integer k in [-127, 127] and each 32-value block reaching 127, s a power of
// two. The engine's input quantization is then exact, so its dot is the exact dot of the
// dequantized weights, and the GPU must match it to float rounding.
static void exact_input(float *x, int n, unsigned seed) {
    for (int i = 0; i < n; i++) x[i] = (float)((int)(rand_r(&seed) % 255) - 127) * 0.0078125f;
    for (int i = 0; i < n; i += 32) x[i + (int)(rand_r(&seed) % 32)] = 127 * 0.0078125f;
}

static int check_matrix(const char *what, const tensor *t, const uint8_t *rows, int n_rows, uint64_t addr) {
    const uint32_t type = t->t->type;
    const int n_in = t->n_in;
    const size_t row_bytes = gguf_row_bytes(type, n_in);
    region io = region_new((size_t)(n_in + n_rows) * 4 + 4096, "check io");
    float *x = (float *)io.host, *y = (float *)io.host + n_in;
    exact_input(x, n_in, 11);
    VkCommandBuffer c = cmd_new();
    mv(c, type, addr, 0, io.addr, 0, io.addr + (size_t)n_in * 4, 0, n_in, n_rows, 1);
    VK(vkEndCommandBuffer(c));
    submit_wait(c);
    void *q = xaligned(quant_input_bytes(type, n_in) + 64);
    quant_input(type, x, q, n_in);
    quant_dot_fn dot = quant_dot_for(type);
    float *ref = xmalloc((size_t)n_rows * 4);
    for (int r = 0; r < n_rows; r++) ref[r] = dot(n_in, rows + (size_t)r * row_bytes, q);
    diff d = {0};
    diff_add(&d, y, ref, n_rows);
    return diff_report(what, &d, 1e-5);
}

static int verify_kernels(void) {
    int ok = 1;
    // Routed experts: real rows from cache slots, read as the engine reads them.
    const layer *l0 = &M.layers[0];
    cache_create(2);
    cache_put(0, 3, 0);
    uint64_t a[3];
    expert_addrs(0, 3, 0, a);
    size_t off[3];
    part_offsets(l0, 3, off);
    tensor eg = {.t = l0->exp_gate, .n_in = (int)l0->exp_gate->ne[0]};
    tensor ed = {.t = l0->exp_down, .n_in = (int)l0->exp_down->ne[0]};
    ok &= check_matrix("iq3_s expert gate, layer 0", &eg, slot_host(0, 0) + off[0], (int)l0->exp_gate->ne[1], a[0]);
    ok &= check_matrix("iq4_xs expert down, layer 0", &ed, slot_host(0, 0) + off[2], (int)l0->exp_down->ne[1], a[2]);
    for (int il = 0; il < M.n_layer; il++) {
        const layer *l = &M.layers[il];
        if (l->type_down == T_Q6_K) {
            cache_put(il, 5, 0);
            expert_addrs(il, 5, 0, a);
            part_offsets(l, 5, off);
            tensor t = {.t = l->exp_down, .n_in = (int)l->exp_down->ne[0]};
            char what[64];
            snprintf(what, sizeof what, "q6_k expert down, layer %d", il);
            ok &= check_matrix(what, &t, slot_host(il, 0) + off[2], (int)l->exp_down->ne[1], a[2]);
            break;
        }
    }
    for (int il = 0; il < M.n_layer; il++) {
        const layer *l = &M.layers[il];
        if (l->type_gate == T_IQ4_XS) {
            cache_put(il, 7, 0);
            expert_addrs(il, 7, 0, a);
            part_offsets(l, 7, off);
            tensor t = {.t = l->exp_gate, .n_in = (int)l->exp_gate->ne[0]};
            char what[64];
            snprintf(what, sizeof what, "iq4_xs expert gate, layer %d", il);
            ok &= check_matrix(what, &t, slot_host(il, 0) + off[0], (int)l->exp_gate->ne[1], a[0]);
            break;
        }
    }
    ok &= check_matrix("q8_0 attn_qkv, layer 0", &l0->qkv, l0->qkv.host, l0->qkv.n_out, l0->qkv.addr);
    ok &= check_matrix("q8_0 ssm_out, layer 0", &l0->ssm_out, l0->ssm_out.host, l0->ssm_out.n_out, l0->ssm_out.addr);
    ok &= check_matrix("f32 router, layer 0", &l0->router, l0->router.host, l0->router.n_out, l0->router.addr);
    ok &= check_matrix("q6_k output, first 8192 rows", &M.output, M.output.host, 8192, M.output.addr);
    return ok;
}

// The engine's gdn_task for one token and one layer, with its own vec_* kernels.
static void gdn_cpu(float *state, const float *qkv, const float *gamma, const float *beta, float *out) {
    const int S = M.ssm_state, G = M.ssm_groups;
    const float scale = 1.0f / sqrtf((float)S);
    float delta[128];
    for (int h = 0; h < M.ssm_vheads; h++) {
        float *st = state + (size_t)h * (size_t)S * (size_t)S;
        const float *q = qkv + (h % G) * S, *k = qkv + G * S + (h % G) * S, *v = qkv + 2 * G * S + h * S;
        vec_scale(S * S, st, expf(gamma[h]));
        for (int j = 0; j < S; j++) delta[j] = (v[j] - vec_dot(S, st + j * S, k)) * beta[h];
        for (int j = 0; j < S; j++) vec_mad(S, st + j * S, k, delta[j]);
        for (int j = 0; j < S; j++) out[h * S + j] = vec_dot(S, st + j * S, q) * scale;
    }
}

static int verify_gdn(void) {
    const int S = M.ssm_state, V = M.ssm_vheads, ch = M.ssm_inner + 2 * M.ssm_groups * S;
    const size_t state_n = (size_t)V * (size_t)S * (size_t)S;
    region r = region_new((state_n + (size_t)ch + 64 + (size_t)V * (size_t)S) * 4, "gdn check");
    float *state = (float *)r.host, *qkv = state + state_n, *gamma = qkv + ch, *beta = gamma + 32, *out = beta + 32;
    unsigned seed = 5;
    for (size_t i = 0; i < state_n; i++) state[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 0.2f;
    for (int i = 0; i < ch; i++) qkv[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 0.3f;
    for (int h = 0; h < V; h++) {
        gamma[h] = -0.05f - 0.3f * (float)rand_r(&seed) / (float)RAND_MAX;
        beta[h] = (float)rand_r(&seed) / (float)RAND_MAX;
    }
    float *ref_state = xmalloc(state_n * 4), *ref_out = xmalloc((size_t)V * (size_t)S * 4);
    memcpy(ref_state, state, state_n * 4);
    int ok = 1;
    for (int step = 0; step < 4; step++) {
        gdn_cpu(ref_state, qkv, gamma, beta, ref_out);
        VkCommandBuffer c = cmd_new();
        const size_t base = r.addr;
        gdn_push p = {base, base + state_n * 4, base + (state_n + (size_t)ch) * 4, base + (state_n + (size_t)ch + 32) * 4, base + (state_n + (size_t)ch + 64) * 4, (uint32_t)M.ssm_groups};
        dispatch(c, P_GDN, &p, sizeof p, (uint32_t)V, (uint32_t)(S / 16));
        VK(vkEndCommandBuffer(c));
        submit_wait(c);
        diff ds = {0}, d_o = {0};
        diff_add(&ds, state, ref_state, (int)state_n);
        diff_add(&d_o, out, ref_out, V * S);
        char what[64];
        snprintf(what, sizeof what, "gdn state, step %d", step + 1);
        ok &= diff_report(what, &ds, 1e-5);
        snprintf(what, sizeof what, "gdn output, step %d", step + 1);
        ok &= diff_report(what, &d_o, 1e-5);
    }
    return ok;
}

static void rms_norm_cpu(int n, float *y, const float *x, const float *w) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / sqrtf((float)(sum / n) + M.eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

// The engine's routing and expert math for one token, from ffn() in src/model.c.
static void moe_cpu(int il, const float *x, int *ids, float *weights, float *out) {
    const layer *l = &M.layers[il];
    const int D = M.n_embd, F = M.n_ff, E = M.n_expert;
    float logits[256], probs[256];
    for (int e = 0; e < E; e++) logits[e] = vec_dot(D, (const float *)l->router.host + (size_t)e * (size_t)D, x);
    vec_softmax(E, probs, logits);
    int found = 0;
    for (int e = 0; e < E; e++) {
        if (found == N_ROUTED && !(probs[e] > probs[ids[N_ROUTED - 1]])) continue;
        int j = found < N_ROUTED ? found++ : N_ROUTED - 1;
        for (; j > 0 && probs[e] > probs[ids[j - 1]]; j--) ids[j] = ids[j - 1];
        ids[j] = e;
    }
    float sum = 0;
    for (int i = 0; i < N_ROUTED; i++) sum += probs[ids[i]];
    if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
    for (int i = 0; i < N_ROUTED; i++) weights[i] = probs[ids[i]] / sum;

    void *xq = xaligned(quant_input_bytes(l->type_up, D) + 64);
    quant_input(l->type_up, x, xq, D);
    float *up = xmalloc((size_t)F * 4), *gate = xmalloc((size_t)F * 4), *down = xmalloc((size_t)D * 4);
    void *hq = xaligned(quant_input_bytes(l->type_down, F) + 64);
    memset(out, 0, (size_t)D * 4);
    for (int i = 0; i < N_ROUTED; i++) {
        const int s = slot_of[il][ids[i]];
        size_t off[3];
        part_offsets(l, ids[i], off);
        const uint8_t *g = slot_host(il, s) + off[0], *u = slot_host(il, s) + off[1], *d = slot_host(il, s) + off[2];
        const size_t rg = gguf_row_bytes(l->type_gate, D), ru = gguf_row_bytes(l->type_up, D), rd = gguf_row_bytes(l->type_down, F);
        for (int r = 0; r < F; r++) {
            up[r] = quant_dot_for(l->type_up)(D, u + (size_t)r * ru, xq);
            gate[r] = quant_dot_for(l->type_gate)(D, g + (size_t)r * rg, xq);
        }
        vec_silu(F, gate, gate);
        for (int r = 0; r < F; r++) gate[r] *= up[r];
        quant_input(l->type_down, gate, hq, F);
        for (int r = 0; r < D; r++) down[r] = quant_dot_for(l->type_down)(F, d + (size_t)r * rd, hq);
        vec_mad(D, out, down, weights[i]);
    }
    // Shared expert, Q8_0.
    const int FS = l->up_sh.n_out;
    void *xq8 = xaligned(quant_input_bytes(T_Q8_0, D) + 64);
    quant_input(T_Q8_0, x, xq8, D);
    float *su = xmalloc((size_t)FS * 4), *sg = xmalloc((size_t)FS * 4);
    const size_t r8 = gguf_row_bytes(T_Q8_0, D);
    for (int r = 0; r < FS; r++) {
        su[r] = quant_dot_for(T_Q8_0)(D, (const uint8_t *)l->up_sh.host + (size_t)r * r8, xq8);
        sg[r] = quant_dot_for(T_Q8_0)(D, (const uint8_t *)l->gate_sh.host + (size_t)r * r8, xq8);
    }
    vec_silu(FS, sg, sg);
    for (int r = 0; r < FS; r++) sg[r] *= su[r];
    void *hq8 = xaligned(quant_input_bytes(T_Q8_0, FS) + 64);
    quant_input(T_Q8_0, sg, hq8, FS);
    const size_t rd8 = gguf_row_bytes(T_Q8_0, FS);
    for (int r = 0; r < D; r++) down[r] = quant_dot_for(T_Q8_0)(FS, (const uint8_t *)l->down_sh.host + (size_t)r * rd8, hq8);
    const float g = 1.0f / (1.0f + expf(-vec_dot(D, l->shared_gate_inp.host, x)));
    vec_mad(D, out, down, g);
}

//
// Activations and the per-token command stream
//

typedef struct {
    uint64_t cur, norm, attn, sum, post, qkv, z, ab, gamma, conv, gdn_out, gated, logits_r, sh_g, gate, up, h, down, sh_down, hfinal, logits;
    uint64_t route;  // [layer][16 words]: ids, then weights
    uint64_t tables; // [layer][3][8] addresses: gate, up, down
    uint64_t states; // DeltaNet, [recurrent layer][heads][S][S]
    uint64_t qfull;
} acts;

static region act_mem;
static acts A;
static float *host_f(uint64_t addr) { return (float *)(act_mem.host + (addr - act_mem.addr)); }

static void acts_create(void) {
    const int D = M.n_embd, F = M.n_ff;
    const size_t ch = (size_t)M.ssm_inner + 2 * (size_t)M.ssm_groups * (size_t)M.ssm_state;
    const size_t states = (size_t)M.n_layer * (size_t)M.ssm_vheads * (size_t)M.ssm_state * (size_t)M.ssm_state * 4;
    act_mem = region_new(states + (size_t)M.n_vocab * 4 + (16u << 20), "activations and state");
    region *r = &act_mem;
#define TAKE(field, floats) A.field = r->addr + region_take(r, (size_t)(floats) * 4, 256)
    TAKE(cur, D); TAKE(norm, D); TAKE(attn, D); TAKE(sum, D); TAKE(post, D);
    TAKE(qkv, ch); TAKE(z, M.ssm_inner); TAKE(ab, 64); TAKE(gamma, 64); TAKE(conv, ch); TAKE(gdn_out, M.ssm_inner); TAKE(gated, M.ssm_inner);
    TAKE(logits_r, 256); TAKE(sh_g, 4); TAKE(gate, 9 * F); TAKE(up, 9 * F); TAKE(h, 9 * F); TAKE(down, N_ROUTED * D); TAKE(sh_down, D);
    TAKE(hfinal, D); TAKE(logits, M.n_vocab); TAKE(route, M.n_layer * 16); TAKE(tables, M.n_layer * 48);
    TAKE(qfull, 2 * M.n_head * M.head_dim);
    TAKE(states, states / 4);
#undef TAKE
    // gamma and beta stay fixed: their transform is a stand-in, and these keep the state finite.
    float *g = host_f(A.gamma);
    for (int h = 0; h < 32; h++) { g[h] = -0.1f; g[32 + h] = 0.5f; }
}

static uint64_t *table_host(int il) { return (uint64_t *)(act_mem.host + (A.tables - act_mem.addr)) + (size_t)il * 24; }
static uint32_t *route_host(int il) { return (uint32_t *)(act_mem.host + (A.route - act_mem.addr)) + (size_t)il * 16; }

// Attention scan of tools/igpu_attn.c, on a KV of `cells` cells per layer.
static region kv_mem, scan_mem;
static int scan_cells;
#define REDUCE_CELLS 256
#define MIX_CHUNK 256

typedef struct { uint32_t kv, q, s, in_, out_, top, n_kv, dim, scale, count, n_ctx, op, total, stride; } scan_push;

static uint32_t groups_of(int n, int size) { return (uint32_t)((n + size - 1) / size); }

static void scan_create(int cells) {
    scan_cells = cells;
    const size_t per_layer = (size_t)M.n_head_kv * (size_t)cells * (size_t)M.head_dim * 2;
    kv_mem = region_new((size_t)M.n_attn * per_layer * 2, "KV cache");
    uint16_t *kv = (uint16_t *)kv_mem.host;
    unsigned seed = 3;
    const size_t n = kv_mem.bytes / 2;
    for (size_t i = 0; i < n; i++) kv[i] = (uint16_t)(0x2c00 + rand_r(&seed) % 0x0800) | (uint16_t)((i & 1) << 15);
    const size_t D = (size_t)M.head_dim, R = groups_of(cells, REDUCE_CELLS), C = groups_of(cells, MIX_CHUNK);
    const size_t floats = 8 * D + (size_t)cells * 8 + R * 8 + 8 + R * 8 + 8 + C * 8 * D + 8 * D;
    scan_mem = region_new(floats * 4 * (size_t)M.n_head_kv, "scan scratch");
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VK(vkCreateDescriptorPool(vk.dev, &dp, NULL, &vk.desc_pool));
    VkDescriptorSetAllocateInfo da = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = vk.desc_pool, .descriptorSetCount = 1, .pSetLayouts = &vk.scan_dsl};
    VK(vkAllocateDescriptorSets(vk.dev, &da, &vk.scan_set));
    VkDescriptorBufferInfo bi[3] = {{kv_mem.buffer, 0, VK_WHOLE_SIZE}, {kv_mem.buffer, 0, VK_WHOLE_SIZE}, {scan_mem.buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[3];
    for (uint32_t i = 0; i < 3; i++)
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vk.scan_set, .dstBinding = i, .descriptorCount = 1,
                                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(vk.dev, 3, w, 0, NULL);
}

// The 8 stages of tools/igpu_attn.c's gpu_record, both KV heads of one attention layer.
static void record_scan(VkCommandBuffer c, int ai) {
    const uint32_t D = (uint32_t)M.head_dim, n = (uint32_t)scan_cells, slices = D / 32;
    const uint32_t R = groups_of(scan_cells, REDUCE_CELLS), C = groups_of(scan_cells, MIX_CHUNK);
    const size_t layer_elems = (size_t)M.n_head_kv * (size_t)scan_cells * D * 2;
    union { float f; uint32_t u; } scale = {.f = 1.0f / sqrtf((float)D)};
    const size_t floats = 8 * (size_t)D + (size_t)n * 8 + R * 8 + 8 + R * 8 + 8 + C * 8 * (size_t)D + 8 * (size_t)D;
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, vk.scan_layout, 0, 1, &vk.scan_set, 0, NULL);
    static const int stage_pipe[8] = {P_SCORE, P_REDUCE, P_REDUCE, P_SOFTMAX, P_REDUCE, P_REDUCE, P_MIX, P_MIX_SUM};
    for (int stage = 0; stage < 8; stage++) {
        for (int kh = 0; kh < M.n_head_kv; kh++) {
            const uint32_t base = (uint32_t)(floats * (size_t)kh);
            const uint32_t q = base, s = q + 8 * D, cmax = s + n * 8, mx = cmax + R * 8, csum = mx + 8, sum = csum + R * 8, part = sum + 8, o = part + C * 8 * D;
            const size_t key = (size_t)ai * layer_elems + (size_t)kh * (size_t)scan_cells * D;
            const size_t value = (size_t)ai * layer_elems + (size_t)M.n_head_kv * (size_t)scan_cells * D + (size_t)kh * slices * (size_t)scan_cells * 32;
            scan_push p = {.q = q, .s = s, .n_kv = n, .dim = D, .scale = scale.u, .n_ctx = n};
            uint32_t gx = 1, gy = 1;
            switch (stage) {
            case 0: p.kv = (uint32_t)(key / 4); gx = groups_of(scan_cells, 32); break;
            case 1: p.in_ = s; p.out_ = cmax; p.count = REDUCE_CELLS; p.total = n; p.stride = 8; p.op = 0; gx = R; break;
            case 2: p.in_ = cmax; p.out_ = mx; p.count = R; p.total = R; p.stride = 8; p.op = 0; break;
            case 3: p.top = mx; gx = groups_of(scan_cells, 32); break;
            case 4: p.in_ = s; p.out_ = csum; p.count = REDUCE_CELLS; p.total = n; p.stride = 8; p.op = 1; gx = R; break;
            case 5: p.in_ = csum; p.out_ = sum; p.count = R; p.total = R; p.stride = 8; p.op = 1; break;
            case 6: p.kv = (uint32_t)value; p.top = sum; p.out_ = part; p.count = MIX_CHUNK; gx = slices; gy = C; break;
            default: p.in_ = part; p.out_ = o; p.total = C; gx = slices; gy = 8; break;
            }
            dispatch(c, stage_pipe[stage], &p, sizeof p, gx, gy);
        }
        stage_end(c);
    }
}

// Attention or DeltaNet, then the FFN up to routing. Ends with ids in the route buffer.
static void record_layer_a(VkCommandBuffer c, int il) {
    const layer *l = &M.layers[il];
    const int D = M.n_embd;
    rmsnorm(c, A.cur, 0, 0, l->attn_norm.addr, A.norm, D, M.eps);
    stage_end(c);
    if (l->recurrent) {
        const int ch = l->qkv.n_out;
        mv(c, T_Q8_0, l->qkv.addr, 0, A.norm, 0, A.qkv, 0, D, ch, 1);
        mv(c, T_Q8_0, l->gate_z.addr, 0, A.norm, 0, A.z, 0, D, l->gate_z.n_out, 1);
        mv(c, T_F32, l->alpha.addr, 0, A.norm, 0, A.ab, 0, D, l->alpha.n_out, 1);
        mv(c, T_F32, l->beta.addr, 0, A.norm, 0, A.ab + 128, 0, D, l->beta.n_out, 1);
        stage_end(c);
        touch(c, A.qkv, A.conv, ch);               // stand-in: conv, silu, L2 norm of q and k
        touch(c, A.ab, A.ab, 64);                   // stand-in: gamma and beta
        stage_end(c);
        int ri = 0;
        for (int i = 0; i < il; i++) ri += M.layers[i].recurrent;
        const size_t state = (size_t)M.ssm_vheads * (size_t)M.ssm_state * (size_t)M.ssm_state * 4;
        gdn_push g = {A.states + (size_t)ri * state, A.conv, A.gamma, A.gamma + 128, A.gdn_out, (uint32_t)M.ssm_groups};
        dispatch(c, P_GDN, &g, sizeof g, (uint32_t)M.ssm_vheads, (uint32_t)(M.ssm_state / 16));
        stage_end(c);
        touch(c, A.gdn_out, A.gated, M.ssm_inner); // stand-in: gated norm
        stage_end(c);
        mv(c, T_Q8_0, l->ssm_out.addr, 0, A.gated, 0, A.attn, 0, l->ssm_out.n_in, D, 1);
    } else {
        mv(c, T_Q8_0, l->wq.addr, 0, A.norm, 0, A.qfull, 0, D, l->wq.n_out, 1);
        mv(c, T_Q8_0, l->wk.addr, 0, A.norm, 0, A.z, 0, D, l->wk.n_out, 1);
        mv(c, T_Q8_0, l->wv.addr, 0, A.norm, 0, A.z + 4096, 0, D, l->wv.n_out, 1);
        stage_end(c);
        touch(c, A.qfull, A.qfull, l->wq.n_out);   // stand-in: q and k norms, RoPE, KV store
        stage_end(c);
        record_scan(c, l->attn_index);
        touch(c, A.qfull, A.gated, l->wo.n_in);    // stand-in: sigmoid gate on the scan output
        stage_end(c);
        mv(c, T_Q8_0, l->wo.addr, 0, A.gated, 0, A.attn, 0, l->wo.n_in, D, 1);
    }
    stage_end(c);
    rmsnorm(c, A.attn, A.cur, A.sum, l->post_norm.addr, A.post, D, M.eps);
    stage_end(c);
    const int F = M.n_ff;
    mv(c, T_F32, l->router.addr, 0, A.post, 0, A.logits_r, 0, D, M.n_expert, 1);
    mv(c, T_Q8_0, l->gate_sh.addr, 0, A.post, 0, A.gate + 8 * (size_t)F * 4, 0, D, l->gate_sh.n_out, 1);
    mv(c, T_Q8_0, l->up_sh.addr, 0, A.post, 0, A.up + 8 * (size_t)F * 4, 0, D, l->up_sh.n_out, 1);
    mv(c, T_F32, l->shared_gate_inp.addr, 0, A.post, 0, A.sh_g, 0, D, 1, 1);
    stage_end(c);
    route_push rp = {A.logits_r, A.route + (size_t)il * 64, (uint32_t)M.n_expert};
    dispatch(c, P_ROUTE, &rp, sizeof rp, 1, 1);
}

// Experts from the slots in this layer's table, the shared expert, and the residual.
static void record_layer_b(VkCommandBuffer c, int il) {
    const layer *l = &M.layers[il];
    const int D = M.n_embd, F = M.n_ff;
    const uint64_t t = A.tables + (size_t)il * 24 * 8;
    mv(c, l->type_gate, 0, t, A.post, 0, A.gate, (uint32_t)F, D, F, N_ROUTED);
    mv(c, l->type_up, 0, t + 64, A.post, 0, A.up, (uint32_t)F, D, F, N_ROUTED);
    stage_end(c);
    act_push ap = {A.gate, A.up, A.h, (uint32_t)F};
    dispatch(c, P_ACT, &ap, sizeof ap, (uint32_t)((F + 63) / 64), N_ROUTED + 1);
    stage_end(c);
    mv(c, l->type_down, 0, t + 128, A.h, (uint32_t)F, A.down, (uint32_t)D, F, D, N_ROUTED);
    mv(c, T_Q8_0, l->down_sh.addr, 0, A.h + 8 * (size_t)F * 4, 0, A.sh_down, 0, l->down_sh.n_in, D, 1);
    stage_end(c);
    combine_push cp = {A.down, A.route + (size_t)il * 64, A.sh_down, A.sh_g, A.sum, A.cur, (uint32_t)D};
    dispatch(c, P_COMBINE, &cp, sizeof cp, (uint32_t)((D + 63) / 64), 1);
    stage_end(c);
}

static void record_head(VkCommandBuffer c) {
    rmsnorm(c, A.cur, 0, 0, M.output_norm.addr, A.hfinal, M.n_embd, M.eps);
    stage_end(c);
    mv(c, M.output.t->type, M.output.addr, 0, A.hfinal, 0, A.logits, 0, M.n_embd, M.n_vocab, 1);
    stage_end(c);
    touch(c, A.logits, A.logits, M.n_vocab);     // stand-in: argmax or the sampler's read
}

static void to_host(VkCommandBuffer c) {
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

static void from_host(VkCommandBuffer c) {
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

static VkCommandBuffer whole_token;              // mode none
static VkCommandBuffer part_a[MAX_LAYERS], part_b[MAX_LAYERS], head;
static int token_dispatches, token_barriers;

static void record_token(void) {
    n_dispatches = n_barriers = 0;
    whole_token = cmd_new();
    from_host(whole_token);
    for (int il = 0; il < M.n_layer; il++) {
        record_layer_a(whole_token, il);
        stage_end(whole_token);
        record_layer_b(whole_token, il);
    }
    record_head(whole_token);
    to_host(whole_token);
    VK(vkEndCommandBuffer(whole_token));
    token_dispatches = n_dispatches;
    token_barriers = n_barriers;
    for (int il = 0; il < M.n_layer; il++) {
        part_a[il] = cmd_new();
        if (il == 0) from_host(part_a[il]);
        record_layer_a(part_a[il], il);
        to_host(part_a[il]);
        VK(vkEndCommandBuffer(part_a[il]));
        part_b[il] = cmd_new();
        from_host(part_b[il]);
        record_layer_b(part_b[il], il);
        VK(vkEndCommandBuffer(part_b[il]));
    }
    head = cmd_new();
    record_head(head);
    to_host(head);
    VK(vkEndCommandBuffer(head));
    printf("TOKEN dispatches=%d barriers=%d attention_cells=%d\n", token_dispatches, token_barriers, scan_cells);
}

//
// Which experts a token uses: the engine's real ids, mapped into the loaded slots
//

static int per_layer_slots;

// The `slots` most used experts of each layer in the dump go in the cache. Ids outside it
// are mapped onto it, so a token still reads 8 distinct experts per layer.
static void cache_fill_from_dump(int slots) {
    cache_create(slots);
    per_layer_slots = slots;
    const double t0 = now_sec();
    for (int il = 0; il < M.n_layer; il++) {
        int count[256] = {0};
        for (int t = 0; t < gen_tokens; t++)
            for (int i = 0; i < N_ROUTED; i++) count[gen_ids[((size_t)t * (size_t)M.n_layer + (size_t)il) * N_ROUTED + (size_t)i]]++;
        for (int s = 0; s < slots; s++) {
            int best = 0;
            for (int e = 1; e < M.n_expert; e++) if (count[e] > count[best]) best = e;
            cache_put(il, best, s);
            count[best] = -1;
        }
    }
    printf("CACHE %d slots per layer, %.2f GiB, filled with O_DIRECT in %.1f s\n", slots, (double)cache_mem.bytes / (1 << 30), now_sec() - t0);
}

static void token_experts(int t, int il, int out[N_ROUTED]) {
    const int *ids = gen_ids + ((size_t)(t % gen_tokens) * (size_t)M.n_layer + (size_t)il) * N_ROUTED;
    int used[257] = {0};
    for (int i = 0; i < N_ROUTED; i++) {
        int s = slot_of[il][ids[i]];
        if (s < 0 || s >= per_layer_slots) s = (ids[i] * 7 + i) % per_layer_slots;
        while (used[s]) s = (s + 1) % per_layer_slots;
        used[s] = 1;
        out[i] = s;
    }
}

static void write_table(int il, const int slot_ids[N_ROUTED]) {
    uint64_t *t = table_host(il);
    for (int i = 0; i < N_ROUTED; i++) {
        uint64_t a[3];
        expert_addrs(il, expert_in[il][slot_ids[i]], slot_ids[i], a);
        t[i] = a[0];
        t[8 + i] = a[1];
        t[16 + i] = a[2];
    }
}

// The miss path: one expert read from NVMe into the layer's spare slot, used in place of
// the first of the layer's 8. Each miss reads a different expert, so no cache helps.
static int miss_counter;

static void take_miss(int il, int slot_ids[N_ROUTED]) {
    const int spare = per_layer_slots;
    const int e = (miss_counter++ * 37 + il) % M.n_expert;
    load_expert(il, e, spare);
    expert_in[il][spare] = (int16_t)e;
    slot_ids[0] = spare;
}

//
// Running tokens
//

enum { MODE_NONE, MODE_HANDOFF, MODE_MISS };

static uint64_t timeline;

static void reset_state(void) {
    const size_t states = (size_t)M.n_layer * (size_t)M.ssm_vheads * (size_t)M.ssm_state * (size_t)M.ssm_state * 4;
    memset(host_f(A.states), 0, states);
}

static double run_token(int t, int mode, int miss_every, int *misses) {
    // Input: the engine's hidden state, standing in for the token embedding.
    memcpy(host_f(A.cur), gen_h + (size_t)(t % gen_tokens) * (size_t)M.n_layer * (size_t)M.n_embd, (size_t)M.n_embd * 4);
    const double t0 = now_sec();
    if (mode == MODE_NONE) {
        for (int il = 0; il < M.n_layer; il++) {
            int s[N_ROUTED];
            token_experts(t, il, s);
            write_table(il, s);
        }
        submit_wait(whole_token);
        return now_sec() - t0;
    }
    const uint64_t base = timeline;
    VkSubmitInfo si[2 * MAX_LAYERS + 1];
    VkTimelineSemaphoreSubmitInfo ti[2 * MAX_LAYERS + 1];
    uint64_t sig[MAX_LAYERS], wait[MAX_LAYERS];
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    int n = 0;
    for (int il = 0; il < M.n_layer; il++) {
        sig[il] = wait[il] = base + (uint64_t)il + 1;
        ti[n] = (VkTimelineSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &sig[il]};
        si[n] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti[n], .commandBufferCount = 1, .pCommandBuffers = &part_a[il],
                               .signalSemaphoreCount = 1, .pSignalSemaphores = &vk.gpu_sem};
        n++;
        ti[n] = (VkTimelineSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &wait[il]};
        si[n] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti[n], .waitSemaphoreCount = 1, .pWaitSemaphores = &vk.host_sem,
                               .pWaitDstStageMask = &stage, .commandBufferCount = 1, .pCommandBuffers = &part_b[il]};
        n++;
    }
    si[n++] = (VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &head};
    VK(vkQueueSubmit(vk.queue, (uint32_t)n, si, vk.fence));
    for (int il = 0; il < M.n_layer; il++) {
        // Wait for the layer's routing, read it, find its experts, then let the GPU go on.
        VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &vk.gpu_sem, .pValues = &sig[il]};
        VK(vkWaitSemaphores(vk.dev, &wi, UINT64_MAX));
        volatile uint32_t *ids = route_host(il);
        uint32_t seen = 0;
        for (int i = 0; i < N_ROUTED; i++) seen |= ids[i];
        if (seen > 255) die("layer %d: routing returned an id past 255", il);
        int s[N_ROUTED];
        token_experts(t, il, s);
        if (mode == MODE_MISS && miss_every > 0 && (t * M.n_layer + il) % miss_every == 0) {
            take_miss(il, s);
            (*misses)++;
        }
        write_table(il, s);
        VkSemaphoreSignalInfo sg = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = vk.host_sem, .value = wait[il]};
        VK(vkSignalSemaphore(vk.dev, &sg));
    }
    VK(vkWaitForFences(vk.dev, 1, &vk.fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(vk.dev, 1, &vk.fence));
    timeline = base + (uint64_t)M.n_layer;
    return now_sec() - t0;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int bench(int mode, double seconds, int miss_every, double report_sec) {
    size_t cap = 1 << 16, n = 0, tick_from = 0;
    double *ms = xmalloc(cap * sizeof *ms);
    int misses = 0;
    for (int t = 0; t < 3; t++) run_token(t, mode, miss_every, &misses); // warm-up
    misses = 0;
    const double t_start = now_sec();
    double t_tick = t_start;
    for (int t = 0; now_sec() - t_start < seconds && n < cap; t++) {
        ms[n++] = run_token(t, mode, miss_every, &misses) * 1000.0;
        if (report_sec > 0 && now_sec() - t_tick >= report_sec) {
            double *tmp = xmalloc((n - tick_from) * sizeof *tmp);
            memcpy(tmp, ms + tick_from, (n - tick_from) * sizeof *tmp);
            qsort(tmp, n - tick_from, sizeof *tmp, cmp_double);
            printf("TICK elapsed=%.1f tokens=%zu median_ms=%.3f\n", now_sec() - t_start, n - tick_from, tmp[(n - tick_from) / 2]);
            fflush(stdout);
            free(tmp);
            tick_from = n;
            t_tick = now_sec();
        }
    }
    qsort(ms, n, sizeof *ms, cmp_double);
    static const char *const names[] = {"none", "handoff", "miss"};
    printf("RESULT mode=%s cells=%d tokens=%zu median_ms_per_token=%.3f min=%.3f max=%.3f tok_s=%.3f misses_per_token=%.3f\n", names[mode], scan_cells, n, ms[n / 2],
           ms[0], ms[n - 1], 1000.0 / ms[n / 2], (double)misses / (double)n);
    return 0;
}

// The handoff only changes when the GPU proceeds, so one token must give identical bits.
static int verify_handoff(void) {
    int misses = 0;
    float *ref = xmalloc((size_t)M.n_vocab * 4);
    reset_state();
    run_token(0, MODE_NONE, 0, &misses);
    memcpy(ref, host_f(A.logits), (size_t)M.n_vocab * 4);
    reset_state();
    run_token(0, MODE_HANDOFF, 0, &misses);
    const int same = !memcmp(ref, host_f(A.logits), (size_t)M.n_vocab * 4);
    int finite = 1;
    for (int i = 0; i < M.n_vocab; i++) finite &= isfinite(ref[i]) != 0;
    printf("HANDOFF logits identical=%d finite=%d %s\n", same, finite, same && finite ? "ok" : "MISMATCH");
    return same && finite;
}

// One layer, real input and real experts: GPU routing and experts against the CPU path.
static int verify_moe(int il) {
    const int D = M.n_embd;
    const layer *l = &M.layers[il];
    const float *h = gen_h + (size_t)il * (size_t)D; // token 0 of the dump, after layer il
    float *x = host_f(A.post);
    rms_norm_cpu(D, x, h, l->post_norm.host);

    int ids[N_ROUTED];
    float w[N_ROUTED], *ref = xmalloc((size_t)D * 4);
    cache_create(N_ROUTED);
    // CPU routing first, only to know which experts to read into the slots.
    {
        float logits[256], probs[256];
        for (int e = 0; e < M.n_expert; e++) logits[e] = vec_dot(D, (const float *)l->router.host + (size_t)e * (size_t)D, x);
        vec_softmax(M.n_expert, probs, logits);
        int found = 0;
        for (int e = 0; e < M.n_expert; e++) {
            if (found == N_ROUTED && !(probs[e] > probs[ids[N_ROUTED - 1]])) continue;
            int j = found < N_ROUTED ? found++ : N_ROUTED - 1;
            for (; j > 0 && probs[e] > probs[ids[j - 1]]; j--) ids[j] = ids[j - 1];
            ids[j] = e;
        }
    }
    for (int i = 0; i < N_ROUTED; i++) cache_put(il, ids[i], i);
    moe_cpu(il, x, ids, w, ref);

    // GPU: routing, then the host fills the table from the GPU's own ids, then experts.
    VkCommandBuffer c = cmd_new();
    from_host(c);
    const int F = M.n_ff;
    mv(c, T_F32, l->router.addr, 0, A.post, 0, A.logits_r, 0, D, M.n_expert, 1);
    mv(c, T_Q8_0, l->gate_sh.addr, 0, A.post, 0, A.gate + 8 * (size_t)F * 4, 0, D, l->gate_sh.n_out, 1);
    mv(c, T_Q8_0, l->up_sh.addr, 0, A.post, 0, A.up + 8 * (size_t)F * 4, 0, D, l->up_sh.n_out, 1);
    mv(c, T_F32, l->shared_gate_inp.addr, 0, A.post, 0, A.sh_g, 0, D, 1, 1);
    stage_end(c);
    route_push rp = {A.logits_r, A.route + (size_t)il * 64, (uint32_t)M.n_expert};
    dispatch(c, P_ROUTE, &rp, sizeof rp, 1, 1);
    to_host(c);
    VK(vkEndCommandBuffer(c));
    submit_wait(c);
    const uint32_t *gids = route_host(il);
    const float *gw = (const float *)(route_host(il) + 8);
    int same_ids = 1;
    double max_w = 0;
    for (int i = 0; i < N_ROUTED; i++) {
        same_ids &= gids[i] == (uint32_t)ids[i];
        if (fabs(gw[i] - w[i]) > max_w) max_w = fabs(gw[i] - w[i]);
    }
    printf("ROUTE layer=%d gpu_ids=", il);
    for (int i = 0; i < N_ROUTED; i++) printf("%u%s", gids[i], i < 7 ? "," : "");
    printf(" cpu_ids=");
    for (int i = 0; i < N_ROUTED; i++) printf("%d%s", ids[i], i < 7 ? "," : "");
    printf(" same=%d max_weight_diff=%.3e\n", same_ids, max_w);
    if (!same_ids) return 0;
    int s[N_ROUTED];
    for (int i = 0; i < N_ROUTED; i++) s[i] = slot_of[il][gids[i]];
    write_table(il, s);
    float *sum = host_f(A.sum);
    memset(sum, 0, (size_t)D * 4); // no residual: compare the FFN output alone
    c = cmd_new();
    from_host(c);
    record_layer_b(c, il);
    to_host(c);
    VK(vkEndCommandBuffer(c));
    submit_wait(c);
    diff d = {0};
    diff_add(&d, host_f(A.cur), ref, D);
    // The CPU quantizes its inputs to 8 bits and the GPU does not, so this is looser than
    // the kernel checks. It is a sanity bound, not the reference test.
    return diff_report("moe layer output, gpu f32 inputs against cpu q8 inputs", &d, 3e-2);
}

// Each kernel kind alone, repeated, for its time and bandwidth. Uses layer 0's tensors and
// the cache slots of cache_fill_from_dump.
typedef void (*rec_fn)(VkCommandBuffer c, int i);
static void prof_one(const char *what, rec_fn fn, double bytes) {
    const int reps = 40;
    VkCommandBuffer c = cmd_new();
    for (int i = 0; i < reps; i++) {
        fn(c, i);
        stage_end(c);
    }
    VK(vkEndCommandBuffer(c));
    submit_wait(c);
    double best = 1e9;
    for (int k = 0; k < 5; k++) {
        const double t0 = now_sec();
        submit_wait(c);
        const double t = (now_sec() - t0) / reps;
        if (t < best) best = t;
    }
    printf("PROFILE %-34s %8.3f ms %7.1f GB/s\n", what, best * 1e3, bytes / best / 1e9);
}
static int prof_layer;
static void r_qkv(VkCommandBuffer c, int i) { (void)i; const layer *l = &M.layers[0]; mv(c, T_Q8_0, l->qkv.addr, 0, A.norm, 0, A.qkv, 0, M.n_embd, l->qkv.n_out, 1); }
static void r_ssm_out(VkCommandBuffer c, int i) { (void)i; const layer *l = &M.layers[0]; mv(c, T_Q8_0, l->ssm_out.addr, 0, A.gated, 0, A.attn, 0, l->ssm_out.n_in, M.n_embd, 1); }
static void r_router(VkCommandBuffer c, int i) { (void)i; const layer *l = &M.layers[0]; mv(c, T_F32, l->router.addr, 0, A.post, 0, A.logits_r, 0, M.n_embd, M.n_expert, 1); }
static void r_gate_up(VkCommandBuffer c, int i) {
    const int il = (prof_layer + i) % M.n_layer;
    const layer *l = &M.layers[il];
    const uint64_t t = A.tables + (size_t)il * 24 * 8;
    mv(c, l->type_gate, 0, t, A.post, 0, A.gate, (uint32_t)M.n_ff, M.n_embd, M.n_ff, N_ROUTED);
    mv(c, l->type_up, 0, t + 64, A.post, 0, A.up, (uint32_t)M.n_ff, M.n_embd, M.n_ff, N_ROUTED);
}
static void r_down(VkCommandBuffer c, int i) {
    const int il = (prof_layer + i) % M.n_layer;
    const layer *l = &M.layers[il];
    const uint64_t t = A.tables + (size_t)il * 24 * 8;
    mv(c, l->type_down, 0, t + 128, A.h, (uint32_t)M.n_ff, A.down, (uint32_t)M.n_embd, M.n_ff, M.n_embd, N_ROUTED);
}
static void r_lm(VkCommandBuffer c, int i) { (void)i; mv(c, M.output.t->type, M.output.addr, 0, A.hfinal, 0, A.logits, 0, M.n_embd, M.n_vocab, 1); }
static void r_gdn(VkCommandBuffer c, int i) {
    const size_t state = (size_t)M.ssm_vheads * (size_t)M.ssm_state * (size_t)M.ssm_state * 4;
    gdn_push g = {A.states + (size_t)(i % 30) * state, A.conv, A.gamma, A.gamma + 128, A.gdn_out, (uint32_t)M.ssm_groups};
    dispatch(c, P_GDN, &g, sizeof g, (uint32_t)M.ssm_vheads, (uint32_t)(M.ssm_state / 16));
}
static void r_scan(VkCommandBuffer c, int i) { record_scan(c, i % M.n_attn); }
static void r_touch(VkCommandBuffer c, int i) { (void)i; touch(c, A.qkv, A.conv, 8192); }
static void r_rms(VkCommandBuffer c, int i) { (void)i; rmsnorm(c, A.cur, 0, 0, M.layers[0].attn_norm.addr, A.norm, M.n_embd, M.eps); }

static void profile(void) {
    for (int il = 0; il < M.n_layer; il++) {
        int s[N_ROUTED];
        token_experts(0, il, s);
        write_table(il, s);
    }
    const layer *l = &M.layers[0];
    prof_one("q8_0 attn_qkv 2048x8192", r_qkv, (double)l->qkv.t->size);
    prof_one("q8_0 ssm_out 4096x2048", r_ssm_out, (double)l->ssm_out.t->size);
    prof_one("f32 router 2048x256", r_router, (double)l->router.t->size);
    prof_one("8 experts gate+up (iq3_s)", r_gate_up, 2.0 * N_ROUTED * (double)l->gate_bytes);
    prof_one("8 experts down (iq4_xs)", r_down, N_ROUTED * (double)l->down_bytes);
    prof_one("q6_k lm head", r_lm, (double)M.output.t->size);
    prof_one("gdn update", r_gdn, 2.0 * 32 * 128 * 128 * 4);
    char what[64];
    snprintf(what, sizeof what, "attention scan, %d cells", scan_cells);
    prof_one(what, r_scan, (double)M.n_head_kv * scan_cells * M.head_dim * 2 * 2);
    prof_one("touch 8192 (dispatch floor)", r_touch, 8192.0 * 8);
    prof_one("rmsnorm 2048", r_rms, 2048.0 * 12);
}

int main(int argc, char **argv) {
    const char *model = NULL, *spv_dir = "tools/igpu", *dumps = "build/igpu/gen", *mode = NULL;
    int vk_kernels = 0, vk_gdn = 0, vk_moe = 0, vk_handoff = 0, prof = 0, cells = 8192, layer_i = 0, slots = 24, miss_every = 40, tokens = 64;
    double seconds = 20, report = 0;
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (die("%s needs a value", s), (char *)NULL))
        if (!strcmp(s, "--model")) model = VAL();
        else if (!strcmp(s, "--spv")) spv_dir = VAL();
        else if (!strcmp(s, "--dumps")) dumps = VAL();
        else if (!strcmp(s, "--verify-kernels")) vk_kernels = 1;
        else if (!strcmp(s, "--verify-gdn")) vk_gdn = 1;
        else if (!strcmp(s, "--verify-moe")) vk_moe = 1;
        else if (!strcmp(s, "--verify-handoff")) vk_handoff = 1;
        else if (!strcmp(s, "--profile")) prof = 1;
        else if (!strcmp(s, "--bench")) mode = VAL();
        else if (!strcmp(s, "--cells")) cells = atoi(VAL());
        else if (!strcmp(s, "--layer")) layer_i = atoi(VAL());
        else if (!strcmp(s, "--slots")) slots = atoi(VAL());
        else if (!strcmp(s, "--miss-every")) miss_every = atoi(VAL());
        else if (!strcmp(s, "--tokens")) tokens = atoi(VAL());
        else if (!strcmp(s, "--seconds")) seconds = atof(VAL());
        else if (!strcmp(s, "--report-sec")) report = atof(VAL());
        else die("unknown option %s: see the top of tools/igpu_gpu.c", s);
    }
    if (!model) die("--model is required");
    if (!(vk_kernels || vk_gdn || vk_moe || vk_handoff || mode || prof)) die("nothing to do: see the top of tools/igpu_gpu.c");
    const int rc = vk_open();
    if (rc) return rc;
    vk_pipelines(spv_dir);
    io_pool = pool_create(3);
    model_open(model);
    acts_create();
    int ok = 1;
    if (vk_kernels) ok &= verify_kernels();
    if (vk_gdn) ok &= verify_gdn();
    if (vk_moe) {
        load_dumps(dumps, 1);
        ok &= verify_moe(layer_i);
    }
    if (vk_handoff || mode || prof) {
        load_dumps(dumps, tokens);
        cache_fill_from_dump(slots);
        scan_create(cells);
        record_token();
        if (vk_handoff) ok &= verify_handoff();
        if (prof) profile();
        if (mode) {
            const int m = !strcmp(mode, "none") ? MODE_NONE : !strcmp(mode, "handoff") ? MODE_HANDOFF : !strcmp(mode, "miss") ? MODE_MISS : -1;
            if (m < 0) die("--bench: none, handoff or miss");
            bench(m, seconds, miss_every, report);
        }
    }
    return ok ? 0 : 1;
}
