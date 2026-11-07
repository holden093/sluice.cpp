// Phase 9 trial: the attention KV scan on the integrated GPU, standalone. It reads the KV and
// the queries exported by `engine --dump-kv --dump-attn`, runs the scan on the GPU and on the
// CPU (same kernels and chunking as src/model.c), and compares both with the engine's results
// or measures their speed. The engine does not link this. See docs/results.md, Phase 9.
//
//   igpu_attn --synthetic                                       self-check on random data
//   igpu_attn --verify --kv F --rec F [--mem M]                 compare GPU, CPU and engine
//   igpu_attn --bench gpu|cpu --kv F --rec F --cells N --seconds S [--batch T] [--gap-us U]
//
// --mem: import (host pointer, default), cached or wc (Vulkan allocation, mapped).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "pool.h"
#include "quant.h"
#include "util.h"

#define SCAN_CELLS_PER_TASK 1024 // as in src/model.c
#define MIX_DIMS_PER_TASK 32
#define GROUP 8                  // query heads per KV head
#define REDUCE_CELLS 256
#define MAX_SUBMIT_SCANS 64

//
// Exported data
//

typedef struct {
    int layer, n, pos0;
    const float *q, *a; // [n][heads][dim]
} record;

typedef struct {
    int n_past, dim, heads, kv_heads, layers;
    int cap;            // cells per head in the KV buffer
    size_t layer_elems; // F16 elements per layer
    uint16_t *kv;
    record *rec;
    int n_rec;
    int *layer_ids;     // ascending ids of the attention layers, from the records
} data;

static uint16_t *d_key(const data *d, int l, int kh) {
    return d->kv + (size_t)l * d->layer_elems + (size_t)kh * (size_t)d->cap * (size_t)d->dim;
}

static uint16_t *d_value(const data *d, int l, int kh, int slice) {
    const size_t slices = (size_t)d->dim / MIX_DIMS_PER_TASK;
    return d->kv + (size_t)l * d->layer_elems + (size_t)d->kv_heads * (size_t)d->cap * (size_t)d->dim +
           ((size_t)kh * slices + (size_t)slice) * (size_t)d->cap * MIX_DIMS_PER_TASK;
}

static void read_all(FILE *f, void *p, size_t bytes, const char *path) {
    if (fread(p, 1, bytes, f) != bytes) die("%s: short read", path);
}

// KV cells past the exported ones repeat them, as model_bench_fill_context does.
static void load_kv_cells(data *d, FILE *f, const char *path) {
    const int D = d->dim, slices = D / MIX_DIMS_PER_TASK, cap = d->cap;
    const int n = d->n_past < cap ? d->n_past : cap;
    const long skip = d->n_past - n;
    for (int l = 0; l < d->layers; l++) {
        for (int kh = 0; kh < d->kv_heads; kh++) {
            uint16_t *k = d_key(d, l, kh);
            read_all(f, k, (size_t)n * (size_t)D * 2, path);
            fseek(f, skip * D * 2, SEEK_CUR);
            for (int r = n; r < cap; r++) memcpy(k + (size_t)r * (size_t)D, k + (size_t)(r % n) * (size_t)D, (size_t)D * 2);
        }
        for (int kh = 0; kh < d->kv_heads; kh++) {
            for (int sl = 0; sl < slices; sl++) {
                uint16_t *v = d_value(d, l, kh, sl);
                read_all(f, v, (size_t)n * MIX_DIMS_PER_TASK * 2, path);
                fseek(f, skip * MIX_DIMS_PER_TASK * 2, SEEK_CUR);
                for (int r = n; r < cap; r++) memcpy(v + (size_t)r * MIX_DIMS_PER_TASK, v + (size_t)(r % n) * MIX_DIMS_PER_TASK, MIX_DIMS_PER_TASK * 2);
            }
        }
    }
}

static void load_records(data *d, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    const size_t size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = xaligned(size);
    read_all(f, buf, size, path);
    fclose(f);
    int cap = 0;
    d->layer_ids = xmalloc((size_t)d->layers * sizeof(int));
    int seen = 0;
    for (size_t at = 0; at < size;) {
        const int *h = (const int *)(buf + at);
        const size_t floats = (size_t)h[1] * (size_t)d->heads * (size_t)d->dim;
        if (d->n_rec == cap) {
            cap = cap ? cap * 2 : 256;
            d->rec = realloc(d->rec, (size_t)cap * sizeof(record));
            if (!d->rec) die("out of memory");
        }
        const float *body = (const float *)(buf + at + 12);
        d->rec[d->n_rec++] = (record){h[0], h[1], h[2], body, body + floats};
        int known = 0;
        for (int i = 0; i < seen; i++) known |= d->layer_ids[i] == h[0];
        if (!known) {
            if (seen == d->layers) die("%s: more attention layers than the KV has", path);
            d->layer_ids[seen++] = h[0];
        }
        at += 12 + floats * 8;
    }
    if (seen != d->layers) die("%s: %d attention layers, the KV has %d", path, seen, d->layers);
}

static int layer_index(const data *d, int id) {
    for (int i = 0; i < d->layers; i++) if (d->layer_ids[i] == id) return i;
    die("unknown layer %d", id);
    return -1;
}

//
// CPU scan: the same steps and chunking as attn_scan_parallel in src/model.c
//

typedef struct {
    const uint16_t *K, *V[16];
    int dim, n_kv, cap;
    const float *q;
    float *o, *s;
    float (*cmax)[8];
    double (*csum)[8];
    float max[8], isum[8];
} cpu_scan;

static void cpu_scan_cells(cpu_scan *c, int task) {
    const int D = c->dim;
    const float scale = 1.0f / sqrtf((float)D);
    const int r0 = task * SCAN_CELLS_PER_TASK;
    const int r1 = r0 + SCAN_CELLS_PER_TASK < c->n_kv ? r0 + SCAN_CELLS_PER_TASK : c->n_kv;
    float mx[8];
    for (int j = 0; j < 8; j++) mx[j] = -INFINITY;
    for (int r = r0; r < r1; r++) {
        float *s = c->s + (size_t)r * 8;
        dot_f16_f32_x8(D, c->K + (size_t)r * (size_t)D, c->q, D, s);
        for (int j = 0; j < 8; j++) {
            s[j] *= scale;
            if (s[j] > mx[j]) mx[j] = s[j];
        }
    }
    memcpy(c->cmax[task], mx, sizeof mx);
}

static void cpu_softmax(cpu_scan *c, int task) {
    const int r0 = task * SCAN_CELLS_PER_TASK;
    const int r1 = r0 + SCAN_CELLS_PER_TASK < c->n_kv ? r0 + SCAN_CELLS_PER_TASK : c->n_kv;
    memset(c->csum[task], 0, sizeof c->csum[task]);
    softmax_cells_x8(r1 - r0, c->s + (size_t)r0 * 8, c->max, c->csum[task]);
}

static void cpu_mix(cpu_scan *c, int slice) {
    const int D = c->dim;
    for (int r = 0; r < c->n_kv; r++) {
        float a[8];
        for (int j = 0; j < 8; j++) a[j] = c->s[(size_t)r * 8 + (size_t)j] * c->isum[j];
        mad_f16_x8(MIX_DIMS_PER_TASK, c->o + slice * MIX_DIMS_PER_TASK, D, c->V[slice] + (size_t)r * MIX_DIMS_PER_TASK, a);
    }
}

static void cpu_scan_task(void *arg, int t, int th) { (void)th; cpu_scan_cells(arg, t); }
static void cpu_softmax_task(void *arg, int t, int th) { (void)th; cpu_softmax(arg, t); }
static void cpu_mix_task(void *arg, int t, int th) { (void)th; cpu_mix(arg, t); }

static void cpu_reduce_max(cpu_scan *c, int chunks) {
    for (int j = 0; j < 8; j++) {
        float m = -INFINITY;
        for (int i = 0; i < chunks; i++) if (c->cmax[i][j] > m) m = c->cmax[i][j];
        c->max[j] = m;
    }
}

static void cpu_reduce_sum(cpu_scan *c, int chunks) {
    for (int j = 0; j < 8; j++) {
        double sum = 0;
        for (int i = 0; i < chunks; i++) sum += c->csum[i][j];
        c->isum[j] = (float)(1.0 / sum);
    }
}

static void cpu_fill(const data *d, cpu_scan *c, int layer, int kh, int n_kv, const float *q, float *o, float *s, void *cmax, void *csum) {
    *c = (cpu_scan){.K = d_key(d, layer, kh), .dim = d->dim, .n_kv = n_kv, .cap = d->cap, .q = q, .o = o, .s = s, .cmax = cmax, .csum = csum};
    for (int sl = 0; sl < d->dim / MIX_DIMS_PER_TASK; sl++) c->V[sl] = d_value(d, layer, kh, sl);
    memset(o, 0, (size_t)GROUP * (size_t)d->dim * 4);
}

static void cpu_run_parallel(pool *p, cpu_scan *c) {
    const int chunks = (c->n_kv + SCAN_CELLS_PER_TASK - 1) / SCAN_CELLS_PER_TASK;
    pool_run(p, cpu_scan_task, c, chunks);
    cpu_reduce_max(c, chunks);
    pool_run(p, cpu_softmax_task, c, chunks);
    cpu_reduce_sum(c, chunks);
    pool_run(p, cpu_mix_task, c, c->dim / MIX_DIMS_PER_TASK);
}

// As attn_token_task: one scan per thread, when there are enough to keep them all busy.
typedef struct {
    const data *d;
    int layer, n_tokens, n_kv;
    const float *q;
    float *o, **s;
    void **cmax, **csum;
} cpu_batch;

static void cpu_batch_task(void *arg, int task, int thread) {
    cpu_batch *b = arg;
    const data *d = b->d;
    const int t = task / d->kv_heads, kh = task % d->kv_heads;
    const size_t at = ((size_t)t * (size_t)d->heads + (size_t)(kh * GROUP)) * (size_t)d->dim;
    cpu_scan c;
    cpu_fill(d, &c, b->layer, kh, b->n_kv, b->q + at, b->o + at, b->s[thread], b->cmax[thread], b->csum[thread]);
    const int chunks = (c.n_kv + SCAN_CELLS_PER_TASK - 1) / SCAN_CELLS_PER_TASK;
    for (int i = 0; i < chunks; i++) cpu_scan_cells(&c, i);
    cpu_reduce_max(&c, chunks);
    for (int i = 0; i < chunks; i++) cpu_softmax(&c, i);
    cpu_reduce_sum(&c, chunks);
    for (int i = 0; i < d->dim / MIX_DIMS_PER_TASK; i++) cpu_mix(&c, i);
}

//
// Vulkan
//

#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) die("%s failed: %d", #call, (int)r_); } while (0)

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *host;
    size_t bytes;
} gpu_buffer;

enum { P_SCORE, P_REDUCE, P_SOFTMAX, P_MIX, P_MIX_SUM, N_PIPES };
static const char *const pipe_names[N_PIPES] = {"score", "reduce", "softmax", "mix", "mix_sum"};

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkPipelineLayout layout;
    VkPipeline pipes[N_PIPES];
    VkDescriptorPool desc_pool;
    VkDescriptorSet set;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem;
    int mode; // 0 import, 1 cached, 2 write-combined
} gpu;

typedef struct {
    uint32_t kv, q, s, in_, out_, top, n_kv, dim, scale, count, n_ctx, op, total, stride;
} push;

// Returns 77, the skip code for ctest, when this machine has no integrated GPU.
static int gpu_open(gpu *g, int mode) {
    memset(g, 0, sizeof *g);
    g->mode = mode;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK(vkCreateInstance(&ici, NULL, &g->instance));
    uint32_t n = 0;
    VK(vkEnumeratePhysicalDevices(g->instance, &n, NULL));
    VkPhysicalDevice devs[16];
    if (n > 16) n = 16;
    VK(vkEnumeratePhysicalDevices(g->instance, &n, devs));
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        // llvmpipe is listed too, and would silently measure the CPU.
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            g->phys = devs[i];
            printf("DEVICE name=\"%s\" type=integrated driver=%u.%u.%u\n", pr.deviceName, VK_VERSION_MAJOR(pr.driverVersion), VK_VERSION_MINOR(pr.driverVersion), VK_VERSION_PATCH(pr.driverVersion));
            break;
        }
    }
    if (!g->phys) {
        printf("no integrated GPU\n");
        return 77;
    }
    vkGetPhysicalDeviceMemoryProperties(g->phys, &g->mem);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &nq, NULL);
    VkQueueFamilyProperties qf[16];
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(g->phys, &nq, qf);
    g->family = UINT32_MAX;
    for (uint32_t i = 0; i < nq && g->family == UINT32_MAX; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) g->family = i;
    if (g->family == UINT32_MAX) die("no compute queue");

    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .shaderFloat16 = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g->family, .queueCount = 1, .pQueuePriorities = &prio};
    const char *exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = 1, .ppEnabledExtensionNames = exts};
    VK(vkCreateDevice(g->phys, &dci, NULL, &g->dev));
    vkGetDeviceQueue(g->dev, g->family, 0, &g->queue);
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g->family};
    VK(vkCreateCommandPool(g->dev, &cpi, NULL, &g->cmd_pool));
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VK(vkAllocateCommandBuffers(g->dev, &cai, &g->cmd));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(g->dev, &fci, NULL, &g->fence));
    return 0;
}

static void *map_host(size_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die_errno("mmap");
    return p;
}

static void print_type_flags(const char *what, VkMemoryPropertyFlags fl, uint32_t type) {
    printf("MEMORY %s type=%u device_local=%d host_visible=%d host_coherent=%d host_cached=%d\n", what, type,
           !!(fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), !!(fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
           !!(fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), !!(fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
}

static gpu_buffer gpu_alloc(gpu *g, size_t bytes, const char *what) {
    gpu_buffer b = {.bytes = (bytes + 4095) & ~(size_t)4095};
    VkExternalMemoryBufferCreateInfo ext = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = g->mode == 0 ? &ext : NULL, .size = b.bytes,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VK(vkCreateBuffer(g->dev, &bci, NULL, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g->dev, b.buffer, &req);
    uint32_t type = UINT32_MAX;
    if (g->mode == 0) {
        b.host = map_host(b.bytes);
        PFN_vkGetMemoryHostPointerPropertiesEXT props_fn = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(g->dev, "vkGetMemoryHostPointerPropertiesEXT");
        VkMemoryHostPointerPropertiesEXT hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        VK(props_fn(g->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, b.host, &hp));
        const uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
        for (uint32_t i = 0; i < g->mem.memoryTypeCount && type == UINT32_MAX; i++) if (bits & (1u << i)) type = i;
        if (type == UINT32_MAX) die("no memory type can import a host pointer for %s (buffer %#x, pointer %#x)", what, req.memoryTypeBits, hp.memoryTypeBits);
        VkImportMemoryHostPointerInfoEXT imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
                                                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, .pHostPointer = b.host};
        VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp, .allocationSize = b.bytes, .memoryTypeIndex = type};
        VK(vkAllocateMemory(g->dev, &mai, NULL, &b.memory));
    } else {
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        for (uint32_t i = 0; i < g->mem.memoryTypeCount && type == UINT32_MAX; i++) {
            const VkMemoryPropertyFlags fl = g->mem.memoryTypes[i].propertyFlags;
            const int cached = !!(fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if ((req.memoryTypeBits & (1u << i)) && (fl & want) == want && cached == (g->mode == 1)) type = i;
        }
        if (type == UINT32_MAX) die("no suitable memory type for %s", what);
        VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type};
        VK(vkAllocateMemory(g->dev, &mai, NULL, &b.memory));
        VK(vkMapMemory(g->dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.host));
    }
    VK(vkBindBufferMemory(g->dev, b.buffer, b.memory, 0));
    print_type_flags(what, g->mem.memoryTypes[type].propertyFlags, type);
    return b;
}

static void gpu_pipelines(gpu *g, const char *spv_dir, const gpu_buffer *kv, const gpu_buffer *scratch) {
    VkDescriptorSetLayoutBinding bind[3];
    for (uint32_t i = 0; i < 3; i++)
        bind[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bind};
    VkDescriptorSetLayout dsl;
    VK(vkCreateDescriptorSetLayout(g->dev, &dl, NULL, &dsl));
    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(push)};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
    VK(vkCreatePipelineLayout(g->dev, &pl, NULL, &g->layout));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VK(vkCreateDescriptorPool(g->dev, &dp, NULL, &g->desc_pool));
    VkDescriptorSetAllocateInfo da = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g->desc_pool, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VK(vkAllocateDescriptorSets(g->dev, &da, &g->set));
    VkDescriptorBufferInfo bi[3] = {{kv->buffer, 0, VK_WHOLE_SIZE}, {kv->buffer, 0, VK_WHOLE_SIZE}, {scratch->buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[3];
    for (uint32_t i = 0; i < 3; i++)
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->set, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(g->dev, 3, w, 0, NULL);
    for (int p = 0; p < N_PIPES; p++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s.spv", spv_dir, pipe_names[p]);
        FILE *f = fopen(path, "rb");
        if (!f) die_errno("open %s", path);
        fseek(f, 0, SEEK_END);
        const size_t size = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        uint32_t *code = xmalloc(size);
        read_all(f, code, size, path);
        fclose(f);
        VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
        VkShaderModule mod;
        VK(vkCreateShaderModule(g->dev, &sm, NULL, &mod));
        VkComputePipelineCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g->layout,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}};
        VK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cp, NULL, &g->pipes[p]));
        vkDestroyShaderModule(g->dev, mod, NULL);
        free(code);
    }
}

// One scan's place in the scratch buffer, in floats.
typedef struct {
    uint32_t q, s, cmax, max, csum, sum, part, o;
    uint32_t kv_key, kv_value; // KV buffer: F16 vec4 index of the keys, F16 index of the values
    int n_kv;
} gpu_scan;

typedef struct {
    int dim, cap, mix_chunk;
} scan_shape;

static uint32_t scan_groups(int n, int size) { return (uint32_t)((n + size - 1) / size); }

static size_t scan_floats(const scan_shape *sh, int n_kv) {
    const size_t D = (size_t)sh->dim, R = scan_groups(n_kv, REDUCE_CELLS), C = scan_groups(n_kv, sh->mix_chunk);
    return 8 * D + (size_t)n_kv * 8 + R * 8 + 8 + R * 8 + 8 + C * 8 * D + 8 * D;
}

static gpu_scan scan_at(const scan_shape *sh, size_t base, int n_kv) {
    const size_t D = (size_t)sh->dim, R = scan_groups(n_kv, REDUCE_CELLS), C = scan_groups(n_kv, sh->mix_chunk);
    gpu_scan g = {.n_kv = n_kv};
    size_t at = base;
    g.q = (uint32_t)at; at += 8 * D;
    g.s = (uint32_t)at; at += (size_t)n_kv * 8;
    g.cmax = (uint32_t)at; at += R * 8;
    g.max = (uint32_t)at; at += 8;
    g.csum = (uint32_t)at; at += R * 8;
    g.sum = (uint32_t)at; at += 8;
    g.part = (uint32_t)at; at += C * 8 * D;
    g.o = (uint32_t)at;
    return g;
}

static void scan_set_kv(const data *d, gpu_scan *s, int layer, int kh) {
    s->kv_key = (uint32_t)((size_t)(d_key(d, layer, kh) - d->kv) / 4);
    s->kv_value = (uint32_t)(size_t)(d_value(d, layer, kh, 0) - d->kv);
}

static void cmd_barrier(VkCommandBuffer c) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
}

// All scans run the same stage together, with one barrier per stage. Those scans do not
// depend on each other, so the GPU can overlap them.
static void gpu_record(gpu *g, const scan_shape *sh, const gpu_scan *scans, int n) {
    VkCommandBuffer c = g->cmd;
    const uint32_t D = (uint32_t)sh->dim, slices = D / MIX_DIMS_PER_TASK;
    union { float f; uint32_t u; } scale = {.f = 1.0f / sqrtf((float)D)};
    VK(vkResetCommandBuffer(c, 0));
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK(vkBeginCommandBuffer(c, &bi));
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g->layout, 0, 1, &g->set, 0, NULL);
    for (int stage = 0; stage < 8; stage++) {
        static const int stage_pipe[8] = {P_SCORE, P_REDUCE, P_REDUCE, P_SOFTMAX, P_REDUCE, P_REDUCE, P_MIX, P_MIX_SUM};
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipes[stage_pipe[stage]]);
        for (int i = 0; i < n; i++) {
            const gpu_scan *s = &scans[i];
            const uint32_t nk = (uint32_t)s->n_kv, R = scan_groups(s->n_kv, REDUCE_CELLS), C = scan_groups(s->n_kv, sh->mix_chunk);
            push p = {.q = s->q, .s = s->s, .n_kv = nk, .dim = D, .scale = scale.u, .n_ctx = (uint32_t)sh->cap};
            uint32_t gx = 1, gy = 1;
            switch (stage) {
            case 0: p.kv = s->kv_key; gx = scan_groups(s->n_kv, 32); break;
            case 1: p.in_ = s->s; p.out_ = s->cmax; p.count = REDUCE_CELLS; p.total = nk; p.stride = 8; p.op = 0; gx = R; break;
            case 2: p.in_ = s->cmax; p.out_ = s->max; p.count = R; p.total = R; p.stride = 8; p.op = 0; break;
            case 3: p.top = s->max; gx = scan_groups(s->n_kv, 32); break;
            case 4: p.in_ = s->s; p.out_ = s->csum; p.count = REDUCE_CELLS; p.total = nk; p.stride = 8; p.op = 1; gx = R; break;
            case 5: p.in_ = s->csum; p.out_ = s->sum; p.count = R; p.total = R; p.stride = 8; p.op = 1; break;
            case 6: p.kv = s->kv_value; p.top = s->sum; p.out_ = s->part; p.count = (uint32_t)sh->mix_chunk; gx = slices; gy = C; break;
            default: p.in_ = s->part; p.out_ = s->o; p.total = C; gx = slices; gy = GROUP; break;
            }
            vkCmdPushConstants(c, g->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
            vkCmdDispatch(c, gx, gy, 1);
        }
        cmd_barrier(c);
    }
    VK(vkEndCommandBuffer(c));
}

static void gpu_submit_wait(gpu *g) {
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g->cmd};
    VK(vkQueueSubmit(g->queue, 1, &si, g->fence));
    VK(vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(g->dev, 1, &g->fence));
}

//
// Comparison
//

typedef struct {
    double max_abs, max_rel, min_cos;
    size_t heads;
} diff;

// One head's output against the reference: largest element difference, that difference
// over the head's largest element, and cosine.
static void diff_add(diff *d, const float *x, const float *ref, int dim) {
    double dot = 0, nx = 0, nr = 0, mx = 0, mr = 0;
    for (int i = 0; i < dim; i++) {
        const double a = x[i], b = ref[i];
        dot += a * b;
        nx += a * a;
        nr += b * b;
        if (fabs(a - b) > mx) mx = fabs(a - b);
        if (fabs(b) > mr) mr = fabs(b);
    }
    const double cosine = nx > 0 && nr > 0 ? dot / sqrt(nx * nr) : (nx == nr ? 1.0 : 0.0);
    const double rel = mr > 0 ? mx / mr : mx;
    if (mx > d->max_abs) d->max_abs = mx;
    if (rel > d->max_rel) d->max_rel = rel;
    if (d->heads == 0 || cosine < d->min_cos) d->min_cos = cosine;
    d->heads++;
}

// Largest difference accepted as float rounding. It is a sanity bound for the self-check,
// not a claim about the reference test, which a GPU result would still have to pass.
#define VERIFY_MAX_REL 1e-2
#define VERIFY_MIN_COS (1.0 - 1e-5)

static int report_diff(const char *what, const diff *d) {
    const int ok = d->max_rel <= VERIFY_MAX_REL && d->min_cos >= VERIFY_MIN_COS;
    printf("DIFF %s heads=%zu max_abs=%.3e max_rel=%.3e min_cos=%.9f %s\n", what, d->heads, d->max_abs, d->max_rel, d->min_cos, ok ? "ok" : "OUT_OF_BOUNDS");
    return ok;
}

typedef struct {
    gpu g;
    gpu_buffer kv, scratch;
    scan_shape sh;
} gpu_ctx;

// Compares GPU and CPU on each scan of the records, in submissions of up to MAX_SUBMIT_SCANS.
static int verify(gpu_ctx *gc, const data *d) {
    pool *p = pool_create(8);
    const int D = d->dim, H = d->heads;
    float *cpu_o = xaligned((size_t)GROUP * (size_t)D * 4);
    float *cpu_s = xaligned((size_t)d->cap * 8 * 4);
    void *cmax = xaligned((size_t)(d->cap / SCAN_CELLS_PER_TASK + 2) * 32);
    void *csum = xaligned((size_t)(d->cap / SCAN_CELLS_PER_TASK + 2) * 64);
    float *scr = gc->scratch.host;
    diff gpu_cpu = {0}, gpu_eng = {0}, cpu_eng = {0};
    gpu_scan scans[MAX_SUBMIT_SCANS];
    const float *eng[MAX_SUBMIT_SCANS];
    const float *qs[MAX_SUBMIT_SCANS];
    int layer_of[MAX_SUBMIT_SCANS], kh_of[MAX_SUBMIT_SCANS];
    int submits = 0;
    for (int ri = 0; ri < d->n_rec; ri++) {
        const record *r = &d->rec[ri];
        const int layer = layer_index(d, r->layer);
        int n = 0;
        size_t base = 0;
        for (int t = 0; t < r->n; t++) {
            for (int kh = 0; kh < d->kv_heads; kh++) {
                const int n_kv = r->pos0 + t + 1;
                const size_t at = ((size_t)t * (size_t)H + (size_t)(kh * GROUP)) * (size_t)D;
                gpu_scan s = scan_at(&gc->sh, base, n_kv);
                base += scan_floats(&gc->sh, n_kv);
                if (base * 4 > gc->scratch.bytes) die("scratch too small");
                scan_set_kv(d, &s, layer, kh);
                memcpy(scr + s.q, r->q + at, (size_t)GROUP * (size_t)D * 4);
                scans[n] = s;
                eng[n] = r->a + at;
                qs[n] = r->q + at;
                layer_of[n] = layer;
                kh_of[n] = kh;
                n++;
                const int last = t == r->n - 1 && kh == d->kv_heads - 1;
                if (n < MAX_SUBMIT_SCANS && !last) continue;
                gpu_record(&gc->g, &gc->sh, scans, n);
                gpu_submit_wait(&gc->g);
                submits++;
                for (int i = 0; i < n; i++) {
                    cpu_scan c;
                    cpu_fill(d, &c, layer_of[i], kh_of[i], scans[i].n_kv, qs[i], cpu_o, cpu_s, cmax, csum);
                    cpu_run_parallel(p, &c);
                    for (int j = 0; j < GROUP; j++) {
                        const float *go = scr + scans[i].o + (size_t)j * (size_t)D;
                        diff_add(&gpu_cpu, go, cpu_o + (size_t)j * (size_t)D, D);
                        if (eng[i]) {
                            diff_add(&gpu_eng, go, eng[i] + (size_t)j * (size_t)D, D);
                            diff_add(&cpu_eng, cpu_o + (size_t)j * (size_t)D, eng[i] + (size_t)j * (size_t)D, D);
                        }
                    }
                }
                n = 0;
                base = 0;
            }
        }
    }
    printf("VERIFY records=%d submits=%d\n", d->n_rec, submits);
    int ok = report_diff("gpu_vs_tool_cpu", &gpu_cpu);
    ok &= report_diff("gpu_vs_engine", &gpu_eng);
    ok &= report_diff("tool_cpu_vs_engine", &cpu_eng);
    pool_destroy(p);
    return ok ? 0 : 1;
}

//
// Speed
//

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median_of(double *v, int n) {
    if (n == 0) return 0;
    qsort(v, (size_t)n, sizeof *v, cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void sleep_us(int us) {
    if (us <= 0) return;
    struct timespec ts = {us / 1000000, (long)(us % 1000000) * 1000};
    nanosleep(&ts, NULL);
}

typedef struct {
    double seconds, report_sec;
    int batch, gap_us, cells;
} bench_opts;

// A record for each layer, n == 1, repeated for each token of a batch.
static const record *bench_record(const data *d, int layer, int step) {
    int seen = 0;
    for (int i = 0; i < d->n_rec; i++) {
        const record *r = &d->rec[i];
        if (r->n == 1 && layer_index(d, r->layer) == layer && seen++ == step) return r;
    }
    return NULL;
}

// "Token" is one pass over all attention layers, with `batch` tokens in each layer.
// The time covers writing queries, recording, submitting, waiting and reading outputs.
static int bench(gpu_ctx *gc, const data *d, const bench_opts *o, int use_gpu) {
    const int D = d->dim, H = d->heads, HK = d->kv_heads, T = o->batch;
    int steps = 0;
    while (bench_record(d, 0, steps)) steps++;
    if (!steps) die("no single-token records to use as queries");
    const size_t q_floats = (size_t)T * (size_t)H * (size_t)D;
    float *q = xaligned(q_floats * 4), *out = xaligned(q_floats * 4);
    pool *p = use_gpu ? NULL : pool_create(8);
    float **scores = NULL;
    void **cmax = NULL, **csum = NULL;
    if (!use_gpu) {
        scores = xmalloc(8 * sizeof *scores);
        cmax = xmalloc(8 * sizeof *cmax);
        csum = xmalloc(8 * sizeof *csum);
        for (int i = 0; i < 8; i++) {
            scores[i] = xaligned((size_t)o->cells * 8 * 4);
            cmax[i] = xaligned((size_t)(o->cells / SCAN_CELLS_PER_TASK + 2) * 32);
            csum[i] = xaligned((size_t)(o->cells / SCAN_CELLS_PER_TASK + 2) * 64);
        }
    }
    gpu_scan *scans = xmalloc((size_t)(T * HK) * sizeof *scans);
    size_t cap = 4096;
    double *samples = xmalloc(cap * sizeof *samples);
    size_t n_samples = 0, tick_from = 0;
    const double t_start = now_sec();
    double t_tick = t_start;
    long step = 0;
    while (now_sec() - t_start < o->seconds) {
        double token_s = 0;
        for (int layer = 0; layer < d->layers; layer++) {
            for (int t = 0; t < T; t++) {
                const record *r = bench_record(d, layer, (int)((step + t) % steps));
                memcpy(q + (size_t)t * (size_t)H * (size_t)D, r->q, (size_t)H * (size_t)D * 4);
            }
            const double t0 = now_sec();
            if (use_gpu) {
                float *scr = gc->scratch.host;
                size_t base = 0;
                int n = 0;
                for (int t = 0; t < T; t++) {
                    for (int kh = 0; kh < HK; kh++) {
                        gpu_scan s = scan_at(&gc->sh, base, o->cells);
                        base += scan_floats(&gc->sh, o->cells);
                        scan_set_kv(d, &s, layer, kh);
                        memcpy(scr + s.q, q + ((size_t)t * (size_t)H + (size_t)(kh * GROUP)) * (size_t)D, (size_t)GROUP * (size_t)D * 4);
                        scans[n++] = s;
                    }
                }
                gpu_record(&gc->g, &gc->sh, scans, n);
                gpu_submit_wait(&gc->g);
                for (int i = 0; i < n; i++)
                    memcpy(out + ((size_t)(i / HK) * (size_t)H + (size_t)((i % HK) * GROUP)) * (size_t)D, scr + scans[i].o, (size_t)GROUP * (size_t)D * 4);
            } else if (T * HK >= 8) {
                cpu_batch b = {d, layer, T, o->cells, q, out, scores, cmax, csum};
                pool_run(p, cpu_batch_task, &b, T * HK);
            } else {
                for (int t = 0; t < T; t++) {
                    for (int kh = 0; kh < HK; kh++) {
                        const size_t at = ((size_t)t * (size_t)H + (size_t)(kh * GROUP)) * (size_t)D;
                        cpu_scan c;
                        cpu_fill(d, &c, layer, kh, o->cells, q + at, out + at, scores[0], cmax[0], csum[0]);
                        cpu_run_parallel(p, &c);
                    }
                }
            }
            token_s += now_sec() - t0;
            sleep_us(o->gap_us);
        }
        if (n_samples == cap) {
            cap *= 2;
            samples = realloc(samples, cap * sizeof *samples);
            if (!samples) die("out of memory");
        }
        samples[n_samples++] = token_s * 1000.0 / T;
        step += T;
        if (o->report_sec > 0 && now_sec() - t_tick >= o->report_sec) {
            size_t m = n_samples - tick_from;
            double *tmp = xmalloc(m * sizeof *tmp);
            memcpy(tmp, samples + tick_from, m * sizeof *tmp);
            printf("TICK elapsed=%.1f samples=%zu median_ms=%.3f\n", now_sec() - t_start, m, median_of(tmp, (int)m));
            fflush(stdout);
            free(tmp);
            tick_from = n_samples;
            t_tick = now_sec();
        }
    }
    const double med = median_of(samples, (int)n_samples);
    printf("RESULT backend=%s cells=%d batch=%d gap_us=%d samples=%zu median_ms_per_token=%.3f min=%.3f max=%.3f\n", use_gpu ? "gpu" : "cpu", o->cells, T, o->gap_us,
           n_samples, med, samples[0], samples[n_samples - 1]);
    return 0;
}

//
// Synthetic data, for the ctest self-check
//

static float rnd_gauss(unsigned *st) {
    float s = 0;
    for (int i = 0; i < 6; i++) s += (float)rand_r(st) / (float)RAND_MAX - 0.5f;
    return s;
}

static void fill_synthetic(data *d) {
    unsigned st = 7;
    const int D = d->dim, slices = D / MIX_DIMS_PER_TASK;
    float *row = xaligned((size_t)D * 4);
    for (int l = 0; l < d->layers; l++) {
        for (int kh = 0; kh < d->kv_heads; kh++) {
            for (int r = 0; r < d->cap; r++) {
                for (int i = 0; i < D; i++) row[i] = rnd_gauss(&st);
                f32_to_f16(D, d_key(d, l, kh) + (size_t)r * (size_t)D, row);
                for (int i = 0; i < D; i++) row[i] = rnd_gauss(&st);
                for (int sl = 0; sl < slices; sl++) f32_to_f16(MIX_DIMS_PER_TASK, d_value(d, l, kh, sl) + (size_t)r * MIX_DIMS_PER_TASK, row + sl * MIX_DIMS_PER_TASK);
            }
        }
    }
    const size_t floats = (size_t)d->heads * (size_t)D;
    float *q = xaligned(floats * 4);
    for (size_t i = 0; i < floats; i++) q[i] = rnd_gauss(&st);
    d->layer_ids = xmalloc((size_t)d->layers * sizeof(int));
    d->rec = xmalloc((size_t)d->layers * sizeof(record));
    pool *p = pool_create(8);
    float *s = xaligned((size_t)d->cap * 8 * 4);
    void *cmax = xaligned((size_t)(d->cap / SCAN_CELLS_PER_TASK + 2) * 32);
    void *csum = xaligned((size_t)(d->cap / SCAN_CELLS_PER_TASK + 2) * 64);
    for (int l = 0; l < d->layers; l++) {
        d->layer_ids[l] = l;
        float *a = xaligned(floats * 4);
        for (int kh = 0; kh < d->kv_heads; kh++) {
            cpu_scan c;
            cpu_fill(d, &c, l, kh, d->cap, q + (size_t)(kh * GROUP) * (size_t)D, a + (size_t)(kh * GROUP) * (size_t)D, s, cmax, csum);
            cpu_run_parallel(p, &c);
        }
        d->rec[l] = (record){l, 1, d->cap - 1, q, a};
    }
    d->n_rec = d->layers;
    pool_destroy(p);
}

int main(int argc, char **argv) {
    const char *kv_path = NULL, *rec_path = NULL, *mem = "import", *spv_dir = "tools/igpu", *backend = NULL;
    int do_verify = 0, synthetic = 0, mix_chunk = 256;
    bench_opts o = {.seconds = 30, .batch = 1, .report_sec = 0};
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (die("%s needs a value", s), (char *)NULL))
        if (!strcmp(s, "--kv")) kv_path = VAL();
        else if (!strcmp(s, "--rec")) rec_path = VAL();
        else if (!strcmp(s, "--mem")) mem = VAL();
        else if (!strcmp(s, "--spv")) spv_dir = VAL();
        else if (!strcmp(s, "--verify")) do_verify = 1;
        else if (!strcmp(s, "--synthetic")) synthetic = 1;
        else if (!strcmp(s, "--bench")) backend = VAL();
        else if (!strcmp(s, "--cells")) o.cells = atoi(VAL());
        else if (!strcmp(s, "--seconds")) o.seconds = atof(VAL());
        else if (!strcmp(s, "--report-sec")) o.report_sec = atof(VAL());
        else if (!strcmp(s, "--batch")) o.batch = atoi(VAL());
        else if (!strcmp(s, "--gap-us")) o.gap_us = atoi(VAL());
        else if (!strcmp(s, "--mix-chunk")) mix_chunk = atoi(VAL());
        else die("unknown option %s", s);
    }
    if (!synthetic && !(do_verify || backend)) die("need --synthetic, --verify or --bench: see the top of tools/igpu_attn.c");
    if (!synthetic && (!kv_path || !rec_path)) die("--kv and --rec are required");
    const int use_gpu = synthetic || do_verify || !strcmp(backend, "gpu");

    data d = {0};
    FILE *kvf = NULL;
    if (synthetic) {
        d = (data){.n_past = 2500, .dim = 256, .heads = 16, .kv_heads = 2, .layers = 2};
        do_verify = 1;
    } else {
        kvf = fopen(kv_path, "rb");
        if (!kvf) die_errno("open %s", kv_path);
        int hdr[5];
        read_all(kvf, hdr, sizeof hdr, kv_path);
        d.n_past = hdr[0], d.dim = hdr[1], d.heads = hdr[2], d.kv_heads = hdr[3], d.layers = hdr[4];
    }
    if (d.dim % MIX_DIMS_PER_TASK || d.heads != d.kv_heads * GROUP) die("unexpected KV shape");
    d.cap = do_verify || !o.cells ? d.n_past : o.cells;
    if (!o.cells) o.cells = d.cap;
    if (o.cells > d.cap) die("--cells past the KV");
    d.layer_elems = (size_t)d.kv_heads * (size_t)d.cap * (size_t)d.dim * 2;
    const size_t kv_bytes = (size_t)d.layers * d.layer_elems * 2;

    gpu_ctx gc = {.sh = {.dim = d.dim, .cap = d.cap, .mix_chunk = mix_chunk}};
    if (use_gpu) {
        const int mode = !strcmp(mem, "import") ? 0 : !strcmp(mem, "cached") ? 1 : !strcmp(mem, "wc") ? 2 : -1;
        if (mode < 0) die("--mem: import, cached or wc");
        const int rc = gpu_open(&gc.g, mode);
        if (rc) return rc;
        gc.kv = gpu_alloc(&gc.g, kv_bytes, "kv");
        const size_t scans = do_verify ? MAX_SUBMIT_SCANS : (size_t)o.batch * (size_t)d.kv_heads;
        gc.scratch = gpu_alloc(&gc.g, scan_floats(&gc.sh, d.cap) * scans * 4, "scratch");
        gpu_pipelines(&gc.g, spv_dir, &gc.kv, &gc.scratch);
        d.kv = gc.kv.host;
    } else {
        d.kv = map_host(kv_bytes);
    }

    // The buffers were imported and bound before this write, so a correct result also
    // shows the GPU sees later CPU writes to the same memory, with no copy or flush.
    if (synthetic) {
        fill_synthetic(&d);
    } else {
        load_kv_cells(&d, kvf, kv_path);
        fclose(kvf);
        load_records(&d, rec_path);
    }

    if (do_verify) return verify(&gc, &d);
    return bench(&gc, &d, &o, use_gpu);
}
