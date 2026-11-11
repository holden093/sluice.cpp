// Host for vk_gemm.comp: raw int8 x int8 -> int32 cooperative-matrix GEMM in Vulkan, timed with timestamp
// queries (median of 5 after 3 warm-ups), each configuration checked against a host GEMM on 64 sampled
// rows. Usage: vk_gemm <size> <config> ...  where config is the TMTxTNT_WGMxWGN part of the spv name in
// build/sycl/ (the program reads build/sycl/vk_gemm_<config>.spv). Build: see tools/sycl/README.md.
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s:%d: %s = %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;

static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type\n");
    exit(1);
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; uint64_t addr; } bufinfo;

static bufinfo make_buf(size_t bytes, int host) {
    bufinfo b;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateFlagsInfo fi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &fi, .allocationSize = mr.size,
                               .memoryTypeIndex = find_mem(mr.memoryTypeBits, host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    b.map = NULL;
    if (host) VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    VkBufferDeviceAddressInfo da = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.buf};
    b.addr = vkGetBufferDeviceAddress(dev, &da);
    return b;
}

// Load average and package temperature, as common.hpp conditions() prints them.
static const char *conditions(void) {
    static char out[256];
    char la[64] = "?";
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) { float a, b, c; if (fscanf(f, "%f %f %f", &a, &b, &c) == 3) snprintf(la, sizeof la, "%.2f %.2f %.2f", a, b, c); fclose(f); }
    int temp = -1;
    for (int z = 0; z < 20 && temp < 0; z++) {
        char path[96], type[64] = "";
        snprintf(path, sizeof path, "/sys/class/thermal/thermal_zone%d/type", z);
        f = fopen(path, "r");
        if (!f) continue;
        if (fscanf(f, "%63s", type) != 1) type[0] = 0;
        fclose(f);
        if (strcmp(type, "x86_pkg_temp")) continue;
        snprintf(path, sizeof path, "/sys/class/thermal/thermal_zone%d/temp", z);
        f = fopen(path, "r");
        if (f) { int mc; if (fscanf(f, "%d", &mc) == 1) temp = mc; fclose(f); }
    }
    snprintf(out, sizeof out, "load %s pkg_temp_C %.1f", la, temp / 1000.0);
    return out;
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: vk_gemm <size> <config>...\n"); return 2; }
    const uint32_t S = (uint32_t)atoi(argv[1]), M = S, N = S, K = S;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    VK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 8;
    VkPhysicalDevice pd[8];
    VK(vkEnumeratePhysicalDevices(inst, &nd, pd));
    phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) { phys = pd[i]; printf("device %s\n", p.deviceName); break; }
    }
    if (!phys) { fprintf(stderr, "no integrated GPU\n"); return 1; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    uint32_t nq = 16;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf);
    uint32_t fam = UINT32_MAX;
    for (uint32_t i = 0; i < nq && fam == UINT32_MAX; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) fam = i;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE};
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &cmf, .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderInt8 = VK_TRUE,
                                            .storageBuffer8BitAccess = VK_TRUE, .bufferDeviceAddress = VK_TRUE, .vulkanMemoryModel = VK_TRUE};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12, .features = {.shaderInt64 = VK_TRUE}};
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = fam, .queueCount = 1, .pQueuePriorities = &prio};
    const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = 1, .ppEnabledExtensionNames = exts};
    VK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, fam, 0, &queue);

    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 40};
    VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
    VkPipelineLayout layout;
    VK(vkCreatePipelineLayout(dev, &pli, NULL, &layout));
    VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = fam, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &cpi, NULL, &pool));
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cb;
    VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkQueryPoolCreateInfo qpi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    VkQueryPool qp;
    VK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fci, NULL, &fence));

    // A, B and C live in device-local memory (memory type without host access); the host data goes through
    // a cached host-visible staging buffer, and C comes back the same way.
    bufinfo ba = make_buf((size_t)M * K, 0), bb = make_buf((size_t)K * N, 0), bc = make_buf((size_t)M * N * 4, 0);
    bufinfo st = make_buf((size_t)M * N * 4, 1);
    int8_t *A = malloc((size_t)M * K), *B = malloc((size_t)K * N), *Bt = malloc((size_t)K * N); // B[k][n], Bt[n][k]
    int32_t *C = st.map;
    uint64_t s = 11;
    for (size_t i = 0; i < (size_t)M * K; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; A[i] = (int8_t)((int)((s >> 33) % 255) - 127); }
    for (size_t i = 0; i < (size_t)K * N; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; B[i] = (int8_t)((int)((s >> 33) % 255) - 127); }
    for (uint32_t k = 0; k < K; k++) for (uint32_t n = 0; n < N; n++) Bt[(size_t)n * K + k] = B[(size_t)k * N + n];
    VkCommandBuffer cb2;
    VkCommandBufferAllocateInfo cai2 = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VK(vkAllocateCommandBuffers(dev, &cai2, &cb2));
#define COPY(src, dst, bytes) do { \
        VkCommandBufferBeginInfo bi_ = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}; \
        VK(vkBeginCommandBuffer(cb2, &bi_)); \
        VkBufferCopy rg_ = {.size = (bytes)}; \
        vkCmdCopyBuffer(cb2, (src), (dst), 1, &rg_); \
        VK(vkEndCommandBuffer(cb2)); \
        VkSubmitInfo si_ = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb2}; \
        VK(vkQueueSubmit(queue, 1, &si_, fence)); \
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); \
        VK(vkResetFences(dev, 1, &fence)); \
        VK(vkResetCommandBuffer(cb2, 0)); } while (0)
    memcpy(st.map, A, (size_t)M * K);
    COPY(st.buf, ba.buf, (size_t)M * K);
    memcpy(st.map, Bt, (size_t)K * N);
    COPY(st.buf, bb.buf, (size_t)K * N);

    for (int ci = 2; ci < argc; ci++) {
        int tm, tn, wm, wn;
        if (sscanf(argv[ci], "%dx%d_%dx%d", &tm, &tn, &wm, &wn) != 4) { fprintf(stderr, "bad config %s\n", argv[ci]); return 2; }
        if (M % (8 * tm * wm) || N % (16 * tn * wn)) continue;
        char path[256];
        snprintf(path, sizeof path, "build/sycl/vk_gemm_%s.spv", argv[ci]);
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint32_t *code = malloc((size_t)sz);
        if (fread(code, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "short read\n"); return 2; }
        fclose(f);
        VkShaderModuleCreateInfo smi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)sz, .pCode = code};
        VkShaderModule mod;
        VK(vkCreateShaderModule(dev, &smi, NULL, &mod));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 16};
        VkComputePipelineCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &rs, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}};
        VkPipeline pipe;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, NULL, &pipe));
        { // clear C so a configuration that writes nothing cannot pass on a previous one's result
            VkCommandBufferBeginInfo bi_ = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK(vkBeginCommandBuffer(cb2, &bi_));
            vkCmdFillBuffer(cb2, bc.buf, 0, VK_WHOLE_SIZE, 0);
            VK(vkEndCommandBuffer(cb2));
            VkSubmitInfo si_ = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb2};
            VK(vkQueueSubmit(queue, 1, &si_, fence));
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(vkResetFences(dev, 1, &fence));
            VK(vkResetCommandBuffer(cb2, 0));
        }
        struct { uint64_t a, b, c; uint32_t m, n, k; } pc = {ba.addr, bb.addr, bc.addr, M, N, K};
        double t[8];
        for (int run = 0; run < 8; run++) { // 3 warm-ups, 5 timed
            VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            VK(vkBeginCommandBuffer(cb, &bi));
            vkCmdResetQueryPool(cb, qp, 0, 2);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 0);
            vkCmdDispatch(cb, N / (16 * tn * wn), M / (8 * tm * wm), 1);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 1);
            VK(vkEndCommandBuffer(cb));
            VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            VK(vkQueueSubmit(queue, 1, &si, fence));
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(vkResetFences(dev, 1, &fence));
            uint64_t ts[2];
            VK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            t[run] = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6;
            VK(vkResetCommandBuffer(cb, 0));
        }
        double timed[5];
        memcpy(timed, t + 3, sizeof timed);
        printf("  vk int8 gemm %u^3 tile %dx%d wg %dx%d runs ms:", S, tm, tn, wm, wn);
        for (int i = 0; i < 5; i++) printf(" %.4f", timed[i]);
        qsort(timed, 5, sizeof timed[0], cmp_d);
        printf("  median %.4f  [%s]\n", timed[2], conditions());
        COPY(bc.buf, st.buf, (size_t)M * N * 4);
        long bad = 0;
        int32_t *row = malloc((size_t)N * 4);
        for (uint32_t m = 0; m < M; m += M / 64) {
            memset(row, 0, (size_t)N * 4);
            for (uint32_t k = 0; k < K; k++) {
                const int32_t a = A[(size_t)m * K + k];
                for (uint32_t n = 0; n < N; n++) row[n] += a * (int32_t)B[(size_t)k * N + n];
            }
            for (uint32_t n = 0; n < N; n++) if (row[n] != C[(size_t)m * N + n]) bad++;
        }
        free(row);
        printf("  check (64 rows x all columns): %s (%ld wrong)\n", bad ? "FAIL" : "OK", bad);
        printf("RESULT vk_int8_gemm_%u_%s_TOPS %.2f\n", S, argv[ci], 2.0 * M * N * K / (timed[2] * 1e-3) / 1e12);
        vkDestroyPipeline(dev, pipe, NULL);
        vkDestroyShaderModule(dev, mod, NULL);
        free(code);
    }
    return 0;
}
