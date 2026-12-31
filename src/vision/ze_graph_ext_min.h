/*
 * Self-contained minimal Intel Level Zero core ABI and NPU extension definitions.
 *
 * Adapted from intel/level-zero-npu-extensions (MIT License,
 * Copyright (C) 2021-2026 Intel Corporation):
 *   - ze_graph_ext.h (v1.0 .. v1.20 DDI table layout, ABI verified against
 *     intel-level-zero-npu 1.39.1 / libze_intel_npu.so.1)
 *   - ze_command_queue_npu_ext.h (v1.0 .. v1.1)
 *
 * Uses mp_ze_* prefixes for core Level Zero ABI types so this header compiles
 * in pure C11 with zero build-time dependency on <level_zero/ze_api.h> (CPU-only
 * builds do not need level-zero-devel) and never collides with ze_api.h.
 */
#ifndef SLUICE_ZE_GRAPH_EXT_MIN_H
#define SLUICE_ZE_GRAPH_EXT_MIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MP_ZE_BIT(i) (1u << (i))
#define MP_ZE_MAKE_VERSION(major, minor) (((uint32_t)(major) << 16) | ((uint32_t)(minor) & 0xFFFFu))
#define MP_ZE_MAJOR_VERSION(ver) ((uint32_t)(ver) >> 16)
#define MP_ZE_MINOR_VERSION(ver) ((uint32_t)(ver) & 0xFFFFu)

#define MP_ZE_RESULT_SUCCESS 0u
#define MP_ZE_MAX_DEVICE_NAME 256
#define MP_ZE_MAX_EXTENSION_NAME 256
#define MP_ZE_MAX_DEVICE_UUID_SIZE 16
#define MP_ZE_MAX_DRIVER_UUID_SIZE 16

#define MP_ZE_DEVICE_TYPE_VPU 5u

#define MP_ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES 0x1u
#define MP_ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES 0x3u
#define MP_ZE_STRUCTURE_TYPE_CONTEXT_DESC 0xdu
#define MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC 0xeu
#define MP_ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC 0xfu
#define MP_ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC 0x16u

#define MP_ZE_GRAPH_EXT_NAME "ZE_extension_graph"
#define MP_ZE_COMMAND_QUEUE_NPU_EXT_NAME "ZE_extension_command_queue_npu"

typedef uint32_t mp_ze_result_t;
typedef uint32_t mp_ze_structure_type_t;
typedef uint32_t mp_ze_api_version_t;
typedef uint32_t mp_ze_device_type_t;
typedef uint32_t mp_ze_flags_t;

typedef struct _ze_driver_handle_t *mp_ze_driver_handle_t;
typedef struct _ze_device_handle_t *mp_ze_device_handle_t;
typedef struct _ze_context_handle_t *mp_ze_context_handle_t;
typedef struct _ze_command_queue_handle_t *mp_ze_command_queue_handle_t;
typedef struct _ze_command_list_handle_t *mp_ze_command_list_handle_t;
typedef struct _ze_event_handle_t *mp_ze_event_handle_t;

typedef struct _ze_graph_handle_t *mp_ze_graph_handle_t;
typedef struct _ze_graph_build_log_handle_t *mp_ze_graph_build_log_handle_t;
typedef struct _ze_graph_query_network_handle_t *mp_ze_graph_query_network_handle_t;
typedef struct _ze_graph_profiling_query_handle_t *mp_ze_graph_profiling_query_handle_t;

/* Core Level Zero ABI structs (sizes/offsets match level_zero/ze_api.h). */
typedef struct mp_ze_driver_uuid_s {
    uint8_t id[MP_ZE_MAX_DRIVER_UUID_SIZE];
} mp_ze_driver_uuid_t;

typedef struct mp_ze_device_uuid_s {
    uint8_t id[MP_ZE_MAX_DEVICE_UUID_SIZE];
} mp_ze_device_uuid_t;

typedef struct mp_ze_driver_properties_s {
    mp_ze_structure_type_t stype;
    void *pNext;
    mp_ze_driver_uuid_t uuid;
    uint32_t driverVersion;
} mp_ze_driver_properties_t;

typedef struct mp_ze_driver_extension_properties_s {
    char name[MP_ZE_MAX_EXTENSION_NAME];
    uint32_t version;
} mp_ze_driver_extension_properties_t;

typedef struct mp_ze_device_properties_s {
    mp_ze_structure_type_t stype;
    void *pNext;
    mp_ze_device_type_t type;
    uint32_t vendorId;
    uint32_t deviceId;
    mp_ze_flags_t flags;
    uint32_t subdeviceId;
    uint32_t coreClockRate;
    uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts;
    uint32_t maxCommandQueuePriority;
    uint32_t numThreadsPerEU;
    uint32_t physicalEUSimdWidth;
    uint32_t numEUsPerSubslice;
    uint32_t numSubslicesPerSlice;
    uint32_t numSlices;
    uint64_t timerResolution;
    uint32_t timestampValidBits;
    uint32_t kernelTimestampValidBits;
    mp_ze_device_uuid_t uuid;
    char name[MP_ZE_MAX_DEVICE_NAME];
} mp_ze_device_properties_t;

typedef struct mp_ze_context_desc_s {
    mp_ze_structure_type_t stype;
    const void *pNext;
    mp_ze_flags_t flags;
} mp_ze_context_desc_t;

typedef struct mp_ze_command_queue_desc_s {
    mp_ze_structure_type_t stype;
    const void *pNext;
    uint32_t ordinal;
    uint32_t index;
    mp_ze_flags_t flags;
    uint32_t mode;
    uint32_t priority;
} mp_ze_command_queue_desc_t;

typedef struct mp_ze_command_list_desc_s {
    mp_ze_structure_type_t stype;
    const void *pNext;
    uint32_t commandQueueGroupOrdinal;
    mp_ze_flags_t flags;
} mp_ze_command_list_desc_t;

typedef struct mp_ze_host_mem_alloc_desc_s {
    mp_ze_structure_type_t stype;
    const void *pNext;
    mp_ze_flags_t flags;
} mp_ze_host_mem_alloc_desc_t;

/* ZE_extension_graph enums and structs (v1.0 .. v1.20). */
typedef enum mp_ze_graph_ext_version_e {
    MP_ZE_GRAPH_EXT_VERSION_1_0 = MP_ZE_MAKE_VERSION(1, 0),
    MP_ZE_GRAPH_EXT_VERSION_1_20 = MP_ZE_MAKE_VERSION(1, 20),
    MP_ZE_GRAPH_EXT_VERSION_FORCE_UINT32 = 0x7fffffff
} mp_ze_graph_ext_version_t;

typedef enum mp_ze_graph_format_e {
    MP_ZE_GRAPH_FORMAT_NATIVE = 0x1,
    MP_ZE_GRAPH_FORMAT_NGRAPH_LITE = 0x2,
    MP_ZE_GRAPH_FORMAT_FORCE_UINT32 = 0x7fffffff
} mp_ze_graph_format_t;

typedef struct mp_ze_graph_compiler_version_info_s {
    uint16_t major;
    uint16_t minor;
} mp_ze_graph_compiler_version_info_t;

typedef struct mp_ze_graph_version_info_s {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} mp_ze_graph_version_info_t;

typedef enum mp_ze_structure_type_graph_ext_e {
    MP_ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES = 0x1,
    MP_ZE_STRUCTURE_TYPE_GRAPH_DESC = 0x2,
    MP_ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES = 0x3,
    MP_ZE_STRUCTURE_TYPE_GRAPH_DESC_2 = 0xE,
    MP_ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2 = 0xF,
    MP_ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2 = 0x10,
    MP_ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3 = 0x11,
    MP_ZE_STRUCTURE_TYPE_GRAPH_FORCE_UINT32 = 0x7fffffff
} mp_ze_structure_type_graph_ext_t;

typedef enum mp_ze_graph_flags_e {
    MP_ZE_GRAPH_FLAG_NONE = 0x0,
    MP_ZE_GRAPH_FLAG_DISABLE_CACHING = MP_ZE_BIT(0),
    MP_ZE_GRAPH_FLAG_FORCE_UINT32 = 0x7fffffff
} mp_ze_graph_flags_t;

typedef enum mp_ze_graph_init_stage_e {
    MP_ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE = 0x1,
    MP_ZE_GRAPH_STAGE_INITIALIZE = 0x2,
    MP_ZE_GRAPH_STAGE_FORCE_UINT32 = 0x7fffffff
} mp_ze_graph_init_stage_t;

typedef enum mp_ze_npu_options_type_e {
    MP_ZE_NPU_COMPILER_OPTIONS = 0x1,
    MP_ZE_NPU_DRIVER_OPTIONS = 0x2,
    MP_ZE_NPU_OPTIONS_FORCE_UINT32 = 0x7fffffff
} mp_ze_npu_options_type_t;

typedef struct mp_ze_device_graph_properties_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    mp_ze_graph_ext_version_t graphExtensionVersion;
    mp_ze_graph_compiler_version_info_t compilerVersion;
    mp_ze_graph_format_t graphFormatsSupported;
    uint32_t maxOVOpsetVersionSupported;
} mp_ze_device_graph_properties_t;

typedef struct mp_ze_device_graph_properties_2_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    mp_ze_graph_ext_version_t graphExtensionVersion;
    mp_ze_graph_compiler_version_info_t compilerVersion;
    mp_ze_graph_format_t graphFormatsSupported;
    uint32_t maxOVOpsetVersionSupported;
    mp_ze_graph_version_info_t elfVersion;
    mp_ze_graph_version_info_t runtimeVersion;
} mp_ze_device_graph_properties_2_t;

typedef struct mp_ze_graph_desc_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    mp_ze_graph_format_t format;
    size_t inputSize;
    const uint8_t *pInput;
    const char *pBuildFlags;
} mp_ze_graph_desc_t;

typedef struct mp_ze_graph_desc_2_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    mp_ze_graph_format_t format;
    size_t inputSize;
    const uint8_t *pInput;
    const char *pBuildFlags;
    uint32_t flags;
} mp_ze_graph_desc_2_t;

typedef struct mp_ze_graph_properties_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
} mp_ze_graph_properties_t;

typedef struct mp_ze_graph_properties_2_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
    mp_ze_graph_init_stage_t initStageRequired;
} mp_ze_graph_properties_2_t;

typedef struct mp_ze_graph_properties_3_s {
    mp_ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
    mp_ze_graph_init_stage_t initStageRequired;
    uint32_t flags;
} mp_ze_graph_properties_3_t;

/* Core Level Zero function pointer types for dlopen("libze_loader.so.1"). */
typedef mp_ze_result_t (*mp_ze_pfnInit_t)(mp_ze_flags_t);
typedef mp_ze_result_t (*mp_ze_pfnDriverGet_t)(uint32_t *, mp_ze_driver_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnDriverGetProperties_t)(mp_ze_driver_handle_t, mp_ze_driver_properties_t *);
typedef mp_ze_result_t (*mp_ze_pfnDriverGetApiVersion_t)(mp_ze_driver_handle_t, mp_ze_api_version_t *);
typedef mp_ze_result_t (*mp_ze_pfnDriverGetExtensionProperties_t)(mp_ze_driver_handle_t, uint32_t *, mp_ze_driver_extension_properties_t *);
typedef mp_ze_result_t (*mp_ze_pfnDriverGetExtensionFunctionAddress_t)(mp_ze_driver_handle_t, const char *, void **);
typedef mp_ze_result_t (*mp_ze_pfnDeviceGet_t)(mp_ze_driver_handle_t, uint32_t *, mp_ze_device_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnDeviceGetProperties_t)(mp_ze_device_handle_t, mp_ze_device_properties_t *);
typedef mp_ze_result_t (*mp_ze_pfnContextCreate_t)(mp_ze_driver_handle_t, const mp_ze_context_desc_t *, mp_ze_context_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnContextDestroy_t)(mp_ze_context_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnCommandQueueCreate_t)(mp_ze_context_handle_t, mp_ze_device_handle_t, const mp_ze_command_queue_desc_t *, mp_ze_command_queue_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnCommandQueueDestroy_t)(mp_ze_command_queue_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnCommandQueueExecuteCommandLists_t)(mp_ze_command_queue_handle_t, uint32_t, mp_ze_command_list_handle_t *, void *);
typedef mp_ze_result_t (*mp_ze_pfnCommandQueueSynchronize_t)(mp_ze_command_queue_handle_t, uint64_t);
typedef mp_ze_result_t (*mp_ze_pfnCommandListCreate_t)(mp_ze_context_handle_t, mp_ze_device_handle_t, const mp_ze_command_list_desc_t *, mp_ze_command_list_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnCommandListDestroy_t)(mp_ze_command_list_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnCommandListClose_t)(mp_ze_command_list_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnCommandListReset_t)(mp_ze_command_list_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnMemAllocHost_t)(mp_ze_context_handle_t, const mp_ze_host_mem_alloc_desc_t *, size_t, size_t, void **);
typedef mp_ze_result_t (*mp_ze_pfnMemFree_t)(mp_ze_context_handle_t, void *);

/* ZE_extension_graph function pointers matching intel/level-zero-npu-extensions v1.0 .. v1.20. */
typedef mp_ze_result_t (*mp_ze_pfnGraphCreate_ext_t)(
    mp_ze_context_handle_t, mp_ze_device_handle_t, const mp_ze_graph_desc_t *, mp_ze_graph_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphDestroy_ext_t)(mp_ze_graph_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnGraphGetProperties_ext_t)(
    mp_ze_graph_handle_t, mp_ze_graph_properties_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphSetArgumentValue_ext_t)(
    mp_ze_graph_handle_t, uint32_t, const void *);
typedef mp_ze_result_t (*mp_ze_pfnAppendGraphInitialize_ext_t)(
    mp_ze_command_list_handle_t, mp_ze_graph_handle_t, mp_ze_event_handle_t, uint32_t, mp_ze_event_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnAppendGraphExecute_ext_t)(
    mp_ze_command_list_handle_t, mp_ze_graph_handle_t, mp_ze_graph_profiling_query_handle_t,
    mp_ze_event_handle_t, uint32_t, mp_ze_event_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphGetNativeBinary_ext_t)(
    mp_ze_graph_handle_t, size_t *, uint8_t *);
typedef mp_ze_result_t (*mp_ze_pfnDeviceGetGraphProperties_ext_t)(
    mp_ze_device_handle_t, mp_ze_device_graph_properties_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphBuildLogGetString_ext_t)(
    mp_ze_graph_handle_t, uint32_t *, char *);
typedef mp_ze_result_t (*mp_ze_pfnGraphCreate_ext_2_t)(
    mp_ze_context_handle_t, mp_ze_device_handle_t, const mp_ze_graph_desc_2_t *, mp_ze_graph_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnDeviceGetGraphProperties_ext_2_t)(
    mp_ze_device_handle_t, mp_ze_device_graph_properties_2_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphGetNativeBinary_ext_2_t)(
    mp_ze_graph_handle_t, size_t *, const uint8_t **);
typedef mp_ze_result_t (*mp_ze_pfnGraphGetProperties_ext_2_t)(
    mp_ze_graph_handle_t, mp_ze_graph_properties_2_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphInitialize_ext_t)(mp_ze_graph_handle_t);
typedef mp_ze_result_t (*mp_ze_pfnGraphCreate_ext_3_t)(
    mp_ze_context_handle_t, mp_ze_device_handle_t, const mp_ze_graph_desc_2_t *, mp_ze_graph_handle_t *,
    mp_ze_graph_build_log_handle_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphGetProperties_ext_3_t)(
    mp_ze_graph_handle_t, mp_ze_graph_properties_3_t *);
typedef mp_ze_result_t (*mp_ze_pfnGraphBuildLogGetString_ext_2_t)(
    mp_ze_graph_build_log_handle_t, uint32_t *, char *);
typedef mp_ze_result_t (*mp_ze_pfnGraphBuildLogDestroy_ext_t)(
    mp_ze_graph_build_log_handle_t);

/* Full 30+ slot DDI table layout matching intel-level-zero-npu 1.39.1 (v1.20). */
typedef struct mp_ze_graph_dditable_ext_s {
    /* v1.0 */
    mp_ze_pfnGraphCreate_ext_t                 pfnCreate;
    mp_ze_pfnGraphDestroy_ext_t                pfnDestroy;
    mp_ze_pfnGraphGetProperties_ext_t          pfnGetProperties;
    void                                      *pfnGetArgumentProperties;
    mp_ze_pfnGraphSetArgumentValue_ext_t       pfnSetArgumentValue;
    mp_ze_pfnAppendGraphInitialize_ext_t       pfnAppendGraphInitialize;
    mp_ze_pfnAppendGraphExecute_ext_t          pfnAppendGraphExecute;
    mp_ze_pfnGraphGetNativeBinary_ext_t        pfnGetNativeBinary;
    mp_ze_pfnDeviceGetGraphProperties_ext_t    pfnDeviceGetGraphProperties;
    /* v1.1 */
    void                                      *pfnGraphGetArgumentMetadata;
    void                                      *pfnGetArgumentProperties2;
    /* v1.2 */
    void                                      *pfnGetArgumentProperties3;
    /* v1.3 */
    void                                      *pfnQueryNetworkCreate;
    void                                      *pfnQueryNetworkDestroy;
    void                                      *pfnQueryNetworkGetSupportedLayers;
    /* v1.4 */
    mp_ze_pfnGraphBuildLogGetString_ext_t      pfnBuildLogGetString;
    /* v1.5 */
    mp_ze_pfnGraphCreate_ext_2_t               pfnCreate2;
    void                                      *pfnQueryNetworkCreate2;
    void                                      *pfnQueryContextMemory;
    /* v1.6 */
    mp_ze_pfnDeviceGetGraphProperties_ext_2_t  pfnDeviceGetGraphProperties2;
    /* v1.7 */
    mp_ze_pfnGraphGetNativeBinary_ext_2_t      pfnGetNativeBinary2;
    /* v1.8 */
    mp_ze_pfnGraphGetProperties_ext_2_t        pfnGetProperties2;
    mp_ze_pfnGraphInitialize_ext_t             pfnGraphInitialize;
    /* v1.11 */
    void                                      *pfnCompilerGetSupportedOptions;
    void                                      *pfnCompilerIsOptionSupported;
    /* v1.12 */
    mp_ze_pfnGraphCreate_ext_3_t               pfnCreate3;
    mp_ze_pfnGraphGetProperties_ext_3_t        pfnGetProperties3;
    mp_ze_pfnGraphBuildLogGetString_ext_2_t    pfnBuildLogGetString2;
    mp_ze_pfnGraphBuildLogDestroy_ext_t        pfnBuildLogDestroy;
    /* v1.15 */
    mp_ze_pfnGraphSetArgumentValue_ext_t       pfnSetArgumentValue2;
    /* v1.16 */
    void                                      *pfnEvict;
    /* v1.20 */
    void                                      *pfnGetArgumentProperties4;
    void                                      *pfnGetArgumentNames;
} mp_ze_graph_dditable_ext_t;

/* ZE_extension_command_queue_npu (v1.0 .. v1.1). */
typedef enum mp_ze_structure_type_command_queue_npu_ext_e {
    MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT = 0x1,
    MP_ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2 = 0x2
} mp_ze_structure_type_command_queue_npu_ext_t;

typedef struct mp_ze_command_queue_desc_npu_ext_s {
    mp_ze_structure_type_command_queue_npu_ext_t stype;
    const void *pNext;
    bool turbo;
} mp_ze_command_queue_desc_npu_ext_t;

#define MP_ZE_NPU_COMMAND_QUEUE_OPTION_TURBO MP_ZE_BIT(0)

typedef struct mp_ze_command_queue_desc_npu_ext_2_s {
    mp_ze_structure_type_command_queue_npu_ext_t stype;
    const void *pNext;
    uint32_t options;
} mp_ze_command_queue_desc_npu_ext_2_t;

#ifdef __cplusplus
}
#endif

#endif /* SLUICE_ZE_GRAPH_EXT_MIN_H */
