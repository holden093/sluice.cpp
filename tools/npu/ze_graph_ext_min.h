/*
 * Minimal vendored Intel Level Zero NPU extension definitions.
 *
 * Adapted from intel/level-zero-npu-extensions (MIT License,
 * Copyright (C) 2021-2026 Intel Corporation):
 *   - ze_graph_ext.h (v1.0 .. v1.20 DDI table layout, ABI verified against
 *     intel-level-zero-npu 1.39.1 / libze_intel_npu.so.1)
 *   - ze_command_queue_npu_ext.h (v1.0 .. v1.1)
 *
 * Requires <level_zero/ze_api.h> (provides ZE_extension_external_memmap_sysmem,
 * ze_external_memmap_sysmem_ext_desc_t, and core Level Zero types).
 */
#ifndef SLUICE_ZE_GRAPH_EXT_MIN_H
#define SLUICE_ZE_GRAPH_EXT_MIN_H

#include <level_zero/ze_api.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef ZE_GRAPH_EXT_NAME
#define ZE_GRAPH_EXT_NAME "ZE_extension_graph"
#endif

#ifndef ZE_COMMAND_QUEUE_NPU_EXT_NAME
#define ZE_COMMAND_QUEUE_NPU_EXT_NAME "ZE_extension_command_queue_npu"
#endif

#ifndef ZE_PROFILING_DATA_EXT_NAME
#define ZE_PROFILING_DATA_EXT_NAME "ZE_extension_profiling_data"
#endif

#ifndef ZE_MAX_GRAPH_ARGUMENT_NAME
#define ZE_MAX_GRAPH_ARGUMENT_NAME 256
#endif

#ifndef ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE
#define ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE 5
#endif

#ifndef ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8
#define ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8 8
#endif

#ifndef ZE_MAX_GRAPH_TENSOR_NAMES_SIZE
#define ZE_MAX_GRAPH_TENSOR_NAMES_SIZE 32
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _ze_graph_handle_t *ze_graph_handle_t;
typedef struct _ze_graph_build_log_handle_t *ze_graph_build_log_handle_t;
typedef struct _ze_graph_query_network_handle_t *ze_graph_query_network_handle_t;
typedef struct _ze_graph_profiling_query_handle_t *ze_graph_profiling_query_handle_t;

typedef enum _ze_graph_ext_version_t {
    ZE_GRAPH_EXT_VERSION_1_0 = ZE_MAKE_VERSION(1, 0),
    ZE_GRAPH_EXT_VERSION_1_20 = ZE_MAKE_VERSION(1, 20),
    ZE_GRAPH_EXT_VERSION_FORCE_UINT32 = 0x7fffffff
} ze_graph_ext_version_t;

typedef enum _ze_graph_format_t {
    ZE_GRAPH_FORMAT_NATIVE = 0x1,
    ZE_GRAPH_FORMAT_NGRAPH_LITE = 0x2,
    ZE_GRAPH_FORMAT_FORCE_UINT32 = 0x7fffffff
} ze_graph_format_t;

typedef struct _ze_graph_compiler_version_info_t {
    uint16_t major;
    uint16_t minor;
} ze_graph_compiler_version_info_t;

typedef struct _ze_graph_version_info_t {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} ze_graph_version_info_t;

typedef enum _ze_structure_type_graph_ext_t {
    ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES = 0x1,
    ZE_STRUCTURE_TYPE_GRAPH_DESC = 0x2,
    ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES = 0x3,
    ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES = 0x4,
    ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_2 = 0xC,
    ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3 = 0xD,
    ZE_STRUCTURE_TYPE_GRAPH_DESC_2 = 0xE,
    ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2 = 0xF,
    ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2 = 0x10,
    ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3 = 0x11,
    ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4 = 0x12,
    ZE_STRUCTURE_TYPE_GRAPH_FORCE_UINT32 = 0x7fffffff
} ze_structure_type_graph_ext_t;

typedef enum _ze_graph_flags_t {
    ZE_GRAPH_FLAG_NONE = 0x0,
    ZE_GRAPH_FLAG_DISABLE_CACHING = ZE_BIT(0),
    ZE_GRAPH_FLAG_ENABLE_PROFILING = ZE_BIT(1),
    ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT = ZE_BIT(2),
    ZE_GRAPH_FLAG_SECURE_COMPILE = ZE_BIT(3),
    ZE_GRAPH_FLAG_OPTIMIZE_FOR_DYNAMIC_SHAPES = ZE_BIT(4),
    ZE_GRAPH_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_graph_flags_t;

typedef enum _ze_graph_init_stage_t {
    ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE = 0x1,
    ZE_GRAPH_STAGE_INITIALIZE = 0x2,
    ZE_GRAPH_STAGE_FORCE_UINT32 = 0x7fffffff
} ze_graph_init_stage_t;

typedef enum _ze_npu_options_type_t {
    ZE_NPU_COMPILER_OPTIONS = 0x1,
    ZE_NPU_DRIVER_OPTIONS = 0x2,
    ZE_NPU_OPTIONS_FORCE_UINT32 = 0x7fffffff
} ze_npu_options_type_t;

typedef enum _ze_graph_memory_query_type_t {
    ZE_GRAPH_QUERY_MEMORY_DDR = 0x01,
    ZE_GRAPH_QUERY_MEMORY_DRIVER_CACHE = 0x02,
    ZE_GRAPH_QUERY_MEMORY_PROGRAM_CACHE = 0x03,
    ZE_GRAPH_QUERY_MEMORY_FORCE_UINT32 = 0x7fffffff
} ze_graph_memory_query_type_t;

typedef struct _ze_graph_memory_query_t {
    uint64_t total;
    uint64_t allocated;
} ze_graph_memory_query_t;

typedef uint32_t ze_graph_properties_flags_t;
typedef enum _ze_graph_properties_flag_t {
    ZE_GRAPH_PROPERTIES_FLAG_LOADED_FROM_CACHE = ZE_BIT(0),
    ZE_GRAPH_PROPERTIES_FLAG_COMPILED = ZE_BIT(1),
    ZE_GRAPH_PROPERTIES_FLAG_PRE_COMPILED = ZE_BIT(2),
    ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION = ZE_BIT(3),
    ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED = ZE_BIT(4),
    ZE_GRAPH_PROPERTIES_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_graph_properties_flag_t;

typedef struct _ze_device_graph_properties_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    ze_graph_ext_version_t graphExtensionVersion;
    ze_graph_compiler_version_info_t compilerVersion;
    ze_graph_format_t graphFormatsSupported;
    uint32_t maxOVOpsetVersionSupported;
} ze_device_graph_properties_t;

typedef struct _ze_device_graph_properties_2_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    ze_graph_ext_version_t graphExtensionVersion;
    ze_graph_compiler_version_info_t compilerVersion;
    ze_graph_format_t graphFormatsSupported;
    uint32_t maxOVOpsetVersionSupported;
    ze_graph_version_info_t elfVersion;
    ze_graph_version_info_t runtimeVersion;
} ze_device_graph_properties_2_t;

typedef struct _ze_graph_desc_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    ze_graph_format_t format;
    size_t inputSize;
    const uint8_t *pInput;
    const char *pBuildFlags;
} ze_graph_desc_t;

typedef struct _ze_graph_desc_2_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    ze_graph_format_t format;
    size_t inputSize;
    const uint8_t *pInput;
    const char *pBuildFlags;
    uint32_t flags;
} ze_graph_desc_2_t;

typedef struct _ze_graph_properties_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
} ze_graph_properties_t;

typedef struct _ze_graph_properties_2_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
    ze_graph_init_stage_t initStageRequired;
} ze_graph_properties_2_t;

typedef struct _ze_graph_properties_3_t {
    ze_structure_type_graph_ext_t stype;
    void *pNext;
    uint32_t numGraphArgs;
    ze_graph_init_stage_t initStageRequired;
    ze_graph_properties_flags_t flags;
} ze_graph_properties_3_t;

/* Function pointer types matching intel/level-zero-npu-extensions v1.0 .. v1.20. */
typedef ze_result_t (ZE_APICALL *ze_pfnGraphCreate_ext_t)(
    ze_context_handle_t, ze_device_handle_t, const ze_graph_desc_t *, ze_graph_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphDestroy_ext_t)(ze_graph_handle_t);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetProperties_ext_t)(
    ze_graph_handle_t, ze_graph_properties_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetArgumentProperties_ext_t)(
    ze_graph_handle_t, uint32_t, void *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphSetArgumentValue_ext_t)(
    ze_graph_handle_t, uint32_t, const void *);
typedef ze_result_t (ZE_APICALL *ze_pfnAppendGraphInitialize_ext_t)(
    ze_command_list_handle_t, ze_graph_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnAppendGraphExecute_ext_t)(
    ze_command_list_handle_t, ze_graph_handle_t, ze_graph_profiling_query_handle_t,
    ze_event_handle_t, uint32_t, ze_event_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetNativeBinary_ext_t)(
    ze_graph_handle_t, size_t *, uint8_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnDeviceGetGraphProperties_ext_t)(
    ze_device_handle_t, ze_device_graph_properties_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphBuildLogGetString_ext_t)(
    ze_graph_handle_t, uint32_t *, char *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphCreate_ext_2_t)(
    ze_context_handle_t, ze_device_handle_t, const ze_graph_desc_2_t *, ze_graph_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphQueryNetworkCreate_ext_2_t)(
    ze_context_handle_t, ze_device_handle_t, const ze_graph_desc_2_t *,
    ze_graph_query_network_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphQueryContextMemory_ext_t)(
    ze_context_handle_t, ze_graph_memory_query_type_t, ze_graph_memory_query_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnDeviceGetGraphProperties_ext_2_t)(
    ze_device_handle_t, ze_device_graph_properties_2_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetNativeBinary_ext_2_t)(
    ze_graph_handle_t, size_t *, const uint8_t **);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetProperties_ext_2_t)(
    ze_graph_handle_t, ze_graph_properties_2_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphInitialize_ext_t)(ze_graph_handle_t);
typedef ze_result_t (ZE_APICALL *ze_pfnGetSupportedOptions_ext_t)(
    ze_device_handle_t, ze_npu_options_type_t, size_t *, char *);
typedef ze_result_t (ZE_APICALL *ze_pfnIsOptionSupported_ext_t)(
    ze_device_handle_t, ze_npu_options_type_t, const char *, const char *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphCreate_ext_3_t)(
    ze_context_handle_t, ze_device_handle_t, const ze_graph_desc_2_t *, ze_graph_handle_t *,
    ze_graph_build_log_handle_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetProperties_ext_3_t)(
    ze_graph_handle_t, ze_graph_properties_3_t *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphBuildLogGetString_ext_2_t)(
    ze_graph_build_log_handle_t, uint32_t *, char *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphBuildLogDestroy_ext_t)(
    ze_graph_build_log_handle_t);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphEvict_ext_t)(ze_graph_handle_t);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetArgumentProperties_ext_4_t)(
    ze_graph_handle_t, uint32_t, void *);
typedef ze_result_t (ZE_APICALL *ze_pfnGraphGetArgumentNames_ext_t)(
    ze_graph_handle_t, uint32_t, uint32_t, size_t *, char *);

/* Full 30-slot DDI table layout matching intel-level-zero-npu 1.39.1 (v1.20). */
typedef struct _ze_graph_dditable_ext_t {
    /* v1.0 */
    ze_pfnGraphCreate_ext_t                 pfnCreate;
    ze_pfnGraphDestroy_ext_t                pfnDestroy;
    ze_pfnGraphGetProperties_ext_t          pfnGetProperties;
    ze_pfnGraphGetArgumentProperties_ext_t  pfnGetArgumentProperties;
    ze_pfnGraphSetArgumentValue_ext_t       pfnSetArgumentValue;
    ze_pfnAppendGraphInitialize_ext_t       pfnAppendGraphInitialize;
    ze_pfnAppendGraphExecute_ext_t          pfnAppendGraphExecute;
    ze_pfnGraphGetNativeBinary_ext_t        pfnGetNativeBinary;
    ze_pfnDeviceGetGraphProperties_ext_t    pfnDeviceGetGraphProperties;
    /* v1.1 */
    void                                   *pfnGraphGetArgumentMetadata;
    void                                   *pfnGetArgumentProperties2;
    /* v1.2 */
    void                                   *pfnGetArgumentProperties3;
    /* v1.3 */
    void                                   *pfnQueryNetworkCreate;
    void                                   *pfnQueryNetworkDestroy;
    void                                   *pfnQueryNetworkGetSupportedLayers;
    /* v1.4 */
    ze_pfnGraphBuildLogGetString_ext_t      pfnBuildLogGetString;
    /* v1.5 */
    ze_pfnGraphCreate_ext_2_t               pfnCreate2;
    ze_pfnGraphQueryNetworkCreate_ext_2_t   pfnQueryNetworkCreate2;
    ze_pfnGraphQueryContextMemory_ext_t     pfnQueryContextMemory;
    /* v1.6 */
    ze_pfnDeviceGetGraphProperties_ext_2_t  pfnDeviceGetGraphProperties2;
    /* v1.7 */
    ze_pfnGraphGetNativeBinary_ext_2_t      pfnGetNativeBinary2;
    /* v1.8 */
    ze_pfnGraphGetProperties_ext_2_t        pfnGetProperties2;
    ze_pfnGraphInitialize_ext_t             pfnGraphInitialize;
    /* v1.11 */
    ze_pfnGetSupportedOptions_ext_t         pfnCompilerGetSupportedOptions;
    ze_pfnIsOptionSupported_ext_t           pfnCompilerIsOptionSupported;
    /* v1.12 */
    ze_pfnGraphCreate_ext_3_t               pfnCreate3;
    ze_pfnGraphGetProperties_ext_3_t        pfnGetProperties3;
    ze_pfnGraphBuildLogGetString_ext_2_t    pfnBuildLogGetString2;
    ze_pfnGraphBuildLogDestroy_ext_t        pfnBuildLogDestroy;
    /* v1.15 */
    ze_pfnGraphSetArgumentValue_ext_t       pfnSetArgumentValue2;
    /* v1.16 */
    ze_pfnGraphEvict_ext_t                  pfnEvict;
    /* v1.20 */
    ze_pfnGraphGetArgumentProperties_ext_4_t pfnGetArgumentProperties4;
    ze_pfnGraphGetArgumentNames_ext_t       pfnGetArgumentNames;
} ze_graph_dditable_ext_t;

/* ZE_extension_command_queue_npu (v1.0 .. v1.1) */
typedef enum _ze_structure_type_command_queue_npu_ext_t {
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT = 0x1,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2 = 0x2,
} ze_structure_type_command_queue_npu_ext_t;

typedef struct _ze_command_queue_desc_npu_ext_t {
    ze_structure_type_command_queue_npu_ext_t stype;
    const void *pNext;
    bool turbo;
} ze_command_queue_desc_npu_ext_t;

typedef uint32_t ze_npu_command_queue_options_t;
typedef enum _ze_npu_command_queue_option_t {
    ZE_NPU_COMMAND_QUEUE_OPTION_TURBO = ZE_BIT(0),
    ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC = ZE_BIT(1),
    ZE_NPU_COMMAND_QUEUE_OPTIONS_FORCE_UINT32 = 0x7fffffff
} ze_npu_command_queue_option_t;

typedef struct _ze_command_queue_desc_npu_ext_2_t {
    ze_structure_type_command_queue_npu_ext_t stype;
    const void *pNext;
    ze_npu_command_queue_options_t options;
} ze_command_queue_desc_npu_ext_2_t;

#ifdef __cplusplus
}
#endif

#endif /* SLUICE_ZE_GRAPH_EXT_MIN_H */
