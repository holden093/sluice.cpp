#pragma once
// SYCL backend memory (Y0). Only compiled with SLUICE_SYCL. This provides the device and queue, the import of
// the regions and expert cache pieces sluice allocates itself (locked anonymous mappings, imported into
// Level Zero at their own address), and a malloc_shared allocator for tests and scratch buffers.
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

// Finds the Intel GPU through Level Zero and creates one context and one queue. Once per process;
// returns 1 if a device is available, else 0 and sy_error() says why.
int sy_available(void);
const char *sy_error(void);
const char *sy_device_name(void);

// sycl::malloc_shared: returns memory both the CPU and SYCL kernels use, returned to the system by sy_free.
// NULL if the allocation fails. Sluice does not use it for the expert cache (those pieces are imported
// mappings); it is for tests and scratch buffers. sy_free waits for GPU work in the context, so free only
// where the GPU is idle.
void *sy_alloc_shared(size_t bytes);
void sy_free(void *p);
// Bytes of the allocation p points into, from p to its end (Level Zero address range), or 0.
size_t sy_usable_bytes(const void *p);
// Number of sy_free calls and of released imported regions so far (a free the cache did not count shows here).
size_t sy_free_calls(void);

// Imports memory sluice owns (page-aligned, e.g. map_locked) with
// ze_external_memmap_sysmem_ext_desc_t, so a kernel can use it at the same address. Always imports in
// 64 MiB chunks (yielding between chunks) to avoid long xe driver stalls. Returns the number of chunks,
// 0 on failure (sy_error says why). Multi-chunk imports still count as one live region in sy_live_imports().
// The region is imported once and released by sy_release_region before it is unmapped.
size_t sy_import_region(void *p, size_t bytes);
void sy_release_region(void *p);
// Releases an imported region and unmaps it, n bytes at p, at once. Opt-in workaround for the container's Level Zero
// driver (1.14.37020), which crashes at process exit when imported memory is munmapped less than about a second after
// zeMemFree (0.2 s and 0.5 s crash, 1 s and 2 s do not): with SLUICE_SYCL_UNMAP_DELAY_MS=2000 the munmap is deferred to
// a later sy_* call that finds the entry old enough, else to process exit. The host driver (26.35, L0 1.17) exits
// cleanly with the immediate munmap, so the default is no delay. Returns 1 if p was an imported region (then the
// unmap is handled here), 0 if the caller must munmap it itself.
int sy_unmap_region(void *p, size_t n);
// Regions imported and not yet released (for leak tests).
size_t sy_live_imports(void);
// Regions imported since the process started (never decreases): a free and re-import shows here, not in sy_live_imports.
size_t sy_total_imports(void);
// Bytes covered by the regions imported and not yet released (page-rounded).
size_t sy_live_import_bytes(void);

#ifdef __cplusplus
}
#endif
