// Intel xe DRM GPU sysfs telemetry reader (pure C11 + POSIX, no sluicecore dependency).
#ifndef SLUICE_BRIDGE_GPU_SYSFS_H
#define SLUICE_BRIDGE_GPU_SYSFS_H

#include <pthread.h>
#include <stdint.h>

typedef struct {
    int64_t clock_mhz;      // -1 if unavailable
    int throttled;          // -1 unavailable, 0 not throttled, 1 throttled
    char reasons[128];      // "" if unavailable, "none" or comma-separated active reasons
} gpu_sysfs_sample;

typedef struct {
    char drm_root[256];
    char gt_dir[384];       // e.g. "<drm_root>/card1/device/tile0/gt0"
    int has_freq0;          // 1 if freq0/ subdir exists under gt_dir
    int probed;
    int available;
    double min_interval_sec; // default 0.5 (<= 2 Hz)
    double last_read_sec;
    int has_cached;
    gpu_sysfs_sample cached;
    pthread_mutex_t mu;
} gpu_sysfs_reader;

void gpu_sysfs_init(gpu_sysfs_reader *r, const char *drm_root); // NULL/empty -> "/sys/class/drm", min_interval_sec = 0.5
void gpu_sysfs_set_min_interval(gpu_sysfs_reader *r, double sec);
void gpu_sysfs_destroy(gpu_sysfs_reader *r);
int gpu_sysfs_read(gpu_sysfs_reader *r, gpu_sysfs_sample *out); // returns 1 if available, 0 if not; sets {-1, -1, ""} on failure

#endif
