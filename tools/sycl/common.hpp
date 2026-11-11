// Shared helpers for the SYCL trial: event timing, median, load average and package temperature.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

inline double ev_ms(sycl::event &e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
}

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

inline std::string conditions() {
    std::string out;
    std::ifstream la("/proc/loadavg");
    std::string a, b, c;
    la >> a >> b >> c;
    out = "load " + a + " " + b + " " + c;
    for (int z = 0; z < 20; z++) {
        std::ifstream t("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/type");
        std::string ty;
        if (!(t >> ty)) continue;
        if (ty != "x86_pkg_temp") continue;
        std::ifstream tv("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
        int mc = 0;
        tv >> mc;
        out += " pkg_temp_C " + std::to_string(mc / 1000.0);
    }
    return out;
}

// 3 warm-ups, then 5 timed runs; fn() submits the work and returns its event. Returns the median ms
// and prints every run.
template <class F>
double time_median(const char *what, F fn) {
    for (int i = 0; i < 3; i++) { auto e = fn(); e.wait(); }
    std::vector<double> t;
    for (int i = 0; i < 5; i++) { auto e = fn(); e.wait(); t.push_back(ev_ms(e)); }
    printf("  %s runs ms:", what);
    for (double x : t) printf(" %.4f", x);
    printf("  median %.4f  [%s]\n", median(t), conditions().c_str());
    return median(t);
}
