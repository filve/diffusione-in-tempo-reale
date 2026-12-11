#include "weights/memory_budget.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

#include "core/backend_fit.h"

namespace sd::weights {

    int64_t HostMemory::available_bytes() const {
        if (physical_bytes < 0)
            return commit_bytes;
        return commit_bytes < 0 ? physical_bytes : std::min(physical_bytes, commit_bytes);
    }

    HostMemory available_host_memory() {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status)) {
            return {static_cast<int64_t>(status.ullAvailPhys), static_cast<int64_t>(status.ullAvailPageFile)};
        }
#elif defined(__linux__)
        std::ifstream meminfo("/proc/meminfo");
        std::string key, unit;
        int64_t kib = 0;
        while (meminfo >> key >> kib >> unit) {
            if (key == "MemAvailable:" && unit == "kB" && kib >= 0) {
                return {kib * 1024};
            }
        }
#elif defined(__APPLE__)
        const mach_port_t host = mach_host_self();
        vm_size_t page_size    = 0;
        vm_statistics64_data_t stats{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        const bool ok                = host_page_size(host, &page_size) == KERN_SUCCESS &&
                                       host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&stats, &count) == KERN_SUCCESS;
        mach_port_deallocate(mach_task_self(), host);
        if (ok) {
            return {static_cast<int64_t>((stats.free_count + uint64_t{stats.inactive_count}) * page_size)};
        }
#endif
        return {};
    }

    // Devices are listed in src/core/backend_fit.cpp, the same listing --auto-fit plans with.
    std::string select_default_backend(const sd::MaxVramAssignment& budgets, const AvailableVRAM& available_vram) {
        return sd::backend_fit::select_default_backend(budgets, available_vram);
    }

    std::string physical_device_key(ggml_backend_dev_t device) {
        return sd::backend_fit::physical_device_key(device);
    }

    std::vector<DeviceBudget> gpu_device_budgets(const sd::MaxVramAssignment& budgets, const AvailableVRAM& available_vram) {
        return sd::backend_fit::gpu_device_budgets(budgets, available_vram);
    }

}  // namespace sd::weights
