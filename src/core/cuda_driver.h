#ifndef __SD_CORE_CUDA_DRIVER_H__
#define __SD_CORE_CUDA_DRIVER_H__

#include <cstddef>

namespace sd::cuda_driver {

    // Compute capability of the CUDA device with this PCI bus id, read through the NVIDIA driver.
    // False when the driver is not installed or does not know the device.
    bool compute_capability(const char* pci_bus_id, int& major, int& minor);

    // The CUDA context current on the calling thread (a CUcontext), read through the NVIDIA driver.
    // False, leaving the argument unchanged, when the driver is not installed or cannot tell.
    bool current_context(void*& context);

    // Makes this CUDA context, or none when it is null, current on the calling thread.
    // False when the driver is not installed or refuses.
    bool set_current_context(void* context);

    enum class HostRegistration { Registered,
                                  OutOfMemory,
                                  Unavailable };

    // Page-locks bytes of host memory at ptr for every CUDA context, through the primary context of the device with
    // this PCI bus id, which stays retained until unregister_host_memory(). On success context and device name the
    // registration; otherwise they are left unchanged and nothing stays registered or retained.
    HostRegistration register_host_memory(const char* pci_bus_id, void* ptr, size_t bytes, void*& context, int& device);

    // Undoes register_host_memory() and releases the primary context it retained.
    // False, leaving the registration in place, when the driver is not installed or refuses.
    bool unregister_host_memory(void* context, int device, void* ptr);

}  // namespace sd::cuda_driver

#endif  // __SD_CORE_CUDA_DRIVER_H__
