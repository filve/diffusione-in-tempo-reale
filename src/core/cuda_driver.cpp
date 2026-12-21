#include "core/cuda_driver.h"

#ifdef SD_USE_CUDA
#include <cuda.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
#else
#include <dlfcn.h>
#endif
#endif

namespace sd::cuda_driver {

#ifdef SD_USE_CUDA

    namespace {

        // The driver is looked up when it is needed instead of being linked: a library that imports it does
        // not load on a machine without an NVIDIA driver, and the CUDA module of a portable package is optional.
        struct Driver {
            CUresult(CUDAAPI* init)(unsigned int)                                   = nullptr;
            CUresult(CUDAAPI* device_by_pci_bus_id)(CUdevice*, const char*)         = nullptr;
            CUresult(CUDAAPI* device_attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
            CUresult(CUDAAPI* current_context)(CUcontext*)                          = nullptr;
            CUresult(CUDAAPI* set_current_context)(CUcontext)                       = nullptr;
            decltype(&cuDevicePrimaryCtxRetain) retain_primary_context              = nullptr;
            decltype(&cuDevicePrimaryCtxRelease) release_primary_context            = nullptr;
            decltype(&cuCtxPushCurrent) push_context                                = nullptr;
            decltype(&cuCtxPopCurrent) pop_context                                  = nullptr;
            decltype(&cuMemHostRegister) register_host                              = nullptr;
            decltype(&cuMemHostUnregister) unregister_host                          = nullptr;
        };

// cuda.h renames some functions to their current version, cuMemHostRegister to cuMemHostRegister_v2 for one, while
// the driver still exports the old ones with their old arguments: look up the name that linking would bind.
#define SD_CUDA_DRIVER_NAME(function) SD_CUDA_DRIVER_STRING(function)
#define SD_CUDA_DRIVER_STRING(name) #name

#ifdef _WIN32
        using Handle = HMODULE;

        Handle open_driver() {
            return LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        }

        template <typename Function>
        Function find_function(Handle handle, const char* name) {
            return reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(handle, name)));
        }
#else
        using Handle = void*;

        Handle open_driver() {
            return dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        }

        template <typename Function>
        Function find_function(Handle handle, const char* name) {
            return reinterpret_cast<Function>(dlsym(handle, name));
        }
#endif

        const Driver& driver() {
            static const Driver loaded = [] {
                Driver found;
                if (Handle handle = open_driver()) {
                    found.init                 = find_function<decltype(found.init)>(handle, "cuInit");
                    found.device_by_pci_bus_id = find_function<decltype(found.device_by_pci_bus_id)>(handle, "cuDeviceGetByPCIBusId");
                    found.device_attribute     = find_function<decltype(found.device_attribute)>(handle, "cuDeviceGetAttribute");
                    found.current_context      = find_function<decltype(found.current_context)>(handle, "cuCtxGetCurrent");
                    found.set_current_context  = find_function<decltype(found.set_current_context)>(handle, "cuCtxSetCurrent");
                    found.retain_primary_context =
                        find_function<decltype(found.retain_primary_context)>(handle, SD_CUDA_DRIVER_NAME(cuDevicePrimaryCtxRetain));
                    found.release_primary_context =
                        find_function<decltype(found.release_primary_context)>(handle, SD_CUDA_DRIVER_NAME(cuDevicePrimaryCtxRelease));
                    found.push_context    = find_function<decltype(found.push_context)>(handle, SD_CUDA_DRIVER_NAME(cuCtxPushCurrent));
                    found.pop_context     = find_function<decltype(found.pop_context)>(handle, SD_CUDA_DRIVER_NAME(cuCtxPopCurrent));
                    found.register_host   = find_function<decltype(found.register_host)>(handle, SD_CUDA_DRIVER_NAME(cuMemHostRegister));
                    found.unregister_host = find_function<decltype(found.unregister_host)>(handle, SD_CUDA_DRIVER_NAME(cuMemHostUnregister));
                }
                return found;
            }();
            return loaded;
        }

    }  // namespace

    bool compute_capability(const char* pci_bus_id, int& major, int& minor) {
        const Driver& cuda = driver();
        if (pci_bus_id == nullptr || cuda.init == nullptr || cuda.device_by_pci_bus_id == nullptr || cuda.device_attribute == nullptr) {
            return false;
        }
        CUdevice device;
        return cuda.init(0) == CUDA_SUCCESS &&
               cuda.device_by_pci_bus_id(&device, pci_bus_id) == CUDA_SUCCESS &&
               cuda.device_attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) == CUDA_SUCCESS &&
               cuda.device_attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) == CUDA_SUCCESS;
    }

    bool current_context(void*& context) {
        const Driver& cuda = driver();
        CUcontext current  = nullptr;
        if (cuda.current_context == nullptr || cuda.current_context(&current) != CUDA_SUCCESS) {
            return false;
        }
        context = current;
        return true;
    }

    bool set_current_context(void* context) {
        const Driver& cuda = driver();
        return cuda.set_current_context != nullptr && cuda.set_current_context(static_cast<CUcontext>(context)) == CUDA_SUCCESS;
    }

    HostRegistration register_host_memory(const char* pci_bus_id, void* ptr, size_t bytes, void*& context, int& device) {
        const Driver& cuda = driver();
        // Without a way back, memory is not registered at all.
        if (pci_bus_id == nullptr || cuda.device_by_pci_bus_id == nullptr || cuda.retain_primary_context == nullptr ||
            cuda.release_primary_context == nullptr || cuda.push_context == nullptr || cuda.pop_context == nullptr ||
            cuda.register_host == nullptr || cuda.unregister_host == nullptr) {
            return HostRegistration::Unavailable;
        }
        CUdevice found_device;
        CUcontext primary = nullptr;
        if (cuda.device_by_pci_bus_id(&found_device, pci_bus_id) != CUDA_SUCCESS ||
            cuda.retain_primary_context(&primary, found_device) != CUDA_SUCCESS) {
            return HostRegistration::Unavailable;
        }
        CUresult status = cuda.push_context(primary);
        if (status == CUDA_SUCCESS) {
            status           = cuda.register_host(ptr, bytes, CU_MEMHOSTREGISTER_PORTABLE);
            CUcontext popped = nullptr;
            cuda.pop_context(&popped);
        }
        if (status != CUDA_SUCCESS) {
            cuda.release_primary_context(found_device);
            return status == CUDA_ERROR_OUT_OF_MEMORY ? HostRegistration::OutOfMemory : HostRegistration::Unavailable;
        }
        context = primary;
        device  = found_device;
        return HostRegistration::Registered;
    }

    bool unregister_host_memory(void* context, int device, void* ptr) {
        const Driver& cuda = driver();
        if (context == nullptr || cuda.push_context == nullptr || cuda.pop_context == nullptr ||
            cuda.unregister_host == nullptr || cuda.release_primary_context == nullptr) {
            return false;
        }
        CUcontext primary = static_cast<CUcontext>(context);
        if (cuda.push_context(primary) != CUDA_SUCCESS) {
            return false;
        }
        const CUresult status = cuda.unregister_host(ptr);
        cuda.pop_context(&primary);
        if (status != CUDA_SUCCESS) {
            return false;
        }
        cuda.release_primary_context(device);
        return true;
    }

#else

    bool compute_capability(const char*, int&, int&) {
        return false;
    }

    bool current_context(void*&) {
        return false;
    }

    bool set_current_context(void*) {
        return false;
    }

    HostRegistration register_host_memory(const char*, void*, size_t, void*&, int&) {
        return HostRegistration::Unavailable;
    }

    bool unregister_host_memory(void*, int, void*) {
        return false;
    }

#endif

}  // namespace sd::cuda_driver
