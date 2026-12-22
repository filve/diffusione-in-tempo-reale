// A stand-in for the NVIDIA driver (libcuda.so.1) for test/cuda_driver_test.cpp. Built from the CUDA header, it
// exports the names the header binds, such as cuMemHostRegister_v2 and not the old cuMemHostRegister, so a loader
// that looks up an old name finds nothing and the test fails. It counts what the loader does through fake_cuda_state().
#include <cuda.h>
#include <string.h>

struct FakeCudaState {
    int retained;        // primary context retains minus releases
    int pushed;          // context pushes minus pops
    int registered;      // host registrations minus unregistrations
    void* last_pointer;  // the last memory registered
    size_t last_bytes;
    unsigned int last_flags;
    CUresult register_result;    // what cuMemHostRegister answers
    CUresult unregister_result;  // what cuMemHostUnregister answers
    CUcontext pushed_context;    // the context pushed last
};

static struct FakeCudaState state = {0, 0, 0, NULL, 0, 0, CUDA_SUCCESS, CUDA_SUCCESS, NULL};
static int primary_context;
static int other_context;
static CUcontext current = (CUcontext)&other_context;

#define FAKE_DEVICE 3
#define FAKE_PCI_BUS_ID "0000:01:00.0"

struct FakeCudaState* fake_cuda_state(void) {
    return &state;
}

CUcontext fake_cuda_primary_context(void) {
    return (CUcontext)&primary_context;
}

CUresult CUDAAPI cuInit(unsigned int flags) {
    return flags == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice* device, const char* pci_bus_id) {
    if (strcmp(pci_bus_id, FAKE_PCI_BUS_ID) != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    *device = FAKE_DEVICE;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice device) {
    if (device != FAKE_DEVICE)
        return CUDA_ERROR_INVALID_DEVICE;
    if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) {
        *value = 8;
    } else if (attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) {
        *value = 6;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext* context) {
    *context = current;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext context) {
    current = context;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice device) {
    if (device != FAKE_DEVICE)
        return CUDA_ERROR_INVALID_DEVICE;
    *context = (CUcontext)&primary_context;
    state.retained++;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice device) {
    if (device != FAKE_DEVICE || state.retained == 0)
        return CUDA_ERROR_INVALID_DEVICE;
    state.retained--;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPushCurrent(CUcontext context) {
    state.pushed++;
    state.pushed_context = context;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent(CUcontext* context) {
    if (state.pushed == 0)
        return CUDA_ERROR_INVALID_CONTEXT;
    state.pushed--;
    if (context)
        *context = state.pushed_context;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostRegister(void* pointer, size_t bytes, unsigned int flags) {
    if (state.pushed == 0 || state.pushed_context != (CUcontext)&primary_context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (state.register_result != CUDA_SUCCESS)
        return state.register_result;
    state.registered++;
    state.last_pointer = pointer;
    state.last_bytes   = bytes;
    state.last_flags   = flags;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostUnregister(void* pointer) {
    if (state.pushed == 0 || state.pushed_context != (CUcontext)&primary_context)
        return CUDA_ERROR_INVALID_CONTEXT;
    if (state.unregister_result != CUDA_SUCCESS)
        return state.unregister_result;
    if (state.registered == 0 || pointer != state.last_pointer)
        return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
    state.registered--;
    return CUDA_SUCCESS;
}
