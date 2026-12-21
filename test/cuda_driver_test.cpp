// Test of the NVIDIA driver loaded at run time (src/core/cuda_driver.cpp), built with SD_USE_CUDA and the CUDA
// header but without a GPU: test/cuda_driver_test.sh runs it once with test/fake_cuda_driver.c as libcuda.so.1 and
// once with no driver at all.
//
//   fake: the compute capability and the current context come from the driver; a host registration goes through
//         the primary context of the device, portable, with pushes and pops balanced and the context retained until
//         it is undone; out of memory and other refusals release the context and say which they were.
//   none: every call says the driver is not there and changes nothing, so the library starts without it.
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda.h>

#include "core/cuda_driver.h"

namespace {

    int failures = 0;

    void check(bool condition, const char* message) {
        std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", message);
        if (!condition)
            failures++;
    }

    struct FakeCudaState {
        int retained;
        int pushed;
        int registered;
        void* last_pointer;
        size_t last_bytes;
        unsigned int last_flags;
        CUresult register_result;
        CUresult unregister_result;
        CUcontext pushed_context;
    };

    using sd::cuda_driver::HostRegistration;

    int run_with_fake_driver() {
        int major = 0, minor = 0;
        check(sd::cuda_driver::compute_capability("0000:01:00.0", major, minor) && major == 8 && minor == 6,
              "the compute capability comes from the driver");
        void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto state_of = library ? reinterpret_cast<FakeCudaState* (*)()>(dlsym(library, "fake_cuda_state")) : nullptr;
        auto primary  = library ? reinterpret_cast<CUcontext (*)()>(dlsym(library, "fake_cuda_primary_context")) : nullptr;
        if (!state_of || !primary) {
            check(false, "the loader opened the fake driver");
            return 1;
        }
        FakeCudaState& state = *state_of();

        void* current = nullptr;
        check(sd::cuda_driver::current_context(current) && current != nullptr && current != primary(),
              "the current context comes from the driver");

        std::vector<char> memory(4096);
        void* context = nullptr;
        int device    = -1;
        check(sd::cuda_driver::register_host_memory("0000:01:00.0", memory.data(), memory.size(), context, device) ==
                  HostRegistration::Registered,
              "host memory registers through the device of the PCI bus id");
        check(context == primary() && device == 3, "the registration names the primary context and the device");
        check(state.registered == 1 && state.last_pointer == memory.data() && state.last_bytes == memory.size(),
              "the driver registered that memory, all of it");
        check(state.last_flags == CU_MEMHOSTREGISTER_PORTABLE, "for every context (portable)");
        check(state.pushed == 0, "the primary context was pushed and popped again");
        check(state.retained == 1, "and stays retained while the memory is registered");

        state.unregister_result = CUDA_ERROR_INVALID_VALUE;
        check(!sd::cuda_driver::unregister_host_memory(context, device, memory.data()),
              "an unregistration the driver refuses says so");
        check(state.registered == 1 && state.retained == 1 && state.pushed == 0,
              "and leaves the registration and the context in place");
        state.unregister_result = CUDA_SUCCESS;
        check(sd::cuda_driver::unregister_host_memory(context, device, memory.data()), "the memory unregisters");
        check(state.registered == 0 && state.retained == 0 && state.pushed == 0,
              "and the primary context is released, with pushes and pops balanced");

        void* untouched_context = &state;
        int untouched_device    = 42;
        state.register_result   = CUDA_ERROR_OUT_OF_MEMORY;
        check(sd::cuda_driver::register_host_memory("0000:01:00.0", memory.data(), memory.size(), untouched_context,
                                                    untouched_device) == HostRegistration::OutOfMemory,
              "a registration out of memory says so");
        check(state.retained == 0 && state.pushed == 0 && untouched_context == &state && untouched_device == 42,
              "and releases the context, leaving the caller's values alone");
        state.register_result = CUDA_ERROR_INVALID_VALUE;
        check(sd::cuda_driver::register_host_memory("0000:01:00.0", memory.data(), memory.size(), untouched_context,
                                                    untouched_device) == HostRegistration::Unavailable &&
                  state.retained == 0,
              "another refusal means unavailable, and releases the context too");
        state.register_result = CUDA_SUCCESS;
        check(sd::cuda_driver::register_host_memory("0000:09:00.0", memory.data(), memory.size(), untouched_context,
                                                    untouched_device) == HostRegistration::Unavailable &&
                  state.retained == 0,
              "a PCI bus id the driver does not know is unavailable, with no context retained");
        check(sd::cuda_driver::register_host_memory(nullptr, memory.data(), memory.size(), untouched_context,
                                                    untouched_device) == HostRegistration::Unavailable,
              "no PCI bus id is unavailable");
        check(!sd::cuda_driver::unregister_host_memory(nullptr, 3, memory.data()), "nothing to unregister without a context");
        return failures == 0 ? 0 : 1;
    }

    int run_without_driver() {
        if (void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)) {
            dlclose(library);
            std::printf("skipped: this machine has an NVIDIA driver\n");
            return 0;
        }
        int major = -1, minor = -1;
        check(!sd::cuda_driver::compute_capability("0000:01:00.0", major, minor) && major == -1 && minor == -1,
              "no compute capability without a driver");
        void* current = &major;
        check(!sd::cuda_driver::current_context(current) && current == &major,
              "no current context without a driver, and the argument unchanged");
        check(!sd::cuda_driver::set_current_context(nullptr), "no context to set without a driver");
        std::vector<char> memory(4096);
        void* context = &minor;
        int device    = 7;
        check(sd::cuda_driver::register_host_memory("0000:01:00.0", memory.data(), memory.size(), context, device) ==
                      HostRegistration::Unavailable &&
                  context == &minor && device == 7,
              "host registration is unavailable without a driver, and changes nothing");
        check(!sd::cuda_driver::unregister_host_memory(&minor, 7, memory.data()), "nor can anything be unregistered");
        return failures == 0 ? 0 : 1;
    }

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "fake") == 0) {
        return run_with_fake_driver();
    }
    if (argc == 2 && std::strcmp(argv[1], "none") == 0) {
        return run_without_driver();
    }
    std::fprintf(stderr, "usage: %s fake|none (see test/cuda_driver_test.sh)\n", argv[0]);
    return 2;
}
