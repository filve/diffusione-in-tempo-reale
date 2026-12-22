#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// cpp-httplib must include Winsock2 before other headers include windows.h.
#include "server_access.h"

#include "async_jobs.h"
#include "common/common.h"
#include "common/profile.h"
#include "common/resource_owners.hpp"
#include "guardian.h"
#include "model_catalog.h"
#include "recovery.h"
#include "routes.h"
#include "runtime.h"
#include "startup_calibration.h"

#ifdef HAVE_INDEX_HTML
#include "frontend/dist/gen_index_html.h"
#endif

// cpp-httplib treats a leading '@' as a Linux abstract socket; keep it a filesystem path.
static std::string unix_socket_bind_path(const std::string& address) {
    return address[0] == '@' ? "./" + address : address;
}

#ifdef _WIN32
static HANDLE bound_unix_socket_dir = INVALID_HANDLE_VALUE;
static std::filesystem::path bound_unix_socket_name;
static BY_HANDLE_FILE_INFORMATION bound_unix_socket_info;

static HANDLE open_bound_unix_socket(DWORD access) {
    std::wstring directory(MAX_PATH, L'\0');
    DWORD size = GetFinalPathNameByHandleW(bound_unix_socket_dir, directory.data(), DWORD(directory.size()), 0);
    if (size >= directory.size()) {
        directory.resize(size);
        size = GetFinalPathNameByHandleW(bound_unix_socket_dir, directory.data(), DWORD(directory.size()), 0);
    }
    if (size == 0 || size >= directory.size()) {
        return INVALID_HANDLE_VALUE;
    }
    directory.resize(size);
    const auto path = std::filesystem::path(directory) / bound_unix_socket_name;
    return CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
}

static bool remember_bound_unix_socket(const std::string& path) {
    const auto socket_path = std::filesystem::u8path(path);
    const auto directory   = socket_path.parent_path().empty() ? std::filesystem::path(L".") : socket_path.parent_path();
    bound_unix_socket_name = socket_path.filename();
    // Hold the directory used at bind time, so a retargeted junction or symlink cannot redirect cleanup.
    bound_unix_socket_dir = CreateFileW(directory.c_str(), FILE_READ_ATTRIBUTES,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    HANDLE handle         = open_bound_unix_socket(FILE_READ_ATTRIBUTES);
    if (handle == INVALID_HANDLE_VALUE) {
        return false;
    }
    FILE_ATTRIBUTE_TAG_INFO tag{};
    const bool found = GetFileInformationByHandle(handle, &bound_unix_socket_info) &&
                       GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                       tag.ReparseTag == IO_REPARSE_TAG_AF_UNIX;
    CloseHandle(handle);
    return found;
}

static void remove_bound_unix_socket() {
    HANDLE handle = open_bound_unix_socket(DELETE | FILE_READ_ATTRIBUTES);
    if (handle == INVALID_HANDLE_VALUE) {
        return;
    }
    // Delete through the handle that was checked, so a replaced entry is left alone.
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileInformationByHandle(handle, &info) &&
        info.dwVolumeSerialNumber == bound_unix_socket_info.dwVolumeSerialNumber &&
        info.nFileIndexHigh == bound_unix_socket_info.nFileIndexHigh &&
        info.nFileIndexLow == bound_unix_socket_info.nFileIndexLow) {
        FILE_DISPOSITION_INFO discard{TRUE};
        SetFileInformationByHandle(handle, FileDispositionInfo, &discard, sizeof(discard));
    }
    CloseHandle(handle);
}
#else
static int bound_unix_socket_dir = -1;
static std::string bound_unix_socket_name;
static struct stat bound_unix_socket_stat;

static bool remember_bound_unix_socket(const std::string& path) {
    const std::filesystem::path socket_path(path);
    const std::string directory = socket_path.parent_path().string();
    bound_unix_socket_name      = socket_path.filename().string();
    const char* directory_path  = directory.empty() ? "." : directory.c_str();
    // Hold the directory used at bind time, so a retargeted parent symlink cannot redirect cleanup.
    // Binding only needs write and search permission on the directory, so try a search-only open first.
#if defined(O_PATH)
    bound_unix_socket_dir = open(directory_path, O_PATH | O_DIRECTORY | O_CLOEXEC);
#elif defined(O_SEARCH)
    bound_unix_socket_dir = open(directory_path, O_SEARCH | O_DIRECTORY | O_CLOEXEC);
#endif
    if (bound_unix_socket_dir < 0) {
        bound_unix_socket_dir = open(directory_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    return bound_unix_socket_dir >= 0 &&
           fstatat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), &bound_unix_socket_stat, AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISSOCK(bound_unix_socket_stat.st_mode);
}

static void remove_bound_unix_socket() {
    struct stat current;
    if (fstatat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 &&
        current.st_dev == bound_unix_socket_stat.st_dev && current.st_ino == bound_unix_socket_stat.st_ino) {
        unlinkat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), 0);
    }
}
#endif

enum UnixSocketState {
    UNIX_SOCKET_UNTRACKED,
    UNIX_SOCKET_BINDING,
    UNIX_SOCKET_TRACKED,
};
static std::atomic<int> unix_socket_state{UNIX_SOCKET_UNTRACKED};

#ifdef _WIN32
static BOOL WINAPI remove_unix_socket_on_console_exit(DWORD event) {
    // Logoff and shutdown events do not stop a console program running as a service.
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT) {
        // This handler runs on its own thread, so let the bind and its tracking finish first.
        while (unix_socket_state == UNIX_SOCKET_BINDING) {
            Sleep(1);
        }
        if (unix_socket_state == UNIX_SOCKET_TRACKED) {
            remove_bound_unix_socket();
        }
    }
    // Return FALSE so the default handler still terminates the process.
    return FALSE;
}
#else
static const int unix_socket_cleanup_signals[] = {SIGINT, SIGTERM, SIGHUP};
static struct sigaction previous_signal_actions[std::size(unix_socket_cleanup_signals)];
static std::atomic<int> deferred_signal{0};

static void stop_on_signal(int sig) {
    if (unix_socket_state == UNIX_SOCKET_TRACKED) {
        remove_bound_unix_socket();
    }
    struct sigaction action = {};
    action.sa_handler       = SIG_DFL;
    sigemptyset(&action.sa_mask);
    sigaction(sig, &action, nullptr);
    raise(sig);
    // The default action is dropped for PID 1 in a container, so exit here.
    _exit(128 + sig);
}

static void remove_unix_socket_on_signal(int sig) {
    // Store the signal before reading the state. finish_unix_socket_cleanup() sets the state
    // before reading the signal, so one of the two always acts on it.
    deferred_signal = sig;
    if (unix_socket_state != UNIX_SOCKET_BINDING) {
        stop_on_signal(sig);
    }
}
#endif

// Install the handlers before binding. A signal that arrives while the socket is created
// is held until the socket is tracked, so it can still be removed.
static void begin_unix_socket_cleanup() {
    unix_socket_state = UNIX_SOCKET_BINDING;
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, TRUE);
#else
    struct sigaction action = {};
    action.sa_handler       = remove_unix_socket_on_signal;
    // Keep the signal unblocked in the handler, so raise() acts at once.
    action.sa_flags = SA_NODEFER;
    sigemptyset(&action.sa_mask);
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], nullptr, &previous_signal_actions[i]);
        // Keep signals the parent ignores, such as SIGINT for background jobs or SIGHUP under nohup.
        if (previous_signal_actions[i].sa_handler != SIG_IGN) {
            sigaction(unix_socket_cleanup_signals[i], &action, nullptr);
        }
    }
#endif
}

static void uninstall_unix_socket_cleanup() {
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, FALSE);
#else
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], &previous_signal_actions[i], nullptr);
    }
#endif
}

// Only track a socket this instance created. An occupied path fails to bind and is left alone.
static bool finish_unix_socket_cleanup(bool bound, const std::string& path) {
    const bool tracked = bound && remember_bound_unix_socket(path);
    unix_socket_state  = tracked ? UNIX_SOCKET_TRACKED : UNIX_SOCKET_UNTRACKED;
    if (!tracked) {
        uninstall_unix_socket_cleanup();
    }
#ifndef _WIN32
    const int sig = deferred_signal;
    if (sig != 0) {
        stop_on_signal(sig);
    }
#endif
    return tracked;
}

static void print_usage(const char* argv0, const std::vector<ArgOptions>& options_list) {
    std::cout << version_string() << "\n";
    std::cout << "Usage: " << argv0 << " [options]\n\n";
    std::cout << "Svr Options:\n";
    options_list[0].print();
    std::cout << "\nContext Options:\n";
    options_list[1].print();
    std::cout << "\nDefault Generation Options:\n";
    options_list[2].print();
}

static sd_profile::Level parse_args(int argc,
                                    const char** argv,
                                    SDSvrParams& svr_params,
                                    SDContextParams& ctx_params,
                                    SDGenerationParams& default_gen_params) {
    std::vector<ArgOptions> options_vec = {
        svr_params.get_options(),
        ctx_params.get_options(),
        default_gen_params.get_options(),
    };
    svr_params.add_access_options(options_vec[0], options_vec);

    if (!parse_options(argc, argv, options_vec)) {
        print_usage(argv[0], options_vec);
        exit(svr_params.normal_exit ? 0 : 1);
    }

    log_level = svr_params.log_level;
    log_color = svr_params.color;

    if (ctx_params.list_devices) {
        exit(ctx_params.print_devices() ? 0 : 1);
    }

    sd_profile::Level profile_level = sd_profile::Level::MAX;
    if (!svr_params.resolve_and_validate() ||
        !ctx_params.resolve_and_validate(IMG_GEN, /*require_model=*/false) ||
        !default_gen_params.resolve_and_validate(IMG_GEN,
                                                 ctx_params.lora_model_dir,
                                                 ctx_params.hires_upscalers_dir) ||
        !sd_profile::apply_from_options(ctx_params, default_gen_params, profile_level)) {
        print_usage(argv[0], options_vec);
        exit(1);
    }

    return profile_level;
}

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    SDSvrParams* svr_params = (SDSvrParams*)data;
    log_print(level, log, svr_params->log_level, svr_params->color);
}

int main(int argc, const char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << version_string() << "\n";
        return EXIT_SUCCESS;
    }
    SDSvrParams svr_params;
    SDContextParams ctx_params;
    // Preserve the CLI default while disabling cwd scans for sd-server.
    ctx_params.lora_model_dir.clear();
    SDGenerationParams default_gen_params;

    const sd_profile::Level profile_level = parse_args(argc, argv, svr_params, ctx_params, default_gen_params);
    const LogCallbackRegistration log_callback(sd_log_cb, &svr_params);

    LOG_VERBOSE("version: %s", version_string().c_str());
    LOG_VERBOSE("%s", sd_get_system_info());
    LOG_DEBUG("%s", svr_params.to_string().c_str());
    LOG_DEBUG("%s", ctx_params.to_string().c_str());
    LOG_DEBUG("%s", default_gen_params.to_string().c_str());

    if (!ctx_params.apply_device_health_option()) {
        return 1;
    }
    if (!ctx_params.register_rpc_devices()) {
        return 1;
    }
    ctx_params.rpc_servers.reset();

    const bool model_requested = !ctx_params.model_path.empty() || !ctx_params.diffusion_model_path.empty();
    ServerModels models;
    try {
        configure_server_file_access(models, svr_params, ctx_params);
    } catch (const std::exception& error) {
        LOG_ERROR("Context setup failed: %s", error.what());
        return 1;
    }

    Guardian guardian(svr_params.guardian);
    if (svr_params.guardian) {
        LOG_INFO("the guardian stops all work when a component is reported critical or device health excludes every GPU and the CPU (--guardian off to disable)");
    } else {
        LOG_INFO("the guardian is off: the server never stops all work by itself (device health still moves work between devices)");
    }

    ContextKeeper::Settings keeper_settings;
    keeper_settings.degradation      = !svr_params.disable_degradation;
    keeper_settings.cooldown_seconds = svr_params.degradation_cooldown;
    ContextKeeper::Hooks keeper_hooks;
    keeper_hooks.halted = [&guardian] { return guardian.evaluate().halted; };
    // Every context the keeper creates, after a step down too, reads files only where the server allows it, and
    // its DGL jobs show their progress on the console as well as in the job.
    keeper_hooks.create_context = [&models](const SDContextParams& params, GenerationFailure& failure) {
        SDCtxPtr ctx = create_context_from_params(params, failure);
        if (ctx == nullptr) {
            return ctx;
        }
        std::string problem;
        if (!apply_server_file_access(models, ctx.get())) {
            problem = std::string("could not restrict the file access of the context: ") + sd_get_last_error();
        }
        if (!problem.empty()) {
            failure         = GenerationFailure();
            failure.code    = SD_ERROR_UNKNOWN;
            failure.message = problem;
            ctx.reset();
        }
        return ctx;
    };
    sd_profile::Level base_level = profile_level;
    if (ctx_params.profile == "calibrate" && !model_requested) {
        LOG_WARN("profile calibrate needs a model given at start (-m or --diffusion-model): the server starts with the defaults of the engine");
    } else if (!calibrate_server_start(ctx_params, default_gen_params, keeper_hooks.create_context, base_level)) {
        return 1;
    }
    ContextKeeper keeper(ctx_params, base_level, keeper_settings, keeper_hooks);
    std::mutex sd_ctx_mutex;

    if (model_requested) {
        GenerationFailure failure;
        if (!keeper.start(failure)) {
            LOG_ERROR("the model could not be loaded: '%s' (%s: %s); check the model file and the logs above, then restart the server",
                      !ctx_params.model_path.empty() ? ctx_params.model_path.c_str()
                                                     : ctx_params.diffusion_model_path.c_str(),
                      sd_error_code_name(failure.code),
                      failure.message.c_str());
            return 1;
        }
        bool unknown_model = false;
        keeper.try_with_context([&unknown_model](sd_ctx_t* ctx) {
            unknown_model = std::string_view(sd_get_model_version_name(ctx)) == "Unknown";
        });
        if (unknown_model) {
            LOG_ERROR("Startup model validation failed: %s", sd_get_last_error());
            return 1;
        }
        if (ctx_params.eager_load.value_or(false)) {
            LOG_INFO("Loading startup model before listening");
            std::string preload_error;
            GenerationFailure preload_failure;
            const bool preloaded = keeper.with_context(
                [&preload_error](sd_ctx_t* ctx) {
                    if (sd_ctx_preload_models(ctx) == SD_STATUS_OK) {
                        return true;
                    }
                    preload_error = sd_get_last_error();
                    return false;
                },
                preload_failure);
            if (!preloaded) {
                LOG_ERROR("Startup model loading failed: %s",
                          !preload_error.empty() ? preload_error.c_str() : preload_failure.message.c_str());
                return 1;
            }
        }
        if (svr_params.disable_degradation) {
            LOG_INFO("a request that runs out of memory is answered with an error (--disable-degradation)");
        } else if (!keeper.can_step_down()) {
            LOG_INFO("a request that runs out of memory is answered with an error: no profile is lighter than %s",
                     keeper.describe_ladder().c_str());
        } else {
            LOG_INFO("a request that runs out of memory makes the server step down: %s", keeper.describe_ladder().c_str());
        }
        const std::string fallback_devices = keeper.describe_devices();
        if (!fallback_devices.empty()) {
            LOG_INFO("a device that fails is replaced by the next one before the cpu takes over: %s", fallback_devices.c_str());
        }
        const nlohmann::json health = keeper.health_json();
        LOG_INFO("the model runs on device '%s' with profile %s",
                 health["device"].get<std::string>().c_str(),
                 health["profile"].get<std::string>().c_str());
        if (!health["cpu_modules"].empty()) {
            LOG_WARN("the cpu does the work of: %s (the GPUs do the rest)", health["cpu_modules"].dump().c_str());
        }
    } else {
        LOG_WARN(
            "starting without a model: device and DGL script endpoints work, "
            "generation endpoints will report that no model is loaded "
            "(load one from the model catalog, or restart with -m/--diffusion-model)");
    }

    std::vector<LoraEntry> lora_cache;
    std::mutex lora_mutex;
    std::vector<UpscalerEntry> upscaler_cache;
    std::mutex upscaler_mutex;
    AsyncJobManager async_job_manager;
    async_job_manager.max_pending_jobs =
        static_cast<size_t>(svr_params.max_pending_jobs);
    async_job_manager.completed_ttl_seconds =
        static_cast<int64_t>(svr_params.completed_ttl_seconds);
    ServerRuntime runtime = {
        &keeper,
        &sd_ctx_mutex,
        &svr_params,
        &ctx_params,
        &default_gen_params,
        &lora_cache,
        &lora_mutex,
        &upscaler_cache,
        &upscaler_mutex,
        &async_job_manager,
        &models,
    };
    runtime.guardian = &guardian;

    try {
        initialize_server_models(runtime);
    } catch (const std::exception& e) {
        LOG_ERROR("model catalog initialization failed: %s", e.what());
        return 1;
    }

    std::thread async_worker(async_job_worker, std::ref(runtime));
    std::thread download_worker(download_job_worker, std::ref(runtime));
    guardian.watch([&runtime](const Guardian::State& state) { stop_work_for_guardian(runtime, state.reason); });

    SDHttpServer svr(svr_params);

    std::string index_html;
#ifdef HAVE_INDEX_HTML
    index_html.assign(reinterpret_cast<const char*>(index_html_bytes), index_html_size);
#else
    index_html = "Stable Diffusion Server is running";
#endif
    register_index_endpoints(svr, svr_params, index_html);
    register_media_view_endpoint(svr, svr_params.media_view, models.file_access.output);
    register_openai_api_endpoints(svr, runtime);
    register_sdapi_endpoints(svr, runtime);
    register_sdcpp_api_endpoints(svr, runtime);
    register_dgl_endpoints(svr, runtime);
    register_model_endpoints(svr, runtime);

    const bool unix_socket      = is_unix_socket_path(svr_params.listen_ip);
    const std::string bind_host = unix_socket ? unix_socket_bind_path(svr_params.listen_ip) : svr_params.listen_ip;
    if (unix_socket) {
        svr.set_address_family(AF_UNIX);
    }
    const std::string listen_address =
        unix_socket ? "unix:" + bind_host
                    : "http://" + bind_host + ":" + std::to_string(svr_params.listen_port);

    // cpp-httplib ignores the port for AF_UNIX, but port 0 makes it query the
    // bound IP port and fail.
    const int bind_port = unix_socket ? 1 : svr_params.listen_port;

    if (unix_socket) {
        begin_unix_socket_cleanup();
    }
    const bool bound          = svr.bind_to_port(bind_host, bind_port);
    const bool socket_cleanup = unix_socket && finish_unix_socket_cleanup(bound, bind_host);

    int exit_code = 0;
    if (bound) {
        if (unix_socket && !socket_cleanup) {
            LOG_WARN("cannot track %s, it will not be removed on exit", bind_host.c_str());
        }
        LOG_INFO("listening on: %s\n", listen_address.c_str());
        try {
            svr.listen_after_bind();
        } catch (const std::exception& error) {
            // The worker threads of the HTTP server could not be created, typically for lack of memory.
            LOG_ERROR("the HTTP server could not run: %s", error.what());
            exit_code = 1;
        }
        if (socket_cleanup) {
            remove_bound_unix_socket();
            uninstall_unix_socket_cleanup();
        }
    } else {
        LOG_ERROR("the server could not listen on %s; check that the address is free and valid", listen_address.c_str());
        exit_code = 1;
    }

    {
        std::lock_guard<std::mutex> lock(async_job_manager.mutex);
        async_job_manager.stop = true;
        for (auto& entry : async_job_manager.jobs)
            if (entry.second->kind == AsyncJobKind::DglDownload)
                entry.second->cancel.requested.store(true);
    }
    async_job_manager.cv.notify_all();
    async_job_manager.download_cv.notify_all();
    async_worker.join();
    download_worker.join();
    // The guardian outlives the runtime its watcher stops the work of.
    guardian.stop_watching();
    return exit_code;
}
