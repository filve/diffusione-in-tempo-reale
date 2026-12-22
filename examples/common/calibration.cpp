#include "calibration.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <thread>
#include <utility>

namespace fs = std::filesystem;

namespace sd_calibration {

    namespace {

        using sd_profile::Level;

        constexpr int PLAN_FORMAT         = 1;
        constexpr size_t MAX_PLANS        = 32;
        constexpr int MAX_TRIAL_STEPS     = 4;
        constexpr double SLOWER_TOLERANCE = 1.03;
        // Over the limit, peaks this many points apart count as equal: so small a difference can come from the
        // other programs alone.
        constexpr double PEAK_TOLERANCE = 2.0;
        // The first step of a pass pays the warm-up, so the steps after it may be up to twice as fast.
        constexpr double FIRST_STEP_SHARE = 0.5;
        constexpr double MiB              = 1024.0 * 1024.0;
        constexpr double GiB              = 1024.0 * 1024.0 * 1024.0;

        const char* const TRIAL_PROMPT = "a photograph of a lake in the mountains at sunrise";

        double median(std::vector<double> values) {
            if (values.empty()) {
                return 0;
            }
            std::sort(values.begin(), values.end());
            const size_t middle = values.size() / 2;
            return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
        }

        double peak(const Trial& trial) {
            return std::max(trial.gpu_peak_percent, trial.ram_peak_percent);
        }

        bool within(const Trial& trial, int limit_percent) {
            return trial.ok && peak(trial) <= limit_percent;
        }

        bool recoverable(sd_error_code_t code) {
            return code == SD_ERROR_OUT_OF_MEMORY || code == SD_ERROR_SHARED_MEMORY || code == SD_ERROR_BACKEND;
        }

        sd_error_code_t error_from_name(const std::string& name) {
            for (int code = SD_ERROR_NONE; code <= SD_ERROR_SHARED_MEMORY; ++code) {
                if (name == sd_error_code_name(static_cast<sd_error_code_t>(code))) {
                    return static_cast<sd_error_code_t>(code);
                }
            }
            return SD_ERROR_UNKNOWN;
        }

        std::string utc_now() {
            const std::time_t now = std::time(nullptr);
            std::tm parts{};
#ifdef _WIN32
            gmtime_s(&parts, &now);
#else
            gmtime_r(&now, &parts);
#endif
            char text[32];
            std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &parts);
            return text;
        }

        // The files of the model, by option; the upscaler is left out, it runs after the generation.
        std::vector<std::pair<const char*, std::string*>> model_files(SDContextParams& ctx) {
            return {{"model", &ctx.model_path},
                    {"diffusion_model", &ctx.diffusion_model_path},
                    {"high_noise_diffusion_model", &ctx.high_noise_diffusion_model_path},
                    {"uncond_diffusion_model", &ctx.uncond_diffusion_model_path},
                    {"clip_l", &ctx.clip_l_path},
                    {"clip_g", &ctx.clip_g_path},
                    {"clip_vision", &ctx.clip_vision_path},
                    {"t5xxl", &ctx.t5xxl_path},
                    {"llm", &ctx.llm_path},
                    {"llm_vision", &ctx.llm_vision_path},
                    {"tokenizer", &ctx.tokenizer},
                    {"embeddings_connectors", &ctx.embeddings_connectors_path},
                    {"vae", &ctx.vae_path},
                    {"audio_vae", &ctx.audio_vae_path},
                    {"audio_encoder", &ctx.audio_encoder_path},
                    {"taesd", &ctx.taesd_path},
                    {"control_net", &ctx.control_net_path},
                    {"ip_adapter", &ctx.ip_adapter_path},
                    {"motion_module", &ctx.motion_module_path},
                    {"photo_maker", &ctx.photo_maker_path},
                    {"pulid_weights", &ctx.pulid_weights_path}};
        }

        nlohmann::json describe_file(const char* option, const std::string& path) {
            std::error_code error;
            const fs::path file            = fs::u8path(path);
            fs::path absolute              = fs::absolute(file, error);
            absolute                       = error ? file : absolute.lexically_normal();
            const auto size                = fs::file_size(file, error);
            const int64_t bytes            = error ? -1 : static_cast<int64_t>(size);
            const auto modified            = fs::last_write_time(file, error);
            const long long modified_count = error ? 0 : static_cast<long long>(modified.time_since_epoch().count());
            return {{"option", option}, {"path", absolute.u8string()}, {"bytes", bytes}, {"modified", modified_count}};
        }

        nlohmann::json read_plans(const std::string& path) {
            if (path.empty()) {
                return nullptr;
            }
            std::ifstream in(fs::u8path(path), std::ios::binary);
            if (!in) {
                return nullptr;
            }
            nlohmann::json document = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
            if (!document.is_object() || !document.contains("format") || document["format"] != PLAN_FORMAT ||
                !document.contains("plans") || !document["plans"].is_array()) {
                return nullptr;
            }
            return document;
        }

        bool write_plans(const std::string& path, const nlohmann::json& document) {
            std::error_code error;
            const fs::path target = fs::u8path(path);
            if (target.has_parent_path()) {
                fs::create_directories(target.parent_path(), error);
            }
            fs::path temporary = target;
            temporary += ".tmp";
            {
                std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
                if (!out) {
                    return false;
                }
                out << document.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
                if (!out) {
                    return false;
                }
            }
            fs::rename(temporary, target, error);
            if (error) {
                fs::remove(temporary, error);
                return false;
            }
            return true;
        }

        nlohmann::json trial_to_json(const Trial& trial) {
            nlohmann::json item = {{"candidate", candidate_name(trial.candidate)},
                                   {"ok", trial.ok},
                                   {"seconds", trial.seconds},
                                   {"requested_steps", trial.requested_steps},
                                   {"sampled_steps", trial.sampled_steps},
                                   {"step_seconds", trial.step_seconds},
                                   {"gpu_peak_percent", trial.gpu_peak_percent},
                                   {"ram_peak_percent", trial.ram_peak_percent}};
            if (!trial.ok) {
                item["error"]   = trial.error_name;
                item["message"] = trial.message;
            }
            return item;
        }

        bool trial_from_json(const nlohmann::json& item, Trial& trial) {
            if (!item.is_object() || !item.contains("candidate") || !item["candidate"].is_string() ||
                !parse_candidate(item["candidate"].get<std::string>(), trial.candidate)) {
                return false;
            }
            try {
                trial.ok               = item.at("ok").get<bool>();
                trial.seconds          = item.at("seconds").get<double>();
                trial.requested_steps  = item.at("requested_steps").get<int>();
                trial.sampled_steps    = item.at("sampled_steps").get<int>();
                trial.step_seconds     = item.at("step_seconds").get<double>();
                trial.gpu_peak_percent = item.at("gpu_peak_percent").get<double>();
                trial.ram_peak_percent = item.at("ram_peak_percent").get<double>();
                trial.error_name       = item.value("error", std::string());
                trial.message          = item.value("message", std::string());
            } catch (const std::exception&) {
                return false;
            }
            trial.error = trial.ok ? SD_ERROR_NONE : error_from_name(trial.error_name);
            return true;
        }

        // Reads the memory in the background while a trial runs.
        class Sampler {
        public:
            Sampler(Recorder& recorder, const std::function<MemoryReading()>& read, int interval_ms) {
                if (interval_ms <= 0) {
                    return;
                }
                thread_ = std::thread([this, &recorder, read, interval_ms] {
                    std::unique_lock<std::mutex> lock(mutex_);
                    while (!done_) {
                        lock.unlock();
                        recorder.on_memory(read());
                        lock.lock();
                        wake_.wait_for(lock, std::chrono::milliseconds(interval_ms), [this] { return done_; });
                    }
                });
            }

            ~Sampler() {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    done_ = true;
                }
                wake_.notify_all();
                if (thread_.joinable()) {
                    thread_.join();
                }
            }

            Sampler(const Sampler&)            = delete;
            Sampler& operator=(const Sampler&) = delete;

        private:
            std::mutex mutex_;
            std::condition_variable wake_;
            bool done_ = false;
            std::thread thread_;
        };

        Hooks with_defaults(Hooks hooks) {
            if (!hooks.read_memory) {
                hooks.read_memory = read_memory;
            }
            if (!hooks.seconds) {
                hooks.seconds = [] {
                    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                };
            }
            if (!hooks.warm_up) {
                hooks.warm_up = warm_up_model_files;
            }
            if (!hooks.probe) {
                hooks.probe = sd_profile::probe;
            }
            return hooks;
        }

        void prepare_request(SDGenerationParams& gen, int steps) {
            gen.sample_params.sample_steps = steps;
            if (gen.high_noise_sample_params.sample_steps && *gen.high_noise_sample_params.sample_steps > steps) {
                gen.high_noise_sample_params.sample_steps = steps;
            }
            if (gen.hires_steps && *gen.hires_steps > steps) {
                gen.hires_steps = steps;
            }
            gen.batch_count = 1;
            if (gen.prompt.empty()) {
                gen.prompt = TRIAL_PROMPT;
            }
        }

        std::string fingerprint(const SDContextParams& ctx, const SDGenerationParams& gen) {
            return ctx.to_string() + (gen.vae_tiling_params.enabled.value_or(false) ? "|tiled" : "");
        }

        // too_slow: stopped by its deadline, which is a measurement and not a failure of the request.
        Trial run_trial(const Candidate& candidate, const SDContextParams& ctx, const SDGenerationParams& gen, int steps, double deadline_seconds, const Settings& settings, const Hooks& hooks, bool& too_slow) {
            too_slow = false;
            Trial trial;
            trial.candidate       = candidate;
            trial.requested_steps = steps;
            Recorder recorder;
            recorder.on_memory(hooks.read_memory());
            const double start = hooks.seconds();
            if (std::isfinite(deadline_seconds)) {
                recorder.set_deadline(start + deadline_seconds, hooks.seconds);
            }
            sd_error_code_t error = SD_ERROR_NONE;
            std::string message;
            bool ok = false;
            {
                Sampler sampler(recorder, hooks.read_memory, settings.sample_interval_ms);
                ok = hooks.run(ctx, gen, recorder, error, message);
            }
            trial.seconds = hooks.seconds() - start;
            recorder.on_memory(hooks.read_memory());
            recorder.fill(trial);
            trial.ok = ok;
            if (!ok) {
                if (recorder.stopped_for_time()) {
                    too_slow    = true;
                    trial.error = SD_ERROR_CANCELLED;
                    char text[160];
                    snprintf(text, sizeof(text), "stopped after %.1f s, bound to take longer than the whole request with the fastest profile",
                             trial.seconds);
                    trial.message = text;
                } else {
                    trial.error   = error == SD_ERROR_NONE ? SD_ERROR_UNKNOWN : error;
                    trial.message = message;
                }
                trial.error_name = sd_error_code_name(trial.error);
            }
            return trial;
        }

    }  // namespace

    bool operator==(const Candidate& a, const Candidate& b) {
        return a.level == b.level && a.offload == b.offload;
    }

    bool operator!=(const Candidate& a, const Candidate& b) {
        return !(a == b);
    }

    std::string candidate_name(const Candidate& candidate) {
        std::string name = sd_profile::level_name(candidate.level);
        if (candidate.offload) {
            name += "+offload";
        }
        return name;
    }

    bool parse_candidate(const std::string& name, Candidate& candidate) {
        static const std::string suffix = "+offload";
        std::string level_name          = name;
        bool offload                    = false;
        if (level_name.size() > suffix.size() &&
            level_name.compare(level_name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            offload = true;
            level_name.resize(level_name.size() - suffix.size());
        }
        for (Level level : {Level::MAX, Level::BALANCED, Level::LITE, Level::LITE_DISK, Level::LITE_HYBRID, Level::LITE_CPU}) {
            if (level_name == sd_profile::level_name(level)) {
                candidate = {level, offload};
                return true;
            }
        }
        return false;
    }

    std::vector<Candidate> candidates(const sd_profile::Resources& resources) {
        const Level level  = sd_profile::choose(resources);
        const bool gpu     = resources.gpu_free > 0;
        const int64_t need = sd_profile::memory_needed(resources.model_bytes);
        switch (level) {
            case Level::MAX:
                return {{Level::MAX, false}};
            case Level::BALANCED:
                // When the weights spill from the GPU into the RAM, keeping them all in RAM, or moving the text
                // encoder to the CPU, can leave the GPU enough room to be faster.
                if (gpu && need > resources.gpu_free) {
                    return {{Level::BALANCED, false}, {Level::LITE, false}, {Level::LITE, true}, {Level::LITE_HYBRID, false}};
                }
                return {{Level::BALANCED, false}, {Level::LITE, false}};
            default:
                if (!gpu) {
                    return {{Level::LITE, false}, {Level::LITE_DISK, false}};
                }
                return {{Level::LITE, false}, {Level::LITE, true}, {Level::LITE_HYBRID, false}, {Level::LITE_DISK, false}};
        }
    }

    bool next_lighter(const Candidate& last, bool has_gpu, Candidate& next) {
        if (last.level == Level::LITE_CPU) {
            return false;
        }
        const Level level = sd_profile::lighter(last.level);
        if (!has_gpu && level >= Level::LITE_HYBRID) {
            return false;
        }
        next = {level, false};
        return true;
    }

    void apply(const Candidate& candidate, SDContextParams& ctx, SDGenerationParams& gen) {
        sd_profile::apply(candidate.level, ctx, gen, /*respect_explicit=*/true);
        if (candidate.offload && !option_was_given("--offload-to-cpu")) {
            ctx.offload_params_to_cpu = true;
        }
    }

    int trial_steps(int steps) {
        return std::max(1, std::min(steps, MAX_TRIAL_STEPS));
    }

    double predict_seconds(const Trial& trial, int steps) {
        if (!trial.ok) {
            return std::numeric_limits<double>::infinity();
        }
        const double ratio   = static_cast<double>(steps) / std::max(trial.requested_steps, 1);
        const double missing = std::max(0.0, trial.sampled_steps * (ratio - 1.0));
        return trial.seconds + missing * trial.step_seconds;
    }

    Choice choose(const std::vector<Trial>& trials, int steps, int limit_percent) {
        Choice choice;
        int fastest = -1;
        for (size_t i = 0; i < trials.size(); ++i) {
            if (within(trials[i], limit_percent) &&
                (fastest < 0 || predict_seconds(trials[i], steps) < predict_seconds(trials[fastest], steps))) {
                fastest = static_cast<int>(i);
            }
        }
        if (fastest >= 0) {
            int best           = fastest;
            const double bound = predict_seconds(trials[fastest], steps) * SLOWER_TOLERANCE;
            for (size_t i = 0; i < trials.size(); ++i) {
                if (within(trials[i], limit_percent) && predict_seconds(trials[i], steps) <= bound && peak(trials[i]) < peak(trials[best])) {
                    best = static_cast<int>(i);
                }
            }
            choice.index        = best;
            choice.within_limit = true;
            return choice;
        }
        int lowest = -1;
        for (size_t i = 0; i < trials.size(); ++i) {
            if (trials[i].ok && (lowest < 0 || peak(trials[i]) < peak(trials[lowest]))) {
                lowest = static_cast<int>(i);
            }
        }
        if (lowest < 0) {
            return choice;
        }
        choice.index       = lowest;
        const double bound = peak(trials[lowest]) + PEAK_TOLERANCE;
        for (size_t i = 0; i < trials.size(); ++i) {
            if (trials[i].ok && peak(trials[i]) <= bound &&
                predict_seconds(trials[i], steps) < predict_seconds(trials[choice.index], steps)) {
                choice.index = static_cast<int>(i);
            }
        }
        return choice;
    }

    MemoryReading read_memory() {
        MemoryReading reading;
        const size_t count = sd_get_device_count();
        for (size_t i = 0; i < count; ++i) {
            sd_device_info_t info;
            if (!sd_get_device_info(i, &info)) {
                continue;
            }
            // An integrated GPU draws on the RAM, which is read on its own.
            if ((info.type == SD_DEVICE_TYPE_GPU || info.type == SD_DEVICE_TYPE_ACCEL) && info.total_memory_bytes > 0) {
                const double used   = 1.0 - static_cast<double>(info.free_memory_bytes) / static_cast<double>(info.total_memory_bytes);
                reading.gpu_percent = std::max(reading.gpu_percent, 100.0 * used);
            }
        }
        sd_system_memory_t memory;
        if (sd_get_system_memory(&memory) && memory.total_bytes > 0 && memory.available_bytes > 0) {
            reading.ram_percent = 100.0 * (1.0 - static_cast<double>(memory.available_bytes) / static_cast<double>(memory.total_bytes));
        }
        return reading;
    }

    void Recorder::on_progress(const sd_generation_progress_t& event) {
        std::function<void()> cancel;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            double still = 0;  // what the pass still needs at the pace of its steps so far
            if (event.stage != nullptr && std::strcmp(event.stage, "sampling") == 0 && event.stage_data != nullptr) {
                const auto* sampling = static_cast<const sd_sampling_progress_t*>(event.stage_data);
                const double left    = static_cast<double>(std::max<int64_t>(0, event.total - event.completed));
                if (event.completed == 0) {
                    sampled_steps_ += static_cast<int>(event.total);
                } else if (event.completed == 1) {
                    first_steps_.push_back(sampling->step_seconds);
                    still = left * sampling->step_seconds * FIRST_STEP_SHARE;
                } else {
                    later_steps_.push_back(sampling->step_seconds);
                    still = left * median(later_steps_);
                }
            }
            if (!stopped_ && cancel_ && seconds_ && seconds_() + still > deadline_) {
                stopped_ = true;
                cancel   = cancel_;
            }
        }
        if (cancel) {
            cancel();
        }
    }

    void Recorder::on_memory(const MemoryReading& reading) {
        std::lock_guard<std::mutex> lock(mutex_);
        gpu_peak_ = std::max(gpu_peak_, reading.gpu_percent);
        ram_peak_ = std::max(ram_peak_, reading.ram_percent);
    }

    void Recorder::progress_callback(const sd_generation_progress_t* event, void* recorder) {
        if (event != nullptr && recorder != nullptr) {
            static_cast<Recorder*>(recorder)->on_progress(*event);
        }
    }

    void Recorder::set_cancel(std::function<void()> cancel) {
        std::lock_guard<std::mutex> lock(mutex_);
        cancel_ = std::move(cancel);
    }

    void Recorder::set_deadline(double deadline, std::function<double()> seconds) {
        std::lock_guard<std::mutex> lock(mutex_);
        deadline_ = deadline;
        seconds_  = std::move(seconds);
    }

    bool Recorder::stopped_for_time() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stopped_;
    }

    void Recorder::fill(Trial& trial) const {
        std::lock_guard<std::mutex> lock(mutex_);
        trial.sampled_steps    = sampled_steps_;
        trial.step_seconds     = later_steps_.empty() ? median(first_steps_) : median(later_steps_);
        trial.gpu_peak_percent = gpu_peak_;
        trial.ram_peak_percent = ram_peak_;
    }

    Machine read_machine() {
        Machine machine;
        machine.engine = version_string();
        for (size_t i = 0; i < sd_get_device_count(); ++i) {
            sd_device_info_t info;
            if (sd_get_device_info(i, &info)) {
                machine.devices.push_back(info);
            }
        }
        sd_system_memory_t memory;
        if (sd_get_system_memory(&memory)) {
            machine.ram_total_bytes = memory.total_bytes;
        }
        return machine;
    }

    nlohmann::json make_key(const Machine& machine, const SDContextParams& ctx, const SDGenerationParams& gen, const std::string& mode) {
        nlohmann::json devices = nlohmann::json::array();
        for (const sd_device_info_t& device : machine.devices) {
            devices.push_back({{"name", device.name},
                               {"description", device.description},
                               {"type", sd_device_type_name(device.type)},
                               {"total_mib", static_cast<int64_t>(device.total_memory_bytes / MiB)}});
        }

        // The files are in the key with their absolute path, size and time; the options keep the rest, so the
        // same files reached through another relative path give the same key.
        SDContextParams options = ctx;
        nlohmann::json models   = nlohmann::json::array();
        for (const auto& [option, path] : model_files(options)) {
            if (!path->empty()) {
                models.push_back(describe_file(option, *path));
                path->clear();
            }
        }
        options.esrgan_path.clear();

        nlohmann::json loras = nlohmann::json::array();
        for (const auto& [path, multiplier] : gen.lora_map) {
            loras.push_back({path, multiplier});
        }
        for (const auto& [path, multiplier] : gen.high_noise_lora_map) {
            loras.push_back({"high_noise:" + path, multiplier});
        }

        const nlohmann::json request = {{"mode", mode},
                                        {"width", gen.width.value_or(0)},
                                        {"height", gen.height.value_or(0)},
                                        {"frames", gen.video_frames.value_or(0)},
                                        {"hires", gen.hires_enabled.value_or(false)},
                                        {"hires_scale", gen.hires_scale.value_or(0.f)},
                                        {"hires_width", gen.hires_width.value_or(0)},
                                        {"hires_height", gen.hires_height.value_or(0)},
                                        {"init_image", !gen.init_image_path.empty()},
                                        {"end_image", !gen.end_image_path.empty()},
                                        {"mask", !gen.mask_image_path.empty()},
                                        {"control_image", !gen.control_image_path.empty()},
                                        {"control_video", !gen.control_video_path.empty()},
                                        {"reference_images", gen.ref_image_paths.size()},
                                        {"reference_videos", gen.ref_video_paths.size()},
                                        {"cfg_scale", gen.sample_params.guidance.txt_cfg},
                                        {"image_cfg_scale", gen.sample_params.guidance.img_cfg},
                                        {"vae_tiling", gen.vae_tiling_params.enabled},
                                        {"loras", loras}};

        return {{"engine", machine.engine},
                {"devices", devices},
                {"ram_total_gib", static_cast<int64_t>(machine.ram_total_bytes / GiB)},
                {"models", models},
                {"request", request},
                {"options", options.to_string()}};
    }

    std::string default_plan_path() {
        fs::path base;
#ifdef _WIN32
        const wchar_t* local = _wgetenv(L"LOCALAPPDATA");
        if (local != nullptr && *local != L'\0') {
            base = fs::path(local);
        }
#elif defined(__APPLE__)
        const char* home = std::getenv("HOME");
        if (home != nullptr && *home != '\0') {
            base = fs::path(home) / "Library" / "Caches";
        }
#else
        const char* cache = std::getenv("XDG_CACHE_HOME");
        const char* home  = std::getenv("HOME");
        if (cache != nullptr && *cache != '\0') {
            base = fs::path(cache);
        } else if (home != nullptr && *home != '\0') {
            base = fs::path(home) / ".cache";
        }
#endif
        if (base.empty()) {
            return "";
        }
        return (base / "stable-diffusion.cpp" / "calibration.json").u8string();
    }

    bool load_plan(const std::string& path, const nlohmann::json& key, std::vector<Trial>& trials, std::string* measured) {
        const nlohmann::json document = read_plans(path);
        if (document.is_null()) {
            return false;
        }
        for (const nlohmann::json& plan : document["plans"]) {
            if (!plan.is_object() || !plan.contains("key") || plan["key"] != key) {
                continue;
            }
            if (!plan.contains("trials") || !plan["trials"].is_array()) {
                return false;
            }
            std::vector<Trial> loaded;
            for (const nlohmann::json& item : plan["trials"]) {
                Trial trial;
                if (!trial_from_json(item, trial)) {
                    return false;
                }
                loaded.push_back(std::move(trial));
            }
            trials = std::move(loaded);
            if (measured != nullptr) {
                *measured = plan.contains("measured") && plan["measured"].is_string() ? plan["measured"].get<std::string>() : "";
            }
            return true;
        }
        return false;
    }

    bool save_plan(const std::string& path, const nlohmann::json& key, const std::vector<Trial>& trials) {
        if (path.empty()) {
            return false;
        }
        nlohmann::json items = nlohmann::json::array();
        for (const Trial& trial : trials) {
            items.push_back(trial_to_json(trial));
        }
        nlohmann::json plans = nlohmann::json::array();
        plans.push_back({{"key", key}, {"measured", utc_now()}, {"trials", items}});
        const nlohmann::json document = read_plans(path);
        if (!document.is_null()) {
            for (const nlohmann::json& plan : document["plans"]) {
                if (plans.size() >= MAX_PLANS) {
                    break;
                }
                if (plan.is_object() && plan.contains("key") && plan["key"] != key) {
                    plans.push_back(plan);
                }
            }
        }
        return write_plans(path, {{"format", PLAN_FORMAT}, {"plans", plans}});
    }

    bool forget_plan(const std::string& path, const nlohmann::json& key) {
        const nlohmann::json document = read_plans(path);
        if (document.is_null()) {
            return false;
        }
        nlohmann::json plans = nlohmann::json::array();
        for (const nlohmann::json& plan : document["plans"]) {
            if (plan.is_object() && plan.contains("key") && plan["key"] != key) {
                plans.push_back(plan);
            }
        }
        return write_plans(path, {{"format", PLAN_FORMAT}, {"plans", plans}});
    }

    void last_failure(sd_error_code_t& error, std::string& message) {
        char text[4096] = {};
        error           = sd_get_last_error_code(text, sizeof(text));
        if (error == SD_ERROR_NONE) {
            error = SD_ERROR_UNKNOWN;
        }
        message = text;
    }

    bool run_trial_on(sd_ctx_t* ctx, Recorder& recorder, const std::function<sd_result_t*(sd_ctx_t*)>& generate, sd_error_code_t& error, std::string& message) {
        const sd_progress_options_t options{true, {"none", 0, false, false}};
        if (sd_ctx_set_progress_callback(ctx, Recorder::progress_callback, &recorder, &options) != SD_STATUS_OK) {
            last_failure(error, message);
            return false;
        }
        recorder.set_cancel([ctx] { sd_cancel_generation(ctx, SD_CANCEL_ALL); });
        sd_result_t* result = generate(ctx);
        const bool ok       = result != nullptr;
        if (!ok) {
            last_failure(error, message);
        }
        sd_result_free(result);
        recorder.set_cancel(nullptr);
        sd_ctx_set_progress_callback(ctx, nullptr, nullptr, nullptr);
        return ok;
    }

    sd_result_t* generate_image(sd_ctx_t* ctx, SDGenerationParams gen) {
        sd_result_t* result = nullptr;
        if (!generate_sd_image(ctx, gen.to_image_opt(), &result)) {
            sd_result_free(result);
            return nullptr;
        }
        return result;
    }

    void warm_up_model_files(const SDContextParams& ctx) {
        SDContextParams copy = ctx;
        std::vector<fs::path> files;
        uint64_t total = 0;
        for (const auto& entry : model_files(copy)) {
            const std::string* path = entry.second;
            if (path->empty()) {
                continue;
            }
            std::error_code error;
            const fs::path file = fs::u8path(*path);
            if (fs::is_regular_file(file, error)) {
                total += fs::file_size(file, error);
                files.push_back(file);
            }
        }
        sd_system_memory_t memory;
        if (files.empty() || !sd_get_system_memory(&memory) || memory.available_bytes == 0 || total > memory.available_bytes / 2) {
            return;
        }
        LOG_INFO("calibration: reading the model files once (%.1f GiB), so that every trial finds them in the cache of the system",
                 total / GiB);
        std::vector<char> buffer(8u << 20);
        for (const fs::path& file : files) {
            std::ifstream in(file, std::ios::binary);
            while (in.read(buffer.data(), static_cast<std::streamsize>(buffer.size())) || in.gcount() > 0) {
            }
        }
    }

    Outcome calibrate(const SDContextParams& ctx, const SDGenerationParams& gen, const nlohmann::json& key, const Settings& settings, const Hooks& given) {
        Outcome outcome;
        if (!given.run) {
            outcome.failure = "no way to run a trial";
            return outcome;
        }
        const Hooks hooks = with_defaults(given);
        const int steps   = std::max(settings.steps, 1);

        if (!settings.remeasure && !settings.plan_path.empty()) {
            std::vector<Trial> saved;
            std::string measured;
            if (load_plan(settings.plan_path, key, saved, &measured)) {
                const Choice choice = choose(saved, steps, settings.limit_percent);
                if (choice.index >= 0) {
                    outcome.chosen       = true;
                    outcome.candidate    = saved[choice.index].candidate;
                    outcome.within_limit = choice.within_limit;
                    outcome.reused       = true;
                    outcome.measured     = measured;
                    outcome.trials       = std::move(saved);
                    return outcome;
                }
            }
        }

        const sd_profile::Resources resources = hooks.probe(ctx);
        const bool has_gpu                    = resources.gpu_free > 0;
        const std::vector<Candidate> queue    = candidates(resources);
        // A custom schedule fixes the number of steps, so the trial runs all of it.
        const int requested = gen.custom_sigmas ? steps : trial_steps(steps);
        hooks.warm_up(ctx);

        std::vector<std::string> tried;
        Candidate lightest = queue.front();
        size_t next        = 0;
        while (outcome.trials.size() < settings.max_trials) {
            Candidate candidate;
            if (next < queue.size()) {
                candidate = queue[next++];
            } else if (choose(outcome.trials, steps, settings.limit_percent).within_limit ||
                       !next_lighter(lightest, has_gpu, candidate)) {
                break;
            }
            if (candidate.level > lightest.level) {
                lightest = candidate;
            }

            SDContextParams trial_ctx    = ctx;
            SDGenerationParams trial_gen = gen;
            apply(candidate, trial_ctx, trial_gen);
            const std::string print = fingerprint(trial_ctx, trial_gen);
            if (std::find(tried.begin(), tried.end(), print) != tried.end()) {
                continue;
            }
            tried.push_back(print);
            prepare_request(trial_gen, requested);

            double best = std::numeric_limits<double>::infinity();
            for (const Trial& done : outcome.trials) {
                best = std::min(best, predict_seconds(done, steps));
            }
            LOG_INFO("calibration: trial %zu, profile %s, %d steps", outcome.trials.size() + 1, candidate_name(candidate).c_str(), requested);
            bool too_slow     = false;
            const Trial trial = run_trial(candidate, trial_ctx, trial_gen, requested, best, settings, hooks, too_slow);
            outcome.trials.push_back(trial);
            if (!trial.ok && !too_slow && !recoverable(trial.error)) {
                outcome.request_broken = true;
                outcome.failure        = trial.message.empty() ? trial.error_name : trial.message;
                return outcome;
            }
        }

        const Choice choice = choose(outcome.trials, steps, settings.limit_percent);
        if (choice.index < 0) {
            outcome.failure = "no profile could run the request on this machine";
            for (auto it = outcome.trials.rbegin(); it != outcome.trials.rend(); ++it) {
                if (!it->message.empty()) {
                    outcome.failure += " (" + candidate_name(it->candidate) + ": " + it->message + ")";
                    break;
                }
            }
            return outcome;
        }
        outcome.chosen       = true;
        outcome.candidate    = outcome.trials[choice.index].candidate;
        outcome.within_limit = choice.within_limit;
        if (!settings.plan_path.empty() && !save_plan(settings.plan_path, key, outcome.trials)) {
            LOG_WARN("calibration: the measurements could not be saved to '%s'; the next run measures again", settings.plan_path.c_str());
        }
        return outcome;
    }

    std::vector<std::string> describe(const Outcome& outcome, const Settings& settings) {
        std::vector<std::string> lines;
        const int steps = std::max(settings.steps, 1);
        char text[640];
        if (outcome.reused) {
            lines.push_back("calibration: measurements of " + (outcome.measured.empty() ? std::string("an earlier run") : outcome.measured) +
                            " (--recalibrate measures again)");
        }
        for (const Trial& trial : outcome.trials) {
            const std::string name = candidate_name(trial.candidate);
            if (trial.ok) {
                std::string gpu;
                if (trial.gpu_peak_percent > 0) {
                    snprintf(text, sizeof(text), "GPU %.0f%%, ", trial.gpu_peak_percent);
                    gpu = text;
                }
                snprintf(text, sizeof(text), "  %-14s %6.1f s for %d steps, %.2f s a step, %sRAM %.0f%% -> about %.0f s for %d steps",
                         name.c_str(), trial.seconds, trial.sampled_steps, trial.step_seconds, gpu.c_str(), trial.ram_peak_percent,
                         predict_seconds(trial, steps), steps);
            } else {
                snprintf(text, sizeof(text), "  %-14s %s", name.c_str(),
                         (trial.error == SD_ERROR_CANCELLED ? trial.message : "failed: " + (trial.message.empty() ? trial.error_name : trial.message)).c_str());
            }
            lines.push_back(text);
        }
        if (outcome.chosen) {
            const std::string name = candidate_name(outcome.candidate);
            if (outcome.within_limit) {
                snprintf(text, sizeof(text), "calibration: %s, the fastest profile that stays under %d%% of the memory", name.c_str(),
                         settings.limit_percent);
            } else {
                snprintf(text, sizeof(text),
                         "calibration: %s, the fastest of those within %.0f points of the lowest memory peak: no profile stayed under %d%% of the memory",
                         name.c_str(), PEAK_TOLERANCE, settings.limit_percent);
            }
            lines.push_back(text);
        } else {
            lines.push_back("calibration: " + outcome.failure);
        }
        return lines;
    }

}  // namespace sd_calibration
