// Test of --profile calibrate (examples/common/calibration.*): the configurations it tries, how a trial is read
// from the progress events and the memory, the estimate and the choice, the key of the plan file, the file
// itself, and the whole calibration with a fake engine.
// Build (from the repository root, after building the library into build/):
//   cc -c thirdparty/zip.c -o zip.o
//   c++ -std=c++17 -Iexamples -Iinclude -Ithirdparty -Isrc test/calibration_test.cpp examples/common/calibration.cpp \
//       examples/common/common.cpp examples/common/log.cpp examples/common/media_io.cpp examples/common/profile.cpp \
//       zip.o -Lbuild/bin -lstable-diffusion -Wl,-rpath,build/bin -pthread -o calibration_test
// Run: ./calibration_test ; exit code 0 = all checks passed.
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/calibration.h"
#include "common/common.h"

namespace fs = std::filesystem;
using sd_calibration::Candidate;
using sd_calibration::Trial;
using sd_profile::Level;

static int failures = 0;
#define CHECK(cond, msg)               \
    do {                               \
        if (!(cond)) {                 \
            printf("FAIL: %s\n", msg); \
            failures++;                \
        } else {                       \
            printf("ok:   %s\n", msg); \
        }                              \
    } while (0)

static constexpr int64_t GiB = 1024ll * 1024ll * 1024ll;

static sd_profile::Resources resources(double model_gib, double ram_gib, double gpu_gib) {
    sd_profile::Resources r;
    r.model_bytes   = static_cast<int64_t>(model_gib * GiB);
    r.ram_available = ram_gib < 0 ? -1 : static_cast<int64_t>(ram_gib * GiB);
    r.gpu_free      = static_cast<int64_t>(gpu_gib * GiB);
    r.gpu_count     = gpu_gib > 0 ? 1 : 0;
    return r;
}

static std::string names(const std::vector<Candidate>& list) {
    std::string text;
    for (const Candidate& candidate : list) {
        text += text.empty() ? "" : ",";
        text += sd_calibration::candidate_name(candidate);
    }
    return text;
}

static std::string names(const std::vector<Trial>& trials) {
    std::vector<Candidate> list;
    for (const Trial& trial : trials) {
        list.push_back(trial.candidate);
    }
    return names(list);
}

static bool near(double a, double b) {
    return std::fabs(a - b) < 1e-6;
}

static Candidate cand(Level level, bool offload = false) {
    return {level, offload};
}

// Parses a command line into fresh parameters, the way sd-cli and sd-server do.
struct Parsed {
    SDContextParams ctx;
    SDGenerationParams gen;
    bool ok = false;

    explicit Parsed(std::vector<const char*> args) {
        args.insert(args.begin(), "test");
        std::vector<ArgOptions> options = {ctx.get_options(), gen.get_options()};
        ok                              = parse_options(static_cast<int>(args.size()), args.data(), options);
    }
};

static Trial trial(const char* name, bool ok, double seconds, double step, double gpu, double ram) {
    Trial t;
    sd_calibration::parse_candidate(name, t.candidate);
    t.ok               = ok;
    t.error            = ok ? SD_ERROR_NONE : SD_ERROR_OUT_OF_MEMORY;
    t.error_name       = ok ? "" : sd_error_code_name(SD_ERROR_OUT_OF_MEMORY);
    t.seconds          = seconds;
    t.requested_steps  = 4;
    t.sampled_steps    = 4;
    t.step_seconds     = step;
    t.gpu_peak_percent = gpu;
    t.ram_peak_percent = ram;
    return t;
}

// What one trial of the fake engine does.
struct FakeRun {
    bool ok               = true;
    sd_error_code_t error = SD_ERROR_NONE;
    double setup          = 10;  // seconds before the first step
    std::vector<double> steps{3, 2, 2, 2};
    double gpu = 50;
    double ram = 40;
};

// Plays a script of trials, keeping a clock that the steps move on.
struct FakeEngine {
    std::vector<FakeRun> script;
    size_t calls = 0;
    double now   = 0;
    sd_profile::Resources machine;
    std::vector<SDContextParams> ctx_seen;
    std::vector<SDGenerationParams> gen_seen;
    int warm_ups = 0;

    sd_calibration::Hooks hooks() {
        sd_calibration::Hooks h;
        h.run = [this](const SDContextParams& ctx, const SDGenerationParams& gen, sd_calibration::Recorder& recorder,
                       sd_error_code_t& error, std::string& message) {
            ctx_seen.push_back(ctx);
            gen_seen.push_back(gen);
            const FakeRun run = calls < script.size() ? script[calls] : FakeRun();
            ++calls;
            bool cancelled = false;
            recorder.set_cancel([&cancelled] { cancelled = true; });
            now += run.setup;
            const int total = gen.sample_params.sample_steps.value_or(20);
            sd_sampling_progress_t sampling{1, 0.f, {}, {}};
            sd_generation_progress_t event{"sampling", "", "steps", 0, total, &sampling};
            recorder.on_progress(event);
            for (int i = 0; i < total && !cancelled; ++i) {
                const double seconds = run.steps[std::min<size_t>(i, run.steps.size() - 1)];
                now += seconds;
                sampling.step_seconds = static_cast<float>(seconds);
                event.completed       = i + 1;
                recorder.on_progress(event);
            }
            recorder.on_memory({run.gpu, run.ram});
            if (cancelled) {
                error   = SD_ERROR_CANCELLED;
                message = "cancelled";
                return false;
            }
            if (!run.ok) {
                error   = run.error;
                message = "the fake engine failed";
                return false;
            }
            return true;
        };
        h.read_memory = [] { return sd_calibration::MemoryReading{10, 20}; };
        h.seconds     = [this] { return now; };
        h.warm_up     = [this](const SDContextParams&) { ++warm_ups; };
        h.probe       = [this](const SDContextParams&) { return machine; };
        return h;
    }
};

static sd_calibration::Settings quiet_settings(const std::string& plan_path) {
    sd_calibration::Settings settings;
    settings.plan_path          = plan_path;
    settings.steps              = 20;
    settings.limit_percent      = 90;
    settings.sample_interval_ms = 0;
    return settings;
}

static sd_calibration::Machine machine_facts() {
    sd_calibration::Machine machine;
    machine.engine = "stable-diffusion.cpp test";
    sd_device_info_t gpu{};
    snprintf(gpu.name, sizeof(gpu.name), "CUDA0");
    snprintf(gpu.description, sizeof(gpu.description), "NVIDIA GeForce RTX 3060 Laptop GPU");
    gpu.type               = SD_DEVICE_TYPE_GPU;
    gpu.free_memory_bytes  = 5ull * GiB;
    gpu.total_memory_bytes = 6ull * GiB;
    machine.devices.push_back(gpu);
    machine.ram_total_bytes = 16ull * GiB;
    return machine;
}

static void write_file(const fs::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("calibration_test_" + std::to_string(static_cast<long long>(std::time(nullptr))));
    fs::create_directories(dir);

    // Names.
    {
        Candidate c;
        CHECK(sd_calibration::candidate_name({Level::MAX, false}) == "max" &&
                  sd_calibration::candidate_name({Level::LITE, true}) == "lite+offload" &&
                  sd_calibration::candidate_name({Level::LITE_DISK, false}) == "lite-disk",
              "names: max, lite+offload, lite-disk");
        bool round_trip = true;
        for (Level level : {Level::MAX, Level::BALANCED, Level::LITE, Level::LITE_DISK, Level::LITE_HYBRID, Level::LITE_CPU}) {
            for (bool offload : {false, true}) {
                const Candidate original{level, offload};
                Candidate parsed;
                round_trip = round_trip && sd_calibration::parse_candidate(sd_calibration::candidate_name(original), parsed) &&
                             parsed == original;
            }
        }
        CHECK(round_trip, "names: every level, with and without offload, reads back");
        CHECK(!sd_calibration::parse_candidate("fast", c) && !sd_calibration::parse_candidate("lite+", c) &&
                  !sd_calibration::parse_candidate("", c),
              "names: unknown names are refused");
    }

    // The configurations worth a trial.
    {
        CHECK(names(sd_calibration::candidates(resources(2, 16, 8))) == "max", "candidates: room on the GPU -> max only");
        CHECK(names(sd_calibration::candidates(resources(4, 16, 6.5))) == "balanced,lite",
              "candidates: tight on the GPU -> balanced, lite");
        CHECK(names(sd_calibration::candidates(resources(7, 12, 5.5))) == "balanced,lite,lite+offload,lite-hybrid",
              "candidates: too big for the GPU, fits in RAM -> also the weights in RAM and the text encoder on the CPU");
        CHECK(names(sd_calibration::candidates(resources(10, 8, 5.5))) == "lite,lite+offload,lite-hybrid,lite-disk",
              "candidates: too big for the GPU and the RAM -> also the weights read from disk");
        CHECK(names(sd_calibration::candidates(resources(2, 16, 0))) == "max", "candidates: cpu with room -> max only");
        CHECK(names(sd_calibration::candidates(resources(4, 6, 0))) == "balanced,lite", "candidates: cpu, tight -> balanced, lite");
        CHECK(names(sd_calibration::candidates(resources(7, 6, 0))) == "lite,lite-disk",
              "candidates: cpu, too big -> lite, lite-disk (nothing that hands work to a cpu that already has all of it)");
        CHECK(names(sd_calibration::candidates(resources(0, 16, 8))) == "max", "candidates: unknown model size -> max");
    }

    // The next lighter configuration, when none so far stayed under the limit.
    {
        Candidate next;
        CHECK(sd_calibration::next_lighter({Level::MAX, false}, true, next) && next == cand(Level::BALANCED),
              "next lighter: max -> balanced");
        CHECK(sd_calibration::next_lighter({Level::LITE, true}, true, next) && next == cand(Level::LITE_DISK),
              "next lighter: lite+offload -> lite-disk");
        CHECK(sd_calibration::next_lighter({Level::LITE_DISK, false}, true, next) && next == cand(Level::LITE_HYBRID),
              "next lighter: lite-disk -> lite-hybrid with a GPU");
        CHECK(!sd_calibration::next_lighter({Level::LITE_DISK, false}, false, next),
              "next lighter: nothing after lite-disk without a GPU");
        CHECK(!sd_calibration::next_lighter({Level::LITE_CPU, false}, true, next), "next lighter: nothing after lite-cpu");
    }

    // Applying a configuration.
    {
        Parsed p({"-m", "model.safetensors"});
        sd_calibration::apply({Level::LITE, true}, p.ctx, p.gen);
        CHECK(p.ok && p.ctx.memory_guard == 85 && p.gen.vae_tiling_params.enabled.value_or(false) &&
                  p.ctx.batched_cfg == false && p.ctx.offload_params_to_cpu,
              "apply: lite+offload sets the options of lite and keeps the weights in RAM");
        Parsed q({"-m", "model.safetensors", "--memory-guard", "70", "--offload-to-cpu"});
        sd_calibration::apply({Level::BALANCED, false}, q.ctx, q.gen);
        CHECK(q.ok && q.ctx.memory_guard == 70 && q.ctx.offload_params_to_cpu,
              "apply: options given on the command line win");
        Parsed d({"-m", "model.safetensors"});
        sd_calibration::apply({Level::LITE_DISK, false}, d.ctx, d.gen);
        CHECK(d.ctx.params_backend.value_or("") == "disk" && !d.ctx.offload_params_to_cpu, "apply: lite-disk reads the weights from disk");
        Parsed m({"-m", "model.safetensors"});
        sd_calibration::apply({Level::MAX, false}, m.ctx, m.gen);
        CHECK(m.ctx.memory_guard == 0 && !m.ctx.offload_params_to_cpu && !m.gen.vae_tiling_params.enabled.has_value(),
              "apply: max changes nothing");
    }

    // Steps of a trial and the estimate.
    {
        CHECK(sd_calibration::trial_steps(20) == 4 && sd_calibration::trial_steps(3) == 3 && sd_calibration::trial_steps(1) == 1 &&
                  sd_calibration::trial_steps(0) == 1,
              "trial steps: at most 4, never more than the request");
        Trial t         = trial("max", true, 30, 2.0, 50, 50);
        t.sampled_steps = 4;
        CHECK(near(sd_calibration::predict_seconds(t, 20), 62) && near(sd_calibration::predict_seconds(t, 4), 30),
              "estimate: the trial plus the missing steps at the pace of the trial");
        t.sampled_steps = 3;
        CHECK(near(sd_calibration::predict_seconds(t, 20), 54), "estimate: an img2img trial that ran 3 of its 4 steps");
        Trial failed = trial("max", false, 30, 2.0, 50, 50);
        CHECK(std::isinf(sd_calibration::predict_seconds(failed, 20)), "estimate: a failed trial never wins");
    }

    // What the recorder reads from the progress events and the memory.
    {
        sd_calibration::Recorder recorder;
        sd_sampling_progress_t sampling{1, 0.f, {}, {}};
        sd_generation_progress_t event{"sampling", "", "steps", 0, 4, &sampling};
        recorder.on_progress(event);
        const double first_pass[] = {5, 2, 3, 2.5};
        for (int i = 0; i < 4; ++i) {
            sampling.step_seconds = static_cast<float>(first_pass[i]);
            event.completed       = i + 1;
            recorder.on_progress(event);
        }
        sampling = {2, 0.f, {}, {}};
        event    = {"sampling", "", "steps", 0, 2, &sampling};
        recorder.on_progress(event);
        const double second_pass[] = {4, 1};
        for (int i = 0; i < 2; ++i) {
            sampling.step_seconds = static_cast<float>(second_pass[i]);
            event.completed       = i + 1;
            recorder.on_progress(event);
        }
        const sd_generation_progress_t other{"vae_decode", "", "", 0, 0, nullptr};
        recorder.on_progress(other);
        const sd_generation_progress_t empty{"sampling", "", "steps", 3, 4, nullptr};
        recorder.on_progress(empty);
        recorder.on_memory({50, 60});
        recorder.on_memory({80, 40});
        Trial t;
        recorder.fill(t);
        CHECK(t.sampled_steps == 6, "recorder: the steps of both passes count");
        CHECK(near(t.step_seconds, 2.25), "recorder: the median step leaves out the first step of each pass");
        CHECK(near(t.gpu_peak_percent, 80) && near(t.ram_peak_percent, 60), "recorder: the highest memory readings");

        sd_calibration::Recorder single;
        sampling = {1, 0.f, {}, {}};
        event    = {"sampling", "", "steps", 0, 1, &sampling};
        single.on_progress(event);
        sampling.step_seconds = 4;
        event.completed       = 1;
        single.on_progress(event);
        Trial one;
        single.fill(one);
        CHECK(one.sampled_steps == 1 && near(one.step_seconds, 4), "recorder: with one step, that step is the pace");
    }

    // The choice.
    {
        std::vector<Trial> trials     = {trial("max", true, 30, 2.0, 95, 50), trial("balanced", true, 38, 2.0, 80, 50),
                                         trial("lite", true, 39, 2.0, 60, 50)};
        sd_calibration::Choice choice = sd_calibration::choose(trials, 20, 90);
        CHECK(choice.index == 2 && choice.within_limit,
              "choice: the fastest under the limit, or one within 3% of it with less memory");
        trials[2].seconds = 45;
        choice            = sd_calibration::choose(trials, 20, 90);
        CHECK(choice.index == 1 && choice.within_limit, "choice: a lighter one that is clearly slower loses");
        std::vector<Trial> over = {trial("max", true, 30, 2.0, 97, 50), trial("balanced", true, 40, 2.0, 50, 93)};
        choice                  = sd_calibration::choose(over, 20, 90);
        CHECK(choice.index == 1 && !choice.within_limit, "choice: when none stays under the limit, the lowest peak");
        // A laptop where other programs held half of the RAM: every configuration took it near 95%.
        std::vector<Trial> busy = {trial("lite", true, 51.3, 11.76, 83.8, 94.7), trial("lite+offload", true, 35.7, 6.45, 83.2, 94.6),
                                   trial("lite-hybrid", true, 46.0, 9.38, 81.6, 94.9), trial("lite-disk", true, 44.1, 9.42, 81.4, 93.7)};
        choice                  = sd_calibration::choose(busy, 25, 90);
        CHECK(choice.index == 1 && !choice.within_limit,
              "choice: over the limit, peaks within 2 points of the lowest count as equal and the fastest wins");
        std::vector<Trial> edge = {trial("max", true, 30, 2.0, 50, 95), trial("balanced", true, 40, 2.0, 50, 93)};
        CHECK(sd_calibration::choose(edge, 20, 90).index == 0, "choice: a peak exactly 2 points above the lowest still counts as equal");
        std::vector<Trial> none = {trial("max", false, 30, 2.0, 50, 50), trial("balanced", false, 30, 2.0, 50, 50)};
        CHECK(sd_calibration::choose(none, 20, 90).index == -1, "choice: none when every trial failed");
    }

    // The key of a plan.
    {
        const fs::path model = dir / "model.safetensors";
        write_file(model, "weights");
        const sd_calibration::Machine machine = machine_facts();
        Parsed a({"-m", model.string().c_str(), "-W", "1024", "-H", "1024", "--steps", "20"});
        const nlohmann::json key = sd_calibration::make_key(machine, a.ctx, a.gen, "img_gen");
        Parsed same({"-m", model.string().c_str(), "-W", "1024", "-H", "1024", "--steps", "30", "--recalibrate",
                     "--calibration-file", (dir / "elsewhere.json").string().c_str()});
        CHECK(a.ok && same.ok && sd_calibration::make_key(machine, same.ctx, same.gen, "img_gen") == key,
              "key: the steps, --recalibrate and --calibration-file do not change it");
        const fs::path old_cwd = fs::current_path();
        fs::current_path(dir);
        Parsed relative({"-m", "model.safetensors", "-W", "1024", "-H", "1024"});
        const nlohmann::json relative_key = sd_calibration::make_key(machine, relative.ctx, relative.gen, "img_gen");
        fs::current_path(old_cwd);
        CHECK(relative_key == key, "key: a relative path to the same file gives the same key");
        Parsed wider({"-m", model.string().c_str(), "-W", "1280", "-H", "1024"});
        CHECK(sd_calibration::make_key(machine, wider.ctx, wider.gen, "img_gen") != key, "key: another size changes it");
        Parsed guard({"-m", model.string().c_str(), "-W", "1024", "-H", "1024", "--memory-guard", "80"});
        CHECK(sd_calibration::make_key(machine, guard.ctx, guard.gen, "img_gen") != key, "key: another context option changes it");
        sd_calibration::Machine other_gpu       = machine;
        other_gpu.devices[0].total_memory_bytes = 8ull * GiB;
        CHECK(sd_calibration::make_key(other_gpu, a.ctx, a.gen, "img_gen") != key, "key: another GPU changes it");
        sd_calibration::Machine other_engine = machine;
        other_engine.engine                  = "stable-diffusion.cpp newer";
        CHECK(sd_calibration::make_key(other_engine, a.ctx, a.gen, "img_gen") != key, "key: another build of the engine changes it");
        sd_calibration::Machine busier      = machine;
        busier.devices[0].free_memory_bytes = 1ull * GiB;
        CHECK(sd_calibration::make_key(busier, a.ctx, a.gen, "img_gen") == key, "key: the free memory of the moment does not change it");
        write_file(model, "other weights");
        CHECK(sd_calibration::make_key(machine, a.ctx, a.gen, "img_gen") != key, "key: a changed model file changes it");
    }

    // The plan file.
    {
        const fs::path plan        = dir / "plans" / "calibration.json";
        const nlohmann::json key_a = {{"name", "a"}};
        const nlohmann::json key_b = {{"name", "b"}};
        std::vector<Trial> trials  = {trial("balanced", true, 41.5, 2.1, 88, 71), trial("lite+offload", false, 12, 0, 99, 70)};
        trials[1].message          = "out of memory on CUDA0";
        CHECK(sd_calibration::save_plan(plan.string(), key_a, trials), "plan file: saved, its folder created");
        std::vector<Trial> loaded;
        std::string measured;
        CHECK(sd_calibration::load_plan(plan.string(), key_a, loaded, &measured) && loaded.size() == 2 &&
                  names(loaded) == "balanced,lite+offload" && loaded[0].ok && near(loaded[0].seconds, 41.5) &&
                  near(loaded[0].step_seconds, 2.1) && near(loaded[0].gpu_peak_percent, 88) &&
                  near(loaded[0].ram_peak_percent, 71) && loaded[0].requested_steps == 4 && loaded[0].sampled_steps == 4 &&
                  !loaded[1].ok && loaded[1].message == "out of memory on CUDA0" && !measured.empty(),
              "plan file: the trials read back as they were saved");
        CHECK(!sd_calibration::load_plan(plan.string(), key_b, loaded), "plan file: another key finds nothing");
        bool every_code = true;
        for (const auto code : {SD_ERROR_OUT_OF_MEMORY, SD_ERROR_STEP_GUARD, SD_ERROR_SHARED_MEMORY}) {
            auto failed       = trial("max", false, 0, 0, 0, 0);
            failed.error      = code;
            failed.error_name = sd_error_code_name(code);
            every_code        = every_code && sd_calibration::save_plan(plan.string(), {{"name", "failed"}}, {failed}) &&
                         sd_calibration::load_plan(plan.string(), {{"name", "failed"}}, loaded) && loaded.size() == 1 && loaded[0].error == code;
        }
        CHECK(every_code, "plan file: a failed trial keeps its reason, whatever it was");
        CHECK(sd_calibration::save_plan(plan.string(), key_b, {trial("max", true, 20, 1.0, 50, 50)}) &&
                  sd_calibration::load_plan(plan.string(), key_a, loaded) && sd_calibration::load_plan(plan.string(), key_b, loaded) &&
                  names(loaded) == "max",
              "plan file: plans of other keys are kept");
        CHECK(sd_calibration::forget_plan(plan.string(), key_a) && !sd_calibration::load_plan(plan.string(), key_a, loaded) &&
                  sd_calibration::load_plan(plan.string(), key_b, loaded),
              "plan file: forgetting a plan leaves the others");
        write_file(plan, "{not json");
        CHECK(!sd_calibration::load_plan(plan.string(), key_b, loaded), "plan file: a damaged file finds nothing");
        CHECK(sd_calibration::save_plan(plan.string(), key_a, trials) && sd_calibration::load_plan(plan.string(), key_a, loaded),
              "plan file: a damaged file is written over");
        for (int i = 0; i < 40; ++i) {
            sd_calibration::save_plan(plan.string(), {{"name", "k" + std::to_string(i)}}, trials);
        }
        CHECK(!sd_calibration::load_plan(plan.string(), {{"name", "k0"}}, loaded) &&
                  sd_calibration::load_plan(plan.string(), {{"name", "k39"}}, loaded) &&
                  sd_calibration::load_plan(plan.string(), {{"name", "k8"}}, loaded) &&
                  !sd_calibration::load_plan(plan.string(), {{"name", "k7"}}, loaded),
              "plan file: only the 32 most recent plans are kept");
        CHECK(!sd_calibration::default_plan_path().empty(), "plan file: there is a default place for it");
    }

    // The whole calibration with a fake engine.
    {
        const std::string plan   = (dir / "run" / "calibration.json").string();
        const nlohmann::json key = {{"name", "fits"}};
        Parsed p({"-m", "model.safetensors", "-b", "3"});
        FakeEngine engine;
        engine.machine                  = resources(2, 16, 8);
        sd_calibration::Outcome outcome = sd_calibration::calibrate(p.ctx, p.gen, key, quiet_settings(plan), engine.hooks());
        CHECK(outcome.chosen && outcome.candidate == cand(Level::MAX) && !outcome.reused && engine.calls == 1 &&
                  outcome.within_limit,
              "calibrate: with room to spare, one trial of max");
        CHECK(engine.gen_seen.size() == 1 && engine.gen_seen[0].sample_params.sample_steps.value_or(0) == 4 &&
                  engine.gen_seen[0].batch_count.value_or(1) == 1 && !engine.gen_seen[0].prompt.empty(),
              "calibrate: a trial runs 4 steps of one image, with a prompt when the request has none");
        CHECK(engine.warm_ups == 1, "calibrate: the model files are read once before the trials");
        outcome = sd_calibration::calibrate(p.ctx, p.gen, key, quiet_settings(plan), engine.hooks());
        CHECK(outcome.chosen && outcome.reused && engine.calls == 1 && engine.warm_ups == 1,
              "calibrate: the next run uses the saved plan without a trial");
        sd_calibration::Settings again = quiet_settings(plan);
        again.remeasure                = true;
        outcome                        = sd_calibration::calibrate(p.ctx, p.gen, key, again, engine.hooks());
        CHECK(outcome.chosen && !outcome.reused && engine.calls == 2, "calibrate: --recalibrate measures again");
        sd_calibration::Settings short_request = quiet_settings("");
        short_request.steps                    = 2;
        engine.gen_seen.clear();
        sd_calibration::calibrate(p.ctx, p.gen, key, short_request, engine.hooks());
        CHECK(engine.gen_seen.size() == 1 && engine.gen_seen[0].sample_params.sample_steps.value_or(0) == 2,
              "calibrate: a request of 2 steps is tried whole");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(10, 8, 5.5);
        FakeRun lite, offload, hybrid, disk;
        lite.gpu      = 85;
        offload.gpu   = 70;
        offload.steps = {3, 2.4, 2.4, 2.4};
        hybrid.setup  = 14;
        disk.steps    = {20, 20, 20, 20};
        engine.script = {lite, offload, hybrid, disk};
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "lite"}}, quiet_settings(""), engine.hooks());
        CHECK(outcome.chosen && outcome.candidate == cand(Level::LITE) && engine.calls == 4 &&
                  names(outcome.trials) == "lite,lite+offload,lite-hybrid,lite-disk",
              "calibrate: too big for the machine, four configurations and the fastest under the limit");
        CHECK(engine.ctx_seen.size() == 4 && engine.ctx_seen[1].offload_params_to_cpu &&
                  engine.ctx_seen[3].params_backend.value_or("") == "disk",
              "calibrate: each trial runs with the options of its configuration");
        CHECK(!outcome.trials[3].ok && outcome.trials[3].error == SD_ERROR_CANCELLED,
              "calibrate: a trial that already took longer than the whole request with the fastest profile is stopped");
        CHECK(!sd_calibration::describe(outcome, quiet_settings("")).empty(), "calibrate: there is a report");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(10, 8, 5.5);
        FakeRun fast, hopeless, warm, rest;
        hopeless.steps = {30, 30, 30, 30};
        warm.steps     = {16, 4, 4, 4};
        engine.script  = {fast, hopeless, warm, rest};
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "hopeless"}}, quiet_settings(""), engine.hooks());
        CHECK(outcome.trials.size() >= 3 && outcome.trials[1].error == SD_ERROR_CANCELLED && near(outcome.trials[1].seconds, 40),
              "calibrate: a trial bound to take longer than the whole request with the fastest profile stops after its first step");
        CHECK(outcome.trials.size() >= 3 && outcome.trials[2].ok,
              "calibrate: a slow first step, which pays the warm-up, does not stop a trial by itself");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(2, 16, 8);
        FakeRun oom, over, good;
        oom.ok        = false;
        oom.error     = SD_ERROR_OUT_OF_MEMORY;
        over.gpu      = 95;
        good.gpu      = 80;
        engine.script = {oom, over, good};
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "down"}}, quiet_settings(""), engine.hooks());
        CHECK(outcome.chosen && outcome.candidate == cand(Level::LITE) && outcome.within_limit && engine.calls == 3 &&
                  names(outcome.trials) == "max,balanced,lite",
              "calibrate: out of memory and over the limit, it goes on with lighter configurations");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(2, 16, 8);
        FakeRun stopped, good;
        stopped.ok    = false;
        stopped.error = SD_ERROR_SHARED_MEMORY;
        good.gpu      = 80;
        engine.script = {stopped, good};
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "stopped"}}, quiet_settings(""), engine.hooks());
        CHECK(outcome.chosen && !outcome.request_broken && outcome.candidate == cand(Level::BALANCED),
              "calibrate: a trial stopped before shared memory is a lack of memory, not a broken request");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(2, 16, 8);
        FakeRun broken;
        broken.ok     = false;
        broken.error  = SD_ERROR_MODEL_FILE;
        engine.script = {broken, FakeRun()};
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "broken"}}, quiet_settings(""), engine.hooks());
        CHECK(!outcome.chosen && outcome.request_broken && engine.calls == 1 && !outcome.failure.empty(),
              "calibrate: a failure no configuration gets around ends the calibration");
    }
    {
        Parsed p({"-m", "model.safetensors"});
        FakeEngine engine;
        engine.machine = resources(10, 8, 5.5);
        FakeRun oom;
        oom.ok        = false;
        oom.error     = SD_ERROR_OUT_OF_MEMORY;
        engine.script = std::vector<FakeRun>(10, oom);
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "nothing"}}, quiet_settings(""), engine.hooks());
        CHECK(!outcome.chosen && !outcome.request_broken && !outcome.failure.empty() && engine.calls == 5 &&
                  names(outcome.trials) == "lite,lite+offload,lite-hybrid,lite-disk,lite-cpu",
              "calibrate: when nothing works it goes down to lite-cpu and says so");
        FakeEngine capped;
        capped.machine                    = resources(10, 8, 5.5);
        capped.script                     = std::vector<FakeRun>(10, oom);
        sd_calibration::Settings settings = quiet_settings("");
        settings.max_trials               = 2;
        sd_calibration::calibrate(p.ctx, p.gen, {{"name", "capped"}}, settings, capped.hooks());
        CHECK(capped.calls == 2, "calibrate: never more trials than max_trials");
    }
    {
        Parsed p({"-m", "model.safetensors", "--params-backend", "disk"});
        FakeEngine engine;
        engine.machine = resources(10, 8, 5.5);
        const sd_calibration::Outcome outcome =
            sd_calibration::calibrate(p.ctx, p.gen, {{"name", "explicit"}}, quiet_settings(""), engine.hooks());
        CHECK(engine.calls == 3 && names(outcome.trials) == "lite,lite+offload,lite-hybrid",
              "calibrate: a configuration that the options make identical to one already tried is skipped");
    }

    std::error_code ignored;
    fs::remove_all(dir, ignored);
    if (failures == 0) {
        printf("all calibration checks passed\n");
        return 0;
    }
    printf("%d calibration checks failed\n", failures);
    return 1;
}
