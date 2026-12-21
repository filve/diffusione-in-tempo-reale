#include "dgl/ops/step_guard_observer.h"

#include <chrono>
#include <utility>

#include "core/last_error.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "dgl/models/dit.h"
#include "runtime/step_guard.h"

namespace sd::dgl::ops {

    namespace {

        class StepGuardSession final : public SamplingObserverSession {
            std::unique_ptr<SamplingObserverSession> inner_;
            sd::guard::StepWatch watch_;
            sd::guard::StepGuardSettings settings_;
            SDVersion version_;
            int total_steps_;
            std::chrono::steady_clock::time_point last_step_;

            void act(const sd::guard::StepDecision& decision) {
                if (decision.verdict == sd::guard::StepVerdict::Warn) {
                    LOG_WARN("%s", decision.message.c_str());
                } else if (decision.verdict == sd::guard::StepVerdict::Stop) {
                    // The stop is the cause of this failure, even when an earlier attempt of the same generation
                    // left another code behind (a VAE allocation retried with smaller tiles, for instance).
                    sd::last_error::clear();
                    LOG_ERROR_CODE(SD_ERROR_STEP_GUARD, "%s", decision.message.c_str());
                    throw Error(SD_STATUS_GENERATION_FAILED, decision.message);
                }
            }

        public:
            StepGuardSession(std::unique_ptr<SamplingObserverSession> inner, const SamplingRun& run, sd::guard::StepGuardSettings settings)
                : inner_(std::move(inner)),
                  watch_(settings),
                  settings_(settings),
                  version_(run.dit.version()),
                  total_steps_(run.total_steps),
                  last_step_(std::chrono::steady_clock::now()) {}

            void before_prediction(const SamplingStep& step, const Tensor<float>& x) override {
                if (inner_)
                    inner_->before_prediction(step, x);
            }

            void after_prediction(const SamplingStep& step, const Tensor<float>& x, const sd::guidance::GuiderOutput& prediction) override {
                if (inner_)
                    inner_->after_prediction(step, x, prediction);
                sd::guard::StepReport report;
                report.step           = step.index;
                report.total_steps    = total_steps_;
                report.finite         = sd::guard::all_finite(prediction.pred);
                report.completes_step = step.completes_step;
                if (report.finite && step.completes_step) {
                    if (settings_.watch_flatness)
                        report.contrast = sd::guard::preview_contrast(prediction.pred, version_);
                    const auto now = std::chrono::steady_clock::now();
                    report.seconds = std::chrono::duration<double>(now - last_step_).count();
                    last_step_     = now;
                }
                act(watch_.observe(report));
            }

            void step_completed(const SamplingStep& step) override {
                if (inner_)
                    inner_->step_completed(step);
            }

            void end(const Tensor<float>& output) override {
                if (inner_)
                    inner_->end(output);
            }
        };

        class StepGuardObserver final : public SamplingObserver {
            std::shared_ptr<SamplingObserver> inner_;
            sd::guard::StepGuardSettings settings_;

        public:
            StepGuardObserver(std::shared_ptr<SamplingObserver> inner, sd::guard::StepGuardSettings settings)
                : inner_(std::move(inner)), settings_(settings) {}

            std::unique_ptr<SamplingObserverSession> start(const SamplingRun& run) const override {
                return std::make_unique<StepGuardSession>(inner_ ? inner_->start(run) : nullptr, run, settings_);
            }
        };

    }  // namespace

    std::shared_ptr<SamplingObserver> with_step_guard(std::shared_ptr<SamplingObserver> inner) {
        const auto settings = sd::guard::current_step_guard();
        if (settings.mode == sd::guard::StepGuardMode::Off)
            return inner;
        return std::make_shared<StepGuardObserver>(std::move(inner), settings);
    }

}  // namespace sd::dgl::ops
