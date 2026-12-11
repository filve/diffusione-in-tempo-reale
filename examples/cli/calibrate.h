#ifndef __SD_EXAMPLES_CLI_CALIBRATE_H__
#define __SD_EXAMPLES_CLI_CALIBRATE_H__

#include <string>
#include <vector>

#include <json.hpp>

#include "common/common.h"
#include "media_input.h"

// What a run of sd-cli keeps of --profile calibrate.
struct CliCalibration {
    bool used = false;  // the options of the run come from a calibration
    std::string plan_path;
    nlohmann::json key;
};

// With --profile calibrate, measures the profiles that suit the machine on the request (or reads the saved
// measurements back) and applies the chosen one to ctx and gen. Does nothing without it. False, with the reason
// logged, when no profile can run the request.
bool calibrate_cli_request(SDMode mode,
                           SDContextParams& ctx,
                           SDGenerationParams& gen,
                           const std::vector<VideoInput>& references,
                           CliCalibration& calibration);

// For a run that failed after a calibration: when it ran out of memory or a backend failed, the saved
// measurements no longer describe the machine, so they are forgotten and the next run measures again.
void forget_failed_calibration(const CliCalibration& calibration);

#endif  // __SD_EXAMPLES_CLI_CALIBRATE_H__
