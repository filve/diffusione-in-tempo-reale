#ifndef __SD_EXAMPLES_SERVER_STARTUP_CALIBRATION_H__
#define __SD_EXAMPLES_SERVER_STARTUP_CALIBRATION_H__

#include <functional>

#include "common/common.h"
#include "common/profile.h"
#include "recovery.h"

// --profile calibrate for sd-server: before the model is loaded, the profiles that suit the machine run the
// default request of the server for a few steps (or the saved measurements are read back). The chosen profile
// is applied to ctx and default_gen and becomes base_level, the top of the ladder the server steps down when
// memory runs short. Does nothing without --profile calibrate. False, with the reason logged, when no profile
// can run the request.
bool calibrate_server_start(SDContextParams& ctx,
                            SDGenerationParams& default_gen,
                            const std::function<SDCtxPtr(const SDContextParams&, GenerationFailure&)>& create_context,
                            sd_profile::Level& base_level);

#endif  // __SD_EXAMPLES_SERVER_STARTUP_CALIBRATION_H__
