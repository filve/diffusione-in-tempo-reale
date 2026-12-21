#ifndef __SD_CORE_RECOVERABLE_CAPACITY_H__
#define __SD_CORE_RECOVERABLE_CAPACITY_H__

#include "core/ggml_runner.h"

namespace sd {

    // Marks the capacity failures of a runner as recoverable for one attempt: the device memory precheck then fails
    // an allocation that does not fit instead of trying it, and the caller retries with smaller tiles.
    class RecoverableCapacity {
        GGMLRunner& runner_;

    public:
        RecoverableCapacity(GGMLRunner& runner, bool recoverable)
            : runner_(runner) {
            runner_.set_capacity_failure_recoverable(recoverable);
        }
        ~RecoverableCapacity() { runner_.set_capacity_failure_recoverable(false); }
        RecoverableCapacity(const RecoverableCapacity&)            = delete;
        RecoverableCapacity& operator=(const RecoverableCapacity&) = delete;
    };

}  // namespace sd

#endif  // __SD_CORE_RECOVERABLE_CAPACITY_H__
