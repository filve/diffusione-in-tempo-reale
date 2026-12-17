#ifndef __SD_DGL_OPS_STEP_GUARD_OBSERVER_H__
#define __SD_DGL_OPS_STEP_GUARD_OBSERVER_H__

#include <memory>

#include "dgl/ops/sampling_observer.h"

namespace sd::dgl::ops {

    // Adds the step guard of this thread (runtime/step_guard.h) to the observer of a sampling run. The inner
    // observer still sees every call; with the guard off it is returned unchanged.
    std::shared_ptr<SamplingObserver> with_step_guard(std::shared_ptr<SamplingObserver> inner);

}  // namespace sd::dgl::ops

#endif  // __SD_DGL_OPS_STEP_GUARD_OBSERVER_H__
