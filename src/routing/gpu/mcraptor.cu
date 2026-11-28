#include "nigiri/routing/gpu/mcraptor.h"

#include "nigiri/routing/gpu/mcraptor.cuh"

namespace nigiri::routing::gpu {

gpu_mcraptor_state::gpu_mcraptor_state(gpu_timetable const& gtt,
                                       gpu_mcraptor_limits const& limits)
    : impl_{std::make_unique<impl>(gtt, limits)} {}

gpu_mcraptor_state::~gpu_mcraptor_state() = default;

}  // namespace nigiri::routing::gpu
