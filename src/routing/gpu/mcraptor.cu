#include "nigiri/routing/gpu/mcraptor.h"

#include "nigiri/routing/gpu/mcraptor.cuh"

namespace nigiri::routing::gpu {

gpu_mcraptor_state::gpu_mcraptor_state(
    gpu_timetable const& gtt,
    gpu_mcraptor_limits const& limits,
    std::optional<gpu_mcraptor_scratch> const& scratch)
    : impl_{std::make_unique<impl>(gtt, limits, scratch)} {}

gpu_mcraptor_state::~gpu_mcraptor_state() = default;

void gpu_mcraptor_state::upload_query(
    direction const dir,
    bitvec const& is_dest,
    std::vector<std::uint16_t> const& dist_to_dest,
    hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
    std::vector<std::uint16_t> const& lb) {
  impl_->query_[dir == direction::kForward ? 0U : 1U].upload_async(
      is_dest, dist_to_dest, td_dist_to_dest, lb, impl_->stream_);
}

}  // namespace nigiri::routing::gpu
