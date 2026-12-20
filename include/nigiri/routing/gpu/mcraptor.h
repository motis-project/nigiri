#pragma once

#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/filter_mask.h"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bounds_view.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/raptor_stats.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/types.h"

namespace nigiri::routing::gpu {

struct gpu_mcraptor_limits {
  std::optional<std::uint32_t> et_tasks_{};
  std::optional<std::uint32_t> boardings_{};
  std::optional<std::uint32_t> bag_pool_blocks_{};
  std::optional<std::uint32_t> breadcrumbs_{};
  std::optional<std::uint32_t> guide_labels_{};
};

template <direction SearchDir, typename Criteria>
struct gpu_mcraptor {
  using algo_state_t = gpu_raptor_state;
  using algo_stats_t = raptor_stats;

  static constexpr bool kUseLowerBounds = true;
  static constexpr bool kNonTransit = Criteria::kNonTransit;
  static constexpr auto const kDirIdx =
      SearchDir == direction::kForward ? 0U : 1U;

  gpu_mcraptor(timetable const& tt,
               rt_timetable const* rtt,
               gpu_raptor_state& state,
               query const& q,
               bool fill_dest = true);

  raptor_stats get_stats() const { return stats_; }

  void reset_arrivals();
  void next_start_time();
  void add_starts(std::span<start const>);

  void execute(
      unixtime_t start_time,
      std::uint8_t max_transfers,
      std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
      pareto_set<journey>& results);

  void reconstruct(query const&, query const& journey_q, journey&);

  void copy_guide_labels();
  void set_guide_targets(std::vector<journey const*> const& targets);

  void set_bounds(bounds_view const& b, unsigned const last_k) {
    bounds_ = b.shifted(last_k);
  }

private:
  date::sys_days base() const {
    return tt_.internal_interval_days().from_ + to_idx(base_) * date::days{1};
  }

  timetable const& tt_;
  rt_timetable const* rtt_;
  gpu_rt_timetable const* gpu_rtt_;
  gpu_raptor_state& state_;
  day_idx_t base_;
  raptor_stats stats_;
  clasz_mask_t allowed_claszes_;
  mc_context ctx_;
  filter_mask_t required_filters_;
  transfer_time_settings transfer_time_settings_;
  profile_idx_t prf_idx_;
  delta_t worst_at_dest_;

  mc_start start_;
  std::vector<std::pair<location_idx_t, unixtime_t>> starts_;
  std::vector<mc_start_label> start_labels_;

  std::uint32_t n_guide_targets_{0U};

  bounds_view bounds_{};
};

}  // namespace nigiri::routing::gpu
