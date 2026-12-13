#pragma once

#include <memory>
#include <optional>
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

struct CUstream_st;  // cudaStream_t

namespace nigiri::routing::gpu {

// labels of both guide copies (take_guide(), one per direction, sharing the
// buffer), 6 bytes each
inline constexpr auto kMcGuideLabels = 1U << 25U;  // 32M: 192 MB

struct gpu_mcraptor_limits {
  std::optional<std::uint32_t> et_tasks_{};
  std::optional<std::uint32_t> boardings_{};
  std::optional<std::uint32_t> bag_pool_blocks_{};
  std::optional<std::uint32_t> breadcrumbs_{};
  std::uint32_t guide_labels_{kMcGuideLabels};
};

// scratch and stream borrowed from the owning scalar state: both engines
// rewrite the scratch every round, and on one stream never overlap
struct gpu_mcraptor_scratch {
  std::uint32_t* et_result_;
  std::uint32_t* et_task_list_;
  CUstream_st* stream_;
  bool* et_result_dirty_;  // set when this state rewrites et_result_
  device_query* query_;  // the scalar state's query_: [0]=fwd, [1]=bwd
};

struct gpu_mcraptor_state {
  explicit gpu_mcraptor_state(
      gpu_timetable const&,
      gpu_mcraptor_limits const& = {},
      std::optional<gpu_mcraptor_scratch> const& = std::nullopt);
  ~gpu_mcraptor_state();

  // as gpu_raptor_state::upload_query (a borrowed state: into its slots)
  void upload_query(
      direction,
      bitvec const& is_dest,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb);

  struct impl;
  std::unique_ptr<impl> impl_;
};

template <direction SearchDir, typename Criteria>
struct gpu_mcraptor {
  using algo_state_t = gpu_mcraptor_state;
  using algo_stats_t = raptor_stats;

  // without lb pruning the fixed-size bags overflow, unless bounded
  static constexpr bool kUseLowerBounds = true;
  static constexpr auto const kDirIdx =
      SearchDir == direction::kForward ? 0U : 1U;

  gpu_mcraptor(
      timetable const& tt,
      rt_timetable const* rtt,
      gpu_mcraptor_state& state,
      bitvec& is_dest,
      std::array<bitvec, kMaxVias> const& is_via,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb,
      std::vector<via_stop> const& via_stops,
      day_idx_t base,
      clasz_mask_t allowed_claszes,
      filter_mask_t required_filters,
      transfer_time_settings const& tts,
      profile_idx_t prf_idx,
      mc_context const& = {});

  raptor_stats get_stats() const { return stats_; }

  void reset_arrivals();
  void next_start_time();
  void add_start(location_idx_t, unixtime_t, via_offset_t = 0U);
  void set_td_start(td_offsets_t const& td) { start_.td_ = &td; }
  void set_start_stops(std::vector<offset> const& offsets,
                       location_match_mode const mode) {
    start_.offsets_ = &offsets;
    start_.mode_ = mode;
  }

  void execute(
      unixtime_t start_time,
      std::uint8_t max_transfers,
      std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
      pareto_set<journey>& results);

  void reconstruct(query const&, journey&);

  // Guided searches (bmrap_profile.cc): take_guide() copies this search's
  // labels per stop into the state, one copy per direction; a later search of
  // the other direction with set_guide() keeps only the labels that join one
  // of them into one of `targets` (trips and criteria within, catchable at the
  // stop). Empty targets, or more than the device buffer holds: not guided. A
  // copy beyond gpu_mcraptor_limits::guide_labels_ does not guide either. The
  // copies share that buffer: a search given targets takes its copy behind the
  // other one (which keeps guiding), any other search from the front.
  void take_guide();
  void set_guide(std::vector<journey const*> const& targets);

  // bounds from gpu_raptor::fill_bounds() of this state (device memory), see
  // basic_mcraptor::set_bounds()
  void set_bounds(bounds_view const&, unsigned last_round);

private:
  date::sys_days base() const {
    return tt_.internal_interval_days().from_ + to_idx(base_) * date::days{1};
  }

  timetable const& tt_;
  rt_timetable const* rtt_;
  gpu_rt_timetable const* gpu_rtt_;
  gpu_mcraptor_state& state_;
  bitvec const& is_dest_;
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
  std::vector<mc_start_label> start_labels_;  // reused, see execute()

  bounds_view bounds_{};
  unsigned bounds_last_k_{0U};
  std::uint32_t n_guide_targets_{0U};
  bool guided_{false};  // set_guide() got targets, see take_guide()
};

}  // namespace nigiri::routing::gpu
