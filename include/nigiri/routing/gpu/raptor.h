#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "nigiri/common/delta_t.h"
#include "nigiri/constants.h"
#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/filter_mask.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bounds_view.h"
#include "nigiri/routing/raptor/raptor_stats.h"
#include "nigiri/routing/raptor/reconstruct.h"
#include "nigiri/routing/start_times.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing::gpu {

struct gpu_limits {
  std::uint32_t rt_locations_{kRtLocationCapacity};
  std::uint32_t rt_transports_{1U << 21U};
  std::optional<std::uint32_t> mc_et_tasks_{};
  std::optional<std::uint32_t> mc_boardings_{};
  std::optional<std::uint32_t> mc_bag_pool_blocks_{};
  std::optional<std::uint32_t> mc_breadcrumbs_{};
  std::optional<std::uint32_t> mc_guide_labels_{};
};

inline bool is_gpu_supported(rt_timetable const* rtt,
                             gpu_limits const& limits = {}) {
  return rtt == nullptr || (rtt->n_rt_locations() <= limits.rt_locations_ &&
                            rtt->n_rt_transports() <= limits.rt_transports_);
}

inline bool is_gpu_supported(query const& q,
                             rt_timetable const* rtt = nullptr,
                             gpu_limits const& limits = {}) {
  return q.via_stops_.empty() && is_gpu_supported(rtt, limits);
}

struct gpu_timetable {
  explicit gpu_timetable(timetable const&,
                         int device = 0,
                         gpu_limits const& = {});
  ~gpu_timetable();

  gpu_limits limits_;

  struct impl;
  std::unique_ptr<impl> impl_;
};

struct gpu_rt_timetable {
  gpu_rt_timetable(timetable const&, rt_timetable const&, int device = 0);
  ~gpu_rt_timetable();

  struct impl;
  std::unique_ptr<impl> impl_;
};

// Type-erased version for rt_timetable
std::unique_ptr<void, void (*)(void*)> make_gpu_rtt(timetable const&,
                                                    rt_timetable const&,
                                                    int device = 0);

struct device_query;

struct gpu_raptor_state {
  // mc: also allocate the McRAPTOR / BM-RAPTOR buffers
  explicit gpu_raptor_state(gpu_timetable const&, bool mc = false);
  ~gpu_raptor_state();

  bool has_mc() const;

  struct impl;
  std::unique_ptr<impl> impl_;
};

template <direction SearchDir, bool WithBounds>
struct gpu_raptor {
  using algo_state_t = gpu_raptor_state;
  using algo_stats_t = raptor_stats;

  static constexpr bool kUseLowerBounds = false;
  static constexpr auto const kDirIdx =
      SearchDir == direction::kForward ? 0U : 1U;

  gpu_raptor(timetable const& tt,
             rt_timetable const* rtt,
             gpu_raptor_state& state,
             query const& q,
             bool with_lb = true);

  raptor_stats get_stats() const { return stats_; }
  void reset_arrivals();
  void next_start_time();

  // as raptor::fill_bounds(), in the state's `slot` (slot 1: BM-RAPTOR
  // states only); the view's data is device memory
  bounds_view fill_bounds(std::size_t n_rows, unsigned slot = 0U);

  // as raptor::set_bounds_producer()
  void produce_bounds() { produce_bounds_ = true; }

  void add_starts(std::span<start const>);

  void execute(
      unixtime_t start_time,
      std::uint8_t max_transfers,
      std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
      pareto_set<journey>& results);

  void reconstruct(query const&, query const& journey_q, journey&);

  // BM-RAPTOR hooks as on the CPU raptor
  // staggered rounds: add_start writes round k, the scan runs k + 1 .. end_k
  void set_start_round(unsigned k) {
    start_round_ = static_cast<std::uint8_t>(k);
  }
  // target pruning with the arrival slack, so the round times form a valid
  // tau_arr^->(v, i) matrix (as raptor::enable_slacked_dest_pruning())
  void prune_with_slack() { prune_with_slack_ = true; }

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
  std::uint32_t n_locations_;
  gpu_raptor_state& state_;
  device_query const& query_;
  day_idx_t base_;
  raptor_stats stats_;
  clasz_mask_t allowed_claszes_;
  filter_mask_t required_filters_;
  transfer_time_settings transfer_time_settings_;

  profile_idx_t prf_idx_;
  bool produce_bounds_{false};

  std::vector<std::pair<location_idx_t, unixtime_t>> starts_;

  // BM-RAPTOR (see the setters above)
  std::uint8_t start_round_{0U};
  bool prune_with_slack_{false};
  bounds_view bounds_{};
};

}  // namespace nigiri::routing::gpu
