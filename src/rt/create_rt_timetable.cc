#include "nigiri/rt/create_rt_timetable.h"

#include <algorithm>

#include "utl/verify.h"

#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace nigiri::rt {

rt_timetable create_rt_timetable(timetable const& tt,
                                 date::sys_days const base_day) {
  utl::verify(tt.bitfields_.size() < kRtBitfieldFlag,
              "too many bitfields for the rt bitfield flag: {}",
              tt.bitfields_.size());

  auto rtt = rt_timetable{};
  rtt.tt_ = &tt;
  rtt.transport_traffic_days_ = tt.transport_traffic_days_;
  rtt.base_day_ = std::max(base_day, tt.internal_interval_days().from_);
  rtt.base_day_idx_ = tt.day_idx(rtt.base_day_);
  // resize for later memory accesses
  rtt.location_rt_transports_[location_idx_t{tt.n_locations() - 1U}];
  rtt.rt_footpaths_out_.resize(tt.n_locations());
  rtt.rt_footpaths_in_.resize(tt.n_locations());
  for (auto i = profile_idx_t{0U}; i != kNProfiles; ++i) {
    if (has_profile_td_footpaths(i) &&
        !tt.locations_.footpaths_out_[i].empty()) {
      rtt.has_td_footpaths_out_[i].resize(tt.n_locations());
      rtt.has_td_footpaths_in_[i].resize(tt.n_locations());
      rtt.td_footpaths_out_[i].resize(tt.n_locations());
      rtt.td_footpaths_in_[i].resize(tt.n_locations());
    }
  }
  rtt.additional_trips_.resize(tt.n_sources());
  rtt.bwd_search_lb_graph_has_edges_.resize(tt.n_locations());
  rtt.fwd_search_lb_graph_has_edges_.resize(tt.n_locations());
  return rtt;
}

}  // namespace nigiri::rt