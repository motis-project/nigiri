#include "nigiri/routing/destinations.h"

#include <limits>

#include "utl/enumerate.h"
#include "utl/helpers/algorithm.h"

#include "nigiri/routing/dijkstra.h"
#include "nigiri/routing/start_times.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

void destinations::set(timetable const& tt,
                       rt_timetable const* rtt,
                       query const& q,
                       direction const dir,
                       bool const with_lb) {
  auto const n = rtt == nullptr ? tt.n_locations() : rtt->n_locations();
  auto const dests =
      collect_destinations(tt, rtt, q.destination_, q.dest_match_mode_);
  is_dest_.resize(n);
  utl::fill(is_dest_.blocks_, 0U);
  dist_to_dest_.clear();
  if (q.dest_match_mode_ == location_match_mode::kIntermodal) {
    is_dest_.set(to_idx(get_special_station(special_station::kEnd)), true);
    dist_to_dest_.resize(n, std::numeric_limits<std::uint16_t>::max());
    for (auto const& d : dests) {
      dist_to_dest_[to_idx(d.target_)] =
          static_cast<std::uint16_t>(d.duration_.count());
    }
  } else {
    for (auto const& d : dests) {
      is_dest_.set(to_idx(d.target_), true);
    }
  }
  td_dist_to_dest_ = q.td_dest_;
  via_stops_ = q.via_stops_;
  for (auto const [i, via] : utl::enumerate(q.via_stops_)) {
    collect_via_destinations(tt, rtt, via.location_, is_via_[i]);
  }

  if (with_lb) {
    dijkstra(tt, rtt, q, dir, lb_);
  } else {
    lb_.clear();
  }
}

}  // namespace nigiri::routing
