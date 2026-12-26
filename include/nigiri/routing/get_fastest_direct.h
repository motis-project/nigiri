#pragma once

#include "nigiri/routing/dijkstra.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/query.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing {

constexpr auto const kUnreachableDirect =
    duration_t{std::numeric_limits<duration_t::rep>::max()};

duration_t get_fastest_direct(
    timetable const&,
    query const&,
    direction const,
    label::dist_t const max_dist = std::numeric_limits<label::dist_t>::max());

inline bool dominated_by_direct(journey const& j,
                                duration_t const fastest_direct,
                                bool const non_transit) {
  return j.travel_time() >= fastest_direct &&
         (!non_transit ||
          j.non_transit_minutes_ >=
              non_transit_dim::add(
                  0U, static_cast<std::uint32_t>(fastest_direct.count())) *
                  non_transit_dim::kBin);
}

}  // namespace nigiri::routing
