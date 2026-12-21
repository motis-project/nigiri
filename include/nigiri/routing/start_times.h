#pragma once

#include <chrono>
#include <array>
#include <set>
#include <vector>

#include "cista/reflection/comparable.h"

#include "nigiri/routing/query.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct rt_timetable;
}  // namespace nigiri

namespace nigiri::routing {

struct start {
  CISTA_FRIEND_COMPARABLE(start)
  unixtime_t time_at_start_;
  unixtime_t time_at_stop_;
  location_idx_t stop_;
  via_offset_t v_{0U};
};

struct prepared_starts {
  std::array<hash_map<location_idx_t, duration_t>, via_offset_t{2}> shortest_;
  hash_set<location_idx_t> start_via_;
};

prepared_starts prepare_starts(direction,
                               timetable const&,
                               rt_timetable const*,
                               query const&);

void get_starts(direction,
                timetable const&,
                rt_timetable const*,
                start_time_t const&,
                query const&,
                prepared_starts const&,
                std::vector<start>&,
                bool add_ontrip = false);

void get_starts(direction,
                timetable const&,
                rt_timetable const*,
                start_time_t const&,
                query const&,
                std::vector<start>&,
                bool add_ontrip = false);

void expand_td_offsets(timetable const&, rt_timetable const*, query&);

std::vector<offset> collect_destinations(timetable const&,
                                         rt_timetable const*,
                                         offset_map_t const& destinations,
                                         location_match_mode);

void collect_via_destinations(timetable const&,
                              rt_timetable const*,
                              location_idx_t via,
                              bitvec& is_destination);

}  // namespace nigiri::routing
