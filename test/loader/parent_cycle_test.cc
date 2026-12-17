#include "gtest/gtest.h"

#include <algorithm>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/timetable.h"

#include "../raptor_search.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::test;

namespace {

loader::mem_dir parent_cycle_files() {
  return loader::mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MTA,MOTIS Transit Authority,https://motis-project.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
S,20240608,1

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,parent_station
A,A,50.00,8.00,
SELF,Self,50.10,8.10,SELF
SELF_1,Self 1,50.1001,8.1001,SELF
B,B,50.20,8.20,
C,C,51.00,9.00,
X,X,51.10,9.10,Y
Y,Y,51.1001,9.1001,X
D,D,51.20,9.20,
E,E,52.00,10.00,
P,P,52.10,10.10,Q
Q,Q,52.1001,10.1001,R
R,R,52.1002,10.1002,P
F,F,52.20,10.20,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,MTA,R1,R1,,3
R2,MTA,R2,R2,,3
R3,MTA,R3,R3,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign
R1,S,T1,T1
R2,S,T2,T2
R3,S,T3,T3

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T1,08:00,08:00,A,0
T1,08:10,08:10,SELF_1,1
T1,08:20,08:20,B,2
T2,08:00,08:00,C,0
T2,08:10,08:10,X,1
T2,08:20,08:20,D,2
T3,08:00,08:00,E,0
T3,08:10,08:10,P,1
T3,08:20,08:20,F,2
)__");
}

}  // namespace

TEST(loader, parent_cycles_are_broken) {
  auto const tt = loader::load(parent_cycle_files(),
                               {2024_y / June / 7, 2024_y / June / 9});

  auto const get = [&](std::string_view id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0U}});
  };
  auto const& parents = tt.locations_.parents_;
  auto const has_child = [&](location_idx_t const parent,
                             location_idx_t const child) {
    auto const children = tt.locations_.children_[parent];
    return utl::find(children, child) != std::end(children);
  };

  auto const self = get("SELF");
  EXPECT_EQ(location_idx_t::invalid(), parents[self]);
  EXPECT_EQ(self, parents[get("SELF_1")]);
  EXPECT_FALSE(has_child(self, self));
  EXPECT_TRUE(has_child(self, get("SELF_1")));

  for (auto const& loop : {std::vector{get("X"), get("Y")},
                           std::vector{get("P"), get("Q"), get("R")}}) {
    EXPECT_EQ(1, std::count_if(begin(loop), end(loop), [&](auto const l) {
                return parents[l] == location_idx_t::invalid();
              }));
    for (auto const l : loop) {
      auto const root = tt.locations_.get_root_idx(l);
      EXPECT_EQ(location_idx_t::invalid(), parents[root]);
      EXPECT_NE(end(loop), utl::find(loop, root));
      EXPECT_FALSE(has_child(l, root));
      if (l != root) {
        EXPECT_TRUE(has_child(parents[l], l));
      }
    }
  }

  for (auto const& [from, to] :
       {std::pair{"A", "B"}, std::pair{"A", "SELF_1"}, std::pair{"C", "D"},
        std::pair{"C", "X"}, std::pair{"E", "F"}, std::pair{"E", "P"}}) {
    EXPECT_EQ(1U, raptor_search(tt, nullptr, from, to,
                                "2024-06-08 07:00 Europe/Berlin")
                      .size())
        << from << " -> " << to;
  }
}
