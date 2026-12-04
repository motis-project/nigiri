#include "gtest/gtest.h"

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

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,MTA,R1,R1,,3
R2,MTA,R2,R2,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign
R1,S,T1,T1
R2,S,T2,T2

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T1,08:00,08:00,A,0
T1,08:10,08:10,SELF_1,1
T1,08:20,08:20,B,2
T2,08:00,08:00,C,0
T2,08:10,08:10,X,1
T2,08:20,08:20,D,2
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

  auto const x = get("X");
  auto const y = get("Y");
  auto const [root, child] = parents[x] == location_idx_t::invalid()
                                 ? std::pair{x, y}
                                 : std::pair{y, x};
  EXPECT_EQ(location_idx_t::invalid(), parents[root]);
  EXPECT_EQ(root, parents[child]);
  EXPECT_FALSE(has_child(child, root));
  EXPECT_TRUE(has_child(root, child));

  for (auto const l : {self, get("SELF_1"), x, y}) {
    EXPECT_EQ(location_idx_t::invalid(),
              parents[tt.locations_.get_root_idx(l)]);
  }

  for (auto const& [from, to] : {std::pair{"A", "B"}, std::pair{"A", "SELF_1"},
                                 std::pair{"C", "D"}, std::pair{"C", "X"}}) {
    EXPECT_EQ(1U, raptor_search(tt, nullptr, from, to,
                                "2024-06-08 07:00 Europe/Berlin")
                      .size())
        << from << " -> " << to;
  }
}
