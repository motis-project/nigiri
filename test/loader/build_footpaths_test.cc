#include "gtest/gtest.h"

#include "utl/enumerate.h"

#include "nigiri/loader/gtfs/files.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/transfers.h"
#include "nigiri/timetable.h"

#include "../transfer_rules_util.h"

using namespace nigiri;
using namespace date;
using namespace std::chrono_literals;
using namespace std::string_view_literals;

namespace {

// Footpaths are the transfers.txt rows in the direction they are stated:
// B->A and B->C exist, A->B does not. There is no transitive closure either:
// A and C stay unconnected although both connect to B.
constexpr auto const test_files = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,2.0,3.0,,
C,C,,4.0,5.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type

# calendar_dates.txt
service_id,date,exception_type

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
B,A,2,180
C,B,2,180
B,C,2,300
)"sv;

// A <-> B are 222m apart, everything else is hundreds of kilometers away.
// Feeds generate such transfers.txt rows by matching stop names (e.g. DELFI
// links "Hochdorf, Bahnhof" near Horb to a Brilon Wald platform that carries
// the same name by mistake, 319km away).
constexpr auto const unwalkable_files = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,0.000,,
B,B,,0.0,0.002,,
X,X,,3.0,0.000,,
P,P,,1.0,1.000,,
Q,Q,,4.0,4.000,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type

# calendar_dates.txt
service_id,date,exception_type

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
A,B,2,60
B,X,2,300
P,Q,2,300
Q,P,2,300
)"sv;

}  // namespace

TEST(loader, build_footpaths) {
  auto const tt = loader::load(
      {{loader::mem_dir::read(test_files), {.default_tz_ = "Europe/Berlin"}}},
      {2024_y / March / 1, 2024_y / March / 2});

  auto ss = std::stringstream{};
  for (auto const [i, x] : utl::enumerate(tt.locations_.footpaths_out_[0])) {
    if (!x.empty()) {
      ss << loc{tt, location_idx_t{i}} << "\n";
      for (auto const y : x) {
        ss << "  " << y.duration() << "->" << loc{tt, y.target()} << "\n";
      }
    }
  }

  EXPECT_EQ(R"((B, B)
  00:03.0->(A, A)
  00:05.0->(C, C)
(C, C)
  00:03.0->(B, B)
)"sv,
            ss.str());
}

// A 5 minute "transfer" between stops 300km apart is not walkable. It has to
// be dropped - writing it with its input duration teleports passengers across
// the map. A transfer shorter than the walk (1 min for 222 m) is raised to the
// walking time.
TEST(loader, build_footpaths_drop_unwalkable) {
  auto const tt = loader::load(
      {{loader::mem_dir::read(unwalkable_files),
        {.adjust_footpaths_ = true, .default_tz_ = "Europe/Berlin"}}},
      {2024_y / March / 1, 2024_y / March / 2},
      {.merge_dupes_intra_src_ = false, .merge_dupes_inter_src_ = false});

  auto ss = std::stringstream{};
  for (auto const [i, x] : utl::enumerate(tt.locations_.footpaths_out_[0])) {
    if (!x.empty()) {
      ss << loc{tt, location_idx_t{i}} << "\n";
      for (auto const y : x) {
        ss << "  " << y.duration() << "->" << loc{tt, y.target()} << "\n";
      }
    }
  }

  EXPECT_EQ(R"((A, A)
  00:03.0->(B, B)
)"sv,
            ss.str());
}

// E1 has a 5 min transfer time. E2 (same feed, 22 m) and E3 (other feed, 21 m)
// are equally close: leaving E1 on foot has to cost the same either way. The
// cross-feed link takes max(transfer times, walk), so the same-feed one has to
// as well.
TEST(loader, build_footpaths_same_feed_walk_respects_transfer_time) {
  auto const tt = test::load_feeds(
      {test::feed(
           {{"E1", 60.5, 20.0}, {"E2", 60.5002, 20.0}, {"E0", 60.6, 20.0}},
           {{"ET1", "RE1", {{"E0", "10:00"}, {"E1", "10:30"}}},
            {"ET2", "RE2", {{"E2", "10:40"}, {"E0", "11:00"}}}},
           "E1,E1,2,300,,,,\n"),
       test::feed({{"E3", 60.5, 20.0004}, {"E9", 60.6, 20.3}},
                  {{"ET3", "RE3", {{"E3", "10:40"}, {"E9", "11:00"}}}}, "")});
  auto const walk = [&](location_idx_t const to) {
    return routing::shortest_transfer(tt, nullptr, kDefaultProfile,
                                      test::lidx(tt, "E1"), to);
  };
  auto const to_e2 = walk(test::lidx(tt, "E2"));
  auto const to_e3 = walk(test::lidx(tt, "E3", source_idx_t{1U}));
  ASSERT_TRUE(to_e2.has_value());
  ASSERT_TRUE(to_e3.has_value());
  EXPECT_EQ(*to_e3, *to_e2);
}

TEST(loader, link_same_name_across_feeds) {
  auto const tt = test::load_feeds(
      {test::feed({{"HBF", 62.0, 6.0}, {"A", 62.0, 6.5}},
                  {{"T1", "R1", {{"A", "10:00"}, {"HBF", "10:30"}}}}, ""),
       test::feed(
           {{"HBF", 62.00135, 6.0}, {"OTHER", 61.99865, 6.0}, {"B", 62.0, 5.5}},
           {{"T2", "R2", {{"HBF", "11:00"}, {"B", "11:30"}}},
            {"T3", "R3", {{"OTHER", "11:00"}, {"B", "11:40"}}}},
           "")});
  auto const is_equivalent = [&](location_idx_t const a,
                                 location_idx_t const b) {
    auto const eq = tt.locations_.equivalences_[a];
    return std::ranges::find(eq, b) != end(eq);
  };
  auto const hbf1 = test::lidx(tt, "HBF");
  auto const hbf2 = test::lidx(tt, "HBF", source_idx_t{1U});
  auto const other = test::lidx(tt, "OTHER", source_idx_t{1U});
  EXPECT_TRUE(is_equivalent(hbf1, hbf2));
  EXPECT_TRUE(is_equivalent(hbf2, hbf1));
  EXPECT_FALSE(is_equivalent(other, hbf1));
  EXPECT_FALSE(is_equivalent(hbf1, other));
}
