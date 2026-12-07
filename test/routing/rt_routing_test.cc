#include "gtest/gtest.h"

#include <algorithm>
#include <string>

#include "fmt/format.h"

#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/direct.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"

#include "../loader/hrd/hrd_timetable.h"

#include "../raptor_search.h"
#include "results_to_string.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace std::chrono_literals;
using nigiri::test::raptor_search;

namespace {

template <direction Dir>
void get_direct_for(timetable const& tt,
                    rt_timetable const* rtt,
                    location_idx_t const from,
                    location_idx_t const to,
                    interval<unixtime_t> const time,
                    std::vector<routing::journey>& direct) {
  if (from == to) {
    return;
  }
  auto qq = routing::query{};
  qq.start_match_mode_ = routing::location_match_mode::kEquivalent;
  qq.dest_match_mode_ = routing::location_match_mode::kEquivalent;
  qq.start_.emplace_back(from, duration_t{0},
                         routing::transport_mode_t::payload_t{0});
  qq.destination_.emplace_back(to, duration_t{0},
                               routing::transport_mode_t::payload_t{0});
  qq.slow_direct_ = true;
  qq.fastest_slow_direct_factor_ = 0.0;  // disable post-filter

  auto results = pareto_set<routing::journey>{};
  routing::enrich_with_slow_direct<Dir>(tt, rtt, qq, time, results);

  for (auto& j : results.els_) {
    std::erase_if(j.legs_, [](auto const& l) {
      return !std::holds_alternative<routing::journey::run_enter_exit>(l.uses_);
    });
    if (j.legs_.empty()) {
      continue;
    }
    j.start_time_ = j.legs_.front().dep_time_;
    j.dest_time_ = j.legs_.back().arr_time_;
    j.dest_ =
        Dir == direction::kForward ? j.legs_.back().to_ : j.legs_.front().from_;
    direct.push_back(std::move(j));
  }
}

// T_RE1
// A | 01.05.  49:00 = 03.05. 01:00
// B | 01.05.  50:00 = 03.05. 02:00
//
// T_RE2
// B | 03.05.  00:30
// C | 03.05.  00:45
// D | 03.05.  01:00
//
// => delay T_RE2 at B  [03.05. 00:30]+2h = [03.05. 02:30]
// => search connection from A --> D (only possible if the transfer at B works!)
// T_RE2a (earlier, same route as T_RE2) and the forbidden transfer T_Z -> T_RE2
// at B (T_Z -> T_RE2a stays allowed) move T_RE2 to a split route that departs
// from a virtual location of B: the journeys below change at B into it.
mem_dir test_files() {
  return mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,0.02,1.03,,
C,C,,0.04,1.05,,
D,D,,0.06,1.07,,
Z,Z,,-5.0,-5.0,,

# calendar_dates.txt
service_id,date,exception_type
S_RE1,20190501,1
S_RE2,20190503,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R_RE1,DB,RE 1,,,3
R_RE2,DB,RE 2,,,3
R_Z,DB,Z,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R_RE1,S_RE1,T_RE1,RE 1,
R_RE2,S_RE2,T_RE2,RE 2,
R_RE2,S_RE2,T_RE2a,RE 2,
R_Z,S_RE2,T_Z,Z,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T_RE1,49:00:00,49:00:00,A,1,0,0
T_RE1,50:00:00,50:00:00,B,2,0,0
T_RE2,00:30:00,00:30:00,B,1,0,0
T_RE2,00:45:00,00:45:00,C,2,0,0
T_RE2,01:00:00,01:00:00,D,3,0,0
T_RE2a,00:10:00,00:10:00,B,1,0,0
T_RE2a,00:25:00,00:25:00,C,2,0,0
T_RE2a,00:40:00,00:40:00,D,3,0,0
T_Z,00:00:00,00:00:00,Z,1,0,0
T_Z,00:05:00,00:05:00,B,2,0,0

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time,from_route_id,to_route_id,from_trip_id,to_trip_id
B,B,3,,,,T_Z,T_RE2
)");
}

constexpr auto const kFwdJourneys = R"(
[2019-05-02 23:00, 2019-05-03 01:00]
TRANSFERS: 1
     FROM: (A, A) [2019-05-02 23:00]
       TO: (D, D) [2019-05-03 01:00]
leg 0: (A, A) [2019-05-02 23:00] -> (B, B) [2019-05-03 00:00]
   0: A       A...............................................                               d: 02.05 23:00 [03.05 01:00]  [{name=RE 1, day=2019-05-02, id=T_RE1, src=0}]
   1: B       B............................................... a: 03.05 00:00 [03.05 02:00]
leg 1: (B, B) [2019-05-03 00:00] -> (B, B) [2019-05-03 00:02]
  FOOTPATH (duration=2)
leg 2: (B, B) [2019-05-03 00:30] -> (D, D) [2019-05-03 01:00]
   0: B       B...............................................                                                             d: 02.05 22:30 [03.05 00:30]  RT 03.05 00:30 [03.05 02:30]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   1: C       C............................................... a: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  d: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   2: D       D............................................... a: 02.05 23:00 [03.05 01:00]  RT 03.05 01:00 [03.05 03:00]

)";

}  // namespace

TEST(routing, rt_raptor_forward) {
  auto const to_unix = [](auto&& x) {
    return std::chrono::time_point_cast<std::chrono::seconds>(x)
        .time_since_epoch()
        .count();
  };

  auto tt =
      loader::load(test_files(), {2019_y / March / 25, 2019_y / November / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});

  transit_realtime::FeedMessage msg;

  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(to_unix(date::sys_days{2019_y / May / 4} + 9h));

  auto const e = msg.add_entity();
  e->set_id("1");
  e->set_is_deleted(false);

  auto const td = e->mutable_trip_update()->mutable_trip();
  td->set_start_time("00:30:00");
  td->set_start_date("20190503");
  td->set_trip_id("T_RE2");
  {
    auto const stop_update = e->mutable_trip_update()->add_stop_time_update();
    stop_update->set_stop_sequence(1U);
    stop_update->mutable_departure()->set_delay(2 * 60 * 60 /* 2h */);
  }

  auto const stats =
      rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);
  EXPECT_EQ(stats.total_entities_success_, 1U);

  auto const results =
      raptor_search(tt, &rtt, "A", "D", sys_days{May / 2 / 2019} + 23h);

  EXPECT_EQ(std::string_view{kFwdJourneys}, to_string(tt, &rtt, results));
  ASSERT_FALSE(results.empty());
  auto const& l = results.begin()->legs_.back();
  auto direct = std::vector<routing::journey>{};
  get_direct_for<direction::kForward>(
      tt, &rtt, l.from_, l.to_,
      interval<unixtime_t>{l.dep_time_, l.dep_time_ + 1min}, direct);
  EXPECT_EQ(R"(
[2019-05-03 00:30, 2019-05-03 01:00]
TRANSFERS: 0
     FROM: (B, B) [2019-05-03 00:30]
       TO: (D, D) [2019-05-03 01:00]
leg 0: (B, B) [2019-05-03 00:30] -> (D, D) [2019-05-03 01:00]
   0: B       B...............................................                                                             d: 02.05 22:30 [03.05 00:30]  RT 03.05 00:30 [03.05 02:30]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   1: C       C............................................... a: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  d: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   2: D       D............................................... a: 02.05 23:00 [03.05 01:00]  RT 03.05 01:00 [03.05 03:00]

)",
            to_string(tt, &rtt, direct));
}

constexpr auto const kBwdJourneys = R"(
[2019-05-02 23:00, 2019-05-03 02:00]
TRANSFERS: 1
     FROM: (A, A) [2019-05-02 23:00]
       TO: (D, D) [2019-05-03 01:00]
leg 0: (A, A) [2019-05-02 23:00] -> (B, B) [2019-05-03 00:00]
   0: A       A...............................................                               d: 02.05 23:00 [03.05 01:00]  [{name=RE 1, day=2019-05-02, id=T_RE1, src=0}]
   1: B       B............................................... a: 03.05 00:00 [03.05 02:00]
leg 1: (B, B) [2019-05-03 00:00] -> (B, B) [2019-05-03 00:02]
  FOOTPATH (duration=2)
leg 2: (B, B) [2019-05-03 00:30] -> (D, D) [2019-05-03 01:00]
   0: B       B...............................................                                                             d: 02.05 22:30 [03.05 00:30]  RT 03.05 00:30 [03.05 02:30]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   1: C       C............................................... a: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  d: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   2: D       D............................................... a: 02.05 23:00 [03.05 01:00]  RT 03.05 01:00 [03.05 03:00]

)";

TEST(routing, rt_raptor_backward) {
  auto const to_unix = [](auto&& x) {
    return std::chrono::time_point_cast<std::chrono::seconds>(x)
        .time_since_epoch()
        .count();
  };

  auto tt =
      loader::load(test_files(), {2019_y / March / 25, 2019_y / November / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});

  transit_realtime::FeedMessage msg;

  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(to_unix(date::sys_days{2019_y / May / 4} + 9h));

  auto const e = msg.add_entity();
  e->set_id("1");
  e->set_is_deleted(false);

  auto const td = e->mutable_trip_update()->mutable_trip();
  td->set_start_time("00:30:00");
  td->set_start_date("20190503");
  td->set_trip_id("T_RE2");
  {
    auto const stop_update = e->mutable_trip_update()->add_stop_time_update();
    stop_update->set_stop_sequence(1U);
    stop_update->mutable_departure()->set_delay(2 * 60 * 60 /* 2h */);
  }

  auto const stats =
      rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);
  EXPECT_EQ(stats.total_entities_success_, 1U);

  auto const results =
      raptor_search(tt, &rtt, "D", "A", sys_days{May / 3 / 2019} + 2h,
                    nigiri::direction::kBackward);

  EXPECT_EQ(std::string_view{kBwdJourneys}, to_string(tt, &rtt, results));
  ASSERT_FALSE(results.empty());
  auto const& l = results.begin()->legs_.back();
  auto direct = std::vector<routing::journey>{};
  get_direct_for<direction::kBackward>(
      tt, &rtt, l.from_, l.to_,
      interval<unixtime_t>{l.arr_time_, l.arr_time_ + 1min}, direct);
  EXPECT_EQ(R"(
[2019-05-03 00:30, 2019-05-03 01:00]
TRANSFERS: 0
     FROM: (B, B) [2019-05-03 00:30]
       TO: (D, D) [2019-05-03 01:00]
leg 0: (B, B) [2019-05-03 00:30] -> (D, D) [2019-05-03 01:00]
   0: B       B...............................................                                                             d: 02.05 22:30 [03.05 00:30]  RT 03.05 00:30 [03.05 02:30]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   1: C       C............................................... a: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  d: 02.05 22:45 [03.05 00:45]  RT 03.05 00:45 [03.05 02:45]  [{name=RE 2, day=2019-05-02, id=T_RE2, src=0}]
   2: D       D............................................... a: 02.05 23:00 [03.05 01:00]  RT 03.05 01:00 [03.05 03:00]

)",
            to_string(tt, &rtt, direct));
}

constexpr auto const unscheduled_journeys = R"(
[2019-05-02 23:00, 2019-05-03 01:00]
TRANSFERS: 1
     FROM: (A, A) [2019-05-02 23:00]
       TO: (D, D) [2019-05-03 01:00]
leg 0: (A, A) [2019-05-02 23:00] -> (B, B) [2019-05-03 00:00]
   0: A       A...............................................                               d: 02.05 23:00 [03.05 01:00]  [{name=RE 1, day=2019-05-02, id=T_RE1, src=0}]
   1: B       B............................................... a: 03.05 00:00 [03.05 02:00]
leg 1: (B, B) [2019-05-03 00:00] -> (B, B) [2019-05-03 00:02]
  FOOTPATH (duration=2)
leg 2: (B, B) [2019-05-03 00:30] -> (D, D) [2019-05-03 01:00]
   0: B       B...............................................                                                             d: 03.05 00:30 [03.05 02:30]  RT 03.05 00:30 [03.05 02:30]
   1: D       D............................................... a: 03.05 01:00 [03.05 03:00]  RT 03.05 01:00 [03.05 03:00]

)";

TEST(routing, rt_raptor_unscheduled) {
  auto const to_unix = [](auto&& x) {
    return std::chrono::time_point_cast<std::chrono::seconds>(x)
        .time_since_epoch()
        .count();
  };

  auto tt =
      loader::load(test_files(), {2019_y / March / 25, 2019_y / November / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});

  transit_realtime::FeedMessage msg;

  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(to_unix(date::sys_days{2019_y / May / 4} + 9h));

  auto const e = msg.add_entity();
  e->set_id("1");
  e->set_is_deleted(false);

  auto const tu = e->mutable_trip_update();
  auto const td = tu->mutable_trip();
  td->set_start_time("02:30:00");
  td->set_start_date("20190503");
  td->set_trip_id("NEW");
  td->set_schedule_relationship(
      transit_realtime::TripDescriptor_ScheduleRelationship_NEW);
  tu->mutable_trip_properties()->set_trip_short_name("Additional");

  {
    auto const stop_update = tu->add_stop_time_update();
    stop_update->set_stop_sequence(1U);
    stop_update->set_stop_id("B");
    stop_update->mutable_departure()->set_time(1556843400);
  }
  {
    auto const stop_update = tu->add_stop_time_update();
    stop_update->set_stop_sequence(2U);
    stop_update->set_stop_id("D");
    stop_update->mutable_arrival()->set_time(1556845200);
  }

  auto const stats =
      rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);
  EXPECT_EQ(stats.total_entities_success_, 1U);

  auto const results =
      raptor_search(tt, &rtt, "A", "D", sys_days{May / 2 / 2019} + 23h);

  EXPECT_EQ(std::string_view{unscheduled_journeys},
            to_string(tt, &rtt, results));
}

namespace {

// LONG: 70 stops P00..P69 (three warp chunks on the GPU), 2 minutes apart from
// 10:00, delayed by 10 minutes. From X it is boarded at P08 (bus feeder), P20
// (rail feeders via Y, same departure: one more transfer but no mode switch,
// a second route bag entry with other criteria) or P40 (20 minute walk).
mem_dir long_run_files() {
  auto s = std::string{R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MTA,MOTIS Transit Authority,https://motis-project.de/,Etc/UTC

# calendar_dates.txt
service_id,date,exception_type
D,20190503,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
RAIL,MTA,RAIL,,,2
BUS,MTA,BUS,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
RAIL,D,LONG,,
BUS,D,FEED_BUS,,
RAIL,D,FEED_RAIL,,
RAIL,D,FEED_RAIL2,,

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
X,P40,2,1200

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
X,X,,,,,,
Y,Y,,,,,,
)"};
  for (auto i = 0; i != 70; ++i) {
    s += fmt::format("P{0:02},P{0:02},,,,,,\n", i);
  }
  s += R"(
# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
FEED_BUS,10:00:00,10:00:00,X,1,0,0
FEED_BUS,10:10:00,10:10:00,P08,2,0,0
FEED_RAIL,10:00:00,10:00:00,X,1,0,0
FEED_RAIL,10:10:00,10:10:00,Y,2,0,0
FEED_RAIL2,10:15:00,10:15:00,Y,1,0,0
FEED_RAIL2,10:30:00,10:30:00,P20,2,0,0
)";
  for (auto i = 0; i != 70; ++i) {
    auto const m = 10 * 60 + 2 * i;
    s += fmt::format("LONG,{0:02}:{1:02}:00,{0:02}:{1:02}:00,P{2:02},{3},0,0\n",
                     m / 60, m % 60, i, i + 1);
  }
  return mem_dir::read(s);
}

}  // namespace

// Every engine (plain, McRAPTOR variants, GPU) agrees on runs longer than a
// warp, boarded in the first and second chunk and left in the second and
// third, forward and backward; all journeys ride the delayed run.
TEST(routing, rt_long_run) {
  auto const tt =
      loader::load(long_run_files(), {2019_y / May / 2, 2019_y / May / 4});
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});

  auto msg = transit_realtime::FeedMessage{};
  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(std::chrono::duration_cast<std::chrono::seconds>(
                         (sys_days{2019_y / May / 3} + 9h).time_since_epoch())
                         .count());
  auto const e = msg.add_entity();
  e->set_id("1");
  auto const td = e->mutable_trip_update()->mutable_trip();
  td->set_start_time("10:00:00");
  td->set_start_date("20190503");
  td->set_trip_id("LONG");
  auto const stop_update = e->mutable_trip_update()->add_stop_time_update();
  stop_update->set_stop_sequence(1U);
  stop_update->mutable_departure()->set_delay(10 * 60);
  EXPECT_EQ(rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg)
                .total_entities_success_,
            1U);

  auto const day = sys_days{2019_y / May / 3};
  // P45 at 11:30, P69 at 12:18 as scheduled
  for (auto const& [to, arr] : {std::pair{"P45", day + 11h + 40min},
                                std::pair{"P69", day + 12h + 28min}}) {
    auto const fwd = raptor_search(
        tt, &rtt, "X", to,
        interval<unixtime_t>{day + 9h + 30min, day + 11h + 15min});
    ASSERT_FALSE(fwd.empty()) << to;
    for (auto const& j : fwd) {
      EXPECT_EQ(arr, j.arrival_time()) << to;
    }
    auto const bwd = raptor_search(
        tt, &rtt, to, "X", interval<unixtime_t>{arr - 30min, arr + 30min},
        direction::kBackward);
    ASSERT_FALSE(bwd.empty()) << to;
    for (auto const& j : bwd) {
      EXPECT_EQ(arr, j.arrival_time()) << to;
    }
  }
}
