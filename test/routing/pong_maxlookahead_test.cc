#include "gtest/gtest.h"

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"

#include "nigiri/routing/raptor/bmraptor.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "../transfer_rules_util.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::loader;
using namespace std::chrono_literals;

namespace {

// One trip per day, S0 -> S1, 08:00 -> 09:00 local time (= 07:00 -> 08:00 UTC,
// Europe/London is UTC+1 in June). Runs for the whole of June 2026, so pong
// could crawl through the entire month to satisfy `min_connection_count_` if
// it were not capped by `kMaxLookAhead`.
constexpr auto kTimetable = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DTA,Demo Transit Authority,,Europe/London

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
S0,S0,,,,,,
S1,S1,,,,,,

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
DAILY,1,1,1,1,1,1,1,20260601,20260630

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R0,DTA,R0,R0,"S0 -> S1",2

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R0,DAILY,R0_DAILY,R0_DAILY,1

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
R0_DAILY,08:00:00,08:00:00,S0,0,0,0
R0_DAILY,09:00:00,09:00:00,S1,1,0,0
)";

timetable get_tt() {
  static auto const files = mem_dir::read(kTimetable);
  return loader::load(
      files, {sys_days{2026_y / June / 01}, sys_days{2026_y / July / 01}});
}

// Enough connections requested that the search would keep crawling through the
// timetable day by day if `kMaxLookAhead` did not stop it.
constexpr auto kMinConnectionCount = 10U;

routing::query make_query(timetable const& tt,
                          interval<unixtime_t> const start_time,
                          bool const fwd) {
  auto const S0 = tt.find(location_id{"S0", source_idx_t{0}}).value();
  auto const S1 = tt.find(location_id{"S1", source_idx_t{0}}).value();
  return routing::query{
      .start_time_ = start_time,
      .start_match_mode_ = routing::location_match_mode::kEquivalent,
      .dest_match_mode_ = routing::location_match_mode::kEquivalent,
      .start_ = {{fwd ? S0 : S1, 0min, 0U}},
      .destination_ = {{fwd ? S1 : S0, 0min, 0U}},
      .min_connection_count_ = kMinConnectionCount,
      .extend_interval_earlier_ = !fwd,
      .extend_interval_later_ = fwd};
}

std::vector<unixtime_t> departures(routing::routing_result const& r) {
  auto times = std::vector<unixtime_t>{};
  for (auto const& j : *r.journeys_) {
    times.emplace_back(j.departure_time());
  }
  return times;
}

std::vector<unixtime_t> arrivals(routing::routing_result const& r) {
  auto times = std::vector<unixtime_t>{};
  for (auto const& j : *r.journeys_) {
    times.emplace_back(j.arrival_time());
  }
  return times;
}

}  // namespace

// Query on Monday 2026-06-01: the six days of lookahead reach up to (but not
// including) Sunday 2026-06-07 07:00 - in particular no journey of the
// following Monday is reported.
TEST(routing, pong_max_lookahead_forward) {
  auto const tt = get_tt();
  auto s_state = routing::search_state{};
  auto r_state = routing::raptor_state{};

  auto const query_start = unixtime_t{sys_days{2026_y / June / 01}};
  auto const result = routing::pong_search(
      tt, nullptr, s_state, r_state,
      make_query(tt, {query_start, query_start + 1h}, true),
      direction::kForward);

  EXPECT_EQ(
      (std::vector<unixtime_t>{unixtime_t{sys_days{2026_y / June / 01}} + 7h,
                               unixtime_t{sys_days{2026_y / June / 02}} + 7h,
                               unixtime_t{sys_days{2026_y / June / 03}} + 7h,
                               unixtime_t{sys_days{2026_y / June / 04}} + 7h,
                               unixtime_t{sys_days{2026_y / June / 05}} + 7h,
                               unixtime_t{sys_days{2026_y / June / 06}} + 7h}),
      departures(result));

  for (auto const t : departures(result)) {
    EXPECT_LT(t, query_start + 6_days);
  }
  EXPECT_LE(result.interval_.to_, query_start + 6_days);
}

// Same in the other direction: arriving on Monday 2026-06-15, no journey of the
// previous Monday is reported.
TEST(routing, pong_max_lookahead_backward) {
  auto const tt = get_tt();
  auto s_state = routing::search_state{};
  auto r_state = routing::raptor_state{};

  auto const query_end = unixtime_t{sys_days{2026_y / June / 16}};
  auto const result = routing::pong_search(
      tt, nullptr, s_state, r_state,
      make_query(tt, {query_end - 1h, query_end}, false), direction::kBackward);

  EXPECT_EQ(
      (std::vector<unixtime_t>{unixtime_t{sys_days{2026_y / June / 10}} + 8h,
                               unixtime_t{sys_days{2026_y / June / 11}} + 8h,
                               unixtime_t{sys_days{2026_y / June / 12}} + 8h,
                               unixtime_t{sys_days{2026_y / June / 13}} + 8h,
                               unixtime_t{sys_days{2026_y / June / 14}} + 8h,
                               unixtime_t{sys_days{2026_y / June / 15}} + 8h}),
      arrivals(result));

  for (auto const t : arrivals(result)) {
    EXPECT_GT(t, query_end - 6_days);
  }
  EXPECT_GE(result.interval_.from_, query_end - 6_days);
}

// pong's NEXT steps past the first journey's start event, but at most
// kMinLookAhead past the step. J and K run on day 4, the ping from the step
// day 0 10:00 sees arrivals up to +5 d (worst_time_at_dest):
//
//   journey     departs A                arrives C               transfers
//   J (direct)  day 4 09:00 (+3 d 23 h)  day 5 12:00 (+5 d 2 h)  0  cut
//   K (via B)   day 4 12:00 (+4 d 2 h)   day 4 18:00 (+4 d 8 h)  1  found
//
// Jumping to day 4 12:01 would lose J, the step day 1 10:00 finds it.
// arriveBy day 9 mirrors it: J departs more than 5 d before the step (cut), K
// less (found), jumping to day 4 17:59 would lose J (arrives day 5 12:00).
// bmrap's ADVANCE steps the same way.
TEST(routing, pong_steps_no_further_than_the_ping_covers) {
  auto const tt = test::load_feeds(
      {test::feed({{"A", 50.0, 8.0}, {"B", 52.0, 8.0}, {"C", 54.0, 8.0}},
                  {{"J", "RJ", {{"A", "09:00"}, {"C", "36:00"}}, {}, 4U},
                   {"K1", "RK1", {{"A", "12:00"}, {"B", "13:00"}}, {}, 4U},
                   {"K2", "RK2", {{"B", "14:00"}, {"C", "18:00"}}, {}, 4U}},
                  "")},
      false, {}, date::days{10});
  auto const day = [](unsigned const d, std::string_view const hhmm) {
    return test::at(hhmm) + date::days{d};
  };
  auto const has = [](pareto_set<routing::journey> const& js,
                      unixtime_t const dep, unixtime_t const arr,
                      std::uint8_t const transfers) {
    return utl::any_of(js, [&](routing::journey const& j) {
      return j.departure_time() == dep && j.arrival_time() == arr &&
             j.transfers_ == transfers;
    });
  };

  auto ss = routing::search_state{};
  auto rs = routing::raptor_state{};
  auto ms = routing::mcraptor_state{};
  for (auto const dir : {direction::kForward, direction::kBackward}) {
    auto const fwd = dir == direction::kForward;
    auto const from = day(fwd ? 0U : 9U, "10:00");
    auto const q = routing::query{
        .start_time_ = interval<unixtime_t>{from, from + 1h},
        .start_ = {{test::lidx(tt, fwd ? "A" : "C"), 0_minutes, 0U}},
        .destination_ = {{test::lidx(tt, fwd ? "C" : "A"), 0_minutes, 0U}},
        .min_connection_count_ = 2U,
        .extend_interval_earlier_ = !fwd,
        .extend_interval_later_ = fwd};
    auto const check = [&](pareto_set<routing::journey> const& js,
                           char const* algo) {
      EXPECT_TRUE(has(js, day(4, "09:00"), day(5, "12:00"), 0U))
          << algo << " J " << (fwd ? "fwd" : "bwd");
      EXPECT_TRUE(has(js, day(4, "12:00"), day(4, "18:00"), 1U))
          << algo << " K " << (fwd ? "fwd" : "bwd");
    };
    check(*routing::pong_search(tt, nullptr, ss, rs, q, dir).journeys_, "pong");
    check(*routing::bmrap_search<routing::mc_criteria<>>(tt, nullptr, ss, rs,
                                                         ms, q, dir)
               .journeys_,
          "bmrap");
  }
}
