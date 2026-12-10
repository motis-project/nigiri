#include "gtest/gtest.h"

#include <deque>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"

#include "nigiri/routing/raptor/bmraptor.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor_search.h"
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

namespace {

// A journey whose start event lies days past the first step: the step's ping
// can cut it (it ends past the ping's horizon), so the scan may not step past
// it (see pong's NEXT). Forward, window day 0 [10:00, 11:00):
//   J: A day 4 09:00 -> C day 5 12:00, direct (27 h, 5 d 2 h past the step)
//   K: A day 4 12:00 -> B 13:00, B 14:00 -> C day 4 18:00 (1 transfer)
// arriveBy, window day 6 [10:00, 11:00), both arrive at C on day 1 at 18:00:
//   J': O day 1 09:00 -> C, direct (starts more than 5 d before the step)
//   K': O day 1 12:00 -> B 13:00, B 14:00 -> C (1 transfer)
timetable gap_tt() {
  return test::load_feeds(
      {test::feed({{"A", 50.0, 8.0},
                   {"B", 52.0, 8.0},
                   {"C", 54.0, 8.0},
                   {"O", 48.0, 8.0}},
                  {{"J", "RJ", {{"A", "09:00"}, {"C", "36:00"}}, {}, 4U},
                   {"K1", "RK1", {{"A", "12:00"}, {"B", "13:00"}}, {}, 4U},
                   {"K2", "RK2", {{"B", "14:00"}, {"C", "18:00"}}, {}, 4U},
                   {"J2", "RJ2", {{"O", "09:00"}, {"C", "18:00"}}, {}, 1U},
                   {"K3", "RK3", {{"O", "12:00"}, {"B", "13:00"}}, {}, 1U},
                   {"K4", "RK4", {{"B", "14:00"}, {"C", "18:00"}}, {}, 1U}},
                  "")},
      false, {}, date::days{7});
}

bool has(pareto_set<routing::journey> const& js,
         unixtime_t const dep,
         unixtime_t const arr,
         std::uint8_t const transfers) {
  return utl::any_of(js, [&](routing::journey const& j) {
    return j.departure_time() == dep && j.arrival_time() == arr &&
           j.transfers_ == transfers;
  });
}

}  // namespace

TEST(routing, pong_steps_no_further_than_the_ping_covers) {
  auto const tt = gap_tt();
  auto const day = [](unsigned const d, std::string_view const hhmm) {
    return test::at(hhmm) + date::days{d};
  };
  auto const fwd = routing::query{
      .start_time_ = interval<unixtime_t>{day(0, "10:00"), day(0, "11:00")},
      .start_ = {{test::lidx(tt, "A"), 0_minutes, 0U}},
      .destination_ = {{test::lidx(tt, "C"), 0_minutes, 0U}},
      .min_connection_count_ = 2U,
      .extend_interval_earlier_ = false,
      .extend_interval_later_ = true};
  auto const bwd = routing::query{
      .start_time_ = interval<unixtime_t>{day(6, "10:00"), day(6, "11:00")},
      .start_ = {{test::lidx(tt, "C"), 0_minutes, 0U}},
      .destination_ = {{test::lidx(tt, "O"), 0_minutes, 0U}},
      .min_connection_count_ = 2U,
      .extend_interval_earlier_ = true,
      .extend_interval_later_ = false};

  auto ss = routing::search_state{};
  auto rs = routing::raptor_state{};
  auto ms = routing::mcraptor_state{};
  auto const pong = [&](routing::query const& q, direction const dir) {
    return *routing::pong_search(tt, nullptr, ss, rs, q, dir).journeys_;
  };
  auto const bmrap = [&](routing::query const& q, direction const dir) {
    return *routing::bmrap_search<routing::mc_criteria<>>(tt, nullptr, ss, rs,
                                                          ms, q, dir)
                .journeys_;
  };
  EXPECT_TRUE(has(pong(fwd, direction::kForward), day(4, "09:00"),
                  day(5, "12:00"), 0U));
  EXPECT_TRUE(has(pong(fwd, direction::kForward), day(4, "12:00"),
                  day(4, "18:00"), 1U));
  EXPECT_TRUE(has(bmrap(fwd, direction::kForward), day(4, "09:00"),
                  day(5, "12:00"), 0U));
  EXPECT_TRUE(has(pong(bwd, direction::kBackward), day(1, "09:00"),
                  day(1, "18:00"), 0U));
  EXPECT_TRUE(has(pong(bwd, direction::kBackward), day(1, "12:00"),
                  day(1, "18:00"), 1U));
  EXPECT_TRUE(has(bmrap(bwd, direction::kBackward), day(1, "09:00"),
                  day(1, "18:00"), 0U));
}

// Randomized: sparse timetables over a week with legs up to 48 h. Every journey
// the event-based range search (search.h, a start per event: no gap between
// step and journey) finds over ten days from the window, departing (arriveBy:
// arriving) in the interval pong searched and taking at most kMaxTravelTime -
// kMinLookAhead, must be in pong's result (see pong's NEXT).
TEST(routing, pong_finds_every_journey_of_the_range_search) {
  auto rng = std::mt19937{42U};
  auto const uniform = [&](int const lo, int const hi) {
    return std::uniform_int_distribution<int>{lo, hi}(rng);
  };
  auto const tuple = [](routing::journey const& j) {
    return std::tuple{j.departure_time(), j.arrival_time(), j.transfers_};
  };
  constexpr auto kStops = 4;
  auto n_checked = 0U;
  for (auto round = 0U; round != 150U; ++round) {
    auto storage = std::deque<std::string>{};
    auto const keep = [&](std::string s) -> std::string_view {
      return storage.emplace_back(std::move(s));
    };
    auto stops = std::vector<test::stop_def>{};
    for (auto s = 0; s != kStops; ++s) {
      stops.push_back({keep(fmt::format("S{}", s)), 40.0 + 2.0 * s, 8.0});
    }
    auto trips = std::vector<test::trip_def>{};
    for (auto t = 0, n = uniform(16, 30); t != n; ++t) {
      auto times = std::vector<std::pair<std::string_view, std::string_view>>{};
      auto minute = uniform(0, 1439);
      auto prev = -1;
      for (auto i = 0, n_stops = uniform(2, 3); i != n_stops; ++i) {
        auto s = uniform(0, kStops - 1);
        while (s == prev) {
          s = uniform(0, kStops - 1);
        }
        prev = s;
        times.emplace_back(
            stops[static_cast<unsigned>(s)].id_,
            keep(fmt::format("{:02}:{:02}", minute / 60, minute % 60)));
        minute += uniform(0, 9) < 4 ? uniform(720, 2880) : uniform(10, 240);
      }
      trips.push_back({.id_ = keep(fmt::format("T{}", t)),
                       .route_ = keep(fmt::format("R{}", t)),
                       .times_ = std::move(times),
                       .day_ = static_cast<unsigned>(uniform(0, 6))});
    }
    auto const tt = test::load_feeds({test::feed(stops, trips, "")}, false, {},
                                     date::days{9});
    auto const ext = tt.external_interval();

    for (auto a = 0; a != kStops; ++a) {
      for (auto b = 0; b != kStops; ++b) {
        if (a == b) {
          continue;
        }
        for (auto const dir : {direction::kForward, direction::kBackward}) {
          auto const fwd = dir == direction::kForward;
          auto const from = test::lidx(tt, fmt::format("S{}", a));
          auto const to = test::lidx(tt, fmt::format("S{}", b));
          auto const t0 = test::kDay + date::days{fwd ? 0 : 7} +
                          std::chrono::minutes{uniform(0, 1439)};
          auto q = routing::query{
              .start_time_ =
                  interval<unixtime_t>{unixtime_t{t0}, unixtime_t{t0} + 1h},
              .start_ = {{fwd ? from : to, 0_minutes, 0U}},
              .destination_ = {{fwd ? to : from, 0_minutes, 0U}},
              .min_connection_count_ = static_cast<unsigned>(uniform(1, 3)),
              .extend_interval_earlier_ = !fwd,
              .extend_interval_later_ = fwd};

          auto ss = routing::search_state{};
          auto rs = routing::raptor_state{};
          auto const p = routing::pong_search(tt, nullptr, ss, rs, q, dir);
          auto const pong_iv = p.interval_;
          auto pong =
              std::vector<std::tuple<unixtime_t, unixtime_t, std::uint8_t>>{};
          for (auto const& j : *p.journeys_) {
            pong.push_back(tuple(j));
          }

          auto r = q;
          auto const window = std::get<interval<unixtime_t>>(q.start_time_);
          r.start_time_ =
              fwd ? interval{window.from_,
                             std::min(window.from_ + date::days{10}, ext.to_)}
                  : interval{std::max(window.to_ - date::days{10}, ext.from_),
                             window.to_};
          r.min_connection_count_ = 0U;
          r.extend_interval_earlier_ = false;
          r.extend_interval_later_ = false;
          auto rss = routing::search_state{};
          auto rrs = routing::raptor_state{};
          for (auto const& j :
               *routing::raptor_search(tt, nullptr, rss, rrs, r, dir)
                    .journeys_) {
            auto const anchor = fwd ? j.departure_time() : j.arrival_time();
            if (!pong_iv.contains(anchor) ||
                j.travel_time() >
                    routing::kMaxTravelTime - routing::kMinLookAhead) {
              continue;
            }
            ++n_checked;
            EXPECT_TRUE(utl::find(pong, tuple(j)) != end(pong))
                << "round " << round << (fwd ? " fwd " : " bwd ") << "S" << a
                << " -> S" << b << ": " << j.departure_time() << " -> "
                << j.arrival_time() << " transfers=" << unsigned{j.transfers_}
                << " missing in pong (searched " << pong_iv << ")";
          }
        }
      }
    }
  }
  EXPECT_GT(n_checked, 500U);
}
