#include "gtest/gtest.h"

#include <chrono>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fmt/format.h"

#include "google/protobuf/util/json_util.h"

#include "gtfsrt/gtfs-realtime.pb.h"

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/build_footpaths.h"
#include "nigiri/resolve.h"
#include "nigiri/routing/direct.h"
#include "nigiri/routing/leg_alternatives.h"
#include "nigiri/routing/one_to_all.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bmraptor.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/rt_transfer_rules.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#endif

#include "../raptor_search.h"
#include "../transfer_rules_util.h"
#include "./util.h"

// Real-time updates in the presence of transfers.txt rules, on the network
// test::network() (transfer_rules_util.h). Every test states its own
// transfers.txt rows and real-time messages.

using namespace nigiri;
using nigiri::test::add_empty_profile;
using nigiri::test::arrival;
using nigiri::test::at;
using nigiri::test::g_from_f;
using nigiri::test::gl_from_f;
using nigiri::test::kDay;
using nigiri::test::lidx;
using nigiri::test::load_network;
using nigiri::test::raptor_search;
using nigiri::test::station_query;
using nigiri::test::trip_update;

// GTFS-RT messages for the transfers.txt rule tests: trip updates of kDay,
// source 0.

// The run of trip_id on kDay (source 0).
rt::frun resolve(timetable const& tt,
                 rt_timetable const& rtt,
                 std::string const& trip_id) {
  return nigiri::resolve(tt, &rtt, trip_id, date::format("%Y%m%d", kDay));
}

// The real-time locations, the stop locations of all real-time transports and
// the real-time footpaths, as text.
std::string rt_state(rt_timetable const& rtt) {
  auto s = fmt::format("rt locations: {}\n", rtt.n_rt_locations());
  for (auto rt_t = rt_transport_idx_t{0U}; rt_t != rtt.n_rt_transports();
       ++rt_t) {
    s += fmt::format("rt transport {}:", to_idx(rt_t));
    for (auto i = stop_idx_t{0U};
         i != rtt.rt_transport_location_seq_[rt_t].size(); ++i) {
      s += fmt::format(" {}", to_idx(rtt.stop_location(rt_t, i)));
    }
    s += "\n";
  }
  for (auto const* fps : {&rtt.rt_footpaths_out_, &rtt.rt_footpaths_in_}) {
    for (auto l = location_idx_t{0U}; l != fps->size(); ++l) {
      auto sorted = std::vector<std::pair<std::uint32_t, std::int16_t>>{};
      for (auto const fp : (*fps)[l]) {
        sorted.emplace_back(to_idx(fp.target()), fp.duration().count());
      }
      std::ranges::sort(sorted);
      for (auto const& [target, duration] : sorted) {
        s += fmt::format("footpath {} {} -> {}: {}\n",
                         fps == &rtt.rt_footpaths_out_ ? "out" : "in",
                         to_idx(l), target, duration);
      }
    }
  }
  return s;
}

// Applies the updates; the transfer rules and the lower bounds follow, as
// motis does after every update. Applying the same message a second time must
// not change anything (motis with incremental_rt_update re-applies the same
// feed every cycle).
void update_msg(timetable const& tt,
                rt_timetable& rtt,
                transit_realtime::FeedMessage const& msg) {
  EXPECT_EQ(0U, rt::validate_transfer_times(tt, rtt, tt.internal_interval()))
      << "before the update";
  auto const apply = [&]() {
    rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "", msg);
    rt::resolve_conflicts(tt, rtt);
    rtt.update_lbs(tt);
  };
  apply();
  EXPECT_EQ(0U, rt::validate_transfer_times(tt, rtt, tt.internal_interval()))
      << "after the update";
  auto const first = rt_state(rtt);
  rt::resolve_conflicts(tt, rtt);
  EXPECT_EQ(first, rt_state(rtt)) << "after resolving again";
  apply();
  EXPECT_EQ(first, rt_state(rtt)) << "after applying the update again";
}

void update(timetable const& tt,
            rt_timetable& rtt,
            std::vector<trip_update> const& updates,
            std::string const& start_date = "20190501") {
  update_msg(tt, rtt,
             test::to_msg(updates, kDay + std::chrono::hours{8}, start_date));
}

// Further stops and trips for the tests that need them:
//   T0  (R0): A0 09:30 -> A 09:50       feeder to F
//   DAB (RD): A0 10:00 -> B 10:45       direct, no change
//   XB  (RX): X1 10:31 -> B 10:40       leaves X right after F arrives at S
//   ST1 (RS1): A2 10:00 -> S1 10:30     first half of a stay-seated chain
//   ST2 (RS2): S1 10:30 -> C 11:00      second half
//   Z: a stop about 180 m north of S4, not walkable except through rules
test::network_rows const kRows{
    .stops_ = {{"A0", 50.0, 5.9}, {"Z", 50.0020, 6.5}},
    .trips_ = {{"T0", "R0", {{"A0", "09:30"}, {"A", "09:50"}}},
               {"DAB", "RD", {{"A0", "10:00"}, {"B", "10:45"}}},
               {"XB", "RX", {{"X1", "10:31"}, {"B", "10:40"}}},
               {"ST1", "RS1", {{"A2", "10:00"}, {"S1", "10:30"}}},
               {"ST2", "RS2", {{"S1", "10:30"}, {"C", "11:00"}}}}};

// The id of the base location of l, as seen outside the routing.
std::string leg_stop_id(timetable const& tt, location_idx_t const l) {
  if (l >= tt.n_locations()) {
    return "out-of-range";
  }
  return std::string{tt.locations_.ids_[tt.base(l)].view()};
}

// The base location a trip stops at, as seen outside the routing.
std::string stop_id_at(timetable const& tt,
                       rt_timetable const& rtt,
                       std::string const& trip_id,
                       stop_idx_t const stop_idx) {
  return leg_stop_id(tt,
                     resolve(tt, rtt, trip_id)[stop_idx].get_location_idx());
}

constexpr auto const kAtoB = std::pair{"A", "B"};
constexpr auto const kAtoC = std::pair{"A", "C"};

pareto_set<routing::journey> search(
    timetable const& tt,
    rt_timetable const& rtt,
    std::pair<char const*, char const*> const& od,
    std::string_view const hhmm,
    direction const dir = direction::kForward) {
  return raptor_search(tt, &rtt,
                       station_query(tt, od.first, od.second, at(hhmm)), dir);
}

std::vector<unixtime_t> direct_arrivals(
    timetable const& tt,
    rt_timetable const& rtt,
    std::pair<char const*, char const*> const& od,
    std::string_view const from,
    std::string_view const to) {
  auto q = station_query(tt, od.first, od.second, at(from));
  q.slow_direct_ = true;
  auto res = pareto_set<routing::journey>{};
  routing::enrich_with_slow_direct<direction::kForward>(
      tt, &rtt, q, interval{at(from), at(to)}, res);
  auto arrivals = std::vector<unixtime_t>{};
  for (auto const& j : res) {
    arrivals.push_back(j.dest_time_);
  }
  return arrivals;
}

// The name of a parameterized case.
template <typename T>
std::string case_name(testing::TestParamInfo<T> const& info) {
  return std::string{info.param.name_};
}

// ===========================================================================
// 1. Delays where a rule decides a change. No track change involved: the rule
//    has to keep applying to the real-time times.
// ===========================================================================

// Trips are late or change platform; the arrival is checked before (if
// before_ is set) and after the updates, and so are the transports and
// locations real time adds (if set). Every platform change is visible at the
// trip's stop.
struct rt_case {
  std::string_view name_;
  std::string_view rules_;
  std::vector<trip_update> updates_;
  std::pair<char const*, char const*> od_;
  unixtime_t (*before_)() = nullptr;
  unixtime_t (*after_)() = nullptr;
  std::optional<std::uint32_t> n_rt_transports_{};
  std::optional<std::uint32_t> n_rt_locations_{};
  // Also with merged duplicates. Not for a rule at a stop the trip only
  // reaches by a track change: merging does not copy it (copy_rules).
  bool with_duplicates_{true};
};

std::ostream& operator<<(std::ostream& out, rt_case const& c) {
  return out << c.name_;
}

class gtfsrt_rules : public testing::TestWithParam<rt_case> {};

// The network with duplicates Fd, Gd, Hd of F, G, H (same route and times,
// also the next day), merged: F, G, H - the trips the rules and updates name -
// are dropped, their rules are copied to the duplicates.
timetable load_network_with_duplicates(std::string_view const rules) {
  auto const feed = loader::mem_dir::read(test::network(
      rules,
      {.trips_ = {
           {"Fd", "RF", {{"A", "10:00"}, {"S1", "10:30"}}, {}, 0U, 2U},
           {"Gd", "RG", {{"S2", "10:40"}, {"B", "11:00"}}, {}, 0U, 2U},
           {"Hd", "RH", {{"S1", "10:31"}, {"C", "11:00"}}, {}, 0U, 2U}}}));
  return loader::load(
      std::vector<loader::dir_source>{{feed, {}}}, {kDay, kDay + date::days{2}},
      {.merge_dupes_intra_src_ = true,
       .max_footpath_length_ = std::numeric_limits<std::uint16_t>::max()});
}

TEST_P(gtfsrt_rules, arrival) {
  auto const& c = GetParam();
  for (auto const duplicates : {false, true}) {
    if (duplicates && !c.with_duplicates_) {
      continue;
    }
    SCOPED_TRACE(duplicates ? "with merged duplicates" : "");
    auto const tt = duplicates ? load_network_with_duplicates(c.rules_)
                               : load_network(c.rules_);
    auto rtt = rt::create_rt_timetable(tt, kDay);
    if (c.before_ != nullptr) {
      EXPECT_EQ(c.before_(), arrival(tt, &rtt, c.od_));
    }
    update(tt, rtt, c.updates_);
    for (auto const& u : c.updates_) {
      for (auto const& stu : u.stus_) {
        if (stu.assigned_.has_value()) {
          EXPECT_EQ(*stu.assigned_,
                    stop_id_at(tt, rtt, u.trip_id_,
                               static_cast<stop_idx_t>(stu.seq_ - 1U)));
        }
      }
    }
    EXPECT_EQ(c.after_(), arrival(tt, &rtt, c.od_));
    if (c.n_rt_transports_.has_value()) {
      EXPECT_EQ(*c.n_rt_transports_, rtt.n_rt_transports());
    }
    if (c.n_rt_locations_.has_value()) {
      EXPECT_EQ(*c.n_rt_locations_, rtt.n_rt_locations());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    delays,
    gtfsrt_rules,
    testing::Values(
        // A slower rule that the schedule satisfies (10 min >= 8 min) becomes
        // binding once the feeder is late: 5 min < 8 min although the walk
        // alone would do. Only the trips whose change the rule decides move:
        // F (late) and G. GL, H, HL and F2 stay as scheduled.
        rt_case{"delay_makes_slower_rule_binding",
                "S,S,2,120,,,,\n"
                "S,S,2,480,,,F,G\n"
                "S,S,2,600,RF,RG,,",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}},
                kAtoB,
                g_from_f,
                gl_from_f,
                2U},
        // F 8 min late (10:38) leaves exactly the default 2 min to G (10:40):
        // the walk would do, the rule (8 min) does not.
        rt_case{"delay_leaves_exactly_the_default_change_time",
                "S,S,2,120,,,,\nS,S,2,480,,,F,G",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 8}}}},
                kAtoB,
                g_from_f,
                gl_from_f},
        // F 1 min early (10:29) leaves exactly the default 2 min to H (10:31),
        // but F -> H is banned.
        rt_case{
            "early_arrival_leaves_the_default_change_time_to_banned_partner",
            "S,S,2,120,,,,\nS,S,3,,,,F,H",
            {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = -1}}}},
            kAtoC,
            [] { return at("11:30"); },
            [] { return at("11:30"); }},
        // A delay that leaves every rule decision as it was moves nothing:
        // F -> G still has 9 min >= 8 min.
        rt_case{"delay_within_rule_moves_nothing",
                "S,S,2,120,,,,\nS,S,2,480,,,F,G",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 1}}}},
                kAtoB,
                nullptr,
                g_from_f,
                1U,
                0U},
        // A faster rule can become binding as well: F2 leaves S1 6 min after
        // F arrives, S1 takes 5 min, the RF trips among themselves 0 min. F 3
        // min late: only the rule keeps F2.
        rt_case{"delay_makes_faster_rule_binding",
                "S1,S1,2,300,,,,\nS1,S1,2,0,RF,RF,,",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 3}}}},
                std::pair{"A", "D"},
                [] { return at("11:06"); },
                [] { return at("11:06"); }},
        // A faster rule (0 min, route pair) keeps a connection the default
        // change time (2 min) would break - also after both trips moved: F
        // arrives 10:33, H leaves 10:33 and reaches C two minutes late.
        rt_case{"delay_keeps_faster_rule",
                "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 3}}},
                 {"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = 2}}}},
                kAtoC,
                g_from_f,
                [] { return at("11:02"); }},
        // A forbidden trip pair stays forbidden however late the connecting
        // trip is.
        rt_case{"delay_keeps_forbidden_pair",
                "S,S,2,120,,,,\nS,S,3,,,,F,G",
                {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .dep_delay_ = 5}}}},
                kAtoB,
                nullptr,
                gl_from_f},
        // Early events change rule decisions as well: G leaves 5 min early,
        // F -> G has 5 min < 8 min ...
        rt_case{"early_departure_makes_slower_rule_binding",
                "S,S,2,120,,,,\nS,S,2,480,,,F,G",
                {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .dep_delay_ = -5}}}},
                kAtoB,
                g_from_f,
                gl_from_f},
        // ... F arrives 5 min early, F -> H has 6 min < 8 min ...
        rt_case{"early_arrival_makes_slower_rule_binding",
                "S,S,2,120,,,,\nS,S,2,480,,,F,H",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = -5}}}},
                kAtoC,
                gl_from_f,
                gl_from_f},
        // ... F2 leaves 3 min early: F -> F2 has 3 min < S1's 5 min, the RF ->
        // RF rule (0 min) allows it.
        rt_case{"early_departure_makes_faster_rule_binding",
                "S1,S1,2,300,,,,\nS1,S1,2,0,RF,RF,,",
                {{"F2", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -3}}}},
                std::pair{"A", "D"},
                [] { return at("11:06"); },
                [] { return at("11:03"); }},
        // A timed rule (0 min) decides changes too: F 5 min late, the 1 min
        // gap to F2 is below S1's 2 min, the RF -> RF guarantee keeps F2.
        rt_case{"delay_makes_timed_rule_binding",
                "S1,S1,1,,RF,RF,,",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}},
                std::pair{"A", "D"},
                [] { return at("11:06"); },
                [] { return at("11:06"); }}),
    case_name<rt_case>);

// F -> QL and P -> QL are forbidden, QL leaves S2 4.5 h after F arrives. No
// trip from A gets to D2. F moved to S3 has to keep the ban.
TEST(gtfsrt_transfer_rules, track_change_keeps_ban_to_late_partner) {
  auto const tt = load_network(
      "S,S,3,,,,F,QL\nS,S,3,,,,P,QL",
      {.stops_ = {{"D2", 50.0, 8.5}},
       .trips_ = {{"QL", "RQL", {{"S2", "15:00"}, {"D2", "15:30"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(std::nullopt, arrival(tt, &rtt, std::pair{"A", "D2"}));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(std::nullopt, arrival(tt, &rtt, std::pair{"A", "D2"}));
}

// F -> G is guaranteed (type 1, 0 min), the walk S1 -> S2 takes 5 min.
// Scheduled, F -> G has 10 min, fine both ways, so the import leaves the
// footpath at the walk. F 7 min late: 3 min is enough by the guarantee but not
// by the footpath. G leaves more than the longest rule duration after F
// arrives and has to be found as a partner anyway.
TEST(gtfsrt_transfer_rules, delay_makes_rule_beyond_rule_window_binding) {
  auto const tt =
      test::load_network_with_walks("S,S,1,,,,F,G", {}, {{"S1", "S2", 5}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 7}}}});
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
}

// G3 leaves Y two days before it reaches S: service day 2019-05-01, S2 at
// 58:40 = 2019-05-03 10:40. F3 runs on 2019-05-03, F3 -> G3 is guaranteed
// (type 1, 0 min), the walk S1 -> S2 takes 5 min. F3 7 min late: 3 min is
// enough by the guarantee but not by the walk. G3 has to be found as a partner
// although its run started two days before.
TEST(gtfsrt_transfer_rules, delay_keeps_rule_to_partner_of_earlier_day) {
  auto const tt = test::load_network_with_walks(
      "S,S,1,,,,F3,G3",
      {.stops_ = {{"Y", 50.2, 6.0}},
       .trips_ = {{"F3", "RF3", {{"A", "10:00"}, {"S1", "10:30"}}, "", 2U},
                  {"G3",
                   "RG3",
                   {{"Y", "10:00"}, {"S2", "58:40"}, {"B", "59:00"}}}}},
      {{"S1", "S2", 5}}, 3);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto const arrival_at_b = [&]() {
    return arrival(raptor_search(
        tt, &rtt,
        station_query(tt, "A", "B", test::t("2019-05-03 10:00 Europe/Berlin")),
        direction::kForward));
  };
  EXPECT_EQ(test::t("2019-05-03 11:00 Europe/Berlin"), arrival_at_b());
  update(tt, rtt, {{"F3", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 7}}}},
         "20190503");
  EXPECT_EQ(test::t("2019-05-03 11:00 Europe/Berlin"), arrival_at_b());
}

// F4 leaves Y two days before it reaches S: service day 2019-05-01, S1 at
// 73:58 = 2019-05-04 01:58 (23:58 UTC). G4 runs on the next service day,
// 2019-05-04: S2 02:08 (00:08 UTC). F4 -> G4 is guaranteed, the walk S1 -> S2
// takes 5 min. G4 leaves 7 min early, 00:01 UTC: 3 min is enough by the
// guarantee but not by the walk. F4 arrives on the UTC day before G4 leaves
// and has to be found as a partner anyway.
TEST(gtfsrt_transfer_rules, early_departure_keeps_rule_over_midnight) {
  auto const tt = test::load_network_with_walks(
      "S,S,1,,,,F4,G4",
      {.stops_ = {{"Y", 50.2, 6.0}, {"W", 50.0, 6.3}},
       .trips_ = {{"F4",
                   "RF4",
                   {{"Y", "10:00"}, {"W", "73:30"}, {"S1", "73:58"}}},
                  {"G4", "RG4", {{"S2", "02:08"}, {"B", "02:30"}}, "", 3U}}},
      {{"S1", "S2", 5}}, 4);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto const arrival_at_b = [&]() {
    return arrival(raptor_search(
        tt, &rtt,
        station_query(tt, "W", "B", test::t("2019-05-04 01:00 Europe/Berlin")),
        direction::kForward));
  };
  EXPECT_EQ(test::t("2019-05-04 02:30 Europe/Berlin"), arrival_at_b());
  update(tt, rtt, {{"G4", {{.seq_ = 1U, .stop_id_ = "S2", .dep_delay_ = -7}}}},
         "20190504");
  EXPECT_EQ(test::t("2019-05-04 02:23 Europe/Berlin"), arrival_at_b());
}

// X runs A -> S1 like F but has no rule. The split keeps it in F's route, so it
// stands on F's virtual location at S1, whose footpath to H encodes the RF ->
// RH guarantee (0 min). X 5 min early: 1 min to H is enough by that footpath,
// but X only has S1's 2 min. X has to leave the virtual location.
TEST(gtfsrt_transfer_rules, trip_without_rules_on_shared_virtual_location) {
  auto const tt = load_network(
      "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,",
      {.trips_ = {{"X", "RX", {{"A", "10:05"}, {"S1", "10:35"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  ASSERT_TRUE(tt.locations_.is_virt(
      resolve(tt, rtt, "X")[1U].get_stop().location_idx()));
  EXPECT_EQ(at("11:30"), arrival(search(tt, rtt, kAtoC, "10:05")));
  update(tt, rtt, {{"X", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = -5}}}});
  EXPECT_EQ(at("11:30"), arrival(search(tt, rtt, kAtoC, "10:05")));
}

TEST(gtfsrt_transfer_rules, delay_moves_both_visits_of_partner) {
  auto const tt = load_network(
      "S,S,2,120,,,,\n"
      "S,S,2,480,,,F,GO",
      {.stops_ = {{"Y", 50.2, 6.5}},
       .trips_ = {{"GO",
                   "RO",
                   {{"S2", "10:40"},
                    {"Y", "10:41"},
                    {"S2", "10:42"},
                    {"B", "10:55"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("10:55"), arrival(tt, &rtt, kAtoB));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}});
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
  EXPECT_EQ(2U, rtt.n_rt_transports());
}

TEST(gtfsrt_transfer_rules, track_change_of_one_visit_keeps_rule) {
  auto const tt = load_network(
      "S,S,2,120,,,,\n"
      "S,S,2,900,,,F,GO\n"
      "S,S,2,900,,,FO,GQ",
      {.stops_ = {{"Y", 50.2, 6.5},
                  {"Z", 50.3, 6.5},
                  {"A3", 50.0, 5.5},
                  {"E", 50.0, 9.0}},
       .trips_ = {
           {"GO",
            "RO",
            {{"S2", "10:40"}, {"Y", "10:41"}, {"S2", "10:42"}, {"B", "10:55"}}},
           {"FO",
            "RFO",
            {{"A3", "10:00"},
             {"S1", "10:28"},
             {"Z", "10:29"},
             {"S1", "10:32"}}},
           {"GQ", "RGQ", {{"S2", "10:40"}, {"E", "11:00"}}},
           {"GQL", "RGQ", {{"S2", "11:10"}, {"E", "11:30"}}}}});
  for (auto const& [trip, moved, other, scheduled, od, expected] :
       {std::tuple{"GO", stop_idx_t{0U}, stop_idx_t{2U}, "S2", kAtoB, "11:00"},
        std::tuple{"GO", stop_idx_t{2U}, stop_idx_t{0U}, "S2", kAtoB, "11:00"},
        std::tuple{"FO", stop_idx_t{1U}, stop_idx_t{3U}, "S1",
                   std::pair{"A3", "E"}, "11:30"},
        std::tuple{"FO", stop_idx_t{3U}, stop_idx_t{1U}, "S1",
                   std::pair{"A3", "E"}, "11:30"}}) {
    auto rtt = rt::create_rt_timetable(tt, kDay);
    update(
        tt, rtt,
        {{trip,
          {{.seq_ = moved + 1U, .stop_id_ = scheduled, .assigned_ = "S3"}}}});
    EXPECT_EQ("S3", stop_id_at(tt, rtt, trip, moved));
    EXPECT_EQ(scheduled, stop_id_at(tt, rtt, trip, other));
    EXPECT_EQ(at(expected), arrival(tt, &rtt, od));
  }
}

std::vector<unixtime_t> alternative_arrivals(
    timetable const& tt,
    rt_timetable const& rtt,
    std::pair<char const*, char const*> const od) {
  auto const q = station_query(tt, od.first, od.second, at("10:00"));
  auto const res = raptor_search(tt, &rtt, q);
  if (res.size() != 1U) {
    return {};
  }
  auto const& j = *begin(res);
  auto last_transit = j.legs_.size();
  for (auto i = 0U; i != j.legs_.size(); ++i) {
    if (test::is_transit(j.legs_[i])) {
      last_transit = i;
    }
  }
  auto arrivals = std::vector<unixtime_t>{};
  for (auto const& a :
       routing::get_leg_alternatives(tt, &rtt, q, j, last_transit, 5U)) {
    arrivals.push_back(a.dest_time_);
  }
  return arrivals;
}

TEST(gtfsrt_transfer_rules, leg_alternatives_from_real_time_location) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ(std::vector{at("13:20")}, alternative_arrivals(tt, rtt, kAtoB));
}

TEST(gtfsrt_transfer_rules, leg_alternatives_to_moved_trip) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  EXPECT_EQ(std::vector{at("13:20")}, alternative_arrivals(tt, rtt, kAtoB));
}

TEST(gtfsrt_transfer_rules, leg_alternatives_after_delayed_feeder) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,480,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}});
  EXPECT_EQ(std::vector{at("13:20")}, alternative_arrivals(tt, rtt, kAtoB));
}

TEST(gtfsrt_transfer_rules, td_offset_at_stop_with_real_time_location) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  auto const res = raptor_search(
      tt, &rtt,
      routing::query{
          .start_time_ = at("09:50"),
          .start_match_mode_ = routing::location_match_mode::kIntermodal,
          .dest_match_mode_ = routing::location_match_mode::kIntermodal,
          .start_ = {{lidx(tt, "A"), 3_minutes, 0U}},
          .td_dest_ = {{lidx(tt, "S3"),
                        {routing::td_offset{.valid_from_ = at("00:00"),
                                            .duration_ = 4_minutes,
                                            .transport_mode_ = 0U}}}}});
  EXPECT_EQ(at("10:34"), arrival(res));
}

// F moves from its scheduled platform S1 to another platform (stated the old
// way, as a different stop_id, if is_assigned_as_stop_id).
std::vector<trip_update> move_f(std::string_view const platform,
                                bool const is_assigned_as_stop_id = false) {
  return {{"F",
           {{.seq_ = 2U,
             .stop_id_ = "S1",
             .assigned_ = std::string{platform},
             .is_assigned_as_stop_id_ = is_assigned_as_stop_id}}}};
}

// ===========================================================================
// 2. Track changes: rules bound to the TRIP (or its route) at station level
//    follow the trip to its new platform.
// ===========================================================================

INSTANTIATE_TEST_SUITE_P(
    trip_rules,
    gtfsrt_rules,
    testing::Values(
        // Slower: F -> G takes 15 min, also from the new platform.
        rt_case{"track_change_keeps_slower_trip_rule",
                "S,S,2,120,,,,\nS,S,2,900,,,F,G", move_f("S3"), kAtoB, nullptr,
                gl_from_f},
        // ... also stated the old way: a different stop_id, no
        // stop_time_properties.
        rt_case{"track_change_via_stop_id_keeps_rule",
                "S,S,2,120,,,,\nS,S,2,900,,,F,G", move_f("S3", true), kAtoB,
                nullptr, gl_from_f},
        // Faster: a timed transfer F -> H (H waits, 0 min) survives F moving
        // away from H's platform, where the walk alone would take longer than 1
        // min.
        rt_case{"track_change_keeps_timed_trip_rule",
                "S,S,2,120,,,,\nS,S,1,,,,F,H", move_f("S3"), kAtoC, g_from_f,
                g_from_f},
        // Without the rule (0 min at S1 for everyone) the same track change
        // does break the connection.
        rt_case{"track_change_without_rule_breaks_tight_connection",
                "S1,S1,2,0,,,,", move_f("S3"), kAtoC, g_from_f, gl_from_f},
        // Forbidden: the trip pair stays forbidden from the new platform.
        rt_case{"track_change_keeps_forbidden_trip_pair",
                "S,S,2,120,,,,\nS,S,3,,,,F,G", move_f("S3"), kAtoB, nullptr,
                gl_from_f},
        // Route-qualified station rule, new platform S4 never saw an RF trip.
        rt_case{"track_change_keeps_route_rule_new_location",
                "S,S,2,120,,,,\nS,S,2,900,RF,RG,,", move_f("S4"), kAtoB,
                nullptr, gl_from_f},
        // The specific rule wins on the new platform as well: the station says
        // 15 min for RF -> RG, the trip pair F -> G is timed.
        rt_case{"track_change_keeps_rule_precedence",
                "S,S,2,120,,,,\nS,S,2,900,RF,RG,,\nS,S,1,,,,F,G", move_f("S4"),
                kAtoB, g_from_f, g_from_f},
        // F is named by a trip rule (15 min, one trip), F0 and F2 only by the
        // route rules (RF: 15 min, RF -> RG: 3 min). For F -> G the trip rule
        // is the most specific one. Moved to S3, F lands on a location that
        // states the same values as F0's - but there the route pair is the
        // most specific rule (3 min), so the signature must keep the
        // specificity of F's rules.
        rt_case{"real_time_signature_keeps_specificity",
                "S,S,2,120,,,,\nS,S,2,900,,,F,\nS,S,2,900,RF,,,\n"
                "S,S,2,180,RF,RG,,",
                move_f("S3"), kAtoB, gl_from_f, gl_from_f}),
    case_name<rt_case>);

// The rule also holds if its TARGET trip changes platform.
TEST(gtfsrt_transfer_rules, track_change_of_target_trip_keeps_rule) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "G", 0U));
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoB));
  // G itself is still usable from its new platform, and a query from the
  // station finds it there.
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, std::pair{"S4", "B"}, "10:35"));
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, std::pair{"S", "B"}, "10:35"));
  EXPECT_EQ(std::vector{g_from_f()},
            direct_arrivals(tt, rtt, std::pair{"S", "B"}, "10:35", "10:45"));
}

// ... and if both change platform (two real-time virtual locations meet):
// slower (F -> G), timed (F -> H), and a faster platform rule (0 min at S3 for
// RF -> RH, and H moves there too) that only becomes binding there.
INSTANTIATE_TEST_SUITE_P(
    both_trips_move,
    gtfsrt_rules,
    testing::Values(
        rt_case{"track_change_of_both_trips_keeps_slower_rule",
                "S,S,2,120,,,,\nS,S,2,900,,,F,G",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}},
                 {"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}},
                kAtoB,
                nullptr,
                gl_from_f},
        rt_case{"track_change_of_both_trips_keeps_timed_rule",
                "S,S,2,120,,,,\nS,S,1,,,,F,H",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}},
                 {"H", {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S2"}}}},
                kAtoC,
                nullptr,
                g_from_f},
        rt_case{"track_change_of_both_trips_makes_platform_rule_binding",
                "S3,S3,2,120,,,,\nS3,S3,2,0,RF,RH,,",
                {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}},
                 {"H", {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S3"}}}},
                kAtoC,
                gl_from_f,  // S1: 1 min < 2 min default
                g_from_f}),
    case_name<rt_case>);

// F and G both change platform. An interval search from S puts both into its
// start set: the journey starts where the moved G departs now (S4, 10:40).
TEST(gtfsrt_transfer_rules, track_change_of_both_trips_interval_start) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt,
         {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}},
          {"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_GE(rtt.n_rt_locations(), 2U) << "precondition";
  auto const res = raptor_search(
      tt, &rtt, station_query(tt, "S", "B", interval{at("10:35"), at("10:50")}),
      direction::kForward);
  ASSERT_EQ(1U, res.size());
  EXPECT_EQ(at("10:40"), begin(res)->start_time_);
  EXPECT_EQ(g_from_f(), begin(res)->dest_time_);
}

// ===========================================================================
// 3. Track changes: rules bound to the PLATFORM stay with the platform.
// ===========================================================================

INSTANTIATE_TEST_SUITE_P(
    platform_rules,
    gtfsrt_rules,
    testing::Values(
        // Leaving a slow platform: S1 -> S2 takes 15 min for F, S3 -> S2 does
        // not.
        rt_case{"track_change_leaves_platform_rule_behind",
                "S1,S2,2,120,,,,\nS1,S2,2,900,,,F,", move_f("S3"), kAtoB,
                gl_from_f, g_from_f},
        // Entering a slow platform (trip-qualified: no virtual location at S3):
        // the rule only becomes binding through the track change.
        rt_case{"track_change_makes_trip_platform_rule_binding",
                "S3,S2,2,120,,,,\nS3,S2,2,900,,,F,",
                move_f("S3"),
                kAtoB,
                g_from_f,
                gl_from_f,
                {},
                {},
                false},
        // Entering a slow platform (route-qualified: F0 already stops at a
        // virtual location of S3).
        rt_case{"track_change_makes_route_platform_rule_binding",
                "S3,S2,2,120,,,,\nS3,S2,2,900,RF,,,", move_f("S3"), kAtoB,
                g_from_f, gl_from_f},
        // Entering a forbidden platform pair: no transfer S3 -> S2 for F at
        // all, and G and GL both leave from S2. What is left is the next
        // feeder, P, two hours later.
        rt_case{"track_change_makes_forbidden_platform_rule_binding",
                "S3,S2,2,120,,,,\nS3,S2,3,,,,F,",
                move_f("S3"),
                kAtoB,
                g_from_f,
                [] { return at("13:20"); },
                {},
                {},
                false},
        // ... also for a route pair whose departing side has no location of
        // its own in the schedule: G has to move, too. (P -> Q is banned, so
        // F -> Q is the only way to 13:20.)
        rt_case{"track_change_makes_forbidden_route_pair_binding",
                "S4,S2,3,,RF,RG,,\nS,S,3,,RP,RQ,,\nX,X,3,,RP,RQ,,",
                move_f("S4"), kAtoB, g_from_f, [] { return at("13:20"); }},
        // An unqualified platform rule needs no virtual location: it stays
        // with S1.
        rt_case{"unqualified_platform_rule", "S1,S2,2,900,,,,", move_f("S3"),
                kAtoB, gl_from_f, g_from_f},
        // Precedence against a rule that names the new platform without
        // qualifying the trip: "anything from S4 to an RG trip at S2: 0 min"
        // names both stops exactly and beats "RF trips at the station: 15 min".
        rt_case{"track_change_platform_rule_beats_station_rule",
                "S,S,2,120,,,,\nS,S,2,900,RF,,,\n"
                "S4,S2,2,120,,,,\nS4,S2,2,0,,RG,,",
                move_f("S4"), kAtoB, gl_from_f, g_from_f}),
    case_name<rt_case>);

// ===========================================================================
// 4. Track change and delay together, reverting, searching the other way.
// ===========================================================================

// 8 min rule, satisfied by the schedule; F changes platform and is 5 min late.
TEST(gtfsrt_transfer_rules, track_change_and_delay_make_rule_binding) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,480,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));  // 10 min >= 8 min
  update(
      tt, rtt,
      {{"F",
        {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3", .arr_delay_ = 5}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoB));  // 5 min < 8 min
}

// A track change that is taken back restores the scheduled rules.
TEST(gtfsrt_transfer_rules, track_change_reverted) {
  auto const tt = load_network("S1,S2,2,120,,,,\nS1,S2,2,900,,,F,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 0}}}});
  EXPECT_EQ("S1", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoB));
}

// ST1 -> ST2 stay seated at S1; a rule names ST2 there. Moving the handover
// stop to S3 and taking it back restores the schedule, and a repeated revert
// message changes nothing.
TEST(gtfsrt_transfer_rules,
     revert_at_stay_seated_handover_stop_restores_schedule) {
  auto const tt = load_network(
      "S1,S1,4,,,,ST1,ST2\nS,S,2,120,,,,\nS,S,2,900,,,F,ST2", kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto n_location_changes = 0U;
  rtt.set_change_callback([&](transport, stop_idx_t, event_type,
                              std::optional<location_idx_t> const l,
                              std::optional<bool>, std::optional<duration_t>) {
    n_location_changes += l.has_value() ? 1U : 0U;
  });

  auto const handover_location = [&]() {
    return resolve(tt, rtt, "ST2")[0U].get_stop().location_idx();
  };
  auto const scheduled = handover_location();

  update(tt, rtt,
         {{"ST2", {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  ASSERT_NE(0U, n_location_changes) << "precondition: the move applied";

  auto const revert =
      trip_update{"ST2", {{.seq_ = 1U, .stop_id_ = "S1", .arr_delay_ = 0}}};
  update(tt, rtt, {revert});
  EXPECT_EQ(scheduled, handover_location());

  n_location_changes = 0U;
  update(tt, rtt, {revert});
  EXPECT_EQ(0U, n_location_changes);
}

// A second track change replaces the first one.
TEST(gtfsrt_transfer_rules, track_change_twice) {
  auto const tt = load_network("S3,S2,2,120,,,,\nS3,S2,2,900,,,F,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoB));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}}});
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
}

// A same-stop rule of the moved trip: F -> any trip at S3 takes 15 min, S3
// itself 2 min. Y leaves S3 5 min after F arrives. Scheduled, F walks over
// from S1 and gets Y. Moved to S3, F misses Y and takes HL - only if F does not
// stand on S3 itself.
TEST(gtfsrt_transfer_rules, track_change_makes_same_stop_rule_binding) {
  auto const tt = load_network(
      "S3,S3,2,120,,,,\nS3,S3,2,900,,,F,",
      {.trips_ = {{"Y", "RY", {{"S3", "10:35"}, {"C", "11:10"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("11:10"), arrival(tt, &rtt, kAtoC));
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, kAtoC));
}

// Backward search uses the rule of the new platform too: arriving at B by
// 11:05 needs G, which F cannot reach from S3. The same holds for a departure
// interval instead of one departure time (range search), in both directions.
TEST(gtfsrt_transfer_rules, track_change_backward_and_interval_search) {
  auto const tt = load_network("S3,S2,2,120,,,,\nS3,S2,2,900,,,F,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto const before =
      search(tt, rtt, std::pair{"B", "A"}, "11:05", direction::kBackward);
  EXPECT_EQ(1U, before.size());
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  auto const after =
      search(tt, rtt, std::pair{"B", "A"}, "11:05", direction::kBackward);
  EXPECT_EQ(0U, after.size());
  auto const later =
      search(tt, rtt, std::pair{"B", "A"}, "11:35", direction::kBackward);
  ASSERT_EQ(1U, later.size());
  EXPECT_EQ(at("10:00"), begin(later)->dest_time_);

  auto const range = [&](direction const dir, char const* from,
                         char const* to) {
    return raptor_search(
        tt, &rtt,
        station_query(tt, from, to, interval{at("09:30"), at("11:40")}), dir);
  };
  auto const fwd = range(direction::kForward, "A", "B");
  ASSERT_EQ(1U, fwd.size());
  EXPECT_EQ(at("10:00"), begin(fwd)->start_time_);
  EXPECT_EQ(gl_from_f(), begin(fwd)->dest_time_);

  auto const bwd = range(direction::kBackward, "B", "A");
  ASSERT_EQ(1U, bwd.size());
  EXPECT_EQ(at("10:00"), begin(bwd)->dest_time_);
  EXPECT_EQ(gl_from_f(), begin(bwd)->start_time_);
}

// ===========================================================================
// 5. What a journey and a query see of a moved trip.
// ===========================================================================

// The journey names the platform the trip really stops at, and a query to the
// station or to the new platform arrives with the moved trip. (A query from
// the station: track_change_of_target_trip_keeps_rule.)
TEST(gtfsrt_transfer_rules, journey_and_query_see_new_platform) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));

  auto const res = search(tt, rtt, std::pair{"A", "B"}, "10:00");
  ASSERT_EQ(1U, res.size());
  auto const& legs = begin(res)->legs_;
  ASSERT_LE(2U, legs.size());
  EXPECT_EQ("S3", leg_stop_id(tt, legs.front().to_));
  EXPECT_EQ("S2", leg_stop_id(tt, legs.back().from_));
  for (auto const& l : legs) {
    EXPECT_LT(l.from_, tt.n_locations());
    EXPECT_LT(l.to_, tt.n_locations());
  }

  EXPECT_EQ(at("10:30"), arrival(tt, &rtt, std::pair{"A", "S"}));
  EXPECT_EQ(at("10:30"), arrival(tt, &rtt, std::pair{"A", "S3"}));
  EXPECT_EQ(std::vector{at("10:30")},
            direct_arrivals(tt, rtt, std::pair{"A", "S"}, "10:00", "10:10"));
}

// P -> Q can change at S or at X. Once P moved to S3, where P -> S2 is not
// possible, the change has to happen at X - and optimize_footpaths, which
// moves changes to better places afterwards, must not move it back to S.
TEST(gtfsrt_transfer_rules, track_change_transfer_not_moved_to_forbidden_pair) {
  auto const tt = load_network("S3,S2,2,120,,,,\nS3,S2,3,,,,P,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"P", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "P", 1U));
  auto const res = search(tt, rtt, std::pair{"A", "B"}, "12:00");
  ASSERT_EQ(1U, res.size());
  EXPECT_EQ(at("13:20"), begin(res)->dest_time_);
  auto const& legs = begin(res)->legs_;
  ASSERT_LE(2U, legs.size());
  EXPECT_EQ("X1", leg_stop_id(tt, legs.front().to_));
  EXPECT_EQ("X2", leg_stop_id(tt, legs.back().from_));
}

// ===========================================================================
// 6. Situations around the real-time virtual locations themselves.
// ===========================================================================

// Two trips of one route move to the same new platform, and the route's own
// rule (RF -> RF takes 10 min) is their transfer time - F -> F2 has 6 min,
// 11 min once F2 is late.
TEST(gtfsrt_transfer_rules, track_change_of_route_pair_keeps_own_rule) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,600,RF,RF,,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(0U, search(tt, rtt, std::pair{"A", "D"}, "10:00").size());
  update(tt, rtt,
         {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}},
          {"F2", {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S4"}}}});
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "F2", 0U));
  auto const n_rt_locations = rtt.n_rt_locations();
  EXPECT_EQ(0U, search(tt, rtt, std::pair{"A", "D"}, "10:00").size());
  update(
      tt, rtt,
      {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}},
       {"F2",
        {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S4", .dep_delay_ = 5}}}});
  EXPECT_EQ(n_rt_locations, rtt.n_rt_locations());  // found, not created
  EXPECT_EQ(at("11:11"), arrival(tt, &rtt, std::pair{"A", "D"}));
}

// No change of vehicles at S4 at all (same-stop ban): that also holds between
// the platform and the real-time virtual location of a moved trip.
TEST(gtfsrt_transfer_rules, track_change_onto_platform_without_transfers) {
  auto const rules = std::string{"S,S,2,120,,,,\nS,S,2,900,,,F,G"};
  auto const moves = std::vector<trip_update>{
      {"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}},
      {"HL", {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S4"}}}};
  {
    auto const tt = load_network(rules);
    auto rtt = rt::create_rt_timetable(tt, kDay);
    update(tt, rtt, moves);
    EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoC));  // F -> HL at S4
  }
  {
    auto const tt = load_network(rules + "\nS4,S4,3,,,,,");
    auto rtt = rt::create_rt_timetable(tt, kDay);
    update(tt, rtt, moves);
    EXPECT_EQ(0U, search(tt, rtt, kAtoC, "10:00").size());
  }
}

// The kept timed transfer F -> H from a real-time virtual location, searched
// forward and backward - until the stop there gets skipped.
TEST(gtfsrt_transfer_rules, skipped_stop_at_real_time_location) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,1,,,,F,H");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoC));
  auto const bwd =
      search(tt, rtt, std::pair{"C", "A"}, "11:00", direction::kBackward);
  ASSERT_EQ(1U, bwd.size());
  EXPECT_EQ(at("10:00"), begin(bwd)->dest_time_);

  update(tt, rtt,
         {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .is_skipped_ = true}}}});
  EXPECT_EQ(0U, search(tt, rtt, kAtoC, "10:00").size());
}

// A profile changes at a virtual location in its transfer time: F -> H (1 min)
// only through the F -> H rule - also once H is a real-time transport (5 min
// late at C), which the profile finds at its scheduled location (not at a
// real-time virtual location).
TEST(gtfsrt_transfer_rules, other_profile_finds_real_time_trips_at_rule_stops) {
  constexpr auto const kProfile = profile_idx_t{1U};
  auto tt = load_network("S,S,2,120,,,,\nS,S,2,60,,,F,H");
  add_empty_profile(tt, kProfile);

  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto const arrival_at_c = [&](profile_idx_t const prf) {
    auto q = station_query(tt, "A", "C", at("10:00"));
    q.prf_idx_ = prf;
    auto const res = raptor_search(tt, &rtt, std::move(q), direction::kForward);
    return res.size() == 1U ? begin(res)->dest_time_ : unixtime_t{};
  };
  EXPECT_EQ(g_from_f(), arrival_at_c(kDefaultProfile));
  EXPECT_EQ(g_from_f(), arrival_at_c(kProfile));

  update(tt, rtt, {{"H", {{.seq_ = 2U, .stop_id_ = "C", .arr_delay_ = 5}}}});
  EXPECT_EQ(at("11:05"), arrival_at_c(kDefaultProfile));
  EXPECT_EQ(at("11:05"), arrival_at_c(kProfile));
}

// Door to door: offsets to the platforms the moved trips use now.
TEST(gtfsrt_transfer_rules, intermodal_with_moved_trips) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt,
         {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}},
          {"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  // ... to a door 4 min from S3, arriving with F
  auto const to_s3 = nigiri::test::raptor_intermodal_search(
      tt, &rtt, {{lidx(tt, "A"), 3_minutes, 0U}},
      {{lidx(tt, "S3"), 4_minutes, 0U}}, at("09:50"));
  ASSERT_EQ(1U, to_s3.size());
  EXPECT_EQ(at("10:34"), begin(to_s3)->dest_time_);
  // ... from a door 5 min from S4, leaving with G
  auto const from_s4 = nigiri::test::raptor_intermodal_search(
      tt, &rtt, {{lidx(tt, "S4"), 5_minutes, 0U}},
      {{lidx(tt, "B"), 2_minutes, 0U}}, at("10:30"));
  ASSERT_EQ(1U, from_s4.size());
  EXPECT_EQ(at("11:02"), begin(from_s4)->dest_time_);
}

// What a stop is called must not depend on whether a rule gave the trip stop
// a virtual location: F stops at platform S1 of station S either way, and an
// alert for the station reaches it.
TEST(gtfsrt_transfer_rules, rule_stop_is_its_platform) {
  auto const with_rule = load_network("S,S,2,120,,,,\nS,S,2,900,,,F,G");
  auto const without_rule = load_network("");
  for (auto const* tt : {&without_rule, &with_rule}) {
    auto rtt = rt::create_rt_timetable(*tt, kDay);
    auto const alert = alert_idx_t{
        static_cast<std::uint32_t>(rtt.alerts_.impact_period_.size())};
    rtt.alerts_.impact_period_.emplace_back(
        std::vector<interval<unixtime_t>>{});  // no period: always active
    rtt.alerts_.location_[lidx(*tt, "S")].push_back(alert);

    auto const fr = resolve(*tt, rtt, "F");  // run_stop points into it
    auto const stop = fr[1U];
    ASSERT_EQ(tt == &with_rule,
              tt->locations_.is_virt(stop.get_stop().location_idx()));
    EXPECT_EQ("S", stop.name(lang_t{}));
    EXPECT_EQ("S", stop.id());
    EXPECT_EQ("S1", stop.get_location_id());
    EXPECT_TRUE(
        rtt.alerts_
            .get_alerts(
                *tt, rtt,
                {.t_ = fr.t_,
                 .stop_range_ = {stop.stop_idx_,
                                 static_cast<stop_idx_t>(stop.stop_idx_ + 1U)},
                 .rt_ = fr.rt_},
                alert_stop_match::kStopMatch)
            .contains(alert));
  }
}

// The timed rule S4 -> X1 for route RF only binds F once F is moved to S4 -
// then F's real-time virtual location has the rule's 0 min transfer to
// X1, and T0 + F + XB arrives at B 10:40, before the direct DAB (10:45) but
// with two changes. When F arrives (round 2), DAB's 10:45 is already known:
// the lower bound of F's location must know that transfer, or the arrival is
// pruned.
TEST(gtfsrt_transfer_rules, lower_bound_knows_real_time_rule_edges) {
  auto const tt = load_network("S4,X1,1,,RF,,,", kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto const arrives_at_10_40 = [](pareto_set<routing::journey> const& res) {
    return utl::any_of(res, [](routing::journey const& j) {
      return j.dest_time_ == at("10:40");
    });
  };

  // Control: from A, F is the first vehicle and nothing is known about B yet
  // when it arrives - the rule's transfer takes F + XB to B at 10:40.
  ASSERT_TRUE(arrives_at_10_40(search(tt, rtt, kAtoB, "10:00")))
      << "precondition: the real-time rule edge works";

  EXPECT_TRUE(arrives_at_10_40(search(tt, rtt, std::pair{"A0", "B"}, "09:30")));
}

// S1 is the stay-seated handover stop of ST1 -> ST2: one vehicle, it arrives as
// ST1 and departs as ST2. Getting off there is ST1's rule (ST1 -> G: 5 min),
// not ST2's (ST2 -> G: 1 min) - nobody gets off ST2 at its first stop. Moved to
// S3 and 6 min late (10:36), the passenger of ST1 misses G (10:40) and takes
// GL (B 11:30). The real-time signature at the handover stop must not let ST2's
// rule decide.
TEST(gtfsrt_transfer_rules,
     track_change_at_handover_stop_keeps_rule_of_arriving_trip) {
  auto const tt = load_network(
      "S1,S1,4,,,,ST1,ST2\nS,S,2,120,,,,\nS,S,2,300,,,ST1,G\n"
      "S,S,2,60,,,ST2,G",
      kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(
      tt, rtt,
      {{"ST1",
        {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3", .arr_delay_ = 6}}}});
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, std::pair{"A2", "B"}));
}

// The handover stop has a rule on both sides: getting off is ST1's rule (ST1 ->
// G: 5 min), getting on is ST2's (F -> ST2: 15 min). Moved to S3 and 6 min late
// (10:36), the one location of the stop has to keep both: ST1 misses G (4 min)
// and takes GL, F misses ST2 (6 min, C 11:06) and takes HL (C 11:30).
TEST(gtfsrt_transfer_rules, track_change_at_handover_stop_keeps_both_rules) {
  auto const tt = load_network(
      "S1,S1,4,,,,ST1,ST2\nS,S,2,120,,,,\nS,S,2,300,,,ST1,G\n"
      "S,S,2,900,,,F,ST2",
      kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, std::pair{"A2", "B"}));
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, kAtoC));
  update(
      tt, rtt,
      {{"ST1",
        {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3", .arr_delay_ = 6}}},
       {"ST2",
        {{.seq_ = 1U, .stop_id_ = "S1", .assigned_ = "S3", .dep_delay_ = 6}}}});
  EXPECT_EQ("S3", stop_id_at(tt, rtt, "ST2", 0U));
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, std::pair{"A2", "B"}));
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, kAtoC));
}

// ===========================================================================
// 7. Rebuilt walks and start walks.
// ===========================================================================

// The walks of the default profile can come from a street router (motis:
// osr_footpath): a trip that moves to another platform walks like that
// platform does. F moves to S4, where a rule names it, so it moves to a
// real-time virtual location.
TEST(gtfsrt_transfer_rules, track_change_follows_routed_walks) {
  constexpr auto const kRules = "S4,S4,2,120,,,,\nS4,S4,2,900,,,F,HL";
  auto const moves = std::vector<trip_update>{
      {"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}}};
  for (auto const& [tt, expected] :
       {std::pair{load_network(kRules), g_from_f()},  // beeline S4 -> S2: 2 min
        std::pair{test::load_network_with_walks(kRules, {}, {{"S4", "S2", 12}}),
                  gl_from_f()}}) {
    auto rtt = rt::create_rt_timetable(tt, kDay);
    update(tt, rtt, moves);
    EXPECT_EQ(expected, arrival(tt, &rtt, kAtoB));
  }
}

// Z -> S4 is a 5 min rule, Z -> S4 for the trip G a 10 min one. Once G and GL
// are moved to S4, a start at Z 10:32 cannot make G (10:40) but makes GL
// (11:10): the start offset of G's real-time virtual location is the trip
// rule's, not its base location's. With the base location's offset, the
// search would find a journey it cannot reconstruct and drop it - and GL,
// which it dominated, with it.
TEST(gtfsrt_transfer_rules, start_offset_of_real_time_location_honours_rule) {
  auto const tt = load_network("Z,S4,2,300,,,,\nZ,S4,2,600,,,,G", kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt,
         {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}},
          {"GL", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto q = station_query(tt, "Z", "B", at("10:32"));
  q.start_match_mode_ = routing::location_match_mode::kExact;
  auto const res = raptor_search(tt, &rtt, std::move(q), direction::kForward);
  ASSERT_EQ(1U, res.size());
  EXPECT_EQ(gl_from_f(), begin(res)->dest_time_);
}

// The first walk of a journey that boards at a real-time virtual location is
// that location's own, the one the search took: the rule's 30 min to G at S4,
// not the 2 min to the platform S4 - neither when the journey is reconstructed
// nor when its walks are shortened afterwards, nor when the ping-pong search
// rebuilds the middle of G -> M1 -> M2 from a direct connection.
TEST(gtfsrt_transfer_rules, start_walk_to_real_time_virtual_location) {
  auto const tt = load_network(
      "S1,S4,2,120,,,,\nS1,S4,2,1800,,,,G",
      {.stops_ = {{"Y", 50.0, 9.5}, {"Z", 50.0, 10.0}},
       .trips_ = {{"M1", "RM1", {{"B", "11:10"}, {"Y", "11:30"}}},
                  {"M2", "RM2", {{"Y", "11:40"}, {"Z", "12:00"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto q = test::exact_query(tt, "S1", "Z", interval{at("10:00"), at("10:15")});
  auto const res = raptor_search(tt, &rtt, std::move(q), direction::kForward);
  ASSERT_EQ(1U, res.size());
  auto const& j = *begin(res);
  ASSERT_TRUE(holds_alternative<footpath>(j.legs_.front().uses_));
  EXPECT_EQ("S4", leg_stop_id(tt, j.legs_.front().to_));
  EXPECT_EQ(30_minutes, get<footpath>(j.legs_.front().uses_).duration());
}

// One-to-all from S4 at 10:30 boards G, moved there: G leaves from its
// real-time virtual location at S4, which starts like the stop itself. B is
// reached with G at 11:00.
TEST(gtfsrt_transfer_rules, one_to_all_starts_at_real_time_virtual_location) {
  auto const tt = load_network("S1,S4,2,120,,,,\nS1,S4,2,1800,,,,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto const b =
      test::one_to_all(tt, &rtt, direction::kForward, "S4", "B", "10:30")
          .fastest_;
  EXPECT_EQ(1U, b.k_);
  EXPECT_EQ(30, b.duration_);
}

// The via S4 (10 min) holds at G's real-time virtual location there as it
// does at the stop: Z -> S4 is a 10 min rule walk for G, so G (S4 10:40)
// leaves Z at 10:20 at the latest - not at 10:30, without the stay.
TEST(gtfsrt_transfer_rules, start_walk_to_real_time_virtual_location_of_via) {
  auto const tt = load_network("Z,S4,2,300,,,,\nZ,S4,2,600,,,,G", kRows);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto q = station_query(tt, "Z", "B", interval{at("10:00"), at("10:35")});
  q.start_match_mode_ = routing::location_match_mode::kExact;
  q.via_stops_ = {{lidx(tt, "S4"), 10_minutes}};
  auto const res = raptor_search(tt, &rtt, std::move(q), direction::kForward);
  ASSERT_EQ(1U, res.size());
  EXPECT_EQ(at("10:20"), begin(res)->start_time_);
  EXPECT_EQ(g_from_f(), begin(res)->dest_time_);
}

// A profile sees G at the platform S4, not at its real-time virtual location
// (the default profile's) with the rule's 5 min from S1: the profile has no
// walks between stops, so after F arrives at S1 (10:30), G (10:40) is out of
// reach.
TEST(gtfsrt_transfer_rules, profile_ignores_real_time_virtual_location) {
  constexpr auto const kProfile = profile_idx_t{1U};
  auto tt = load_network("S1,S4,2,120,,,,\nS1,S4,2,300,,,,G");
  add_empty_profile(tt, kProfile);
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"G", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}}});
  ASSERT_EQ(1U, rtt.n_rt_locations()) << "precondition";

  auto q = test::exact_query(tt, "A", "B", at("10:00"));
  q.prf_idx_ = kProfile;
  EXPECT_TRUE(
      raptor_search(tt, &rtt, std::move(q), direction::kForward).empty());
}

// S4 bans changes, except RF -> RH (1 min). H4 (RH) leaves S4 15 min after F,
// moved there, arrives: the exception holds at any gap.
TEST(gtfsrt_transfer_rules, track_change_onto_banned_platform_keeps_exception) {
  auto const tt = load_network(
      "S4,S4,3,,,,,\nS4,S4,2,60,RF,RH,,",
      {.trips_ = {{"H4", "RH", {{"S4", "10:45"}, {"C", "11:15"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("11:15"), arrival(tt, &rtt, kAtoC));  // F -> walk -> H4
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}}});
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "F", 1U));
  EXPECT_EQ(at("11:15"), arrival(tt, &rtt, kAtoC));
}

// The RF -> RG rule (8 min) puts F on a location it only arrives at. The
// through trip Y (RF) is 20 min late: Y -> GL (5 min) needs the rule as well,
// so Y moves to F's location - where K's passengers have to be able to board
// it.
//   GX (RG): S2 10:35 -> B 10:55 (makes F -> RG binding)
//   Y  (RF): A 10:00 -> S1 10:45 -> D 11:15
//   K  (RK): C 10:20 -> S2 10:40, then a walk to Y at S1
TEST(gtfsrt_transfer_rules, move_onto_location_without_departures) {
  auto const tt = load_network(
      "S,S,2,120,,,,\nS,S,2,480,RF,RG,,",
      {.trips_ = {
           {"GX", "RG", {{"S2", "10:35"}, {"B", "10:55"}}},
           {"Y", "RF", {{"A", "10:00"}, {"S1", "10:45"}, {"D", "11:15"}}},
           {"K", "RK", {{"C", "10:20"}, {"S2", "10:40"}}}}});
  ASSERT_LT(0U, test::n_virts(tt));
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("11:15"), arrival(tt, &rtt, std::pair{"C", "D"}, "10:15"));
  update(tt, rtt,
         {{"Y",
           {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 20, .dep_delay_ = 20},
            {.seq_ = 3U, .stop_id_ = "D", .arr_delay_ = 20}}}});
  EXPECT_EQ(at("11:35"), arrival(tt, &rtt, std::pair{"C", "D"}, "10:15"));
}

// F -> G (at S) and M -> K (at X) are guaranteed (type 1, 0 min), the walks
// S1 <-> S2 and X1 <-> X2 take 5 min, S1 -> X1 8 min (X1 -> S1 30 min). F 7
// min late and K 3 min early break both guarantees by the walks: F, K and
// their partners G, M each move to a real-time virtual location. F -> K has no
// rule, the walk between their locations is S1 -> X1's (not the way back): F
// (10:37) still reaches K (10:47), not only KL (11:20) at X1.
//   M  (RM): Y 10:10 -> X2 10:44
//   K  (RK): X1 10:50 -> D 11:20
//   KL (RK): X1 11:20 -> D 11:50
TEST(gtfsrt_transfer_rules, walk_between_real_time_locations) {
  auto const tt = test::load_network_with_walks(
      "S,S,1,,,,F,G\nX,X,1,,,,M,K",
      {.stops_ = {{"Y", 50.2, 6.8}},
       .trips_ = {{"M", "RM", {{"Y", "10:10"}, {"X2", "10:44"}}},
                  {"K", "RK", {{"X1", "10:50"}, {"D", "11:20"}}},
                  {"KL", "RK", {{"X1", "11:20"}, {"D", "11:50"}}}}},
      {{"S1", "S2", 5}, {"X1", "X2", 5}, {"S1", "X1", 8, 30}});
  auto const f =
      trip_update{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 7}}};
  auto const k =
      trip_update{"K", {{.seq_ = 1U, .stop_id_ = "X1", .dep_delay_ = -3}}};
  // Both orders: the location placed second builds the walk between them
  // (F's from the walks out of S1, K's from the walks into X1).
  for (auto const& updates : {std::vector{f, k}, std::vector{k, f}}) {
    auto rtt = rt::create_rt_timetable(tt, kDay);
    EXPECT_EQ(at("11:06"), arrival(tt, &rtt, std::pair{"A", "D"}));  // F -> F2
    update(tt, rtt, updates);
    ASSERT_EQ(4U, rtt.n_rt_locations()) << "precondition";
    EXPECT_EQ(at("11:17"), arrival(tt, &rtt, std::pair{"A", "D"}))
        << updates.front().trip_id_ << " first";
  }
}

// F -> G takes 8 min by rule, Y2 -> HL 5 min, other changes at S 2 min. F 5
// min late makes F -> G binding: F moves to a real-time virtual location at S1
// it only arrives at (G moves as well). Y2 2 min late still makes HL (9 min >=
// 5 min) and has to stay: the change from S2 to F's location has to be the one
// to S1, although nothing leaves there.
//   Y2 (RY): A2 10:20 -> S2 10:50
TEST(gtfsrt_transfer_rules, partner_stays_next_to_arrival_only_location) {
  auto const tt = load_network(
      "S,S,2,120,,,,\nS,S,2,480,,,F,G\nS,S,2,300,,,Y2,HL",
      {.trips_ = {{"Y2", "RY", {{"A2", "10:20"}, {"S2", "10:50"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(g_from_f(), arrival(tt, &rtt, kAtoB));
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, std::pair{"A2", "C"}));
  update(tt, rtt,
         {{"Y2", {{.seq_ = 2U, .stop_id_ = "S2", .arr_delay_ = 2}}},
          {"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}});
  EXPECT_EQ(2U, rtt.n_rt_locations());
  EXPECT_EQ(gl_from_f(), arrival(tt, &rtt, kAtoB));
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, std::pair{"A2", "C"}));
}

// Changes at S4 take 2 min, RF -> RH 10 min, changes to RG are banned. F and
// GX move to S4. F (10:30) -> H4 (10:35) breaks the RF -> RH rule: F moves to
// a real-time virtual location at S4 it only arrives at (H4 moves as well).
// GX (10:20) is banned from every arrival at S4, so it cannot stay on the
// platform. Its own location keeps the walks from S1..S3: F0 (S3 09:30) still
// reaches GX and B at 10:45, not only G (11:00).
//   H4 (RH): S4 10:35 -> C 11:05
//   GX (RG): S2 10:20 -> B 10:45
TEST(gtfsrt_transfer_rules, banned_departure_keeps_walks_from_neighbours) {
  auto const tt = load_network(
      "S4,S4,2,120,,,,\nS4,S4,2,600,RF,RH,,\nS4,S4,3,,,RG,,",
      {.trips_ = {{"H4", "RH", {{"S4", "10:35"}, {"C", "11:05"}}},
                  {"GX", "RG", {{"S2", "10:20"}, {"B", "10:45"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("10:45"), arrival(tt, &rtt, std::pair{"A2", "B"}, "09:00"));
  update(tt, rtt,
         {{"GX", {{.seq_ = 1U, .stop_id_ = "S2", .assigned_ = "S4"}}},
          {"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S4"}}}});
  EXPECT_EQ("S4", stop_id_at(tt, rtt, "GX", 0U));
  EXPECT_EQ(at("10:45"), arrival(tt, &rtt, std::pair{"A2", "B"}, "09:00"));
}

// The journeys from -> to (departing at hhmm) of mcraptor with the walking
// criterion, on the CPU and, in CUDA builds, the GPU. test::raptor_search only
// checks them against raptor's departure, arrival and transfers. BMRAPP the
// same, departing within 10 min of hhmm (it hands a fixed time to mcraptor).
std::vector<std::pair<char const*, pareto_set<routing::journey>>> walk_journeys(
    timetable const& tt,
    rt_timetable& rtt,
    char const* from,
    char const* to,
    std::string_view const hhmm) {
  auto const q = station_query(tt, from, to, at(hhmm));
  auto const run = [&](auto& state) {
    auto ss = routing::search_state{};
    return *routing::raptor_search<routing::non_transit_criteria>(
                tt, &rtt, ss, state, q, direction::kForward)
                .journeys_;
  };
  auto res =
      std::vector<std::pair<char const*, pareto_set<routing::journey>>>{};
  auto qi = q;
  qi.start_time_ = interval{at(hhmm), at(hhmm) + 10_minutes};
  auto const bmrapp = [&](auto& algo_state) {
    auto ss = routing::search_state{};
    auto ms = routing::mcraptor_state{};
    return *routing::bmrap_profile_search<routing::non_transit_criteria>(
                tt, &rtt, ss, algo_state, ms, qi, direction::kForward)
                .journeys_;
  };
  auto cpu = routing::mcraptor_state{};
  res.emplace_back("cpu", run(cpu));
  auto cpu_bmrapp = routing::raptor_state{};
  res.emplace_back("bmrapp", bmrapp(cpu_bmrapp));
#if defined(NIGIRI_CUDA)
  rtt.gpu_rtt_.ptr_ = routing::gpu::make_gpu_rtt(tt, rtt);
  auto const gtt = routing::gpu::gpu_timetable{tt};
  auto gpu = routing::gpu::gpu_mcraptor_state{gtt};
  res.emplace_back("gpu", run(gpu));
  auto gpu_bmrapp =
      routing::gpu::gpu_raptor_state{gtt, routing::gpu::gpu_mcraptor_limits{}};
  res.emplace_back("gpu bmrapp", bmrapp(gpu_bmrapp));
#endif
  return res;
}

// F has 15 min to change at S3 (other arrivals 6 min) and moves there: it
// stands on a real-time virtual location of S3, 15 min of footpath away from
// Y2. That footpath is a change within S3, no walk.
//   Y1 (RY): S3 10:40 -> C 11:10   10 min after F: too short
//   Y2 (RY): S3 10:50 -> C 11:20
TEST(gtfsrt_transfer_rules, change_at_real_time_location_is_no_walk) {
  auto const tt = load_network(
      "S3,S3,2,360,,,,\nS3,S3,2,900,,,F,",
      {.trips_ = {{"Y1", "RY", {{"S3", "10:40"}, {"C", "11:10"}}},
                  {"Y2", "RY", {{"S3", "10:50"}, {"C", "11:20"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"F", {{.seq_ = 2U, .stop_id_ = "S1", .assigned_ = "S3"}}}});
  ASSERT_LT(0U, rtt.n_rt_locations());
  EXPECT_EQ(at("11:20"), arrival(tt, &rtt, kAtoC));
  for (auto const& [engine, js] : walk_journeys(tt, rtt, "A", "C", "10:00")) {
    EXPECT_EQ(1U, js.size()) << engine;
    for (auto const& j : js) {
      EXPECT_EQ(at("11:20"), j.arrival_time()) << engine;
      EXPECT_EQ(0U, j.non_transit_minutes_) << engine;
    }
  }
}

// Y moves onto S4, where no arrival may change to it: all changes at S4 are
// banned, or the changes to RY (Y then stands on a real-time virtual location
// of its own). X1 is at S4 first, only the walk-in from X2 at S3 boards Y:
// X1 must not change to Y (no walk: it would dominate) nor drop the walk-in.
//   X1 (RX1): O 10:00 -> S4 10:30
//   X2 (RX2): O 10:05 -> S3 10:31
//   Y  (RY):  S3 10:40 -> E 11:00
TEST(gtfsrt_transfer_rules, track_change_onto_banned_platform_keeps_walk_ins) {
  for (auto const& [rules, n_rt_locations] :
       {std::pair{"S4,S4,3,,,,,", 0U}, std::pair{"S4,S4,3,,,RY,,", 1U}}) {
    auto const tt = load_network(
        rules, {.stops_ = {{"O", 50.0, 5.8}, {"E", 50.0, 9.0}},
                .trips_ = {{"X1", "RX1", {{"O", "10:00"}, {"S4", "10:30"}}},
                           {"X2", "RX2", {{"O", "10:05"}, {"S3", "10:31"}}},
                           {"Y", "RY", {{"S3", "10:40"}, {"E", "11:00"}}}}});
    auto rtt = rt::create_rt_timetable(tt, kDay);
    update(tt, rtt,
           {{"Y", {{.seq_ = 1U, .stop_id_ = "S3", .assigned_ = "S4"}}}});
    ASSERT_EQ("S4", stop_id_at(tt, rtt, "Y", 0U)) << rules;
    ASSERT_EQ(n_rt_locations, rtt.n_rt_locations()) << rules;
    EXPECT_EQ(at("11:00"), arrival(tt, &rtt, std::pair{"O", "E"})) << rules;
    for (auto const& [engine, js] : walk_journeys(tt, rtt, "O", "E", "10:00")) {
      EXPECT_EQ(1U, js.size()) << rules << ", " << engine;
      for (auto const& j : js) {
        auto const first = utl::find_if(j.legs_, test::is_transit);
        ASSERT_NE(end(j.legs_), first) << rules << ", " << engine;
        EXPECT_EQ(at("10:05"), first->dep_time_) << rules << ", " << engine;
      }
    }
  }
}

// The arrival at `to` of a search that starts where trip_id stops at `stop`
// (its location, virtual or not), departing at hhmm.
std::optional<unixtime_t> arrival(timetable const& tt,
                                  rt_timetable const& rtt,
                                  std::string const& trip_id,
                                  stop_idx_t const stop,
                                  std::string_view const hhmm,
                                  std::string_view const to) {
  auto q = routing::query{
      .start_time_ = at(hhmm),
      .start_ = {{resolve(tt, rtt, trip_id)[stop].get_stop().location_idx(),
                  0_minutes, 0U}},
      .destination_ = {{lidx(tt, to), 0_minutes, 0U}}};
  return arrival(raptor_search(tt, &rtt, std::move(q), direction::kForward));
}

// RF -> RH is guaranteed (0 min), other changes at S1 take 2 min. X (no rule)
// runs A -> S1 like F and stands on F's virtual location. Before the update,
// X (from its location at 10:29) and F (from A) both make H. After it, X
// misses H: no footpath from the shared location does both, so H moves, X
// keeps the 2 min to it, F moves as well and keeps the guarantee.
//   X (RX): A 09:59 -> S1 10:29
TEST(gtfsrt_transfer_rules, guarantee_and_plain_change_on_one_location) {
  struct test_case {
    char const* name_;
    std::vector<trip_update> updates_;
    bool is_x_rt_;
    char const* f_arrival_;  // F -> H (or HL) after the updates
  };
  for (auto const& c : std::initializer_list<test_case>{
           // H leaves 1 min early: F has 0 min to H, X 1 min.
           {"h_1_min_early",
            {{"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -1}}}},
            false,
            "10:59"},
           // H leaves 2 min early (10:29), in the minute X arrives: 0 min is
           // exactly the guarantee's footpath, X needs the 2 min default. F
           // (10:30) misses H as well.
           {"h_in_the_arrival_minute_of_x",
            {{"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -2}}}},
            false,
            "11:30"},
           // X has a real-time update (on time): its arrival on F's virtual
           // location is a real-time transport's event the window of H has to
           // see as well.
           {"x_real_time",
            {{"X", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 0}}},
             {"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -1}}}},
            true,
            "10:59"}}) {
    SCOPED_TRACE(c.name_);
    auto const tt = load_network(
        "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,",
        {.trips_ = {{"X", "RX", {{"A", "09:59"}, {"S1", "10:29"}}}}});
    auto rtt = rt::create_rt_timetable(tt, kDay);
    ASSERT_TRUE(tt.locations_.is_virt(
        resolve(tt, rtt, "X")[1U].get_stop().location_idx()));
    EXPECT_EQ(at("11:00"), arrival(tt, rtt, "X", 1U, "10:29", "C"));  // X -> H
    EXPECT_EQ(at("11:00"), arrival(search(tt, rtt, kAtoC, "10:00")));  // F -> H
    update(tt, rtt, c.updates_);
    ASSERT_EQ(c.is_x_rt_, resolve(tt, rtt, "X").is_rt()) << "precondition";
    EXPECT_EQ(at("11:30"), arrival(tt, rtt, "X", 1U, "10:29", "C"));  // X -> HL
    EXPECT_EQ(at(c.f_arrival_), arrival(search(tt, rtt, kAtoC, "10:00")));
  }
}

// The pattern of guarantee_and_plain_change_on_one_location twice, at S1 and
// at X1, as two updates on one real-time timetable: H leaves 1 min early (F
// and H move), then W leaves 1 min early (P and W move). The second update
// adds footpaths for its locations to the real-time footpaths of the first,
// which have to stay: F still makes H, X still misses it.
//   X  (RX): A  09:59 -> S1 10:29
//   V  (RV): A  11:59 -> S1 12:29 -> X1 12:49
//   W  (RW): X1 12:51 -> D 13:20
//   WL (RW): X1 13:21 -> D 13:50
TEST(gtfsrt_transfer_rules, second_update_keeps_footpaths_of_first) {
  auto const tt = load_network(
      "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,\nX1,X1,2,120,,,,\nX1,X1,2,0,RP,RW,,",
      {.trips_ = {
           {"X", "RX", {{"A", "09:59"}, {"S1", "10:29"}}},
           {"V", "RV", {{"A", "11:59"}, {"S1", "12:29"}, {"X1", "12:49"}}},
           {"W", "RW", {{"X1", "12:51"}, {"D", "13:20"}}},
           {"WL", "RW", {{"X1", "13:21"}, {"D", "13:50"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  update(tt, rtt, {{"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -1}}}});
  ASSERT_EQ(2U, rtt.n_rt_locations()) << "precondition";
  EXPECT_EQ(at("11:30"), arrival(tt, rtt, "X", 1U, "10:29", "C"));  // X -> HL
  EXPECT_EQ(at("10:59"), arrival(search(tt, rtt, kAtoC, "10:00")));  // F -> H
  EXPECT_EQ(at("13:20"), arrival(tt, rtt, "V", 2U, "12:49", "D"));  // V -> W
  update(tt, rtt, {{"W", {{.seq_ = 1U, .stop_id_ = "X1", .dep_delay_ = -1}}}});
  ASSERT_EQ(4U, rtt.n_rt_locations()) << "precondition";
  EXPECT_EQ(at("13:50"), arrival(tt, rtt, "V", 2U, "12:49", "D"));  // V -> WL
  EXPECT_EQ(at("13:19"),
            arrival(search(tt, rtt, std::pair{"A", "D"}, "12:00")));
  EXPECT_EQ(at("11:30"), arrival(tt, rtt, "X", 1U, "10:29", "C"));  // X -> HL
  EXPECT_EQ(at("10:59"), arrival(search(tt, rtt, kAtoC, "10:00")));  // F -> H
}

// B1 and B2 are one vehicle (block BL): B1 A2 10:00 -> S1 10:30, B2 S1 10:30
// -> C 11:00. The rule B2 -> F2 (10 min) names an arrival of B2 at S1 that B2
// does not have: the vehicle's arrival at S1 is B1's (B2's stop range starts
// there, the arrival belongs to B1's section). F2 leaves 1 min late (10:37):
// B1 still makes it by the default 2 min, the rule must not decide.
TEST(gtfsrt_transfer_rules, rule_on_arrival_the_continuing_trip_does_not_have) {
  auto const tt = load_network(
      "S1,S1,2,120,,,,\nS1,S1,2,600,,,B2,F2",
      {.trips_ = {{"B1", "RB1", {{"A2", "10:00"}, {"S1", "10:30"}}, "BL"},
                  {"B2", "RB2", {{"S1", "10:30"}, {"C", "11:00"}}, "BL"}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("11:06"), arrival(tt, &rtt, std::pair{"A2", "D"}));
  update(tt, rtt, {{"F2", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = 1}}}});
  EXPECT_EQ(at("11:07"), arrival(tt, &rtt, std::pair{"A2", "D"}));
}

// FY (route RY) changes to route RG at S in 60 min: G (10 min after FY) and GL
// (40 min) are too early, GN (5.5 h later) is the one. 2 min early, FY breaks
// the 41 min footpath of its static location (GL leaves 42 min after it) and
// gets a real-time location. GN, more than 255 min after FY, stays reachable
// from there.
TEST(gtfsrt_transfer_rules, real_time_location_reaches_late_partner) {
  auto const tt = load_network(
      "S,S,2,120,,,,\nS,S,2,3600,RY,RG,,",
      {.stops_ = {{"AY", 50.0, 5.8}, {"ZY", 50.0, 9.5}},
       .trips_ = {{"FY", "RY", {{"AY", "10:00"}, {"S1", "10:30"}}},
                  {"GN", "RG", {{"S2", "16:00"}, {"ZY", "16:20"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("16:20"), arrival(tt, &rtt, std::pair{"AY", "ZY"}));
  update(tt, rtt, {{"FY", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = -2}}}});
  ASSERT_LT(0U, rtt.n_rt_locations()) << "precondition";
  EXPECT_EQ(at("16:20"), arrival(tt, &rtt, std::pair{"AY", "ZY"}));
}

// RX trips may not change at S at all (RX -> any: forbidden), except X1 to Y
// (10 min): X1's location at S1 walks to Y's location at S2. X2 (RX) is moved
// from S3 to S1. Y leaves 5 h after X2 arrives - beyond what a footpath
// holds, but still forbidden: X2 may not join X1's location.
TEST(gtfsrt_transfer_rules, joined_location_keeps_ban_beyond_255_min) {
  auto const tt = load_network(
      "S,S,2,120,,,,\nS,S,3,,RX,,,\nS,S,2,600,,,X1,Y",
      {.stops_ = {{"AX", 50.0, 5.7}, {"AX2", 50.0, 5.6}, {"ZY", 50.0, 9.5}},
       .trips_ = {{"X1", "RX", {{"AX", "09:30"}, {"S1", "10:00"}}},
                  {"X2", "RX", {{"AX2", "11:30"}, {"S3", "12:00"}}},
                  {"Y", "RY", {{"S2", "17:00"}, {"ZY", "17:20"}}}}});
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(at("17:20"), arrival(tt, &rtt, std::pair{"AX", "ZY"}, "09:30"));
  EXPECT_EQ(std::nullopt, arrival(tt, &rtt, std::pair{"AX2", "ZY"}, "11:30"));
  update(tt, rtt,
         {{"X2", {{.seq_ = 2U, .stop_id_ = "S3", .assigned_ = "S1"}}}});
  EXPECT_EQ("S1", stop_id_at(tt, rtt, "X2", 1U));
  EXPECT_EQ(std::nullopt, arrival(tt, &rtt, std::pair{"AX2", "ZY"}, "11:30"));
}

// The check the sweep relies on finds a stale footpath: F 5 min late leaves
// 5 min to G, the rule F -> G needs 8. Without resolve_conflicts F's riders
// still make G (the static location's 2 min), which validate_transfer_times
// reports.
TEST(gtfsrt_transfer_rules, validator_reports_stale_footpath) {
  auto const tt = load_network("S,S,2,120,,,,\nS,S,2,480,,,F,G");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  EXPECT_EQ(0U, rt::validate_transfer_times(tt, rtt, tt.internal_interval()));
  rt::gtfsrt_update_msg(
      tt, rtt, source_idx_t{0}, "",
      test::to_msg({{"F", {{.seq_ = 2U, .stop_id_ = "S1", .arr_delay_ = 5}}}},
                   kDay + std::chrono::hours{8}, "20190501"));
  EXPECT_LT(0U, rt::validate_transfer_times(tt, rtt, tt.internal_interval()));
}

// Every single-trip delay from -4 to +14 min on six rule sets: update() checks
// the transfer times (validate_transfer_times) and that applying the update
// again changes nothing. Then the same delays one after another on one
// real-time timetable, ending with the delay taken back (0 min): every step
// keeps the transfer times, and at the end the arrivals are the static ones.
TEST(gtfsrt_transfer_rules, delays_keep_transfer_times_sweep) {
  auto const rule_sets = std::vector<std::string>{
      "S,S,2,120,,,,\nS,S,2,480,,,F,G",
      "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,",
      "S,S,2,120,,,,\nS,S,2,600,RF,RG,,",
      "S,S,2,120,,,,\nS,S,3,,,,F,H",
      "S,S,2,120,,,,\nS,S,2,300,,,F,G\nS,S,2,60,,,F2,G",
      "S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,\nS1,S1,2,300,RX,RH,,"};
  struct upd {
    std::string trip_;
    unsigned seq_;
    std::string stop_;
    bool is_arr_;
  };
  auto const trips = std::vector<upd>{
      {"F", 2U, "S1", true},  {"X", 2U, "S1", true},   {"G", 1U, "S2", false},
      {"H", 1U, "S1", false}, {"F2", 1U, "S1", false}, {"HL", 1U, "S1", false}};
  for (auto const& rules : rule_sets) {
    auto const tt = load_network(
        rules, {.trips_ = {{"X", "RX", {{"A", "09:59"}, {"S1", "10:29"}}}}});
    for (auto const& u : trips) {
      auto const delayed = [&](int const delay) {
        auto s = test::stu{.seq_ = u.seq_, .stop_id_ = u.stop_};
        if (u.is_arr_) {
          s.arr_delay_ = delay;
        } else {
          s.dep_delay_ = delay;
        }
        return std::vector<trip_update>{{u.trip_, {s}}};
      };
      for (auto delay = -4; delay <= 14; ++delay) {
        SCOPED_TRACE(
            fmt::format("rules=[{}] trip={} delay={}", rules, u.trip_, delay));
        auto rtt = rt::create_rt_timetable(tt, kDay);
        update(tt, rtt, delayed(delay));
      }

      SCOPED_TRACE(
          fmt::format("rules=[{}] trip={} consecutive", rules, u.trip_));
      auto rtt = rt::create_rt_timetable(tt, kDay);
      for (auto delay = -4; delay <= 14; ++delay) {
        update(tt, rtt, delayed(delay));
      }
      update(tt, rtt, delayed(0));
      for (auto const& od :
           {std::pair{"A", "B"}, std::pair{"A", "C"}, std::pair{"A", "D"}}) {
        EXPECT_EQ(arrival(tt, nullptr, od), arrival(tt, &rtt, od))
            << od.first << " -> " << od.second;
      }
    }
  }
}

// Z is added in real time (NEW, route RG: no rule). It gets off passengers at
// S1 but takes none (pickupType NONE). Its arrival at S1 is a plain event with
// the default 2 min: 10:29 -> H 10:31 works, after H leaves 1 min early
// (10:30) it does not, while F -> H keeps its guarantee (0 min).
TEST(gtfsrt_transfer_rules, added_trip_at_rule_stop) {
  auto const tt = load_network("S1,S1,2,120,,,,\nS1,S1,2,0,RF,RH,,");
  auto rtt = rt::create_rt_timetable(tt, kDay);
  auto const time = [](std::string_view const hhmm) {
    return at(hhmm).time_since_epoch().count() * 60;
  };
  auto msg = transit_realtime::FeedMessage{};
  ASSERT_TRUE(google::protobuf::util::JsonStringToMessage(
                  fmt::format(R"({{
 "header": {{"gtfsRealtimeVersion": "2.0", "incrementality": "FULL_DATASET",
             "timestamp": "{}"}},
 "entity": [{{"id": "z", "tripUpdate": {{
   "trip": {{"tripId": "Z", "startTime": "10:00:00", "startDate": "20190501",
            "scheduleRelationship": "NEW", "routeId": "RG"}},
   "stopTimeUpdate": [
    {{"stopSequence": 1, "stopId": "A2", "arrival": {{"time": "{}"}},
      "departure": {{"time": "{}"}}}},
    {{"stopSequence": 2, "stopId": "S1", "arrival": {{"time": "{}"}},
      "departure": {{"time": "{}"}},
      "stopTimeProperties": {{"dropOffType": "REGULAR", "pickupType": "NONE"}}}},
    {{"stopSequence": 3, "stopId": "D", "arrival": {{"time": "{}"}},
      "departure": {{"time": "{}"}}}}]}}}}]}})",
                              time("08:00"), time("10:00"), time("10:00"),
                              time("10:29"), time("10:29"), time("11:00"),
                              time("11:00")),
                  &msg)
                  .ok());
  update_msg(tt, rtt, msg);
  ASSERT_EQ(1U, rtt.n_rt_transports()) << "precondition";
  EXPECT_EQ(at("11:00"), arrival(tt, &rtt, std::pair{"A2", "C"}));  // Z -> H
  EXPECT_EQ(at("11:00"), arrival(tt, &rtt, std::pair{"A2", "D"}));  // Z
  EXPECT_EQ(at("11:06"),  // F2: Z takes no one at S1
            arrival(tt, &rtt, std::pair{"S1", "D"}, "10:29"));
  update(tt, rtt, {{"H", {{.seq_ = 1U, .stop_id_ = "S1", .dep_delay_ = -1}}}});
  EXPECT_EQ(at("11:30"), arrival(tt, &rtt, std::pair{"A2", "C"}));  // Z -> HL
  EXPECT_EQ(at("10:59"), arrival(tt, &rtt, kAtoC));  // F -> H
}
