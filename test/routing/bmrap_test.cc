#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "fmt/format.h"

#include "utl/concat.h"
#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"

#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/result_checks.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#endif

#include "../raptor_search.h"
#include "../transfer_rules_util.h"

using namespace date;
using namespace nigiri;
using namespace std::chrono_literals;

namespace {

// Three ways from O to D forming a proper (arrival, transfers) pareto set, so
// the restricted set has something to restrict, over several departures, so
// the profile driver takes more than one step:
//
//   route(s)        | dep O | arr D | transfers
//   ----------------+-------+-------+----------
//   RD (direct)     | 10:00 | 14:00 | 0
//   RA1 + RA2       | 10:10 | 12:30 | 1
//   RB1 + RB2 + RB3 | 10:20 | 12:00 | 2
//   RD (direct)     | 11:00 | 15:00 | 0
//   RA1 + RA2       | 11:10 | 13:30 | 1
//
// All pareto-optimal on (departure, arrival, transfers). Times below are local
// (Europe/Berlin, May => UTC+2).
std::string main_feed() {
  auto trips = std::vector<test::trip_def>{
      {"TD1", "RD", {{"O", "10:05"}, {"D", "14:00"}}},
      {"TD2", "RD", {{"O", "11:00"}, {"D", "15:00"}}},
      {"TA1a", "RA1", {{"O", "10:10"}, {"M", "11:00"}}},
      {"TA2a", "RA2", {{"M", "11:10"}, {"D", "12:30"}}},
      {"TA1b", "RA1", {{"O", "11:10"}, {"M", "12:00"}}},
      {"TA2b", "RA2", {{"M", "12:10"}, {"D", "13:30"}}},
      {"TB1", "RB1", {{"O", "10:20"}, {"X", "10:50"}}},
      {"TB2", "RB2", {{"X", "11:00"}, {"M", "11:30"}}},
      {"TB3", "RB3", {{"M", "11:40"}, {"D", "12:00"}}}};
  for (auto& t : trips) {
    t.n_days_ = 3U;
  }
  return test::feed(
      {{"O", 0.0, 1.0}, {"X", 2.0, 3.0}, {"M", 4.0, 5.0}, {"D", 6.0, 7.0}},
      trips, "");
}

using tuple_t = std::tuple<unixtime_t, unixtime_t, unsigned>;

// (departure, arrival, transfers), normalised: a backward search reports
// start_time_ as the arrival, departure_time()/arrival_time() undo that.
std::vector<tuple_t> tuples(auto&& js) {
  auto v = utl::to_vec(js, [](routing::journey const& j) {
    return tuple_t{j.departure_time(), j.arrival_time(),
                   static_cast<unsigned>(j.transfers_)};
  });
  utl::sort(v);
  return v;
}

struct fixture {
  explicit fixture(std::string const& gtfs = main_feed(),
                   std::vector<test::walk> const& walks = {},
                   int const n_days = 2)
      : tt_{test::load_feeds_with_walks({gtfs}, walks, n_days)},
        o_{test::lidx(tt_, "O")},
        d_{test::lidx(tt_, "D")} {}

  // Backward (arriveBy) starts at the destination, so start_ is D and the
  // window is an arrival window, as the routing endpoint builds it.
  routing::query make_query(direction const dir = direction::kForward) const {
    auto q = routing::query{};
    auto const day = test::kDay + date::days{1};
    if (dir == direction::kForward) {
      // local 10:00-12:00, covering all five departures
      q.start_time_ =
          interval<unixtime_t>{unixtime_t{day} + 8h, unixtime_t{day} + 10h};
      q.start_ = {{o_, 0_minutes, 0U}};
      q.destination_ = {{d_, 0_minutes, 0U}};
    } else {
      // local 12:00-15:00, covering every arrival except the last (15:00)
      q.start_time_ =
          interval<unixtime_t>{unixtime_t{day} + 10h, unixtime_t{day} + 13h};
      q.start_ = {{d_, 0_minutes, 0U}};
      q.destination_ = {{o_, 0_minutes, 0U}};
    }
    q.min_connection_count_ = 1U;
    return q;
  }

  timetable tt_;
  location_idx_t o_, d_;
};

struct run_result {
  std::vector<tuple_t> js_;
  interval<unixtime_t> scanned_{};
};

// BMRAPP on the CPU scalar engine; the state type selects the scalar engine
// (see bmrap_algo_for), so the GPU variant below runs the same assertions.
template <typename Criteria>
run_result bmrap(fixture const& f, routing::query q, direction const dir) {
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const r = routing::bmrap_search<Criteria>(f.tt_, nullptr, ss, as,
                                                 std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_};
}

// Plain range search: Criteria = void the two-criteria search, i.e. the
// anchor set J_A itself; with criteria the unrestricted McRAPTOR set.
template <typename Criteria = void>
pareto_set<routing::journey> reference(fixture const& f,
                                       routing::query q,
                                       direction const dir) {
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  return *routing::raptor_search<Criteria>(f.tt_, nullptr, ss, as, std::move(q),
                                           dir)
              .journeys_;
}

std::string describe(tuple_t const& j) {
  return fmt::format("dep={} arr={} transfers={}",
                     std::get<0>(j).time_since_epoch().count(),
                     std::get<1>(j).time_since_epoch().count(), std::get<2>(j));
}

void expect_subset(std::vector<tuple_t> const& super,
                   std::vector<tuple_t> const& sub,
                   char const* const what) {
  ASSERT_FALSE(sub.empty()) << what << ": nothing to check";
  auto const have = std::set<tuple_t>{begin(super), end(super)};
  for (auto const& j : sub) {
    EXPECT_TRUE(have.contains(j))
        << what << ": journey the reference does not have: " << describe(j);
  }
}

constexpr auto const kDirs =
    std::array{direction::kForward, direction::kBackward};

char const* name(direction const dir) {
  return dir == direction::kForward ? "forward" : "backward";
}

// The unrestricted range mcraptor set cut down by the restricted-set
// definition (bmrap_common.h): the anchors are its own journeys that are
// optimal on (departure, arrival, transfers) alone, and a journey survives if
// it is an anchor or stays within its A(J)'s slacked k and deadline. This is
// what bmrap_search computes, only the slow way.
template <typename Criteria>
std::vector<tuple_t> restricted_reference(fixture const& f,
                                          routing::query const& q,
                                          direction const dir) {
  auto const js = reference<Criteria>(f, q, dir);
  auto const anchors = routing::anchors_of(js);
  return tuples(
      js | std::views::filter([&](routing::journey const& j) {
        return dir == direction::kForward
                   ? !routing::outside_restriction<direction::kForward>(
                         anchors, routing::triple_of(j))
                   : !routing::outside_restriction<direction::kBackward>(
                         anchors, routing::triple_of(j));
      }));
}

// journeys whose scan key (departure forward, arrival backward) is in `win`
std::vector<tuple_t> in_window(std::vector<tuple_t> const& js,
                               interval<unixtime_t> const& win,
                               direction const dir) {
  return utl::to_vec(js | std::views::filter([&](tuple_t const& j) {
                       return win.contains(dir == direction::kForward
                                               ? std::get<0>(j)
                                               : std::get<1>(j));
                     }));
}

std::vector<routing::journey::leg> rides_of(
    pareto_set<routing::journey> const& js,
    unixtime_t const dep,
    unixtime_t const arr) {
  auto const j = utl::find_if(js, [&](routing::journey const& x) {
    return x.departure_time() == dep && x.arrival_time() == arr;
  });
  return j == end(js)
             ? std::vector<routing::journey::leg>{}
             : utl::to_vec(j->legs_ | std::views::filter(test::is_transit));
}

}  // namespace

// Adding a pareto dimension can only split classes apart, so a composed
// criteria must never lose what a subset of its dimensions finds. This breaks
// if a dimension's dominance folds the wrong way.
TEST(bmrap, more_dimensions_never_lose_journeys) {
  auto const f = fixture{};
  auto const walk = bmrap<routing::non_transit_criteria>(f, f.make_query(),
                                                         direction::kForward)
                        .js_;
  auto const walk_clasz = bmrap<routing::non_transit_mode_switches_criteria>(
                              f, f.make_query(), direction::kForward)
                              .js_;
  ASSERT_FALSE(walk.empty());
  expect_subset(walk_clasz, walk,
                "adding the clasz dimension dropped a journey");
}

// The same journeys whichever end the search starts from, compared on the box
// both scans cover (departure in the forward window, arrival in the backward
// one); outside it either scan is legitimately blind.
TEST(bmrap, backward_matches_forward) {
  auto const f = fixture{};
  auto const qf = f.make_query(direction::kForward);
  auto const qb = f.make_query(direction::kBackward);
  auto const dep_win = std::get<interval<unixtime_t>>(qf.start_time_);
  auto const arr_win = std::get<interval<unixtime_t>>(qb.start_time_);

  auto const box = [&](std::vector<tuple_t> const& v) {
    return in_window(in_window(v, dep_win, direction::kForward), arr_win,
                     direction::kBackward);
  };

  auto const fwd =
      box(bmrap<routing::mc_criteria<>>(f, qf, direction::kForward).js_);
  auto const bwd =
      box(bmrap<routing::mc_criteria<>>(f, qb, direction::kBackward).js_);

  ASSERT_FALSE(fwd.empty()) << "the shared box is empty - test says nothing";
  EXPECT_EQ(fwd, bwd);
}

// ---------------------------------------------------------------------------
// interval extension
// ---------------------------------------------------------------------------
// BMRAPP extends the window itself, stepping past it until
// min_connection_count_ is met. The side it grows on is fixed by the search
// direction and only matches the requested side in the two PONG-applicable
// ("aligned") combinations; for the opposed pair a bicriteria range search
// settles the window up front (see bmrap.cc).

namespace {

struct extend_case {
  direction dir_;
  bool earlier_, later_;
  interval<unixtime_t> win_;
  char const* name_;
};

unixtime_t at(int const h, int const m) {
  return unixtime_t{test::kDay + date::days{1}} + std::chrono::hours{h} +
         std::chrono::minutes{m};
}

// requested side == the side the scan grows on
std::vector<extend_case> aligned_cases() {
  return {
      // one departure (10:05 local) in the window, more available later
      {direction::kForward,
       false,
       true,
       {at(8, 0), at(8, 6)},
       "departAfter, extend later"},
      // one arrival (15:00 local) in the window, more available earlier
      {direction::kBackward,
       true,
       false,
       {at(12, 55), at(13, 1)},
       "arriveBy, extend earlier"},
  };
}

std::vector<extend_case> opposed_cases() {
  return {
      // one departure (11:00 local), the others are earlier
      {direction::kForward,
       true,
       false,
       {at(9, 0), at(9, 6)},
       "departAfter, extend earlier"},
      // one arrival (12:00 local), the others are later
      {direction::kBackward,
       false,
       true,
       {at(10, 0), at(10, 6)},
       "arriveBy, extend later"},
  };
}

std::vector<extend_case> all_extend_cases() {
  auto v = aligned_cases();
  return utl::concat(v, opposed_cases());
}

routing::query extend_query(fixture const& f, extend_case const& c) {
  auto q = f.make_query(c.dir_);
  q.start_time_ = c.win_;
  q.extend_interval_earlier_ = c.earlier_;
  q.extend_interval_later_ = c.later_;
  q.min_connection_count_ = 3U;
  return q;
}

// A query must grow on its allowed side until min_connection_count_ is met.
// Each window holds exactly one journey, so without extension that is all
// there would be.
void expect_grows_on_allowed_side(fixture const& f, extend_case const& c) {
  auto const q = extend_query(f, c);
  auto const r = bmrap<routing::mc_criteria<>>(f, q, c.dir_);
  auto const ref = reference(f, q, c.dir_);
  EXPECT_GE(ref.size(), q.min_connection_count_)
      << c.name_
      << ": the reference did not extend either - the fixture "
         "cannot support this case";
  EXPECT_GE(r.js_.size(), q.min_connection_count_)
      << c.name_ << ": stopped at " << r.js_.size() << " journeys";
  if (c.earlier_) {
    EXPECT_LT(r.scanned_.from_, c.win_.from_)
        << c.name_ << ": did not extend earlier";
  }
  if (c.later_) {
    EXPECT_GT(r.scanned_.to_, c.win_.to_)
        << c.name_ << ": did not extend later";
  }
}

}  // namespace

TEST(bmrap, extends_on_the_allowed_side) {
  auto const f = fixture{};
  for (auto const& c : all_extend_cases()) {
    expect_grows_on_allowed_side(f, c);
  }
}

TEST(bmrap, engines_agree) {
  auto const f = fixture{};
  for (auto const dir : kDirs) {
    SCOPED_TRACE(name(dir));
    test::raptor_search(f.tt_, nullptr, f.make_query(dir), dir);
  }
  for (auto const& c : all_extend_cases()) {
    SCOPED_TRACE(c.name_);
    test::raptor_search(f.tt_, nullptr, extend_query(f, c), c.dir_);
  }
}

// The fallback must not lose anything. numItineraries is satisfied on the
// bicriteria journeys there, so the window comes out wider than needed and the
// result is a superset of what normal PONG operation returns for that window -
// the harmless direction, and the property worth pinning down.
TEST(bmrap, opposed_extension_is_a_superset_of_pong) {
  auto const f = fixture{};
  for (auto const& c : opposed_cases()) {
    auto const r = bmrap<routing::mc_criteria<>>(f, extend_query(f, c), c.dir_);
    ASSERT_FALSE(r.js_.empty()) << c.name_ << ": no result to compare";

    // the window the fallback settled on, requested the normal way round: the
    // extension side aligned with the search direction so PONG applies, and no
    // numItineraries growth
    auto q = f.make_query(c.dir_);
    q.start_time_ = r.scanned_;
    q.extend_interval_earlier_ = c.dir_ == direction::kBackward;
    q.extend_interval_later_ = c.dir_ == direction::kForward;
    q.min_connection_count_ = 0U;

    // PONG may grow on the aligned side and return journeys past the window
    // (its last re-anchoring step can land there); the opposed query forbids
    // that side, so compare inside the window only
    expect_subset(
        r.js_,
        in_window(tuples(test::search_pong(f.tt_, nullptr, q, c.dir_)),
                  r.scanned_, c.dir_),
        c.name_);
  }
}

namespace {

// Whichever path settled the window (aligned: the scan, opposed: the range
// search up front), the result is the restricted set over that window.
template <typename Criteria>
void expect_extension_equals_restricted_mcraptor(fixture const& f,
                                                 extend_case const& c) {
  auto const r = bmrap<Criteria>(f, extend_query(f, c), c.dir_);
  ASSERT_FALSE(r.js_.empty()) << c.name_ << ": nothing to compare";

  auto q = f.make_query(c.dir_);
  q.start_time_ = r.scanned_;
  q.min_connection_count_ = 0U;  // the window is settled: no extension
  EXPECT_EQ(restricted_reference<Criteria>(f, q, c.dir_), r.js_) << c.name_;
}

// The aligned and the opposed query of one direction see different windows,
// but must return the same journeys where those overlap.
template <typename Criteria>
void expect_aligned_matches_opposed(fixture const& f, direction const dir) {
  auto const of_dir = [&](std::vector<extend_case> const& cases) {
    return *utl::find_if(cases,
                         [&](extend_case const& c) { return c.dir_ == dir; });
  };
  auto const a = of_dir(aligned_cases());
  auto const o = of_dir(opposed_cases());
  auto const ra = bmrap<Criteria>(f, extend_query(f, a), dir);
  auto const ro = bmrap<Criteria>(f, extend_query(f, o), dir);

  auto const common =
      interval<unixtime_t>{std::max(ra.scanned_.from_, ro.scanned_.from_),
                           std::min(ra.scanned_.to_, ro.scanned_.to_)};
  ASSERT_LT(common.from_, common.to_)
      << name(dir) << ": the two windows do not overlap";
  auto const aligned = in_window(ra.js_, common, dir);
  ASSERT_FALSE(aligned.empty())
      << name(dir) << ": no journey in the common window - says nothing";
  EXPECT_EQ(aligned, in_window(ro.js_, common, dir)) << name(dir);
}

}  // namespace

TEST(bmrap, extension_cases_equal_restricted_mcraptor) {
  auto const f = fixture{};
  for (auto const& c : all_extend_cases()) {
    expect_extension_equals_restricted_mcraptor<routing::non_transit_criteria>(
        f, c);
  }
}

TEST(bmrap, aligned_extension_matches_opposed) {
  auto const f = fixture{};
  for (auto const dir : kDirs) {
    expect_aligned_matches_opposed<routing::mc_criteria<>>(f, dir);
    expect_aligned_matches_opposed<routing::non_transit_criteria>(f, dir);
  }
}

TEST(bmrap, paging_back_over_a_gap_returns_the_page) {
  auto const f = fixture{
      test::feed({{"O", 0.0, 1.0}, {"D", 6.0, 7.0}},
                 {{"T1", "R", {{"O", "10:00"}, {"D", "11:00"}}, "", 3U},
                  {"T2", "R", {{"O", "11:00"}, {"D", "12:00"}}, "", 3U}},
                 ""),
      {},
      5};
  auto const day = unixtime_t{test::kDay + date::days{3}};
  auto const page = [&](direction const dir, interval<unixtime_t> const win,
                        bool const later) {
    auto q = f.make_query(dir);
    q.start_time_ = win;
    q.extend_interval_earlier_ = !later;
    q.extend_interval_later_ = later;
    q.min_connection_count_ = 3U;
    q.max_travel_time_ = 3h;
    return bmrap<routing::mc_criteria<>>(f, q, dir);
  };
  auto const before = [](interval<unixtime_t> const& s) {
    return interval<unixtime_t>{s.from_ - 30min, s.from_};
  };
  auto const after = [](interval<unixtime_t> const& s) {
    return interval<unixtime_t>{s.to_, s.to_ + 30min};
  };

  auto const fwd =
      page(direction::kForward, {day + 7h, day + 7h + 30min}, true);
  ASSERT_EQ(2U, fwd.js_.size());
  auto const fwd_next = page(direction::kForward, after(fwd.scanned_), true);
  auto const fwd_back =
      page(direction::kForward, before(fwd_next.scanned_), false);
  EXPECT_EQ(fwd.js_,
            in_window(fwd_back.js_, fwd.scanned_, direction::kForward));

  auto const bwd =
      page(direction::kBackward, {day + 10h + 30min, day + 11h}, false);
  ASSERT_EQ(2U, bwd.js_.size());
  auto const bwd_prev = page(direction::kBackward, before(bwd.scanned_), false);
  auto const bwd_back =
      page(direction::kBackward, after(bwd_prev.scanned_), true);
  EXPECT_EQ(bwd.js_,
            in_window(bwd_back.js_, bwd.scanned_, direction::kBackward));
}

// The next departure worth taking can lie far beyond fastest_direct: the scan
// bound limits the arrival relative to the step's departure, not the travel
// time. Queried after the last departure of test::kDay, the next one leaves
// ~18h later - a ping bounded by fastest_direct (6h) found nothing and the scan
// ended empty, while PONG kept looking.
TEST(bmrap, finds_departures_beyond_fastest_direct) {
  auto const f = fixture{};
  auto q = f.make_query();
  auto const t = unixtime_t{test::kDay} + 14h;
  q.start_time_ = interval<unixtime_t>{t, t + 1min};
  q.extend_interval_later_ = true;
  q.fastest_direct_ = 6h;
  auto const pong =
      tuples(test::search_pong(f.tt_, nullptr, q, direction::kForward));
  ASSERT_FALSE(pong.empty()) << "the fixture cannot support this case";
  EXPECT_EQ(pong, bmrap<routing::mc_criteria<>>(f, q, direction::kForward).js_);
}

// The restriction references J_A(J): the anchors the search from J's departure
// finds arriving no later than A(J), the earliest-arriving available anchor
// with at most J's trips. Default slack: deadline = departure + travel +
// clamp(travel / 2, 20 min, 180 min).
TEST(bmrap, restriction_uses_anchors_up_to_a_of_j) {
  using routing::outside_restriction;
  using routing::triple;
  auto const anchors = std::vector<triple>{
      {at(10, 30), at(11, 0), 1U},  // A(J) for J with 2 trips, deadline 11:20
      {at(10, 0), at(10, 55), 3U},  // arrives before A(J), deadline 11:23
      {at(10, 0), at(11, 10), 4U},  // arrives after A(J), deadline 11:45
  };
  auto const outside = [&](unixtime_t const arr) {
    return outside_restriction<direction::kForward>(anchors,
                                                    {at(10, 0), arr, 2U});
  };
  EXPECT_FALSE(outside(at(11, 20))) << "within A(J)'s deadline";
  EXPECT_FALSE(outside(at(11, 22)))
      << "past A(J)'s deadline, within the one of an anchor arriving before";
  EXPECT_TRUE(outside(at(11, 30)))
      << "the anchor arriving after A(J) is not in J_A(J)";
}

// A(J) on a tie in arrival is the anchor with the fewest trips - the one a
// search from J reports, whatever the order of the anchor list (bmrap builds
// it incrementally, the reference from a pareto set).
TEST(bmrap, restriction_ties_take_fewest_trips) {
  using routing::outside_restriction;
  using routing::triple;
  auto anchors = std::vector<triple>{
      {at(10, 0), at(11, 0), 1U},  // slacked k 2: J's 3 trips exceed it
      {at(10, 20), at(11, 0), 3U},  // slacked k 4, deadline 11:20
  };
  for (auto i = 0; i != 2; ++i) {
    EXPECT_EQ(1U,
              routing::anchor_of<direction::kForward>(anchors, at(9, 50), 3U)
                  ->trips_);
    EXPECT_TRUE(outside_restriction<direction::kForward>(
        anchors, {at(9, 50), at(11, 10), 3U}))
        << "over A(J)'s slacked k; the 3-trip anchor ties A(J)'s arrival, so "
           "the search from 9:50 does not find it (not in J_A(J))";
    EXPECT_FALSE(outside_restriction<direction::kForward>(
        anchors, {at(10, 10), at(11, 10), 3U}))
        << "departing after the 1-trip anchor, the 3-trip one is A(J)";
    std::reverse(begin(anchors), end(anchors));
  }
}

// J_A(J) holds only the anchors the search from J's departure finds (each its
// own A for its trips), arriving no later than A(J): S (more trips, earlier)
// counts, R (not on that front: S arrives earlier with fewer trips) does not.
TEST(bmrap, restriction_uses_the_front_of_j) {
  using routing::outside_restriction;
  using routing::triple;
  auto const anchors = std::vector<triple>{
      {at(10, 30), at(11, 0), 1U},  // A1 = A(J) for J's 2 trips, deadline 11:20
      {at(10, 0), at(10, 55), 3U},  // S, on the front, deadline 11:23
      {at(10, 5), at(10, 58), 4U},  // R, not on the front, deadline 11:25
  };
  auto const outside = [&](int const h, int const m) {
    return outside_restriction<direction::kForward>(anchors,
                                                    {at(10, 0), at(h, m), 2U});
  };
  EXPECT_FALSE(outside(11, 15)) << "within A1's deadline";
  EXPECT_FALSE(outside(11, 22)) << "past A1's deadline, within S's";
  EXPECT_TRUE(outside(11, 24)) << "only within R's deadline: R does not count";
}

// The paper's cap: an earlier-arriving anchor with more trips caps a run at its
// trips - 1 (anchors of one step of a Europe-wide query, step 12:30).
TEST(bmrap, bound_runs_cap) {
  using routing::triple;
  auto const day = unixtime_t{sys_days{2026_y / November / 24}};
  auto const at = [&](int const h, int const m) {
    return day + std::chrono::hours{h} + std::chrono::minutes{m};
  };
  auto const anchors = std::vector<triple>{{at(12, 32), at(15, 28), 8U},
                                           {at(13, 27), at(16, 28), 6U},
                                           {at(13, 27), at(17, 28), 5U}};
  // slacked_k() 10, 8 and 7: 8 capped by the 8-trip anchor, 7 by the 6-trip one
  EXPECT_EQ((std::vector<routing::bound_run>{
                {at(16, 56), 10U}, {at(17, 59), 7U}, {at(19, 29), 5U}}),
            routing::get_bound_runs<direction::kForward>(anchors, 10U));
}

TEST(bmrap, fastest_direct_factor_saturates) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"A", 0.0, 1.0}, {"B", 0.01, 1.0}},
                  {{"T", "R", {{"A", "10:00"}, {"B", "10:30"}}}}, "")},
      {{"A", "B", 40}});
  auto q = test::station_query(tt, "A", "B", {});

  auto const fp = routing::get_fastest_direct(tt, q, direction::kForward);
  ASSERT_GE(fp, 33min) << "the footpath must be long enough to overflow";
  ASSERT_LT(fp, routing::kUnreachableDirect);

  q.fastest_direct_factor_ = 1000.0;
  EXPECT_EQ(routing::kUnreachableDirect,
            routing::get_fastest_direct(tt, q, direction::kForward));
}

// The mc ping's arrival bound. A step's departure can lie days before the
// journeys it finds (the scan jumps to the first anchor), so "step + 5 days"
// cut off mc journeys that depart right away and arrive after it, though an
// anchor's deadline admits them. Here the query is 5 days before the only
// departures; A (walk to O2, 08:55 -> 09:50) is the anchor, J (08:00 ->
// 10:10 from O itself) is optimal by walking less and within A's deadline
// (10:18), but arrives after query + 5 days (10:00).
TEST(bmrap, mc_ping_bound_follows_anchor_deadlines) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"O", 0.0, 1.0}, {"O2", 0.001, 1.0}, {"D", 5.0, 1.0}},
                  {{"TA", "RA", {{"O2", "09:00"}, {"D", "09:50"}}, "", 6U},
                   {"TJ", "RJ", {{"O", "08:00"}, {"D", "10:10"}}, "", 6U}},
                  "")},
      {{"O", "O2", 5}}, 10);

  // local 2019-05-02 10:00, five days before the only departures
  auto const t = unixtime_t{test::kDay + date::days{1}} + 8h;
  auto q = test::exact_query(tt, "O", "D", interval<unixtime_t>{t, t + 1min});
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;

  auto const day = unixtime_t{test::kDay + date::days{6}};
  auto const j = tuple_t{day + 6h, day + 8h + 10min, 0U};  // 08:00 -> 10:10
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const bm = tuples(*routing::bmrap_search<routing::non_transit_criteria>(
                              tt, nullptr, ss, as, q, direction::kForward)
                              .journeys_);
  ASSERT_FALSE(bm.empty()) << "the anchor itself was not found";
  EXPECT_TRUE(utl::find(bm, j) != end(bm))
      << "the journey walking less, arriving after query + 5 days, is lost";
}

// close_anchor_profile() has to supply every trip count's A(J) past the
// window: a low-trip A(J) arrives later than the fastest journey from the
// boundary. With the anchors only reaching the fastest one, L (1 trip, far
// past the window) was missing, so there was no A(J) for J and it was
// dropped - by range BMRAP, and by BMRAPP for a window it may not extend
// (there its anchors come from the same range search).
TEST(bmrap, anchor_margin_covers_every_trip_count) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"O", 0.0, 1.0},
                   {"O2", 0.001, 1.0},
                   {"X1", 1.0, 1.0},
                   {"X2", 2.0, 1.0},
                   {"Y1", 1.0, 2.0},
                   {"Y2", 2.0, 2.0},
                   {"D", 5.0, 1.0}},
                  {{"TH1", "H1", {{"O", "10:10"}, {"Y1", "10:15"}}},
                   {"TH2", "H2", {{"Y1", "10:20"}, {"Y2", "10:25"}}},
                   {"TH3", "H3", {{"Y2", "10:30"}, {"D", "10:40"}}},
                   {"TE1", "E1", {{"O", "11:00"}, {"X1", "11:10"}}},
                   {"TE2", "E2", {{"X1", "11:15"}, {"X2", "11:20"}}},
                   {"TE3", "E3", {{"X2", "11:25"}, {"D", "11:30"}}},
                   {"TJ", "RJ", {{"O", "10:20"}, {"D", "15:00"}}},
                   {"TL", "RL", {{"O2", "12:00"}, {"D", "14:00"}}}},
                  "")},
      {{"O", "O2", 5}});

  auto const day = unixtime_t{test::kDay};
  // local 10:00 - 10:30, fixed
  auto const q = test::exact_query(
      tt, "O", "D", interval<unixtime_t>{day + 8h, day + 8h + 30min});

  auto const j = tuple_t{day + 8h + 20min, day + 13h, 0U};  // 10:20 -> 15:00
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const profile =
      tuples(*routing::bmrap_search<routing::non_transit_criteria>(
                  tt, nullptr, ss, as, q, direction::kForward)
                  .journeys_);
  // a fixed window is BMRAPP's "opposed" case: its anchors come from the same
  // range search and close_anchor_profile()
  EXPECT_TRUE(utl::find(profile, j) != end(profile))
      << "BMRAPP: J restricted away, its A(J) lies past the margin";
}

// The forward re-realization (bmrap.cc 5b) must still replace the mc
// pong's LATEST connections with the EARLIEST ones under its own bounds (the
// mc pong's labels). O 10:00 -> M 10:20, then M -> X by 10:25 -> 10:35 or
// 10:45 -> 10:55, then X 11:00 -> D 11:30: the backward reconstruction takes
// the later M -> X trip, the realization the earlier one.
TEST(bmrap, realization_takes_earliest_connections) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed(
          {{"O", 0.0, 1.0}, {"M", 1.0, 1.0}, {"X", 2.0, 1.0}, {"D", 3.0, 1.0}},
          {{"T1", "R1", {{"O", "10:00"}, {"M", "10:20"}}},
           {"T2", "R2", {{"M", "10:25"}, {"X", "10:35"}}},
           {"T3", "R2", {{"M", "10:45"}, {"X", "10:55"}}},
           {"T4", "R3", {{"X", "11:00"}, {"D", "11:30"}}}},
          "")},
      {});

  auto const day = unixtime_t{test::kDay};
  // arriveBy realizes nothing: its mc pong runs forward and takes the
  // earliest connections itself
  for (auto const dir : {direction::kForward, direction::kBackward}) {
    auto const fwd = dir == direction::kForward;
    auto q = test::exact_query(
        tt, fwd ? "O" : "D", fwd ? "D" : "O",
        fwd ? interval<unixtime_t>{day + 8h, day + 8h + 1min}
            : interval<unixtime_t>{day + 9h + 30min, day + 9h + 31min});
    q.min_connection_count_ = 1U;
    q.extend_interval_later_ = fwd;
    q.extend_interval_earlier_ = !fwd;

    auto ss = routing::search_state{};
    auto as = routing::raptor_state{};
    auto const r = routing::bmrap_search<routing::non_transit_criteria>(
        tt, nullptr, ss, as, q, dir);
    auto const rides = rides_of(*r.journeys_, day + 8h, day + 9h + 30min);
    ASSERT_EQ(3U, rides.size())
        << "O 10:00 -> D 11:30" << (fwd ? "" : " (arriveBy)");
    EXPECT_EQ(day + 8h + 35min, rides[1].arr_time_)
        << "M -> X is not the earliest connection (10:35 local)"
        << (fwd ? "" : " (arriveBy)");
  }
}

// The 2-criteria journey O 10:00 -> D 11:30 (the only one, an anchor) has
// three transfers, the middle two at B (R2a, R3a: at E 10:40) or at C (R2b,
// R3b: at E 10:55), both for R4. PONG keeps its backward pong's latest
// departure from M (via C): its reconstruction only moves a ride to an earlier
// trip of the same leg. BMRAPP realizes the anchor like any other result: the
// forward run reaches E earliest via B. The mc pong's legs, the latest
// connections, never reach the result.
TEST(bmrap, anchors_are_realized_unlike_pong) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"O", 0.0, 1.0},
                   {"M", 1.0, 1.0},
                   {"B", 2.0, 1.0},
                   {"C", 2.0, 2.0},
                   {"E", 3.0, 1.0},
                   {"D", 4.0, 1.0}},
                  {{"T1", "R1", {{"O", "10:00"}, {"M", "10:20"}}},
                   {"T2a", "R2a", {{"M", "10:22"}, {"B", "10:30"}}},
                   {"T3a", "R3a", {{"B", "10:32"}, {"E", "10:40"}}},
                   {"T2b", "R2b", {{"M", "10:30"}, {"C", "10:40"}}},
                   {"T3b", "R3b", {{"C", "10:45"}, {"E", "10:55"}}},
                   {"T4", "R4", {{"E", "11:00"}, {"D", "11:30"}}}},
                  "")},
      {});
  auto const day = unixtime_t{test::kDay};
  auto q = test::exact_query(tt, "O", "D",
                             interval<unixtime_t>{day + 8h, day + 8h + 1min});
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;

  // where the journey O 10:00 -> D 11:30 transfers after its second ride,
  // and when its third reaches E
  auto const transfer = [&](pareto_set<routing::journey> const& js) {
    auto const rides = rides_of(js, day + 8h, day + 9h + 30min);
    EXPECT_EQ(4U, rides.size()) << "O 10:00 -> D 11:30";
    return rides.size() == 4U
               ? std::pair{rides[1].to_, rides[2].arr_time_}
               : std::pair{location_idx_t::invalid(), unixtime_t{}};
  };

  EXPECT_EQ(std::pair(test::lidx(tt, "C"), unixtime_t{day + 8h + 55min}),
            transfer(test::search_pong(tt, nullptr, q, direction::kForward)))
      << "PONG: the latest departure from M, via C";

  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const r = routing::bmrap_search<routing::non_transit_criteria>(
      tt, nullptr, ss, as, q, direction::kForward);
  EXPECT_EQ(std::pair(test::lidx(tt, "B"), unixtime_t{day + 8h + 40min}),
            transfer(*r.journeys_))
      << "BMRAPP: the earliest arrival at E, via B";
}

// Ties for the guided realization: equal journeys through different stops
// (X and Y), and two start stops with equal offsets (O1, O2), so the mc pong's
// destination pruning drops tied alternatives. The realization prunes with
// the mc pong's labels and must still realize every departure with connected
// legs - which holds as long as the bounded mc phases project with a zero
// lower bound (see kGuided in bmrap.cc).
TEST(bmrap, guided_realization_survives_ties) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"O", 0.0, 1.0},
                   {"O1", 0.0, 1.1},
                   {"O2", 0.0, 1.2},
                   {"X", 1.0, 1.0},
                   {"Y", 1.0, 2.0},
                   {"D", 3.0, 1.0}},
                  {{"T1", "R1", {{"O", "10:00"}, {"X", "10:20"}}},
                   {"T2", "R2", {{"O", "10:00"}, {"Y", "10:20"}}},
                   {"T3", "R3", {{"X", "10:30"}, {"D", "11:00"}}},
                   {"T4", "R4", {{"Y", "10:30"}, {"D", "11:00"}}},
                   {"T5", "R5", {{"O1", "10:10"}, {"D", "11:10"}}},
                   {"T6", "R6", {{"O2", "10:10"}, {"D", "11:10"}}}},
                  "")},
      {});
  auto const day = unixtime_t{test::kDay};

  struct tie_case {
    char const* name_;
    std::vector<routing::offset> start_;
    routing::location_match_mode start_match_;
    unixtime_t dep_, arr_;
    unsigned transfers_;
  };
  auto const cases =
      std::vector<tie_case>{{"through X or Y",
                             {{test::lidx(tt, "O"), 0_minutes, 0U}},
                             routing::location_match_mode::kEquivalent,
                             day + 8h,
                             day + 9h,
                             1U},
                            {"from O1 or O2",
                             {{test::lidx(tt, "O1"), 5_minutes, 0U},
                              {test::lidx(tt, "O2"), 5_minutes, 0U}},
                             routing::location_match_mode::kIntermodal,
                             day + 8h + 5min,
                             day + 9h + 10min,
                             0U}};
  for (auto const& c : cases) {
    for (auto const dir : {direction::kForward, direction::kBackward}) {
      auto q = routing::query{};
      q.start_time_ = interval<unixtime_t>{day + 7h + 55min, day + 8h + 15min};
      q.start_ = c.start_;
      q.start_match_mode_ = c.start_match_;
      q.destination_ = {{test::lidx(tt, "D"), 0_minutes, 0U}};
      q.min_connection_count_ = 1U;
      if (dir == direction::kBackward) {
        q.flip_dir();
        q.start_time_ =
            interval<unixtime_t>{day + 8h + 55min, day + 9h + 15min};
      }
      SCOPED_TRACE(fmt::format("{} {}", c.name_,
                               dir == direction::kForward ? "fwd" : "bwd"));
      auto const found = [&](pareto_set<routing::journey> const& js) {
        return utl::any_of(js, [&](routing::journey const& x) {
          return x.departure_time() == c.dep_ && x.arrival_time() == c.arr_ &&
                 x.transfers_ == c.transfers_;
        });
      };
      EXPECT_TRUE(found(test::raptor_search(tt, nullptr, q, dir, false)));
#if defined(NIGIRI_CUDA)
      // a copy past its capacity runs the guided search unguided (complete,
      // only slower) instead of losing journeys; the mc ping's copy guides
      // the mc pong in both directions
      auto const gtt = routing::gpu::gpu_timetable{tt};
      auto small = routing::gpu::gpu_raptor_state{
          gtt, routing::gpu::gpu_mcraptor_limits{.guide_labels_ = 1U}};
      auto ss = routing::search_state{};
      auto const& js =
          *routing::bmrap_search<
               routing::non_transit_avoided_modes_mode_switches_criteria>(
               tt, nullptr, ss, small, q, dir)
               .journeys_;
      EXPECT_TRUE(found(js)) << "gpu, guide capacity 1";
      EXPECT_EQ(
          std::vector<std::string>{},
          routing::check_legs(tt, nullptr, q, js, routing::mc_crits::all())
              .problems_)
          << "gpu, guide capacity 1";
#endif
    }
  }
}

// Two destination offsets reached in the same round: D1 at 10:30 (2
// transfers), then D2 at 10:35. The ping's target pruning uses the arrival
// slack, so 10:35 still beats time_at_dest_ - it must not overwrite the
// round's 10:30, or the journey turns into one a direct trip dominates (10:32
// from the 10:00 step, 10:33 from the 10:01 step), the anchors keep only one
// trip, and the slacked k cuts the mc phases off from the 2-transfer
// journey.
TEST(bmrap, slacked_ping_keeps_best_intermodal_arrival) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"O", 0.0, 1.0},
                   {"A", 2.0, 3.0},
                   {"B", 4.0, 5.0},
                   {"D1", 6.0, 7.0},
                   {"D2", 8.0, 9.0}},
                  {{"T0", "R0", {{"O", "10:00"}, {"D2", "10:32"}}},
                   {"T1", "R1", {{"O", "10:01"}, {"A", "10:08"}}},
                   {"T2", "R2", {{"A", "10:12"}, {"B", "10:18"}}},
                   {"T3", "R3", {{"B", "10:22"}, {"D1", "10:30"}}},
                   {"T4", "R4", {{"B", "10:22"}, {"D2", "10:35"}}},
                   {"T5", "R5", {{"O", "10:02"}, {"D2", "10:33"}}}},
                  "")},
      {});
  ASSERT_LT(test::lidx(tt, "D1"), test::lidx(tt, "D2"))
      << "D2 must be written after D1";

  auto q = routing::query{};
  auto const day = test::kDay;
  q.start_time_ =
      interval<unixtime_t>{unixtime_t{day} + 8h, unixtime_t{day} + 8h + 2min};
  q.start_ = {{test::lidx(tt, "O"), 0_minutes, 0U}};
  q.destination_ = {{test::lidx(tt, "D1"), 0_minutes, 0U},
                    {test::lidx(tt, "D2"), 0_minutes, 0U}};
  q.dest_match_mode_ = routing::location_match_mode::kIntermodal;
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;  // the per-step ping ("aligned") path

  auto const pong =
      tuples(test::search_pong(tt, nullptr, q, direction::kForward));
  auto const two_transfers =
      tuple_t{unixtime_t{day} + 8h + 1min, unixtime_t{day} + 8h + 30min, 2U};
  ASSERT_TRUE(utl::find(pong, two_transfers) != end(pong))
      << "the fixture cannot support this case";

  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  expect_subset(tuples(*routing::bmrap_search<routing::mc_criteria<>>(
                            tt, nullptr, ss, as, q, direction::kForward)
                            .journeys_),
                pong, "two destination offsets in one round");
}

// ---------------------------------------------------------------------------
// transfer time settings
// ---------------------------------------------------------------------------
// Non-default settings (adjusted_transfer_time()) reach every phase: the
// engines' transfer buffers, the bound matrices (raptor::fill_bounds(): the
// readers' post-transfer times) and the guide's catchability. The fixture's
// tightest transfers leave 10 minutes at stops with the default 2: settings up
// to the limit find the default journeys, past it those transfers are gone
// (longer ones remain). The footpath fixture below walks 5 minutes and boards
// right away (no transfer buffer after a walk), which only post-transfer bound
// checks and the guide let through. Per setting, on the plain windows and the
// four extension cases, BMRAPP on the CPU must be the restricted range mcraptor
// set and contain every plain raptor journey, and the device (BMRAPP and plain
// raptor) must agree with the CPU.
namespace {

//   route | dep         | arr         | transfers
//   ------+-------------+-------------+----------
//   R1+R2 | 10:00 O     | 12:30 D     | 1 (A -5 min walk-> B, 15 min there)
//   RD    | 10:10 O     | 13:00 D     | 0
//   R1+R2 | 11:00 O     | 13:30 D     | 1 (as above)
std::string walk_feed() {
  auto trips = std::vector<test::trip_def>{
      {"T1a", "R1", {{"O", "10:00"}, {"A", "11:50"}}},
      {"T2a", "R2", {{"B", "12:05"}, {"D", "12:30"}}},
      {"T1b", "R1", {{"O", "11:00"}, {"A", "12:50"}}},
      {"T2b", "R2", {{"B", "13:05"}, {"D", "13:30"}}},
      {"TD", "RD", {{"O", "10:10"}, {"D", "13:00"}}}};
  for (auto& t : trips) {
    t.n_days_ = 3U;
  }
  return test::feed(
      {{"O", 0.0, 1.0}, {"A", 2.0, 3.0}, {"B", 4.0, 5.0}, {"D", 6.0, 7.0}},
      trips, "");
}

struct tts_case {
  routing::transfer_time_settings tts_;
  bool as_default_;  // the 10-minute transfers stay
  bool walk_as_default_;  // the 5-minute walk still makes it in 15
  char const* name_;
};

// as_default_ / walk_as_default_: see above, for 2-minute transfers and the
// 5-minute walk
std::vector<tts_case> tts_cases() {
  return {
      {{}, true, true, "default"},
      {{.default_ = false}, true, true, "factor 1, not default"},
      {{.default_ = false, .factor_ = 2.0F}, true, true, "factor 2"},
      {{.default_ = false, .factor_ = 3.0F},
       true,
       true,
       "factor 3 (walk at the limit)"},
      {{.default_ = false, .factor_ = 5.0F},
       true,
       false,
       "factor 5 (transfers at the limit, walk past it)"},
      {{.default_ = false, .min_transfer_time_ = duration_t{10}},
       true,
       true,
       "min 10 (transfers at the limit)"},
      {{.default_ = false, .min_transfer_time_ = duration_t{11}},
       false,
       true,
       "min 11"},
      {{.default_ = false, .additional_time_ = duration_t{9}},
       false,
       true,
       "additional 9"},
  };
}

#if defined(NIGIRI_CUDA)
// BMRAPP on the device, all phases.
template <typename Criteria>
run_result bmrap_gpu(fixture const& f, routing::query q, direction const dir) {
  auto ss = routing::search_state{};
  auto gtt = routing::gpu::gpu_timetable{f.tt_};
  auto as =
      routing::gpu::gpu_raptor_state{gtt, routing::gpu::gpu_mcraptor_limits{}};
  auto const r = routing::bmrap_search<Criteria>(f.tt_, nullptr, ss, as,
                                                 std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_};
}
#endif

template <typename Criteria>
void expect_tts_consistent(fixture const& f,
                           routing::query const& q,
                           direction const dir,
                           bool const as_default,
                           std::string const& tag) {
  SCOPED_TRACE(tag);
  auto const r = bmrap<Criteria>(f, q, dir);
  ASSERT_FALSE(r.js_.empty()) << tag;

  // the restricted set over the window the search settled
  auto settled = q;
  settled.start_time_ = r.scanned_;
  settled.min_connection_count_ = 0U;
  EXPECT_EQ(restricted_reference<Criteria>(f, settled, dir), r.js_) << tag;

  // plain raptor: J_A, each of its journeys is its own A(J)
  auto const plain = tuples(test::raptor_search(f.tt_, nullptr, settled, dir));
  expect_subset(r.js_, plain, tag.c_str());
  auto by_default = settled;
  by_default.transfer_time_settings_ = {};
  EXPECT_EQ(as_default, plain == tuples(reference(f, by_default, dir)))
      << tag << ": the setting does not do what the fixture expects";

#if defined(NIGIRI_CUDA)
  EXPECT_EQ(r.js_, bmrap_gpu<Criteria>(f, q, dir).js_) << tag << ", gpu";
#endif
}

}  // namespace

TEST(bmrap, adjusted_transfer_times) {
  auto const f = fixture{};
  auto const walk = fixture{walk_feed(), {{"A", "B", 5}}};
  for (auto const& t : tts_cases()) {
    auto const run = [&](fixture const& fx, routing::query q,
                         direction const dir, bool const as_default,
                         std::string const& what) {
      q.transfer_time_settings_ = t.tts_;
      auto const tag = fmt::format("{}, {}", t.name_, what);
      expect_tts_consistent<routing::mc_criteria<>>(fx, q, dir, as_default,
                                                    tag);
      expect_tts_consistent<routing::non_transit_mode_switches_criteria>(
          fx, q, dir, as_default, tag + ", composed");
    };
    for (auto const dir : kDirs) {
      run(f, f.make_query(dir), dir, t.as_default_, name(dir));
      run(walk, walk.make_query(dir), dir, t.walk_as_default_,
          fmt::format("walk, {}", name(dir)));
    }
    for (auto const& c : all_extend_cases()) {
      run(f, extend_query(f, c), c.dir_, t.as_default_, c.name_);
    }
  }
}

// The guided mc pong keeps a label where it joins one of the mc ping's labels
// into a target. Ending another way, it is no target, and the guide may have
// cut its rivals. W (10:55) leaves O-Y-X-D the only target arriving at 11:00.
// It keeps X's boarding at A, which also ends in the walk to A (09:50), while
// the guide cut the boarding at B (same walk units, 09:55). The window ends
// right after 09:50: the next step (09:51) would find 09:55 and drop 09:50.
TEST(bmrap, mc_pong_keeps_only_targets) {
  auto const f = fixture{test::feed(
      {{"O", 0.0, 0.0}, {"A", 1.0, 0.0}, {"B", 2.0, 0.0}, {"D", 3.0, 0.0}},
      {{"W1", "W", {{"A", "09:00"}, {"D", "10:55"}}, "", 1U},
       {"X1", "X", {{"A", "10:00"}, {"B", "10:05"}, {"D", "11:00"}}, "", 1U},
       {"Y1", "Y", {{"O", "09:40"}, {"A", "09:50"}}, "", 1U}},
      "")};
  auto q = f.make_query();
  q.start_time_ = interval<unixtime_t>{at(6, 40), at(7, 51)};
  q.start_match_mode_ = routing::location_match_mode::kIntermodal;
  q.start_ = {{f.o_, 0_minutes, 0U},
              {test::lidx(f.tt_, "A"), 10_minutes, 0U},
              {test::lidx(f.tt_, "B"), 10_minutes, 0U}};
  EXPECT_EQ(
      restricted_reference<routing::non_transit_criteria>(f, q,
                                                          direction::kForward),
      bmrap<routing::non_transit_criteria>(f, q, direction::kForward).js_);
}

// The earlier page of a forward search (opposed: the anchors come from a range
// search up front) whose journeys are all dominated (2-criteria) by one from
// past the window's end: the range search returns none, the anchors past the
// end still restrict the window's other journeys, as on the aligned page.
//   A 10:40 -> B 10:50, B 12:00 -> C 13:00             1 transfer, no walk
//   A 11:05 -> B2 11:15, walk 5 to B, B 12:00 -> C 13:00  1 transfer, walks
TEST(bmrap, opposed_window_dominated_from_past_its_end) {
  auto const tt = test::load_feeds_with_walks(
      {test::feed({{"A", 50.0, 8.0},
                   {"B", 52.0, 8.0},
                   {"B2", 52.001, 8.0},
                   {"C", 54.0, 8.0}},
                  {{"T0", "R0", {{"A", "10:40"}, {"B", "10:50"}}},
                   {"T1", "R1", {{"A", "11:05"}, {"B2", "11:15"}}},
                   {"T2", "R2", {{"B", "12:00"}, {"C", "13:00"}}}},
                  "")},
      {{"B2", "B", 5}});
  for (auto const later : {false, true}) {
    SCOPED_TRACE(later ? "aligned" : "opposed");
    auto const q =
        routing::query{.start_time_ = interval<unixtime_t>{test::at("10:00"),
                                                           test::at("11:00")},
                       .start_ = {{test::lidx(tt, "A"), 0_minutes, 0U}},
                       .destination_ = {{test::lidx(tt, "C"), 0_minutes, 0U}},
                       .min_connection_count_ = 1U,
                       .extend_interval_earlier_ = !later,
                       .extend_interval_later_ = later};
    auto const no_walk = [&](pareto_set<routing::journey> const& js) {
      return utl::any_of(js, [&](routing::journey const& j) {
        return j.departure_time() == test::at("10:40") &&
               j.arrival_time() == test::at("13:00") && j.transfers_ == 1U &&
               j.non_transit_minutes_ == 0U;
      });
    };
    auto ss = routing::search_state{};
    auto rs = routing::raptor_state{};
    EXPECT_TRUE(no_walk(*routing::bmrap_search<routing::non_transit_criteria>(
                             tt, nullptr, ss, rs, q, direction::kForward)
                             .journeys_));
    test::raptor_search(tt, nullptr, q, direction::kForward);  // the checks
  }
}
