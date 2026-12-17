#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "fmt/format.h"

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#endif

#include "../raptor_search.h"
#include "../transfer_rules_util.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::loader;
using namespace std::chrono_literals;
using namespace std::string_view_literals;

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
// (Europe/Berlin, June => UTC+2).
constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
X,X,2.0,3.0,,
M,M,4.0,5.0,,
D,D,6.0,7.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
RD,DB,RD,,,3
RA1,DB,RA1,,,3
RA2,DB,RA2,,,3
RB1,DB,RB1,,,3
RB2,DB,RB2,,,3
RB3,DB,RB3,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
RD,S,TD1,,
RD,S,TD2,,
RA1,S,TA1a,,
RA2,S,TA2a,,
RA1,S,TA1b,,
RA2,S,TA2b,,
RB1,S,TB1,,
RB2,S,TB2,,
RB3,S,TB3,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
TD1,10:05:00,10:05:00,O,0,0,0
TD1,14:00:00,14:00:00,D,1,0,0
TD2,11:00:00,11:00:00,O,0,0,0
TD2,15:00:00,15:00:00,D,1,0,0
TA1a,10:10:00,10:10:00,O,0,0,0
TA1a,11:00:00,11:00:00,M,1,0,0
TA2a,11:10:00,11:10:00,M,0,0,0
TA2a,12:30:00,12:30:00,D,1,0,0
TA1b,11:10:00,11:10:00,O,0,0,0
TA1b,12:00:00,12:00:00,M,1,0,0
TA2b,12:10:00,12:10:00,M,0,0,0
TA2b,13:30:00,13:30:00,D,1,0,0
TB1,10:20:00,10:20:00,O,0,0,0
TB1,10:50:00,10:50:00,X,1,0,0
TB2,11:00:00,11:00:00,X,0,0,0
TB2,11:30:00,11:30:00,M,1,0,0
TB3,11:40:00,11:40:00,M,0,0,0
TB3,12:00:00,12:00:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240618,1
S,20240619,1
S,20240620,1
)"sv;

using tuple_t = std::tuple<unixtime_t, unixtime_t, unsigned>;

// (departure, arrival, transfers), normalised: a backward search reports
// start_time_ as the arrival, departure_time()/arrival_time() undo that.
std::vector<tuple_t> tuples(pareto_set<routing::journey> const& js) {
  auto v = std::vector<tuple_t>{};
  for (auto const& j : js) {
    v.emplace_back(j.departure_time(), j.arrival_time(),
                   static_cast<unsigned>(j.transfers_));
  }
  std::sort(begin(v), end(v));
  return v;
}

struct fixture {
  explicit fixture(std::string_view const gtfs = kGTFS,
                   sys_days const last_day = sys_days{2024_y / June / 20})
      : tt_{loader::load(mem_dir::read(std::string{gtfs}),
                         {sys_days{2024_y / June / 18}, last_day})} {
    o_ = tt_.locations_.location_id_to_idx_.at({"O", source_idx_t{0}});
    d_ = tt_.locations_.location_id_to_idx_.at({"D", source_idx_t{0}});
  }

  // Backward (arriveBy) starts at the destination, so start_ is D and the
  // window is an arrival window, as the routing endpoint builds it.
  routing::query make_query(direction const dir = direction::kForward) const {
    auto q = routing::query{};
    auto const day = sys_days{2024_y / June / 19};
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
    q.via_stops_ = {};
    q.min_connection_count_ = 1U;
    return q;
  }

  timetable tt_;
  location_idx_t o_, d_;
};

struct run_result {
  std::vector<tuple_t> js_;
  interval<unixtime_t> scanned_{};
  std::map<std::string, std::uint64_t> stats_{};
};

// BMRAPP on the CPU scalar engine; the state type selects the scalar engine
// (see bmrap_algo_for), so the GPU variant below runs the same assertions.
template <typename Criteria>
run_result bmrapp(fixture const& f, routing::query q, direction const dir) {
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const r = routing::bmrap_search<Criteria>(f.tt_, nullptr, ss, as,
                                                 std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_, r.algo_stats_};
}

// Plain range search: Criteria = void the two-criteria search, i.e. the
// anchor set J_A itself; with criteria the unrestricted McRAPTOR set.
template <typename AlgoState, typename Criteria = void>
run_result reference(fixture const& f, routing::query q, direction const dir) {
  auto ss = routing::search_state{};
  auto as = AlgoState{};
  auto const r = routing::raptor_search<Criteria>(f.tt_, nullptr, ss, as,
                                                  std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_};
}

// "normal PONG operation": the engine serving a window whose extension side
// matches the search direction.
run_result pong_reference(fixture const& f,
                          routing::query q,
                          direction const dir) {
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const r =
      routing::pong_search(f.tt_, nullptr, ss, as, std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_};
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

// Every element of `sub` inside the range `super` actually scanned must be in
// `super`; the engines stop scanning at different points, so journeys beyond
// the shorter scan are legitimately absent. The scan key is the departure
// forward and the arrival backward.
void expect_contains_prefix(std::vector<tuple_t> const& super,
                            std::vector<tuple_t> const& sub,
                            char const* const what,
                            direction const dir = direction::kForward) {
  ASSERT_FALSE(super.empty()) << what << ": nothing to compare against";
  auto const fwd = dir == direction::kForward;
  auto const key = [&](tuple_t const& t) {
    return fwd ? std::get<0>(t) : std::get<1>(t);
  };
  auto cut = key(super.front());
  for (auto const& t : super) {
    if (fwd ? key(t) > cut : key(t) < cut) {
      cut = key(t);
    }
  }
  auto const have = std::set<tuple_t>{begin(super), end(super)};
  auto checked = 0U;
  for (auto const& j : sub) {
    if (fwd ? key(j) < cut : key(j) > cut) {
      ++checked;
      EXPECT_TRUE(have.contains(j))
          << what << ": missing journey " << describe(j);
    }
  }
  EXPECT_GT(checked, 0U) << what << ": no journey fell inside the range";
}

constexpr auto const kDirs =
    std::array{direction::kForward, direction::kBackward};

char const* name(direction const dir) {
  return dir == direction::kForward ? "forward" : "backward";
}

// The restricted set is a subset of the full multicriteria set: BM-RAPTOR may
// drop journeys the restriction rules out, but must never invent one.
template <typename Criteria>
void expect_restricted_subset_of_mcraptor(direction const dir) {
  auto const f = fixture{};
  auto const q = f.make_query(dir);
  auto const restricted = bmrapp<Criteria>(f, q, dir).js_;
  ASSERT_FALSE(restricted.empty());
  expect_subset(reference<routing::raptor_state, Criteria>(f, q, dir).js_,
                restricted, name(dir));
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
  auto const fwd = dir == direction::kForward;
  auto js = reference<routing::raptor_state, Criteria>(f, q, dir).js_;
  // the tuple is (dep, arr, transfers) in both directions
  auto const dominates = [](tuple_t const& a, tuple_t const& b) {
    return std::get<2>(a) <= std::get<2>(b) &&
           std::get<0>(a) >= std::get<0>(b) && std::get<1>(a) <= std::get<1>(b);
  };
  auto anchors = std::vector<routing::triple>{};
  for (auto const& j : js) {
    if (std::none_of(begin(js), end(js), [&](tuple_t const& o) {
          return dominates(o, j) && !dominates(j, o);
        })) {
      auto const& [dep, arr, transfers] = j;
      anchors.push_back({fwd ? dep : arr, fwd ? arr : dep,
                         static_cast<std::uint8_t>(transfers + 1U)});
    }
  }
  std::erase_if(js, [&](tuple_t const& j) {
    auto const& [dep, arr, transfers] = j;
    auto const trips = static_cast<std::uint8_t>(transfers + 1U);
    return fwd ? routing::outside_restriction<direction::kForward>(
                     anchors, {dep, arr, trips})
               : routing::outside_restriction<direction::kBackward>(
                     anchors, {arr, dep, trips});
  });
  return js;
}

// bmrap_search must return exactly the restricted set of the range
// mcraptor, not just a subset of it.
template <typename Criteria>
void expect_bmrap_equals_restricted_mcraptor(direction const dir) {
  auto const f = fixture{};
  auto const q = f.make_query(dir);
  auto const bm = bmrapp<Criteria>(f, q, dir).js_;
  ASSERT_FALSE(bm.empty());
  EXPECT_EQ(restricted_reference<Criteria>(f, q, dir), bm) << name(dir);
}

}  // namespace

TEST(bmrap, subset_of_mcraptor) {
  for (auto const dir : kDirs) {
    expect_restricted_subset_of_mcraptor<routing::mc_criteria<>>(dir);
  }
}

TEST(bmrap, equals_restricted_mcraptor) {
  for (auto const dir : kDirs) {
    expect_bmrap_equals_restricted_mcraptor<routing::mc_criteria<>>(dir);
  }
}

TEST(bmrap, composed_equals_restricted_mcraptor) {
  for (auto const dir : kDirs) {
    expect_bmrap_equals_restricted_mcraptor<
        routing::non_transit_mode_switches_criteria>(dir);
  }
}

// Same for composed criteria, covering mc_criteria<>'s machinery: dominance,
// the carried state and apply_to must fold over two dimensions.
TEST(bmrap, composed_subset_of_mcraptor) {
  for (auto const dir : kDirs) {
    expect_restricted_subset_of_mcraptor<
        routing::non_transit_mode_switches_criteria>(dir);
  }
}

// Anchors are their own A(J), so no two-criteria journey may be restricted
// away. Regressed twice (anchor pareto-domination, filter/bounds reference
// mismatch).
TEST(bmrap, contains_bicriteria_journeys) {
  auto const f = fixture{};
  for (auto const dir : kDirs) {
    auto const q = f.make_query(dir);
    expect_contains_prefix(bmrapp<routing::mc_criteria<>>(f, q, dir).js_,
                           reference<routing::raptor_state>(f, q, dir).js_,
                           name(dir), dir);
  }
}

// Adding a pareto dimension can only split classes apart, so a composed
// criteria must never lose what a subset of its dimensions finds. This breaks
// if a dimension's dominance folds the wrong way.
TEST(bmrap, more_dimensions_never_lose_journeys) {
  auto const f = fixture{};
  auto const walk = bmrapp<routing::non_transit_criteria>(f, f.make_query(),
                                                          direction::kForward)
                        .js_;
  auto const walk_clasz = bmrapp<routing::non_transit_mode_switches_criteria>(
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
    auto out = std::vector<tuple_t>{};
    for (auto const& j : v) {
      if (dep_win.contains(std::get<0>(j)) &&
          arr_win.contains(std::get<1>(j))) {
        out.emplace_back(j);
      }
    }
    return out;
  };

  auto const fwd =
      box(bmrapp<routing::mc_criteria<>>(f, qf, direction::kForward).js_);
  auto const bwd =
      box(bmrapp<routing::mc_criteria<>>(f, qb, direction::kBackward).js_);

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

unixtime_t at(std::chrono::hours const h, std::chrono::minutes const m) {
  return unixtime_t{sys_days{2024_y / June / 19}} + h + m;
}

// requested side == the side the scan grows on
std::vector<extend_case> aligned_cases() {
  return {
      // one departure (10:05 local) in the window, more available later
      {direction::kForward,
       false,
       true,
       {at(8h, 0min), at(8h, 6min)},
       "departAfter, extend later"},
      // one arrival (15:00 local) in the window, more available earlier
      {direction::kBackward,
       true,
       false,
       {at(12h, 55min), at(13h, 1min)},
       "arriveBy, extend earlier"},
  };
}

std::vector<extend_case> opposed_cases() {
  return {
      // one departure (11:00 local), the others are earlier
      {direction::kForward,
       true,
       false,
       {at(9h, 0min), at(9h, 6min)},
       "departAfter, extend earlier"},
      // one arrival (12:00 local), the others are later
      {direction::kBackward,
       false,
       true,
       {at(10h, 0min), at(10h, 6min)},
       "arriveBy, extend later"},
  };
}

routing::query extend_query(fixture const& f, extend_case const& c) {
  auto q = f.make_query(c.dir_);
  q.start_time_ = c.win_;
  q.extend_interval_earlier_ = c.earlier_;
  q.extend_interval_later_ = c.later_;
  q.min_connection_count_ = 3U;
  return q;
}

// journeys whose scan key (departure forward, arrival backward) is in `win`
std::vector<tuple_t> in_window(std::vector<tuple_t> const& js,
                               interval<unixtime_t> const& win,
                               direction const dir) {
  auto v = std::vector<tuple_t>{};
  for (auto const& j : js) {
    if (win.contains(dir == direction::kForward ? std::get<0>(j)
                                                : std::get<1>(j))) {
      v.push_back(j);
    }
  }
  return v;
}

// A query that forbids growing on one side must not grow on it: journeys
// outside the requested window are not what was asked for, and on a paging
// request they are the ones already shown.
void expect_stays_inside(fixture const& f, extend_case const& c) {
  auto const r = bmrapp<routing::mc_criteria<>>(f, extend_query(f, c), c.dir_);
  if (!c.earlier_) {
    EXPECT_GE(r.scanned_.from_, c.win_.from_)
        << c.name_ << ": extended earlier although the query forbids it";
  }
  if (!c.later_) {
    EXPECT_LE(r.scanned_.to_, c.win_.to_)
        << c.name_ << ": extended later although the query forbids it";
  }
}

// ...and it must grow on the allowed side until min_connection_count_ is met.
// Each window holds exactly one journey, so without extension that is all
// there would be.
void expect_grows_on_allowed_side(fixture const& f, extend_case const& c) {
  auto const q = extend_query(f, c);
  auto const r = bmrapp<routing::mc_criteria<>>(f, q, c.dir_);
  auto const ref = reference<routing::raptor_state>(f, q, c.dir_);
  EXPECT_GE(ref.js_.size(), q.min_connection_count_)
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

TEST(bmrap, extends_towards_the_search_direction) {
  auto const f = fixture{};
  for (auto const& c : aligned_cases()) {
    expect_stays_inside(f, c);
    expect_grows_on_allowed_side(f, c);
  }
}

// The opposed pair: the window comes from the range search instead and must be
// right on both counts as well.
TEST(bmrap, extends_against_the_search_direction) {
  auto const f = fixture{};
  for (auto const& c : opposed_cases()) {
    expect_stays_inside(f, c);
    expect_grows_on_allowed_side(f, c);
  }
}

// The fallback must not lose anything. numItineraries is satisfied on the
// bicriteria journeys there, so the window comes out wider than needed and the
// result is a superset of what normal PONG operation returns for that window -
// the harmless direction, and the property worth pinning down.
TEST(bmrap, opposed_extension_is_a_superset_of_pong) {
  auto const f = fixture{};
  for (auto const& c : opposed_cases()) {
    auto const r =
        bmrapp<routing::mc_criteria<>>(f, extend_query(f, c), c.dir_);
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
        r.js_, in_window(pong_reference(f, q, c.dir_).js_, r.scanned_, c.dir_),
        c.name_);
  }
}

namespace {

std::vector<extend_case> all_extend_cases() {
  auto v = aligned_cases();
  for (auto const& c : opposed_cases()) {
    v.push_back(c);
  }
  return v;
}

// Whichever path settled the window (aligned: the scan, opposed: the range
// search up front), the result is the restricted set over that window.
template <typename Criteria>
void expect_extension_equals_restricted_mcraptor(fixture const& f,
                                                 extend_case const& c) {
  auto const r = bmrapp<Criteria>(f, extend_query(f, c), c.dir_);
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
    return *std::find_if(begin(cases), end(cases),
                         [&](extend_case const& c) { return c.dir_ == dir; });
  };
  auto const a = of_dir(aligned_cases());
  auto const o = of_dir(opposed_cases());
  auto const ra = bmrapp<Criteria>(f, extend_query(f, a), dir);
  auto const ro = bmrapp<Criteria>(f, extend_query(f, o), dir);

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
    expect_extension_equals_restricted_mcraptor<routing::mc_criteria<>>(f, c);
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

constexpr auto const kGapGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
D,D,6.0,7.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R,DB,R,,,3

# calendar_dates.txt
service_id,date,exception_type
S,20240621,1

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R,S,T1,,
R,S,T2,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,O,1,0,0
T1,11:00:00,11:00:00,D,2,0,0
T2,11:00:00,11:00:00,O,1,0,0
T2,12:00:00,12:00:00,D,2,0,0
)";

TEST(bmrap, paging_back_over_a_gap_returns_the_page) {
  auto const f = fixture{kGapGTFS, sys_days{2024_y / June / 23}};
  auto const day = unixtime_t{sys_days{2024_y / June / 21}};
  auto const page = [&](direction const dir, interval<unixtime_t> const win,
                        bool const later) {
    auto q = f.make_query(dir);
    q.start_time_ = win;
    q.extend_interval_earlier_ = !later;
    q.extend_interval_later_ = later;
    q.min_connection_count_ = 3U;
    q.max_travel_time_ = 3h;
    return bmrapp<routing::mc_criteria<>>(f, q, dir);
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
// time. Queried after the last departure of the 18th, the next one leaves ~18h
// later - a ping bounded by fastest_direct (6h) found nothing and the scan
// ended empty, while PONG kept looking.
TEST(bmrap, finds_departures_beyond_fastest_direct) {
  auto const f = fixture{};
  auto q = f.make_query();
  auto const t = unixtime_t{sys_days{2024_y / June / 18}} + 14h;
  q.start_time_ = interval<unixtime_t>{t, t + 1min};
  q.extend_interval_later_ = true;
  q.fastest_direct_ = 6h;
  auto const pong = pong_reference(f, q, direction::kForward);
  ASSERT_FALSE(pong.js_.empty()) << "the fixture cannot support this case";
  EXPECT_EQ(pong.js_,
            bmrapp<routing::mc_criteria<>>(f, q, direction::kForward).js_);
}

// The restriction references J_A(J): the anchors the search from J's departure
// finds arriving no later than A(J), the earliest-arriving available anchor
// with at most J's trips. Default slack: deadline = departure + travel +
// clamp(travel / 2, 20 min, 180 min).
TEST(bmrap, restriction_uses_anchors_up_to_a_of_j) {
  using routing::outside_restriction;
  using routing::triple;
  auto const at = [](int const h, int const m) {
    return unixtime_t{sys_days{2024_y / June / 19}} + std::chrono::hours{h} +
           std::chrono::minutes{m};
  };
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
// search from J reports, whatever the order of the anchor list (bmrapp builds
// it incrementally, the reference from a pareto set).
TEST(bmrap, restriction_ties_take_fewest_trips) {
  using routing::outside_restriction;
  using routing::triple;
  auto const at = [](int const h, int const m) {
    return unixtime_t{sys_days{2024_y / June / 19}} + std::chrono::hours{h} +
           std::chrono::minutes{m};
  };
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
  auto const at = [](int const h, int const m) {
    return unixtime_t{sys_days{2024_y / June / 19}} + std::chrono::hours{h} +
           std::chrono::minutes{m};
  };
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

namespace {

constexpr auto const kFootpathGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
A,A,0.0,1.0,,
B,B,0.01,1.0,,

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
A,B,2,2400

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R,DB,R,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R,S,T,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T,10:00:00,10:00:00,A,0,0,0
T,10:30:00,10:30:00,B,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, fastest_direct_factor_saturates) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kFootpathGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };

  auto q = routing::query{};
  q.start_ = {{loc("A"), 0_minutes, 0U}};
  q.destination_ = {{loc("B"), 0_minutes, 0U}};
  q.start_match_mode_ = routing::location_match_mode::kEquivalent;
  q.dest_match_mode_ = routing::location_match_mode::kEquivalent;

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
namespace {

constexpr auto const kFarGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
O2,O2,0.001,1.0,,
D,D,5.0,1.0,,

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
O,O2,2,300

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
RA,DB,RA,,,3
RJ,DB,RJ,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
RA,S,TA,,
RJ,S,TJ,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
TA,09:00:00,09:00:00,O2,0,0,0
TA,09:50:00,09:50:00,D,1,0,0
TJ,08:00:00,08:00:00,O,0,0,0
TJ,10:10:00,10:10:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240616,1
)"sv;

}  // namespace

TEST(bmrap, mc_ping_bound_follows_anchor_deadlines) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kFarGTFS}),
      {sys_days{2024_y / June / 10}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };

  auto q = routing::query{};
  // local 2024-06-11 10:00, five days before the only departures
  auto const t = unixtime_t{sys_days{2024_y / June / 11}} + 8h;
  q.start_time_ = interval<unixtime_t>{t, t + 1min};
  q.start_ = {{loc("O"), 0_minutes, 0U}};
  q.destination_ = {{loc("D"), 0_minutes, 0U}};
  q.via_stops_ = {};
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;

  auto const day = unixtime_t{sys_days{2024_y / June / 16}};
  auto const j = tuple_t{day + 6h, day + 8h + 10min, 0U};  // 08:00 -> 10:10
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const bm = tuples(*routing::bmrap_search<routing::non_transit_criteria>(
                              tt, nullptr, ss, as, q, direction::kForward)
                              .journeys_);
  ASSERT_FALSE(bm.empty()) << "the anchor itself was not found";
  EXPECT_TRUE(std::find(begin(bm), end(bm), j) != end(bm))
      << "the journey walking less, arriving after query + 5 days, is lost";
}

// close_anchor_profile() has to supply every trip count's A(J) past the
// window: a low-trip A(J) arrives later than the fastest journey from the
// boundary. With the anchors only reaching the fastest one, L (1 trip, far
// past the window) was missing, so there was no A(J) for J and it was
// dropped - by range BMRAP, and by BMRAPP for a window it may not extend
// (there its anchors come from the same range search).
namespace {

constexpr auto const kMarginGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
O2,O2,0.001,1.0,,
X1,X1,1.0,1.0,,
X2,X2,2.0,1.0,,
Y1,Y1,1.0,2.0,,
Y2,Y2,2.0,2.0,,
D,D,5.0,1.0,,

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
O,O2,2,300

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
H1,DB,H1,,,3
H2,DB,H2,,,3
H3,DB,H3,,,3
E1,DB,E1,,,3
E2,DB,E2,,,3
E3,DB,E3,,,3
RJ,DB,RJ,,,3
RL,DB,RL,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
H1,S,TH1,,
H2,S,TH2,,
H3,S,TH3,,
E1,S,TE1,,
E2,S,TE2,,
E3,S,TE3,,
RJ,S,TJ,,
RL,S,TL,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
TH1,10:10:00,10:10:00,O,0,0,0
TH1,10:15:00,10:15:00,Y1,1,0,0
TH2,10:20:00,10:20:00,Y1,0,0,0
TH2,10:25:00,10:25:00,Y2,1,0,0
TH3,10:30:00,10:30:00,Y2,0,0,0
TH3,10:40:00,10:40:00,D,1,0,0
TE1,11:00:00,11:00:00,O,0,0,0
TE1,11:10:00,11:10:00,X1,1,0,0
TE2,11:15:00,11:15:00,X1,0,0,0
TE2,11:20:00,11:20:00,X2,1,0,0
TE3,11:25:00,11:25:00,X2,0,0,0
TE3,11:30:00,11:30:00,D,1,0,0
TJ,10:20:00,10:20:00,O,0,0,0
TJ,15:00:00,15:00:00,D,1,0,0
TL,12:00:00,12:00:00,O2,0,0,0
TL,14:00:00,14:00:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, anchor_margin_covers_every_trip_count) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kMarginGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };

  auto const day = unixtime_t{sys_days{2024_y / June / 19}};
  auto q = routing::query{};
  // local 10:00 - 10:30, fixed
  q.start_time_ = interval<unixtime_t>{day + 8h, day + 8h + 30min};
  q.start_ = {{loc("O"), 0_minutes, 0U}};
  q.destination_ = {{loc("D"), 0_minutes, 0U}};
  q.via_stops_ = {};
  q.min_connection_count_ = 0U;

  auto const j = tuple_t{day + 8h + 20min, day + 13h, 0U};  // 10:20 -> 15:00
  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const profile =
      tuples(*routing::bmrap_search<routing::non_transit_criteria>(
                  tt, nullptr, ss, as, q, direction::kForward)
                  .journeys_);
  // a fixed window is BMRAPP's "opposed" case: its anchors come from the same
  // range search and close_anchor_profile()
  EXPECT_TRUE(std::find(begin(profile), end(profile), j) != end(profile))
      << "BMRAPP: J restricted away, its A(J) lies past the margin";
}

// The forward re-realization (bmrap.cc 5b) must still replace the mc
// pong's LATEST connections with the EARLIEST ones under its own bounds (the
// mc pong's labels). O 10:00 -> M 10:20, then M -> X by 10:25 -> 10:35 or
// 10:45 -> 10:55, then X 11:00 -> D 11:30: the backward reconstruction takes
// the later M -> X trip, the realization the earlier one.
namespace {

constexpr auto const kRealizeGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
M,M,1.0,1.0,,
X,X,2.0,1.0,,
D,D,3.0,1.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3
R2,DB,R2,,,3
R3,DB,R3,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S,T1,,
R2,S,T2,,
R2,S,T3,,
R3,S,T4,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,O,0,0,0
T1,10:20:00,10:20:00,M,1,0,0
T2,10:25:00,10:25:00,M,0,0,0
T2,10:35:00,10:35:00,X,1,0,0
T3,10:45:00,10:45:00,M,0,0,0
T3,10:55:00,10:55:00,X,1,0,0
T4,11:00:00,11:00:00,X,0,0,0
T4,11:30:00,11:30:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, realization_takes_earliest_connections) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kRealizeGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };

  auto const day = unixtime_t{sys_days{2024_y / June / 19}};
  // arriveBy realizes nothing: its mc pong runs forward and takes the
  // earliest connections itself
  for (auto const dir : {direction::kForward, direction::kBackward}) {
    auto const fwd = dir == direction::kForward;
    auto q = routing::query{};
    q.start_time_ =
        fwd ? interval<unixtime_t>{day + 8h, day + 8h + 1min}
            : interval<unixtime_t>{day + 9h + 30min, day + 9h + 31min};
    q.start_ = {{loc(fwd ? "O" : "D"), 0_minutes, 0U}};
    q.destination_ = {{loc(fwd ? "D" : "O"), 0_minutes, 0U}};
    q.via_stops_ = {};
    q.min_connection_count_ = 1U;
    q.extend_interval_later_ = fwd;
    q.extend_interval_earlier_ = !fwd;

    auto ss = routing::search_state{};
    auto as = routing::raptor_state{};
    auto const r = routing::bmrap_search<routing::non_transit_criteria>(
        tt, nullptr, ss, as, q, dir);
    auto const j = std::find_if(begin(*r.journeys_), end(*r.journeys_),
                                [&](routing::journey const& x) {
                                  return x.departure_time() == day + 8h &&
                                         x.arrival_time() == day + 9h + 30min;
                                });
    ASSERT_NE(j, end(*r.journeys_))
        << "O 10:00 -> D 11:30 not found" << (fwd ? "" : " (arriveBy)");
    auto rides = std::vector<routing::journey::leg>{};
    for (auto const& l : j->legs_) {
      if (std::holds_alternative<routing::journey::run_enter_exit>(l.uses_)) {
        rides.push_back(l);
      }
    }
    ASSERT_EQ(3U, rides.size());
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
namespace {

constexpr auto const kTransferGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
M,M,1.0,1.0,,
B,B,2.0,1.0,,
C,C,2.0,2.0,,
E,E,3.0,1.0,,
D,D,4.0,1.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3
R2a,DB,R2a,,,3
R3a,DB,R3a,,,3
R2b,DB,R2b,,,3
R3b,DB,R3b,,,3
R4,DB,R4,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S,T1,,
R2a,S,T2a,,
R3a,S,T3a,,
R2b,S,T2b,,
R3b,S,T3b,,
R4,S,T4,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,O,0,0,0
T1,10:20:00,10:20:00,M,1,0,0
T2a,10:22:00,10:22:00,M,0,0,0
T2a,10:30:00,10:30:00,B,1,0,0
T3a,10:32:00,10:32:00,B,0,0,0
T3a,10:40:00,10:40:00,E,1,0,0
T2b,10:30:00,10:30:00,M,0,0,0
T2b,10:40:00,10:40:00,C,1,0,0
T3b,10:45:00,10:45:00,C,0,0,0
T3b,10:55:00,10:55:00,E,1,0,0
T4,11:00:00,11:00:00,E,0,0,0
T4,11:30:00,11:30:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, anchors_are_realized_unlike_pong) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kTransferGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };
  auto const day = unixtime_t{sys_days{2024_y / June / 19}};
  auto q = routing::query{};
  q.start_time_ = interval<unixtime_t>{day + 8h, day + 8h + 1min};
  q.start_ = {{loc("O"), 0_minutes, 0U}};
  q.destination_ = {{loc("D"), 0_minutes, 0U}};
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;

  // where the journey O 10:00 -> D 11:30 transfers after its second ride,
  // and when its third reaches E
  auto const transfer = [&](pareto_set<routing::journey> const& js) {
    auto const j = utl::find_if(js, [&](routing::journey const& x) {
      return x.departure_time() == day + 8h &&
             x.arrival_time() == day + 9h + 30min;
    });
    EXPECT_NE(j, end(js)) << "O 10:00 -> D 11:30 not found";
    auto rides = std::vector<routing::journey::leg>{};
    if (j != end(js)) {
      for (auto const& l : j->legs_) {
        if (std::holds_alternative<routing::journey::run_enter_exit>(l.uses_)) {
          rides.push_back(l);
        }
      }
    }
    EXPECT_EQ(4U, rides.size());
    return rides.size() == 4U
               ? std::pair{rides[1].to_, rides[2].arr_time_}
               : std::pair{location_idx_t::invalid(), unixtime_t{}};
  };

  auto pong_ss = routing::search_state{};
  auto pong_as = routing::raptor_state{};
  auto const pong = routing::pong_search(tt, nullptr, pong_ss, pong_as, q,
                                         direction::kForward);
  EXPECT_EQ(std::pair(loc("C"), unixtime_t{day + 8h + 55min}),
            transfer(*pong.journeys_))
      << "PONG: the latest departure from M, via C";

  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const r = routing::bmrap_search<routing::non_transit_criteria>(
      tt, nullptr, ss, as, q, direction::kForward);
  EXPECT_EQ(std::pair(loc("B"), unixtime_t{day + 8h + 40min}),
            transfer(*r.journeys_))
      << "BMRAPP: the earliest arrival at E, via B";
}

// Ties for the guided realization: equal journeys through different stops
// (X and Y), and two start stops with equal offsets (O1, O2), so the mc pong's
// destination pruning drops tied alternatives. The realization prunes with
// the mc pong's labels and must still realize every departure with connected
// legs - which holds as long as the bounded mc phases project with a zero
// lower bound (see kGuided in bmrap.cc).
namespace {

constexpr auto const kTieGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
O1,O1,0.0,1.1,,
O2,O2,0.0,1.2,,
X,X,1.0,1.0,,
Y,Y,1.0,2.0,,
D,D,3.0,1.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3
R2,DB,R2,,,3
R3,DB,R3,,,3
R4,DB,R4,,,3
R5,DB,R5,,,3
R6,DB,R6,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S,T1,,
R2,S,T2,,
R3,S,T3,,
R4,S,T4,,
R5,S,T5,,
R6,S,T6,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,O,0,0,0
T1,10:20:00,10:20:00,X,1,0,0
T2,10:00:00,10:00:00,O,0,0,0
T2,10:20:00,10:20:00,Y,1,0,0
T3,10:30:00,10:30:00,X,0,0,0
T3,11:00:00,11:00:00,D,1,0,0
T4,10:30:00,10:30:00,Y,0,0,0
T4,11:00:00,11:00:00,D,1,0,0
T5,10:10:00,10:10:00,O1,0,0,0
T5,11:10:00,11:10:00,D,1,0,0
T6,10:10:00,10:10:00,O2,0,0,0
T6,11:10:00,11:10:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

// every journey's legs connect, in place and time
void expect_connected(routing::journey const& j) {
  ASSERT_FALSE(j.legs_.empty());
  EXPECT_EQ(j.departure_time(), j.legs_.front().dep_time_);
  EXPECT_EQ(j.arrival_time(), j.legs_.back().arr_time_);
  for (auto i = 1U; i < j.legs_.size(); ++i) {
    EXPECT_EQ(j.legs_[i - 1U].to_, j.legs_[i].from_) << "leg " << i;
    EXPECT_LE(j.legs_[i - 1U].arr_time_, j.legs_[i].dep_time_) << "leg " << i;
  }
}

}  // namespace

TEST(bmrap, guided_realization_survives_ties) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kTieGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };
  auto const day = unixtime_t{sys_days{2024_y / June / 19}};

  struct tie_case {
    char const* name_;
    std::vector<routing::offset> start_;
    routing::location_match_mode start_match_;
    unixtime_t dep_, arr_;
    unsigned transfers_;
  };
  auto const cases = std::vector<tie_case>{
      {"through X or Y",
       {{loc("O"), 0_minutes, 0U}},
       routing::location_match_mode::kEquivalent,
       day + 8h,
       day + 9h,
       1U},
      {"from O1 or O2",
       {{loc("O1"), 5_minutes, 0U}, {loc("O2"), 5_minutes, 0U}},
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
      q.destination_ = {{loc("D"), 0_minutes, 0U}};
      q.min_connection_count_ = 1U;
      if (dir == direction::kBackward) {
        q.flip_dir();
        q.start_time_ =
            interval<unixtime_t>{day + 8h + 55min, day + 9h + 15min};
      }
      auto ss = routing::search_state{};
      auto const check = [&](auto& algo_state, char const* engine) {
        auto const r = routing::bmrap_search<
            routing::non_transit_avoided_modes_mode_switches_criteria>(
            tt, nullptr, ss, algo_state, q, dir);
        auto const tag =
            fmt::format("{} {} {}", c.name_,
                        dir == direction::kForward ? "fwd" : "bwd", engine);
        EXPECT_TRUE(std::any_of(begin(*r.journeys_), end(*r.journeys_),
                                [&](routing::journey const& x) {
                                  return x.departure_time() == c.dep_ &&
                                         x.arrival_time() == c.arr_ &&
                                         x.transfers_ == c.transfers_;
                                }))
            << tag;
        for (auto const& x : *r.journeys_) {
          expect_connected(x);
        }
      };
      auto as = routing::raptor_state{};
      check(as, "cpu");
#if defined(NIGIRI_CUDA)
      // the device copies of the mc ping and mc pong labels
      // (copy_guide_labels())
      auto const gtt = routing::gpu::gpu_timetable{tt};
      auto gs = routing::gpu::gpu_raptor_state{
          gtt, routing::gpu::gpu_mcraptor_limits{}};
      check(gs, "gpu");
      // a copy past its capacity runs the guided search unguided (complete,
      // only slower) instead of losing journeys; the mc ping's copy guides
      // the mc pong in both directions
      auto small = routing::gpu::gpu_raptor_state{
          gtt, routing::gpu::gpu_mcraptor_limits{.guide_labels_ = 1U}};
      check(small, "gpu, guide capacity 1");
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
namespace {

constexpr auto const kTwoDestGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
A,A,2.0,3.0,,
B,B,4.0,5.0,,
D1,D1,6.0,7.0,,
D2,D2,8.0,9.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R0,DB,R0,,,3
R1,DB,R1,,,3
R2,DB,R2,,,3
R3,DB,R3,,,3
R4,DB,R4,,,3
R5,DB,R5,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R0,S,T0,,
R1,S,T1,,
R2,S,T2,,
R3,S,T3,,
R4,S,T4,,
R5,S,T5,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T0,10:00:00,10:00:00,O,0,0,0
T0,10:32:00,10:32:00,D2,1,0,0
T1,10:01:00,10:01:00,O,0,0,0
T1,10:08:00,10:08:00,A,1,0,0
T2,10:12:00,10:12:00,A,0,0,0
T2,10:18:00,10:18:00,B,1,0,0
T3,10:22:00,10:22:00,B,0,0,0
T3,10:30:00,10:30:00,D1,1,0,0
T4,10:22:00,10:22:00,B,0,0,0
T4,10:35:00,10:35:00,D2,1,0,0
T5,10:02:00,10:02:00,O,0,0,0
T5,10:33:00,10:33:00,D2,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, slacked_ping_keeps_best_intermodal_arrival) {
  auto const tt = loader::load(
      mem_dir::read(std::string{kTwoDestGTFS}),
      {sys_days{2024_y / June / 18}, sys_days{2024_y / June / 20}});
  auto const loc = [&](char const* id) {
    return tt.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };
  ASSERT_LT(loc("D1"), loc("D2")) << "D2 must be written after D1";

  auto q = routing::query{};
  auto const day = sys_days{2024_y / June / 19};
  q.start_time_ =
      interval<unixtime_t>{unixtime_t{day} + 8h, unixtime_t{day} + 8h + 2min};
  q.start_ = {{loc("O"), 0_minutes, 0U}};
  q.destination_ = {{loc("D1"), 0_minutes, 0U}, {loc("D2"), 0_minutes, 0U}};
  q.dest_match_mode_ = routing::location_match_mode::kIntermodal;
  q.via_stops_ = {};
  q.min_connection_count_ = 1U;
  q.extend_interval_later_ = true;  // the per-step ping ("aligned") path

  auto ss = routing::search_state{};
  auto as = routing::raptor_state{};
  auto const pong =
      tuples(*routing::pong_search(tt, nullptr, ss, as, q, direction::kForward)
                  .journeys_);
  auto const two_transfers =
      tuple_t{unixtime_t{day} + 8h + 1min, unixtime_t{day} + 8h + 30min, 2U};
  ASSERT_TRUE(std::find(begin(pong), end(pong), two_transfers) != end(pong))
      << "the fixture cannot support this case";

  auto ss2 = routing::search_state{};
  auto as2 = routing::raptor_state{};
  expect_subset(tuples(*routing::bmrap_search<routing::mc_criteria<>>(
                            tt, nullptr, ss2, as2, q, direction::kForward)
                            .journeys_),
                pong, "two destination offsets in one round");
}

#if defined(NIGIRI_CUDA)
namespace {

// BMRAPP on the device, all phases.
template <typename Criteria>
run_result bmrapp_gpu(fixture const& f, routing::query q, direction const dir) {
  auto ss = routing::search_state{};
  auto gtt = routing::gpu::gpu_timetable{f.tt_};
  auto as =
      routing::gpu::gpu_raptor_state{gtt, routing::gpu::gpu_mcraptor_limits{}};
  auto const r = routing::bmrap_search<Criteria>(f.tt_, nullptr, ss, as,
                                                 std::move(q), dir);
  return {tuples(*r.journeys_), r.interval_, r.algo_stats_};
}

// The device mcraptor on its own: nothing else exercises gpu_mcraptor, so a
// divergence shows up here rather than as a BMRAPP failure.
std::vector<tuple_t> run_gpu_mcraptor(fixture const& f,
                                      routing::query q,
                                      direction const dir) {
  auto ss = routing::search_state{};
  auto gtt = routing::gpu::gpu_timetable{f.tt_};
  auto as = routing::gpu::gpu_raptor_state{gtt, {}};
  return tuples(*(routing::raptor_search<routing::mc_criteria<>>(
                      f.tt_, nullptr, ss, as, std::move(q), dir)
                      .journeys_));
}

template <typename Criteria>
void expect_gpu_matches_cpu(direction const dir) {
  auto const f = fixture{};
  auto const q = f.make_query(dir);
  EXPECT_EQ(bmrapp<Criteria>(f, q, dir).js_,
            bmrapp_gpu<Criteria>(f, q, dir).js_)
      << name(dir);
}

}  // namespace

TEST(bmrap, gpu_mcraptor_matches_cpu) {
  auto const f = fixture{};
  for (auto const dir : kDirs) {
    auto const q = f.make_query(dir);
    EXPECT_EQ(
        (reference<routing::raptor_state, routing::mc_criteria<>>(f, q, dir)
             .js_),
        run_gpu_mcraptor(f, q, dir))
        << name(dir);
  }
}

// Every phase on the device; arriveBy exercises the other, direction-indexed
// half of the GPU state.
TEST(bmrap, gpu_matches_cpu) {
  for (auto const dir : kDirs) {
    expect_gpu_matches_cpu<routing::mc_criteria<>>(dir);
    expect_gpu_matches_cpu<routing::non_transit_criteria>(dir);
    // the timetable has no flights, so this only pins that the extra label
    // field does not perturb the arrival-only result
    expect_gpu_matches_cpu<routing::avoided_modes_criteria>(dir);
  }
}

// The four (arriveBy x extension side) cases on the device.
TEST(bmrap, gpu_extension_cases_match_cpu) {
  auto const f = fixture{};
  for (auto const& c : all_extend_cases()) {
    auto const q = extend_query(f, c);
    EXPECT_EQ(bmrapp<routing::non_transit_criteria>(f, q, c.dir_).js_,
              bmrapp_gpu<routing::non_transit_criteria>(f, q, c.dir_).js_)
        << c.name_;
  }
}

#endif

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
constexpr auto const kWalkGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,1.0,,
A,A,2.0,3.0,,
B,B,4.0,5.0,,
D,D,6.0,7.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3
R2,DB,R2,,,3
RD,DB,RD,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S,T1a,,
R2,S,T2a,,
R1,S,T1b,,
R2,S,T2b,,
RD,S,TD,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1a,10:00:00,10:00:00,O,0,0,0
T1a,11:50:00,11:50:00,A,1,0,0
T2a,12:05:00,12:05:00,B,0,0,0
T2a,12:30:00,12:30:00,D,1,0,0
T1b,11:00:00,11:00:00,O,0,0,0
T1b,12:50:00,12:50:00,A,1,0,0
T2b,13:05:00,13:05:00,B,0,0,0
T2b,13:30:00,13:30:00,D,1,0,0
TD,10:10:00,10:10:00,O,0,0,0
TD,13:00:00,13:00:00,D,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240618,1
S,20240619,1
S,20240620,1

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time
A,B,2,300
B,A,2,300
)"sv;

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
std::vector<tuple_t> run_gpu_raptor(fixture const& f,
                                    routing::query q,
                                    direction const dir) {
  auto ss = routing::search_state{};
  auto gtt = routing::gpu::gpu_timetable{f.tt_};
  auto as = routing::gpu::gpu_raptor_state{gtt};
  return tuples(
      *(routing::raptor_search(f.tt_, nullptr, ss, as, std::move(q), dir)
            .journeys_));
}
#endif

template <typename Criteria>
void expect_tts_consistent(fixture const& f,
                           routing::query const& q,
                           direction const dir,
                           bool const as_default,
                           std::string const& tag) {
  auto const r = bmrapp<Criteria>(f, q, dir);
  ASSERT_FALSE(r.js_.empty()) << tag;

  // the restricted set over the window the search settled
  auto settled = q;
  settled.start_time_ = r.scanned_;
  settled.min_connection_count_ = 0U;
  EXPECT_EQ(restricted_reference<Criteria>(f, settled, dir), r.js_) << tag;

  // plain raptor: J_A, each of its journeys is its own A(J)
  auto const plain = reference<routing::raptor_state>(f, settled, dir).js_;
  expect_subset(r.js_, plain, tag.c_str());
  auto by_default = settled;
  by_default.transfer_time_settings_ = {};
  EXPECT_EQ(as_default,
            plain == reference<routing::raptor_state>(f, by_default, dir).js_)
      << tag << ": the setting does not do what the fixture expects";

#if defined(NIGIRI_CUDA)
  auto const g = bmrapp_gpu<Criteria>(f, q, dir);
  EXPECT_EQ(r.js_, g.js_) << tag << ", gpu";
  EXPECT_EQ(plain, run_gpu_raptor(f, settled, dir)) << tag << ", gpu raptor";
#endif
}

}  // namespace

TEST(bmrap, adjusted_transfer_times) {
  auto const f = fixture{};
  auto const walk = fixture{kWalkGTFS};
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
namespace {

constexpr auto const kGuideGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,DB,https://db.de,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
O,O,0.0,0.0,,
A,A,1.0,0.0,,
B,B,2.0,0.0,,
D,D,3.0,0.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
W,DB,W,,,3
X,DB,X,,,3
Y,DB,Y,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
W,S,W1,,
X,S,X1,,
Y,S,Y1,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
W1,09:00:00,09:00:00,A,0,0,0
W1,10:55:00,10:55:00,D,1,0,0
X1,10:00:00,10:00:00,A,0,0,0
X1,10:05:00,10:05:00,B,1,0,0
X1,11:00:00,11:00:00,D,2,0,0
Y1,09:40:00,09:40:00,O,0,0,0
Y1,09:50:00,09:50:00,A,1,0,0

# calendar_dates.txt
service_id,date,exception_type
S,20240619,1
)"sv;

}  // namespace

TEST(bmrap, mc_pong_keeps_only_targets) {
  auto const f = fixture{kGuideGTFS};
  auto const loc = [&](char const* id) {
    return f.tt_.locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  };
  auto q = f.make_query();
  q.start_time_ = interval<unixtime_t>{at(6h, 40min), at(7h, 51min)};
  q.start_match_mode_ = routing::location_match_mode::kIntermodal;
  q.start_ = {{f.o_, 0_minutes, 0U},
              {loc("A"), 10_minutes, 0U},
              {loc("B"), 10_minutes, 0U}};
  EXPECT_EQ(
      restricted_reference<routing::non_transit_criteria>(f, q,
                                                          direction::kForward),
      bmrapp<routing::non_transit_criteria>(f, q, direction::kForward).js_);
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
#if defined(NIGIRI_CUDA)
    auto const gtt = routing::gpu::gpu_timetable{tt};
    auto gs = routing::gpu::gpu_raptor_state{
        gtt, routing::gpu::gpu_mcraptor_limits{}};
    EXPECT_TRUE(no_walk(*routing::bmrap_search<routing::non_transit_criteria>(
                             tt, nullptr, ss, gs, q, direction::kForward)
                             .journeys_))
        << "gpu";
#endif
    test::raptor_search(tt, nullptr, q, direction::kForward);  // the checks
  }
}
