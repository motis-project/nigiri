#if defined(NIGIRI_CUDA)

#include "gtest/gtest.h"

#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "fmt/format.h"

#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/timetable.h"

using namespace date;
using namespace nigiri;
using namespace std::chrono_literals;
using routing::gpu::gpu_limits;

namespace {

// Route R boards at S0 .. S<B-1> and ends at D. per_stop[b] labels reach S<b>
// in round 1, pareto over (arrival, non_transit): label g walks 5 * (N - g)
// min (N - g non_transit units) to its own access stop A<g>, whose trip Q<g>
// drops it at S<b> 5 min before R's trip g departs there. Each label catches a
// different trip of R, so all N = sum(per_stop) journeys to D stay
// pareto-optimal and R's route bag holds N entries. R's trips run from 01:10
// every 10 min, all before midnight (N <= 127, the most non_transit units):
// one route R with N trips.
loader::mem_dir make_files(std::vector<unsigned> const& per_stop) {
  auto const n = std::accumulate(begin(per_stop), end(per_stop), 0U);
  auto const n_board = static_cast<unsigned>(per_stop.size());
  auto const hhmm = [](unsigned const min) {
    return fmt::format("{:02}:{:02}:00", min / 60U, min % 60U);
  };
  // R's trip g at S<b>
  auto const dep = [](unsigned const g, unsigned const b) {
    return 1U * 60U + 10U + 10U * g + 2U * b;
  };

  auto stops = std::string{};
  auto routes = std::string{"R,DB,R,,,2\n"};
  auto trips = std::string{};
  auto stop_times = std::string{};
  auto lat = 0U;
  auto const add_stop = [&](std::string const& id) {
    stops += fmt::format("{},{},,{}.0,1.0,,\n", id, id, lat++);
  };
  for (auto b = 0U; b != n_board; ++b) {
    add_stop(fmt::format("S{}", b));
  }
  add_stop("D");
  for (auto g = 0U, b = 0U, in_b = 0U; g != n; ++g, ++in_b) {
    while (in_b == per_stop[b]) {
      ++b;
      in_b = 0U;
    }
    add_stop(fmt::format("A{}", g));
    routes += fmt::format("Q{},DB,Q{},,,2\n", g, g);
    trips += fmt::format("Q{},MON,QT{},,\n", g, g);
    stop_times += fmt::format("QT{},{},{},A{},1,0,0\n", g,
                              hhmm(dep(g, b) - 10U), hhmm(dep(g, b) - 10U), g);
    stop_times += fmt::format("QT{},{},{},S{},2,0,0\n", g, hhmm(dep(g, b) - 5U),
                              hhmm(dep(g, b) - 5U), b);

    trips += fmt::format("R,MON,RT{},,\n", g);
    for (auto s = 0U; s != n_board; ++s) {
      stop_times += fmt::format("RT{},{},{},S{},{},0,0\n", g, hhmm(dep(g, s)),
                                hhmm(dep(g, s)), s, s + 1U);
    }
    auto const arr = dep(g, n_board) + 30U;
    stop_times += fmt::format("RT{},{},{},D,{},0,0\n", g, hhmm(arr), hhmm(arr),
                              n_board + 1U);
  }

  return loader::mem_dir::read(fmt::format(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Etc/UTC

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
{}
# calendar_dates.txt
service_id,date,exception_type
MON,20240617,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
{}
# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
{}
# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
{})",
                                           stops, routes, trips, stop_times));
}

struct fixture {
  explicit fixture(std::vector<unsigned> const& per_stop)
      : n_{std::accumulate(begin(per_stop), end(per_stop), 0U)},
        tt_{loader::load(make_files(per_stop),
                         {2024_y / June / 16, 2024_y / June / 19})} {}

  // from the first m access stops: m pareto journeys
  // The search starts 5 * (N + 1) min before 01:00 (on June 16 from N = 12):
  // label g reaches A<g> at 00:55 - 5 * g, before Q<g> departs (01:00 + 10 * g
  // at the earliest).
  routing::query query(unsigned const m) const {
    auto starts = std::vector<routing::offset>{};
    for (auto g = 0U; g != m; ++g) {
      starts.emplace_back(
          tt_.find(location_id{fmt::format("A{}", g), source_idx_t{0}}).value(),
          duration_t{5U * (n_ - g)}, 0U);
    }
    return {
        .start_time_ = unixtime_t{sys_days{2024_y / June / 17} + 1h -
                                  duration_t{5U * (n_ + 1U)}},
        .start_match_mode_ = routing::location_match_mode::kIntermodal,
        .dest_match_mode_ = routing::location_match_mode::kIntermodal,
        .start_ = starts,
        .destination_ = {
            {tt_.find(location_id{"D", source_idx_t{0}}).value(), 0min, 0U}}};
  }

  unsigned n_;
  timetable tt_;
};

template <typename State>
auto run(timetable const& tt, routing::query const& q, State& state) {
  auto ss = routing::search_state{};
  auto v = utl::to_vec(*routing::raptor_search<routing::non_transit_criteria>(
                            tt, nullptr, ss, state, q, direction::kForward)
                            .journeys_,
                       [](routing::journey const& j) { return j.criteria(); });
  utl::sort(v);
  return v;
}

auto run_cpu(timetable const& tt, routing::query const& q) {
  auto state = routing::raptor_state{};
  return run(tt, q, state);
}

using gpu_state = routing::gpu::gpu_raptor_state;

}  // namespace

// The device route scan holds a route's boardings in fixed-size route bags:
// kSmallRouteBagSize = 2 entries per lane (and boardings stored per et task
// slot), larger ones go to the pairwise scan. No step may lose a journey.
TEST(gpu_mcraptor, route_bag_sizes_match_cpu) {
  struct bag_case {
    std::vector<unsigned> per_stop_;
    char const* what_;
  };
  for (auto const& c : std::vector<bag_case>{
           {{2U}, "route bag over K = 1: rescanned with K = 2"},
           {{3U}, "over 2 boardings at a stop: the pairwise scan"},
           {{2U, 2U},
            "the boardings per stop fit, the route bag (4) does not: the "
            "pairwise scan"},
           {{13U}, "13 boardings at a stop: the pairwise scan"},
           {{7U, 7U}, "the route bag (14): the pairwise scan"}}) {
    auto const f = fixture{c.per_stop_};
    auto const q = f.query(f.n_);
    auto const cpu = run_cpu(f.tt_, q);
    ASSERT_EQ(f.n_, cpu.size()) << c.what_ << ": every trip of R is pareto";

    auto const expect_same = [&](gpu_limits const& limits, char const* what) {
      auto const gtt = routing::gpu::gpu_timetable{f.tt_, 0, limits};
      auto state = gpu_state{gtt, true};
      EXPECT_EQ(cpu, run(f.tt_, q, state)) << c.what_ << what;
    };
    expect_same({}, "");
    // a single et task slot: no other boardable stop has stored boardings
    expect_same({.mc_et_tasks_ = 1U}, ", one task slot");
    // room for a single stored boarding: the other stops become lookups
    expect_same({.mc_boardings_ = 1U}, ", one boarding");
  }
}

// A capacity that would make the search lossy fails it (naming the capacity)
// rather than returning fewer journeys, and leaves the state usable: a search
// that fits on the same state still matches the CPU.
TEST(gpu_mcraptor, capacity_overflows_throw) {
  struct capacity_case {
    std::vector<unsigned> per_stop_;
    gpu_limits limits_;
    std::string_view flag_;  // in the message
    unsigned fits_;  // access stops of a search within the capacity
    char const* what_;
  };
  for (auto const& c : std::vector<capacity_case>{
           {{9U},
            {.mc_bag_pool_blocks_ = 0U},
            "bag=true",
            2U,
            "9 labels at S, 8 inline slots, no pool blocks"},
           {{4U},
            {.mc_breadcrumbs_ = 8U},
            "arena=true",
            1U,
            "3 breadcrumbs per journey (2 rides + egress), arena of 8"},
           {{97U},
            {},
            "route_bag=true",
            4U,
            "97 boardings at S, the pairwise scan holds 96 per stop"}}) {
    auto const f = fixture{c.per_stop_};
    ASSERT_EQ(f.n_, run_cpu(f.tt_, f.query(f.n_)).size()) << c.what_;

    auto const gtt = routing::gpu::gpu_timetable{f.tt_, 0, c.limits_};
    auto state = gpu_state{gtt, true};
    try {
      run(f.tt_, f.query(f.n_), state);
      ADD_FAILURE() << c.what_ << ": no capacity overflow";
    } catch (std::exception const& e) {
      EXPECT_NE(std::string_view{e.what()}.find(c.flag_),
                std::string_view::npos)
          << c.what_ << ": " << e.what();
    }

    auto const fits = f.query(c.fits_);
    auto const cpu = run_cpu(f.tt_, fits);
    ASSERT_EQ(c.fits_, cpu.size()) << c.what_;
    EXPECT_EQ(cpu, run(f.tt_, fits, state)) << c.what_ << ", after overflow";
  }
}

TEST(gpu_raptor, no_rt_capacity) {
  auto const f = fixture{{4U}};
  auto const q = f.query(f.n_);
  auto const gtt = routing::gpu::gpu_timetable{
      f.tt_, 0, {.rt_locations_ = 0U, .rt_transports_ = 0U}};
  auto state = gpu_state{gtt, true};
  EXPECT_EQ(run_cpu(f.tt_, q), run(f.tt_, q, state));
}

#endif
