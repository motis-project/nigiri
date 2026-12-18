#include "./raptor_search.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "fmt/ranges.h"

#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"
#include "utl/visit.h"

#include "nigiri/common/parse_time.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/result_checks.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/rt_transfer_rules.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#endif

namespace nigiri::test {

std::string print_results(timetable const& tt,
                          rt_timetable const* rtt,
                          pareto_set<routing::journey> const& results) {
  std::stringstream ss;
  ss << "\n";
  for (auto const& x : results) {
    x.print(ss, tt, rtt);
    ss << "\n\n";
  }
  return ss.str();
}

namespace {

struct range_result {
  pareto_set<routing::journey> journeys_;
  interval<unixtime_t> interval_;
  pareto_set<routing::journey> last_ontrip_{};
  std::vector<routing::triple> anchors_{};
};

routing::result_view view(range_result const& r, std::string_view const label) {
  return {r.journeys_, r.last_ontrip_, r.anchors_, r.interval_, label};
}

template <typename State, typename Criteria = void, typename... StateArgs>
range_result run_search(timetable const& tt,
                        rt_timetable const* rtt,
                        routing::query const& q,
                        direction const search_dir,
                        StateArgs&&... state_args) {
  auto search_state = routing::search_state{};
  auto state = State{std::forward<StateArgs>(state_args)...};
  auto const r = routing::raptor_search<Criteria>(tt, rtt, search_state, state,
                                                  q, search_dir);
  return {*r.journeys_, r.interval_};
}

using routing::mc_crits;

void expect_no_problems(routing::check_result const& d,
                        std::string_view const config) {
  EXPECT_TRUE(d.problems_.empty())
      << config << ": " << fmt::format("{}", fmt::join(d.problems_, "; "));
}

void expect_valid(timetable const& tt,
                  rt_timetable const* rtt,
                  routing::query const& q,
                  range_result const& r,
                  mc_crits const c,
                  std::string_view const config) {
  expect_no_problems(routing::check_legs(tt, rtt, q, r.journeys_, c), config);
  expect_no_problems(routing::check_window(q, view(r, config)), config);
  expect_no_problems(routing::check_non_dominated(view(r, config), c), config);
}

void expect_same(timetable const& tt,
                 routing::query const& q,
                 direction const search_dir,
                 range_result const& a,
                 range_result const& b,
                 bool const with_legs,
                 std::string_view const a_label,
                 std::string_view const b_label) {
  auto const x = view(a, a_label);
  auto const y = view(b, b_label);
  auto const label = fmt::format("{} vs {}", a_label, b_label);
  expect_no_problems(
      routing::check_same_journeys({tt, q, search_dir}, x, y, with_legs),
      label);
  expect_no_problems(routing::check_same_interval(x, y), label);
}

template <typename Criteria>
void expect_found_backward(timetable const& tt,
                           rt_timetable const* rtt,
                           routing::query const& q,
                           direction const search_dir,
                           pareto_set<routing::journey> const& js,
                           std::string_view const config) {
  expect_no_problems(routing::check_backward(
                         tt, rtt, q, js,
                         [&](routing::query const& bq) {
                           return run_search<routing::raptor_state, Criteria>(
                                      tt, rtt, bq, flip(search_dir))
                               .journeys_;
                         },
                         config),
                     config);
}

template <typename Search>
void expect_repeat(timetable const& tt,
                   rt_timetable const* rtt,
                   routing::query const& q,
                   direction const search_dir,
                   range_result const& r,
                   mc_crits const c,
                   Search&& search,
                   std::string_view const config) {
  if (q.is_ontrip()) {
    return;
  }
  auto const rq = routing::repeat_query(q, r.interval_, search_dir);
  auto const repeat = search(rq);
  expect_valid(tt, rtt, rq, repeat, c, fmt::format("{} repeat", config));
  expect_same(tt, q, search_dir, r, repeat, false, config, "repeat");
}

template <typename Criteria>
void expect_ontrip(timetable const& tt,
                   rt_timetable const* rtt,
                   routing::query const& q,
                   direction const search_dir,
                   pareto_set<routing::journey> const& js,
                   std::string_view const config) {
  expect_no_problems(routing::check_ontrip(
                         tt, q, search_dir, js,
                         [&](routing::query const& range_q) {
                           return run_search<routing::raptor_state, Criteria>(
                                      tt, rtt, range_q, search_dir)
                               .journeys_;
                         },
                         config),
                     fmt::format("{} from a fixed time vs range", config));
}

mc_crits crits_of(unsigned const bits) {
  return {.non_transit_ = (bits & 1U) != 0U,
          .avoided_modes_ = (bits & 2U) != 0U,
          .mode_switches_ = (bits & 4U) != 0U};
}

// McRAPTOR criteria keep every raptor journey (or a variant of it)
template <typename Criteria>
range_result expect_superset(timetable const& tt,
                             rt_timetable const* rtt,
                             routing::query const& q,
                             direction const search_dir,
                             std::array<range_result, 8U>& fronts,
                             unsigned const bits,
                             std::string_view const config) {
  auto mc = run_search<routing::raptor_state, Criteria>(tt, rtt, q, search_dir);
  mc.last_ontrip_ = routing::last_ontrip(
      q, mc.interval_, search_dir, [&](routing::query const& oq) {
        return run_search<routing::raptor_state, Criteria>(tt, rtt, oq,
                                                           search_dir)
            .journeys_;
      });
  for (auto k = 0U; k != bits; ++k) {
    if ((k & bits) == k) {
      expect_no_problems(routing::check_same_front(
                             {tt, q, search_dir}, view(fronts[k], "subset"),
                             view(mc, "mcraptor"), crits_of(k)),
                         fmt::format("{} vs subset {}", config, k));
    }
  }
  fronts[bits] = mc;
  expect_valid(tt, rtt, q, mc, crits_of(bits), config);

  expect_ontrip<Criteria>(tt, rtt, q, search_dir, mc.journeys_,
                          fmt::format("mcraptor ({})", config));
  expect_repeat(
      tt, rtt, q, search_dir, mc, crits_of(bits),
      [&](routing::query const& rq) {
        return run_search<routing::raptor_state, Criteria>(tt, rtt, rq,
                                                           search_dir);
      },
      config);
  return mc;
}

template <typename Criteria, typename State, typename... StateArgs>
range_result run_bmrap(timetable const& tt,
                       rt_timetable const* rtt,
                       routing::query const& q,
                       direction const search_dir,
                       StateArgs&&... state_args) {
  auto search_state = routing::search_state{};
  auto state = State{std::forward<StateArgs>(state_args)...};
  auto const r = routing::bmrap_search<Criteria>(tt, rtt, search_state, state,
                                                 q, search_dir);
  return {*r.journeys_, r.interval_, {}, r.anchors_};
}

template <typename Criteria>
range_result expect_bmrap(timetable const& tt,
                          rt_timetable const* rtt,
                          routing::query const& q,
                          direction const search_dir,
                          range_result const& bicrit,
                          range_result const& mc,
                          mc_crits const crits,
                          std::string_view const config) {
  auto bm = run_bmrap<Criteria, routing::raptor_state>(tt, rtt, q, search_dir);
  bm.last_ontrip_ = routing::last_ontrip(
      q, bm.interval_, search_dir, [&](routing::query const& oq) {
        return run_bmrap<Criteria, routing::raptor_state>(tt, rtt, oq,
                                                          search_dir)
            .journeys_;
      });
  expect_valid(tt, rtt, q, bm, crits, fmt::format("bmrap {}", config));
  expect_no_problems(
      routing::check_same_front({tt, q, search_dir}, view(bm, "bmrap"),
                                view(bicrit, "raptor"), {}),
      config);
  expect_no_problems(
      routing::check_restricted_front({tt, q, search_dir}, view(bm, "bmrap"),
                                      view(mc, "mcraptor"), crits),
      config);
  expect_repeat(
      tt, rtt, q, search_dir, bm, crits,
      [&](routing::query const& rq) {
        return run_bmrap<Criteria, routing::raptor_state>(tt, rtt, rq,
                                                          search_dir);
      },
      fmt::format("bmrap {}", config));
  return bm;
}

#if defined(NIGIRI_CUDA)
std::optional<routing::gpu::gpu_timetable> make_gpu_tt(
    timetable const& tt, rt_timetable const* rtt, routing::query const& q) {
  // is_gpu_supported(q, rtt) needs the rtt upload below: its capacity by hand
  if (!routing::gpu::is_gpu_supported(q) ||
      (rtt != nullptr &&
       rtt->n_rt_locations() > routing::gpu::kRtLocationCapacity)) {
    return std::nullopt;
  }
  if (rtt != nullptr) {
    // Re-upload every call: tests mutate rtt between searches.
    const_cast<rt_timetable&>(*rtt).gpu_rtt_.ptr_ =
        routing::gpu::make_gpu_rtt(tt, *rtt);
  }
  return std::optional<routing::gpu::gpu_timetable>{std::in_place, tt};
}
#endif

}  // namespace

static range_result search_range(timetable const& tt,
                                 rt_timetable const* rtt,
                                 routing::query q,
                                 direction const search_dir,
                                 bool const mc_same_legs) {
  auto raptor = run_search<routing::raptor_state>(tt, rtt, q, search_dir);
  expect_valid(tt, rtt, q, raptor, {}, "raptor");
  expect_repeat(
      tt, rtt, q, search_dir, raptor, {},
      [&](routing::query const& rq) {
        return run_search<routing::raptor_state>(tt, rtt, rq, search_dir);
      },
      "raptor");
  expect_ontrip<void>(tt, rtt, q, search_dir, raptor.journeys_, "raptor");
  auto const mc = routing::mcraptor_supported(q, rtt);

#if defined(NIGIRI_CUDA)
  // no device check: a CUDA build without a device should fail
  auto gpu_tt = make_gpu_tt(tt, rtt, q);
  if (gpu_tt.has_value()) {
    auto const gpu_results = run_search<routing::gpu::gpu_raptor_state>(
        tt, rtt, q, search_dir, *gpu_tt);
    expect_valid(tt, rtt, q, gpu_results, {}, "gpu raptor");
    expect_same(tt, q, search_dir, raptor, gpu_results, true, "raptor",
                "gpu raptor");

    if (mc) {
      auto const gpu_plain =
          run_search<routing::gpu::gpu_raptor_state, routing::mc_criteria<>>(
              tt, rtt, q, search_dir, *gpu_tt,
              routing::gpu::gpu_mcraptor_limits{});
      expect_same(tt, q, search_dir, raptor, gpu_plain, false, "raptor",
                  "gpu mcraptor");
      expect_valid(tt, rtt, q, gpu_plain, {}, "gpu mcraptor");
    }
  }
#else
  [[maybe_unused]] static auto const warn_no_cuda_once = [&] {
    std::cerr << "\n[raptor_search] WARNING: built without NIGIRI_CUDA - the "
                 "GPU comparison checks are SKIPPED for this run.\n\n";
    return true;
  }();
#endif

  if (mc) {
    // without McRAPTOR criteria, mcraptor is raptor - down to the legs (as
    // found: mcraptor does not run optimize_footpaths)
    auto const mc_plain =
        run_search<routing::raptor_state, routing::mc_criteria<>>(tt, rtt, q,
                                                                  search_dir);
    if (mc_same_legs) {
      auto as_found_state = routing::raptor_state{};
      as_found_state.skip_optimize_footpaths_ = true;
      auto as_found_search_state = routing::search_state{};
      auto const as_found = routing::raptor_search(
          tt, rtt, as_found_search_state, as_found_state, q, search_dir);
      expect_same(tt, q, search_dir,
                  range_result{*as_found.journeys_, as_found.interval_},
                  mc_plain, true, "raptor as found", "mcraptor");
    } else {
      expect_same(tt, q, search_dir, raptor, mc_plain, false, "raptor",
                  "mcraptor");
    }
    expect_valid(tt, rtt, q, mc_plain, {}, "mcraptor");
    auto const bm_plain = expect_bmrap<routing::mc_criteria<>>(
        tt, rtt, q, search_dir, raptor, mc_plain, {}, "arrival only");
    expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                  raptor.journeys_, "raptor");
    expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                  bm_plain.journeys_, "bmrap");

    // every set of McRAPTOR criteria: the CPU, then the GPU on its values
    auto fronts = std::array<range_result, 8U>{raptor};
    auto bms = std::array<range_result, 8U>{bm_plain};
    for (auto i = 1U; i != 8U; ++i) {
      auto const c = crits_of(i);
      auto const name =
          fmt::format("non_transit={} avoided_modes={} mode_switches={}",
                      c.non_transit_, c.avoided_modes_, c.mode_switches_);
      routing::with_mc_criteria(c, [&]<typename Criteria>(Criteria) {
        [[maybe_unused]] auto const cpu =
            expect_superset<Criteria>(tt, rtt, q, search_dir, fronts, i, name);
        [[maybe_unused]] auto const bm = expect_bmrap<Criteria>(
            tt, rtt, q, search_dir, raptor, cpu, c, name);
        for (auto k = 0U; k != i; ++k) {
          if ((k & i) == k) {
            expect_no_problems(routing::check_restricted_front(
                                   {tt, q, search_dir}, view(bms[k], "bmrap"),
                                   view(cpu, "mcraptor"), crits_of(k)),
                               fmt::format("{} vs bmrap subset {}", name, k));
          }
        }
        bms[i] = bm;
        expect_found_backward<Criteria>(tt, rtt, q, search_dir, cpu.journeys_,
                                        name);
        expect_found_backward<Criteria>(tt, rtt, q, search_dir, bm.journeys_,
                                        fmt::format("bmrap {}", name));
#if defined(NIGIRI_CUDA)
        if (gpu_tt.has_value()) {
          // the plain one runs above
          if constexpr (!std::is_same_v<Criteria, routing::mc_criteria<>>) {
            // Compared on values, not legs: racing device inserts may pick
            // other trips of equal value.
            auto const gpu =
                run_search<routing::gpu::gpu_raptor_state, Criteria>(
                    tt, rtt, q, search_dir, *gpu_tt,
                    routing::gpu::gpu_mcraptor_limits{});
            expect_same(tt, q, search_dir, cpu, gpu, false,
                        fmt::format("mcraptor {}", name),
                        fmt::format("gpu mcraptor {}", name));
            expect_valid(tt, rtt, q, gpu, c, fmt::format("gpu {}", name));
          }
          auto const gpu_bm =
              run_bmrap<Criteria, routing::gpu::gpu_raptor_state>(
                  tt, rtt, q, search_dir, *gpu_tt,
                  routing::gpu::gpu_mcraptor_limits{.guide_labels_ = 1U
                                                                     << 16U});
          expect_same(tt, q, search_dir, bm, gpu_bm, false,
                      fmt::format("bmrap {}", name),
                      fmt::format("gpu bmrap {}", name));
          expect_valid(tt, rtt, q, gpu_bm, c,
                       fmt::format("gpu bmrap {}", name));
        }
#endif
      });
    }
  }

  return raptor;
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           std::string_view from,
                                           std::string_view to,
                                           routing::start_time_t time,
                                           direction const search_dir,
                                           routing::clasz_mask_t const mask,
                                           bool const require_bikes_allowed,
                                           bool const require_cars_allowed,
                                           bool const no_compulsory_reservation,
                                           profile_idx_t const profile) {
  auto const src = source_idx_t{0};
  auto q = routing::query{
      .start_time_ = time,
      .start_ = {{tt.locations_.location_id_to_idx_.at({from, src}), 0_minutes,
                  0U}},
      .destination_ = {{tt.locations_.location_id_to_idx_.at({to, src}),
                        0_minutes, 0U}},
      .prf_idx_ = profile,
      .allowed_claszes_ = mask,
      .required_filters_ =
          (require_bikes_allowed ? routing::kBikeSections : 0U) |
          (require_cars_allowed ? routing::kCarSections : 0U) |
          (no_compulsory_reservation ? routing::kNoCompulsoryReservationSections
                                     : 0U),
      .via_stops_ = {}};
  return raptor_search(tt, rtt, std::move(q), search_dir);
}

pareto_set<routing::journey> raptor_search(
    timetable const& tt,
    rt_timetable const* rtt,
    std::string_view from,
    std::string_view to,
    std::string_view time,
    direction const search_dir,
    routing::clasz_mask_t mask,
    bool const require_bikes_allowed,
    bool const require_cars_allowed,
    bool const no_compulsory_reservation) {
  return raptor_search(tt, rtt, from, to,
                       parse_time_tz(time, "%Y-%m-%d %H:%M %Z"), search_dir,
                       mask, require_bikes_allowed, require_cars_allowed,
                       no_compulsory_reservation, 0U);
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           routing::query&& q,
                                           std::string_view from,
                                           std::string_view to,
                                           std::string_view time,
                                           direction const search_dir) {
  auto const src = source_idx_t{0};
  if (!from.empty()) {
    q.start_ = {
        {tt.locations_.location_id_to_idx_.at({from, src}), 0_minutes, 0U}};
  }
  if (!to.empty()) {
    q.destination_ = {
        {tt.locations_.location_id_to_idx_.at({to, src}), 0_minutes, 0U}};
  }
  if (!time.empty()) {
    q.start_time_ = parse_time_tz(time, "%Y-%m-%d %H:%M %Z");
  }
  return raptor_search(tt, rtt, std::move(q), search_dir);
}

pareto_set<routing::journey> raptor_intermodal_search(
    timetable const& tt,
    rt_timetable const* rtt,
    std::vector<routing::offset> start,
    std::vector<routing::offset> destination,
    routing::start_time_t const interval,
    direction const search_dir,
    std::uint8_t const min_connection_count,
    bool const extend_interval_earlier,
    bool const extend_interval_later,
    bool const mc_same_legs) {
  auto q = routing::query{
      .start_time_ = interval,
      .start_match_mode_ = routing::location_match_mode::kIntermodal,
      .dest_match_mode_ = routing::location_match_mode::kIntermodal,
      .start_ = std::move(start),
      .destination_ = std::move(destination),
      .min_connection_count_ = min_connection_count,
      .extend_interval_earlier_ = extend_interval_earlier,
      .extend_interval_later_ = extend_interval_later,
      .prf_idx_ = 0,
      .via_stops_ = {}};
  return raptor_search(tt, rtt, std::move(q), search_dir, mc_same_legs);
}

static range_result pong_range(timetable const& tt,
                               rt_timetable const* rtt,
                               routing::query const& q,
                               direction const search_dir) {
  auto search_state = routing::search_state{};
  auto algo_state = routing::raptor_state{};
  auto const r =
      routing::pong_search(tt, rtt, search_state, algo_state, q, search_dir);
  auto results = range_result{*r.journeys_, r.interval_};
  results.last_ontrip_ = routing::last_ontrip(
      q, r.interval_, search_dir, [&](routing::query const& oq) {
        return run_search<routing::raptor_state>(tt, rtt, oq, search_dir)
            .journeys_;
      });
  expect_valid(tt, rtt, q, results, {}, "pong");

#if defined(NIGIRI_CUDA)
  if (auto const gpu_tt = make_gpu_tt(tt, rtt, q); gpu_tt.has_value()) {
    auto gpu_search_state = routing::search_state{};
    auto gpu_state = routing::gpu::gpu_raptor_state{*gpu_tt};
    auto const g = routing::pong_search(tt, rtt, gpu_search_state, gpu_state, q,
                                        search_dir);
    auto const gpu_results = range_result{*g.journeys_, g.interval_};
    expect_valid(tt, rtt, q, gpu_results, {}, "gpu pong");
    expect_same(tt, q, search_dir, results, gpu_results, true, "pong",
                "gpu pong");
  }
#endif

  return results;
}

pareto_set<routing::journey> search_pong(timetable const& tt,
                                         rt_timetable const* rtt,
                                         routing::query q,
                                         direction const search_dir) {
  return pong_range(tt, rtt, q, search_dir).journeys_;
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           routing::query q,
                                           direction const search_dir,
                                           bool const mc_same_legs) {
  auto const range = search_range(tt, rtt, q, search_dir, mc_same_legs);
  if (!q.is_ontrip() && q.is_aligned(search_dir)) {
    auto const pong = pong_range(tt, rtt, q, search_dir);
    expect_repeat(
        tt, rtt, q, search_dir, pong, {},
        [&](routing::query const& rq) {
          return run_search<routing::raptor_state>(tt, rtt, rq, search_dir);
        },
        "pong");
    if (routing::mcraptor_supported(q, rtt)) {
      expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                    pong.journeys_, "pong");
    }
    expect_no_problems(
        routing::check_same_journeys({tt, q, search_dir}, view(range, "raptor"),
                                     view(pong, "pong"), true),
        "pong vs raptor");
    expect_no_problems(
        routing::check_same_front({tt, q, search_dir}, view(range, "raptor"),
                                  view(pong, "pong"), {}),
        "pong vs raptor");
  }
  return range.journeys_;
}

}  // namespace nigiri::test
