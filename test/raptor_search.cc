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

#include "utl/erase_if.h"
#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"
#include "utl/visit.h"

#include "nigiri/common/parse_time.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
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
};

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
  EXPECT_EQ(0U, d.mismatches_)
      << config << ": " << fmt::format("{}", fmt::join(d.problems_, "; "));
}

void expect_valid(timetable const& tt,
                  rt_timetable const* rtt,
                  routing::query const& q,
                  direction const search_dir,
                  range_result const& r,
                  mc_crits const c,
                  std::string_view const config) {
  expect_no_problems(routing::legs_problems(tt, rtt, q, r.journeys_, c),
                     config);
  expect_no_problems(
      routing::window_problems(q, search_dir, r.journeys_, r.interval_, config),
      config);
}

void expect_same(range_result const& a,
                 range_result const& b,
                 direction const search_dir,
                 bool const with_legs,
                 std::string_view const a_label,
                 std::string_view const b_label) {
  expect_no_problems(
      routing::same_problems(a.journeys_, b.journeys_, search_dir, std::nullopt,
                             with_legs, a_label, b_label),
      fmt::format("{} vs {}", a_label, b_label));
  EXPECT_EQ(a.interval_, b.interval_) << a_label << " vs " << b_label;
}

template <typename Criteria>
void expect_found_backward(timetable const& tt,
                           rt_timetable const* rtt,
                           routing::query const& q,
                           direction const search_dir,
                           pareto_set<routing::journey> const& js,
                           std::string_view const config) {
  expect_no_problems(routing::backward_problems(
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
void expect_inward(timetable const& tt,
                   rt_timetable const* rtt,
                   routing::query const& q,
                   direction const search_dir,
                   range_result const& r,
                   mc_crits const c,
                   Search&& search,
                   std::string_view const config) {
  if (!std::holds_alternative<interval<unixtime_t>>(q.start_time_)) {
    return;
  }
  auto const iq = routing::inward_query(q, r.interval_, search_dir);
  auto const inward = search(iq);
  expect_valid(tt, rtt, iq, search_dir, inward, c,
               fmt::format("{} inward", config));
  expect_no_problems(
      routing::same_problems(r.journeys_, inward.journeys_, search_dir,
                             r.interval_.intersect(inward.interval_), false,
                             config, "inward"),
      fmt::format("{} inward", config));
}

template <typename Criteria>
void expect_ontrip(timetable const& tt,
                   rt_timetable const* rtt,
                   routing::query const& q,
                   direction const search_dir,
                   pareto_set<routing::journey> const& js,
                   std::string_view const config) {
  expect_no_problems(routing::ontrip_problems(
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
  auto keep_q = q;
  keep_q.keep_last_ontrip_ = true;
  auto mc =
      run_search<routing::raptor_state, Criteria>(tt, rtt, keep_q, search_dir);
  for (auto k = 0U; k != bits; ++k) {
    if ((k & bits) == k) {
      expect_no_problems(
          routing::front_problems(
              tt, q, search_dir, fronts[k].journeys_, mc.journeys_, crits_of(k),
              false, q.min_connection_count_, "subset", "mcraptor"),
          fmt::format("{} vs subset {}", config, k));
    }
  }
  fronts[bits] = mc;
  utl::erase_if(mc.journeys_,
                [](routing::journey const& j) { return !j.is_reconstructed_; });
  expect_valid(tt, rtt, q, search_dir, mc, crits_of(bits), config);

  expect_ontrip<Criteria>(tt, rtt, q, search_dir, mc.journeys_,
                          fmt::format("mcraptor ({})", config));
  expect_inward(
      tt, rtt, q, search_dir, mc, crits_of(bits),
      [&](routing::query const& iq) {
        return run_search<routing::raptor_state, Criteria>(tt, rtt, iq,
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
  return {*r.journeys_, r.interval_};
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
  expect_valid(tt, rtt, q, search_dir, bm, crits,
               fmt::format("bmrap {}", config));
  expect_no_problems(
      routing::bmrapp_problems(tt, q, search_dir, bm.journeys_, bm.interval_,
                               bicrit.journeys_, bicrit.interval_,
                               q.min_connection_count_, "bmrap", "raptor"),
      config);
  expect_no_problems(routing::restricted_problems(
                         bm.journeys_, bm.interval_, mc.journeys_, mc.interval_,
                         search_dir, crits, "bmrap", "mcraptor"),
                     config);
  expect_inward(
      tt, rtt, q, search_dir, bm, crits,
      [&](routing::query const& iq) {
        return run_bmrap<Criteria, routing::raptor_state>(tt, rtt, iq,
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
  expect_valid(tt, rtt, q, search_dir, raptor, {}, "raptor");
  expect_inward(
      tt, rtt, q, search_dir, raptor, {},
      [&](routing::query const& iq) {
        return run_search<routing::raptor_state>(tt, rtt, iq, search_dir);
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
    expect_valid(tt, rtt, q, search_dir, gpu_results, {}, "gpu raptor");
    expect_same(raptor, gpu_results, search_dir, true, "raptor", "gpu raptor");

    if (mc) {
      auto const gpu_plain =
          run_search<routing::gpu::gpu_raptor_state, routing::mc_criteria<>>(
              tt, rtt, q, search_dir, *gpu_tt,
              routing::gpu::gpu_mcraptor_limits{});
      expect_same(raptor, gpu_plain, search_dir, false, "raptor",
                  "gpu mcraptor");
      expect_valid(tt, rtt, q, search_dir, gpu_plain, {}, "gpu mcraptor");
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
      expect_same(range_result{*as_found.journeys_, as_found.interval_},
                  mc_plain, search_dir, true, "raptor as found", "mcraptor");
    } else {
      expect_same(raptor, mc_plain, search_dir, false, "raptor", "mcraptor");
    }
    expect_valid(tt, rtt, q, search_dir, mc_plain, {}, "mcraptor");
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
            expect_no_problems(routing::restricted_problems(
                                   bms[k].journeys_, bms[k].interval_,
                                   cpu.journeys_, cpu.interval_, search_dir,
                                   crits_of(k), "bmrap", "mcraptor"),
                               fmt::format("{} vs bmrap subset {}", name, k));
          }
        }
        expect_no_problems(routing::bmrapp_problems(
                               tt, q, search_dir, bm.journeys_, bm.interval_,
                               bm_plain.journeys_, bm_plain.interval_,
                               q.min_connection_count_, "bmrap", "bmrap plain"),
                           fmt::format("{} vs bmrap plain", name));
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
            expect_same(cpu, gpu, search_dir, false,
                        fmt::format("mcraptor {}", name),
                        fmt::format("gpu mcraptor {}", name));
            expect_valid(tt, rtt, q, search_dir, gpu, c,
                         fmt::format("gpu {}", name));
          }
          auto const gpu_bm =
              run_bmrap<Criteria, routing::gpu::gpu_raptor_state>(
                  tt, rtt, q, search_dir, *gpu_tt,
                  routing::gpu::gpu_mcraptor_limits{.guide_labels_ = 1U
                                                                     << 16U});
          expect_same(bm, gpu_bm, search_dir, false,
                      fmt::format("bmrap {}", name),
                      fmt::format("gpu bmrap {}", name));
          expect_valid(tt, rtt, q, search_dir, gpu_bm, c,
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
  expect_valid(tt, rtt, q, search_dir, results, {}, "pong");

#if defined(NIGIRI_CUDA)
  if (auto const gpu_tt = make_gpu_tt(tt, rtt, q); gpu_tt.has_value()) {
    auto gpu_search_state = routing::search_state{};
    auto gpu_state = routing::gpu::gpu_raptor_state{*gpu_tt};
    auto const g = routing::pong_search(tt, rtt, gpu_search_state, gpu_state, q,
                                        search_dir);
    auto const gpu_results = range_result{*g.journeys_, g.interval_};
    expect_valid(tt, rtt, q, search_dir, gpu_results, {}, "gpu pong");
    expect_same(results, gpu_results, search_dir, true, "pong", "gpu pong");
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
  auto results = search_range(tt, rtt, q, search_dir, mc_same_legs).journeys_;
  if (std::holds_alternative<interval<unixtime_t>>(q.start_time_) &&
      q.is_aligned(search_dir)) {
    auto const pong = pong_range(tt, rtt, q, search_dir);
    expect_inward(
        tt, rtt, q, search_dir, pong, {},
        [&](routing::query const& iq) {
          return run_search<routing::raptor_state>(tt, rtt, iq, search_dir);
        },
        "pong");
    auto const iv = std::get<interval<unixtime_t>>(q.start_time_);
    if (routing::mcraptor_supported(q, rtt)) {
      expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                    pong.journeys_, "pong");
    }
    expect_no_problems(
        routing::same_problems(results, pong.journeys_, search_dir, iv, true,
                               "raptor", "pong"),
        "pong vs raptor");
    expect_no_problems(routing::front_problems(
                           tt, q, search_dir, results, pong.journeys_, {}, true,
                           q.min_connection_count_, "raptor", "pong"),
                       "pong vs raptor");
  }
  return results;
}

}  // namespace nigiri::test
