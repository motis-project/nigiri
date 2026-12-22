#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/raptor/bmrap_slack.h"
#include "nigiri/types.h"

namespace nigiri::routing {

struct triple {
  bool operator==(triple const&) const = default;

  unixtime_t dep_, arr_;
  std::uint8_t trips_;
};

inline triple triple_of(journey const& j) {
  return {j.start_time_, j.dest_time_, j.trips()};
}

// The anchors of a multicriteria result set: its bi-criteria front
inline std::vector<triple> anchors_of(pareto_set<journey> const& res) {
  auto anchors = std::vector<triple>{};
  for (auto const& j : res) {
    if (utl::none_of(res, [&](journey const& o) {
          return o.dominates_without_mc_criteria(j) &&
                 !j.dominates_without_mc_criteria(o);
        })) {
      anchors.push_back(triple_of(j));
    }
  }
  return anchors;
}

// Latest arrival of a journey J with anchor A(J) = a
inline unixtime_t slacked_arr(triple const& a) {
  auto const signed_travel = (a.arr_ - a.dep_).count();
  auto const sign = signed_travel < 0 ? -1 /* bwd search */ : 1;
  auto const slacked = std::llround(
      slacked_travel(static_cast<double>(std::abs(signed_travel))));
  return a.dep_ + i32_minutes{static_cast<std::int32_t>(sign * slacked)};
}

// The earliest arriving anchor with:
//   * less transfers   a.trips <= trips
//   * later departure    a.dep >= dep
// using #transfers as tiebreaker
template <direction SearchDir>
triple const* anchor_of(std::vector<triple> const& anchors,
                        unixtime_t const dep,
                        unsigned const trips) {
  triple const* best = nullptr;
  for (auto const& a : anchors) {
    if (is_better<SearchDir>(a.dep_, dep) || a.trips_ > trips) {
      continue;
    }
    if (best == nullptr || is_better<SearchDir>(a.arr_, best->arr_) ||
        (a.arr_ == best->arr_ && a.trips_ < best->trips_)) {
      best = &a;
    }
  }
  return best;
}

// J is not part of the restricted Pareto set: There's no anchor A(J) for which
// arrival time and transfers of J are within the slack.
template <direction SearchDir>
bool outside_restriction(std::vector<triple> const& anchors, triple const& j) {
  if (utl::find(anchors, j) != end(anchors)) {
    return false;
  }

  auto j_anchor_by_trips =
      std::array<std::optional<triple const*>, kMaxTransfers + 2U>{};
  auto const anchor_of_trips = [&](unsigned const trips) {
    auto& x = j_anchor_by_trips.at(trips);
    if (!x.has_value()) {
      x = anchor_of<SearchDir>(anchors, j.dep_, trips);
    }
    return *x;
  };

  auto const* const a = anchor_of_trips(j.trips_);
  return a == nullptr || utl::none_of(anchors, [&](triple const& o) {
           auto const is_o_in_anchors_of_j =
               anchor_of_trips(o.trips_) == &o &&
               !is_better<SearchDir>(a->arr_, o.arr_);

           auto const is_part_of_restricted_pareto_set =
               j.trips_ <=
                   slacked_k(o.trips_, std::uint8_t{kMaxTransfers + 1U}) &&
               !is_better<SearchDir>(slacked_arr(o), j.arr_);

           return is_o_in_anchors_of_j && is_part_of_restricted_pareto_set;
         });
}

struct bound_run {
  bool operator==(bound_run const&) const = default;

  unixtime_t slacked_arr_;  // the run starts there (slacked_arr())
  std::uint8_t max_k_;  // at most that many trips
};

// Runs: one per anchor a for all J with a = A(J) arriving latest by
// slacked_arr(a) with at most slacked_k(a) transfers BUT fewer than the
// previous anchor (p), otherwise A(J) = p => J is already covered by it
template <direction SearchDir>
std::vector<bound_run> get_bound_runs(std::vector<triple> anchors,
                                      std::uint8_t const max_k) {
  std::ranges::sort(anchors, std::greater{}, &triple::trips_);
  auto runs = std::vector<bound_run>{};
  auto cap = max_k;
  for (auto const& a : anchors) {
    auto const run = bound_run{slacked_arr(a), slacked_k(a.trips_, cap)};
    if (runs.empty() ||
        is_better<SearchDir>(runs.back().slacked_arr_, run.slacked_arr_)) {
      runs.push_back(run);
    }
    cap = static_cast<std::uint8_t>(a.trips_ - 1U);
  }
  return runs;
}

}  // namespace nigiri::routing
