#pragma once

// The restricted Pareto set of BM-RAPTOR (bmrap_profile.cc): anchors, their
// slacked k and deadline, and the restriction they define.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/raptor/bmrap_slack.h"
#include "nigiri/types.h"

namespace nigiri::routing {

template <direction Dir>
constexpr bool is_better(auto const a, auto const b) {
  return Dir == direction::kForward ? a < b : a > b;
}

struct triple {
  bool operator==(triple const&) const = default;

  // departs no earlier, arrives no later, with no more trips
  template <direction SearchDir>
  bool dominates(triple const& o) const {
    return !is_better<SearchDir>(dep_, o.dep_) &&
           !is_better<SearchDir>(o.arr_, arr_) && trips_ <= o.trips_;
  }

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
  auto const relaxed =
      std::llround(relax_arr(static_cast<double>(std::abs(signed_travel))));
  return a.dep_ + i32_minutes{static_cast<std::int32_t>(sign * relaxed)};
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
  auto const* const a = anchor_of<SearchDir>(anchors, j.dep_, j.trips_);
  return a == nullptr || utl::none_of(anchors, [&](triple const& o) {
           auto const is_o_in_anchors_of_j =
               anchor_of<SearchDir>(anchors, j.dep_, o.trips_) == &o &&
               !is_better<SearchDir>(a->arr_, o.arr_);

           auto const is_part_of_restricted_pareto_set =
               j.trips_ <=
                   slacked_k(o.trips_, std::uint8_t{kMaxTransfers + 1U}) &&
               !is_better<SearchDir>(slacked_arr(o), j.arr_);

           return is_o_in_anchors_of_j && is_part_of_restricted_pareto_set;
         });
}

// tau_dep^<-(v, i): the paper's reverse search per anchor from its deadline,
// capped at its slacked k (compute_bounds() in bmrap_profile.cc): per anchor
// its deadline and slacked k, reduced to the front over both. The
// paper's cap: a journey with as many trips as an earlier-arriving anchor has
// that one (or a better one) as A(J). A journey departing after that anchor is
// found by a later step, which no longer has it - if the anchor departs at or
// after the step (horizon + 1): the pong can move one before it, and the next
// step starts after the step's first departure.
struct bound_run {
  bool operator==(bound_run const&) const = default;

  unixtime_t slacked_arr_;  // the run starts there (slacked_arr())
  std::uint8_t max_k_;  // at most that many trips
};

template <direction SearchDir>
std::vector<bound_run> get_bound_runs(std::vector<triple> const& anchors,
                                      unixtime_t const horizon,
                                      std::uint8_t const max_k) {
  auto runs = std::vector<bound_run>{};
  runs.reserve(anchors.size());
  for (auto const& a : anchors) {
    auto run_max_k = slacked_k(a.trips_, max_k);
    for (auto const& x : anchors) {
      if (x.trips_ > a.trips_ &&  //
          is_better<SearchDir>(x.arr_, a.arr_) &&  //
          is_better<SearchDir>(horizon, x.dep_)) {
        run_max_k =
            std::min(run_max_k, static_cast<std::uint8_t>(x.trips_ - 1U));
      }
    }
    runs.push_back({slacked_arr(a), run_max_k});
  }

  // most trips first: a run is redundant if a kept one is at least as loose
  utl::sort(runs, [](bound_run const& a, bound_run const& b) {
    return a.max_k_ != b.max_k_
               ? a.max_k_ > b.max_k_
               : is_better<SearchDir>(b.slacked_arr_, a.slacked_arr_);
  });
  auto reduced = std::vector<bound_run>{};
  for (auto const& x : runs) {
    if (reduced.empty() ||
        is_better<SearchDir>(reduced.back().slacked_arr_, x.slacked_arr_)) {
      reduced.push_back(x);
    }
  }
  return reduced;
}

}  // namespace nigiri::routing
