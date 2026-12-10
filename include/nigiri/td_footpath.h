#pragma once

#include <map>
#include <span>
#include <vector>

#include "cista/reflection/comparable.h"

#include "utl/cflow.h"
#include "utl/equal_ranges_linear.h"
#include "utl/pairwise.h"

#include "nigiri/constants.h"
#include "nigiri/footpath.h"
#include "nigiri/routing/limits.h"
#include "nigiri/types.h"

namespace nigiri {

struct timetable;

constexpr auto const kNull = unixtime_t{0_minutes};
constexpr auto const kTdFootpathBan = duration_t::max();

struct td_footpath {
  CISTA_FRIEND_COMPARABLE(td_footpath)
  location_idx_t target_;
  unixtime_t valid_from_;
  duration_t duration_;
};

// The usable entries from t on as (duration incl. waiting, entry), each walking
// less than the ones before: the Pareto options over time and walk (the first
// is the fastest). fn returns false to stop.
template <direction SearchDir, typename Collection, typename Fn>
void for_each_td_duration(Collection const& c, unixtime_t const t, Fn&& fn) {
  using namespace std::chrono_literals;

  auto walk = kTdFootpathBan;  // skips banned entries, too
  if constexpr (SearchDir == direction::kForward) {
    for (auto i = cbegin(c); i != cend(c); ++i) {
      if (i->duration_ >= walk || (i->valid_from_ < t && (i + 1) != cend(c) &&
                                   (i + 1)->valid_from_ <= t)) {
        continue;
      }

      if (i->valid_from_ - t > routing::kMaxTravelTime) {
        break;
      }

      walk = i->duration_;
      if (!fn(std::max(i->valid_from_, t) + i->duration_ - t, *i)) {
        return;
      }
    }

  } else /* (SearchDir == direction::kBackward) */ {
    for (auto i = crbegin(c); i != crend(c); ++i) {
      if (i->duration_ >= walk || i->valid_from_ + i->duration_ > t) {
        continue;
      }

      auto const latest_arr =
          i == crbegin(c)
              ? t
              : std::min(
                    t, unixtime_t{(i - 1)->valid_from_ - 1min + i->duration_});

      if (t - latest_arr > routing::kMaxTravelTime) {
        break;
      }

      walk = i->duration_;
      if (!fn(t - (latest_arr - i->duration_), *i)) {
        return;
      }
    }
  }
}

// the fastest of for_each_td_duration()
template <direction SearchDir, typename Collection>
std::optional<std::pair<duration_t, typename Collection::value_type>>
get_td_duration(Collection const& c, unixtime_t const t) {
  auto first =
      std::optional<std::pair<duration_t, typename Collection::value_type>>{};
  for_each_td_duration<SearchDir>(
      c, t, [&](duration_t const d, typename Collection::value_type const& e) {
        first = std::pair{d, e};
        return false;
      });
  return first;
}

template <typename Collection>
std::optional<std::pair<duration_t, typename Collection::value_type>>
get_td_duration(direction const search_dir,
                Collection const& c,
                unixtime_t const t) {
  return search_dir == direction::kForward
             ? get_td_duration<direction::kForward>(c, t)
             : get_td_duration<direction::kBackward>(c, t);
}

// Callback: target, duration and walking time. The duration includes waiting
// for the footpath to become usable and is not limited to
// footpath::kMax, the walking time doesn't include waiting.
template <direction SearchDir, typename Collection, typename Fn>
void for_each_footpath(Collection const& c, unixtime_t const t, Fn&& f) {
  utl::equal_ranges_linear(
      begin(c), end(c),
      [](td_footpath const& a, td_footpath const& b) {
        return a.target_ == b.target_;
      },
      [&](auto&& from, auto&& to) {
        auto const fp = get_td_duration<SearchDir>(std::span{from, to}, t);
        if (fp.has_value()) {
          f(from->target_, fp->first, fp->second.duration_);
        }
      });
}

// for_each_footpath() with every Pareto option per target (time vs. walk, see
// for_each_td_duration()): for searches that count the walk
template <direction SearchDir, typename Collection, typename Fn>
void for_each_footpath_option(Collection const& c, unixtime_t const t, Fn&& f) {
  utl::equal_ranges_linear(
      begin(c), end(c),
      [](td_footpath const& a, td_footpath const& b) {
        return a.target_ == b.target_;
      },
      [&](auto&& from, auto&& to) {
        for_each_td_duration<SearchDir>(
            std::span{from, to}, t,
            [&](duration_t const d, td_footpath const& fp) {
              f(from->target_, d, fp.duration_);
              return true;
            });
      });
}

template <typename Collection, typename Fn>
void for_each_footpath(direction const search_dir,
                       Collection const& c,
                       unixtime_t const t,
                       Fn&& f) {
  search_dir == direction::kForward
      ? for_each_footpath<direction::kForward>(c, t, std::forward<Fn>(f))
      : for_each_footpath<direction::kBackward>(c, t, std::forward<Fn>(f));
}

void expand_td_footpaths_to_virts(
    timetable const&, std::map<location_idx_t, std::vector<td_footpath>>&);

}  // namespace nigiri