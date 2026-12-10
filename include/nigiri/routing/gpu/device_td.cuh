#pragma once

#include "nigiri/constants.h"
#include "nigiri/routing/limits.h"
#include "nigiri/td_footpath.h"
#include "nigiri/types.h"

namespace nigiri::routing::gpu {

using td_dest_group_idx_t = cista::strong<std::uint32_t, struct td_dest_group_>;
using td_dest_offsets_t = vecvec<td_dest_group_idx_t, td_offset>;
struct d_td_result {
  duration_t duration_{kTdFootpathBan};
  std::uint32_t idx_{0U};  // winning entry index (for its transport mode)
  bool valid_{false};
};

// for_each_td_duration() (td_footpath.h) on [from, to): fn(duration incl.
// waiting, entry index) per Pareto option, returns false to stop
template <direction SearchDir, typename Collection, typename Fn>
__device__ void d_for_each_td_duration(Collection const& c,
                                       std::uint32_t const from,
                                       std::uint32_t const to,
                                       unixtime_t const t,
                                       Fn&& fn) {
  constexpr auto const kMaxWait = i32_minutes{routing::kMaxTravelTime.count()};
  auto walk = kTdFootpathBan.count();  // skips banned entries, too
  if constexpr (SearchDir == direction::kForward) {
    for (auto i = from; i != to; ++i) {
      auto const& e = c[i];
      if (e.duration_.count() >= walk ||
          (e.valid_from_ < t && (i + 1U) != to && c[i + 1U].valid_from_ <= t)) {
        continue;
      }
      if (e.valid_from_ - t > kMaxWait) {
        break;
      }
      walk = e.duration_.count();
      auto const start = e.valid_from_ < t ? t : e.valid_from_;
      auto const d = (start + e.duration_ - t).count();
      if (!fn(duration_t{static_cast<duration_t::rep>(d)}, i)) {
        return;
      }
    }
  } else {
    for (auto i = to; i != from; --i) {
      auto const& e = c[i - 1U];
      if (e.duration_.count() >= walk || e.valid_from_ + e.duration_ > t) {
        continue;
      }
      auto const next_end =
          i == to ? t : c[i].valid_from_ - i32_minutes{1} + e.duration_;
      auto const latest_arr = next_end < t ? next_end : t;
      if (t - latest_arr > kMaxWait) {
        break;
      }
      walk = e.duration_.count();
      auto const d = (t - (latest_arr - e.duration_)).count();
      if (!fn(duration_t{static_cast<duration_t::rep>(d)}, i - 1U)) {
        return;
      }
    }
  }
}

// the fastest of d_for_each_td_duration()
template <direction SearchDir, typename Collection>
__device__ d_td_result d_get_td_duration(Collection const& c,
                                         std::uint32_t const from,
                                         std::uint32_t const to,
                                         unixtime_t const t) {
  auto r = d_td_result{};
  d_for_each_td_duration<SearchDir>(
      c, from, to, t, [&](duration_t const d, std::uint32_t const idx) {
        r = {d, idx, true};
        return false;
      });
  return r;
}

template <direction SearchDir, typename Collection, typename Fn>
__device__ void d_for_each_td_footpath(Collection const& c,
                                       unixtime_t const t,
                                       Fn&& f) {
  auto const n = static_cast<std::uint32_t>(c.size());
  auto i = std::uint32_t{0U};
  while (i < n) {
    auto j = i + 1U;
    while (j < n && c[j].target_ == c[i].target_) {
      ++j;
    }
    auto const r = d_get_td_duration<SearchDir>(c, i, j, t);
    if (r.valid_) {
      f(c[i].target_, r.duration_, c[r.idx_].duration_);
    }
    i = j;
  }
}

// d_for_each_td_footpath() with every Pareto option per target (time vs. walk)
template <direction SearchDir, typename Collection, typename Fn>
__device__ void d_for_each_td_footpath_option(Collection const& c,
                                              unixtime_t const t,
                                              Fn&& f) {
  auto const n = static_cast<std::uint32_t>(c.size());
  auto i = std::uint32_t{0U};
  while (i < n) {
    auto j = i + 1U;
    while (j < n && c[j].target_ == c[i].target_) {
      ++j;
    }
    d_for_each_td_duration<SearchDir>(
        c, i, j, t, [&](duration_t const d, std::uint32_t const idx) {
          f(c[i].target_, d, c[idx].duration_);
          return true;
        });
    i = j;
  }
}

}  // namespace nigiri::routing::gpu
