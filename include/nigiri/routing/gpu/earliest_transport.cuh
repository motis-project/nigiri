#pragma once

#include "nigiri/routing/gpu/device_timetable.cuh"

namespace nigiri::routing::gpu {

struct et_task {
  route_idx_t r_;
  stop_idx_t stop_idx_;
  delta_t time_;
};

// rel_day: day relative to base - kEtDaysBefore
// t_offset: transport offset within its route
//
// numeric min(a, b) on packed trips has to yield:
// - earlier transport for FWD => pack = [rel_day:6,t_offset:26]
// - later transprort for BWD => pack = kEtReverseBase - [rel_day:6,t_offset:26]
//   (kEtReverseBase - x) must not be kEtInvalid, rel_day=t_offset=0 is valid
//   => kEtReverseBase = kEtInvalid - 1
using packed_trip_t = std::uint32_t;
inline constexpr auto kEtInvalid = ~packed_trip_t{0};
inline constexpr auto kEtRelDayShift = 26U;
inline constexpr auto kEtReverseBase = kEtInvalid - 1U;
inline constexpr auto kEtDaysBefore = 28;

template <direction SearchDir>
__device__ transport
get_earliest_transport(device_timetable const& tt,
                       device_rt_timetable const& rtt,
                       route_idx_t const r,
                       stop_idx_t const stop_idx,
                       day_idx_t const day_at_stop,
                       minutes_after_midnight_t const mam_at_stop,
                       auto&& give_up) {
  constexpr auto kFwd = SearchDir == direction::kForward;
  auto const is_better = [](auto a, auto b) { return kFwd ? a < b : a > b; };
  auto const event_times = tt.event_times_at_stop(
      r, stop_idx, kFwd ? event_type::kDep : event_type::kArr);
  auto const n = static_cast<unsigned>(event_times.size());

  auto const t_offset_at = [&](unsigned const i) {
    return kFwd ? i : n - 1U - i;
  };

  auto const seek_first_day = [&]() {
    auto lo = 0U;
    auto hi = n;
    while (lo < hi) {
      auto const mid = lo + (hi - lo) / 2U;
      if (is_better(event_times[t_offset_at(mid)].mam(), mam_at_stop.count())) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    return lo;
  };

  constexpr auto const kNDaysToIterate = static_cast<day_idx_t::value_t>(
      kMaxTravelTime / std::chrono::days{1} + 1U);
  for (auto i = day_idx_t::value_t{0U}; i != kNDaysToIterate; ++i) {
    auto const day = kFwd ? day_at_stop + i : day_at_stop - i;
    if (!tt.is_route_active(r, day)) {
      continue;
    }
    for (auto pos = i == 0U ? seek_first_day() : 0U; pos < n; ++pos) {
      auto const t_offset = t_offset_at(pos);
      auto const ev = event_times[t_offset];
      auto const ev_mam = ev.mam();
      if (give_up(day, ev_mam)) {
        return {transport_idx_t::invalid(), day_idx_t::invalid()};
      }
      if (i == 0U && is_better(ev_mam, mam_at_stop.count())) {
        continue;
      }
      auto const t = event_times.transport(t_offset);
      auto const start_day = static_cast<int>(day.v_) - ev.days();
      if (!tt.is_transport_active(rtt, t,
                                  static_cast<std::size_t>(start_day))) {
        continue;
      }
      return {t, static_cast<day_idx_t>(start_day)};
    }
  }

  return {};
}

template <direction SearchDir>
__device__ __forceinline__ packed_trip_t pack_et(device_timetable const& tt,
                                                 route_idx_t const r,
                                                 transport const t,
                                                 day_idx_t const base) {
  if (!t.is_valid()) {
    return kEtInvalid;
  }
  auto const rel_day = static_cast<std::uint32_t>(
      static_cast<int>(t.day_.v_) - static_cast<int>(base.v_) + kEtDaysBefore);
  auto const t_offset =
      to_idx(t.t_idx_) - to_idx(tt.route_times_[r].transports_.from_);
  auto const x = (rel_day << kEtRelDayShift) | t_offset;
  return SearchDir == direction::kForward ? x : kEtReverseBase - x;
}

template <direction SearchDir>
__device__ __forceinline__ transport unpack_et(device_timetable const& tt,
                                               route_idx_t const r,
                                               packed_trip_t const p,
                                               day_idx_t const base) {
  auto const x = SearchDir == direction::kForward ? p : kEtReverseBase - p;
  auto const rel_day = x >> kEtRelDayShift;
  auto const t_offset = x & ((1U << kEtRelDayShift) - 1U);
  return transport{
      transport_idx_t{to_idx(tt.route_times_[r].transports_.from_) + t_offset},
      day_idx_t{static_cast<day_idx_t::value_t>(static_cast<int>(rel_day) +
                                                static_cast<int>(base.v_) -
                                                kEtDaysBefore)}};
}

}  // namespace nigiri::routing::gpu
