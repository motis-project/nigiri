#include "nigiri/routing/transfers.h"

#include "nigiri/for_each_meta.h"
#include "nigiri/td_footpath.h"

namespace nigiri::routing {

std::optional<duration_t> shortest_transfer(timetable const& tt,
                                            rt_timetable const* rtt,
                                            profile_idx_t const prf_idx,
                                            location_idx_t const from,
                                            location_idx_t const to) {
  auto shortest = std::optional<duration_t>{};
  if (from == to) {
    if (auto const transfer_time = get_transfer_time(tt, rtt, from);
        transfer_time != kNoTransferAllowed) {
      shortest = duration_t{transfer_time.count()};
    }
  }
  for (auto const fp :
       get_transfers<direction::kForward>(tt, rtt, prf_idx, from)) {
    if (fp.target() == to &&
        (!shortest.has_value() || fp.duration() < *shortest)) {
      shortest = fp.duration();
    }
  }
  return shortest;
}

std::optional<footpath_duration> get_footpath_duration(
    timetable const& tt,
    rt_timetable const* rtt,
    profile_idx_t const prf_idx,
    transfer_time_settings const& settings,
    direction const dir,
    unixtime_t const t,
    location_idx_t const from,
    location_idx_t const to) {
  if (from != to && is_td_source(rtt, prf_idx, from)) {
    auto best = std::optional<footpath_duration>{};
    for_each_footpath(
        dir, rtt->td_footpaths_out_[prf_idx][from], t,
        [&](location_idx_t const target, duration_t const d,
            duration_t const w) {
          if (target == to && (!best.has_value() || d < best->duration_)) {
            best = footpath_duration{d, w, w};
          }
        });
    return best;
  }
  auto const raw = shortest_transfer(tt, rtt, prf_idx, from, to);
  if (!raw.has_value()) {
    return std::nullopt;
  }
  auto const d = adjusted_transfer_time(settings, *raw);
  return footpath_duration{d, d, *raw};
}

std::optional<journey::leg> get_offset_leg(
    timetable const& tt,
    event_type const ev,
    unixtime_t const t,
    location_idx_t const l,
    special_station const special,
    std::vector<offset> const& offsets,
    td_offsets_t const& td_offsets,
    std::optional<unixtime_t> const least_walk_within) {
  auto const dir =
      ev == event_type::kDep ? direction::kBackward : direction::kForward;

  auto best = std::optional<std::pair<offset, duration_t>>{};
  auto const update = [&](offset const& o, duration_t const d) {
    if (!least_walk_within.has_value()) {
      if (!best.has_value() || d < best->second) {
        best = std::pair{o, d};
      }
      return;
    }
    if (ev == event_type::kDep ? t - d < *least_walk_within
                               : t + d > *least_walk_within) {
      return;
    }
    if (!best.has_value() ||
        std::pair{o.duration(), d} <
            std::pair{best->first.duration(), best->second}) {
      best = std::pair{o, d};
    }
  };

  for (auto const target : {l, tt.locations_.parents_[l]}) {
    if (target == location_idx_t::invalid() ||
        !matches(tt, nullptr, location_match_mode::kIntermodal, target, l)) {
      continue;
    }
    for (auto const& o : offsets) {
      if (o.target() == target) {
        update(o, o.duration());
      }
    }
    if (auto const it = td_offsets.find(target); it != end(td_offsets)) {
      auto const option = [&](duration_t const d, td_offset const& x) {
        update(offset{target, x.duration(), x.mode()}, d);
        return least_walk_within.has_value();
      };
      dir == direction::kForward
          ? for_each_td_duration<direction::kForward>(it->second, t, option)
          : for_each_td_duration<direction::kBackward>(it->second, t, option);
    }
  }

  if (!best.has_value()) {
    return std::nullopt;
  }

  auto const& o = best->first;
  auto const boundary = get_special_station(special);
  if (ev == event_type::kDep) {
    // Boarding -> waiting spent after the walk.
    auto const dep = t - best->second;
    return journey::leg{direction::kForward, boundary, o.target(), dep,
                        dep + o.duration(),  o};
  } else {
    // Alighting -> waiting spent before the walk.
    auto const arr = t + best->second;
    return journey::leg{direction::kForward, o.target(), boundary,
                        arr - o.duration(),  arr,        o};
  }
}

}  // namespace nigiri::routing
