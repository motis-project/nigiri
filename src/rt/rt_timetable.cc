#include "nigiri/rt/rt_timetable.h"

#include <algorithm>
#include <span>
#include <utility>

#include "utl/enumerate.h"
#include "utl/helpers/algorithm.h"
#include "utl/overloaded.h"
#include "utl/timer.h"
#include "utl/verify.h"

#include "nigiri/loader/gtfs/route.h"

namespace nigiri {

rt_transport_idx_t rt_timetable::add_rt_transport(
    source_idx_t const src,
    timetable const& tt,
    transport const t,
    std::span<stop::value_type> stop_seq,
    std::span<delta_t> time_seq,
    std::string_view new_trip_id,
    std::string_view route_id,
    direction_id_t const direction_id,
    std::string_view trip_short_name,
    delta_t const offset) {
  auto const [t_idx, day] = t;

  auto const rt_t_idx = rt_transport_src_.size();
  auto const rt_t = rt_transport_idx_t{rt_t_idx};
  if (new_trip_id.empty() && t.is_valid()) {
    static_trip_lookup_.emplace(t, rt_t_idx);
    rt_transport_static_transport_.emplace_back(t);

    auto const static_bf = traffic_days(transport_traffic_days_[t_idx]);
    bitfields_.emplace_back(static_bf).set(to_idx(day), false);
    transport_traffic_days_[t_idx] = rt_bitfield_idx();
  } else {
    auto const rt_add_idx =
        rt_add_trip_id_idx_t{additional_trips_.at(src).transports_.size()};
    additional_trips_.at(src).ids_.store(new_trip_id);
    additional_trips_.at(src).transports_.emplace_back(rt_t_idx);
    rt_transport_static_transport_.emplace_back(rt_add_idx);
  }

  auto const r =
      t.is_valid() ? tt.transport_route_[t_idx] : route_idx_t::invalid();
  auto const given_r = tt.route_ids_[src].ids_.find(route_id).value_or(
      route_id_idx_t::invalid());
  auto const location_seq = stop_seq.empty() && r != route_idx_t::invalid()
                                ? std::span{tt.route_location_seq_[r]}
                                : stop_seq;
  rt_transport_location_seq_.emplace_back(location_seq);
  rt_transport_src_.emplace_back(src);
  rt_transport_route_id_.emplace_back(given_r);
  alerts_.rt_transport_.emplace_back_empty();

  for (auto const s : location_seq) {
    add_location_rt_transport(stop{s}.location_idx(), rt_t);
  }

  if (time_seq.empty() && r != route_idx_t::invalid()) {
    auto times =
        rt_transport_stop_times_.add_back_sized(location_seq.size() * 2U - 2U);
    auto i = 0U;
    auto const static_location_seq_len = tt.route_location_seq_[r].size();
    auto stop_idx = stop_idx_t{0U};
    for (auto const [a, b] : utl::pairwise(location_seq)) {
      CISTA_UNUSED_PARAM(a)
      CISTA_UNUSED_PARAM(b)
      times[i++] =
          unix_to_delta(tt.event_time(t, stop_idx, event_type::kDep)) + offset;
      times[i++] =
          unix_to_delta(tt.event_time(t, ++stop_idx, event_type::kArr)) +
          offset;
      if (stop_idx + 1U >= static_location_seq_len) {
        break;
      }
    }

    coverage_ = coverage_.hull(rt_transport_interval(rt_t));
  } else {
    rt_transport_stop_times_.emplace_back(time_seq);
  }

  rt_transport_data_states_.add_back_sized(
      rt_transport_stop_times_[rt_t].size());

  coverage_ = coverage_.hull(static_transport_interval(tt, t));

  rt_transport_track_sequence_.add_back_sized(0U);

  auto const flags_defaults = std::array{
      // TODO
      false,  // kBikesAllowed
      false,  // kCarsAllowed
      false,  // kWheelchairAccessible
      true,  // kReservationNotRequired
  };

  rt_transport_line_.add_back_sized(0U);
  rt_transport_is_cancelled_.resize(rt_transport_is_cancelled_.size() + 1U);
  for (auto i = 0U; i < kNumRouteFlags; ++i) {
    rt_transport_flags_[i].resize(rt_transport_flags_[i].size() + 2U);
  }
  rt_transport_section_directions_.add_back_sized(0U);  // TODO outside
  rt_transport_trip_short_names_.emplace_back(trip_short_name);

  rt_transport_direction_id_.resize(rt_transport_direction_id_.size() + 1U);
  rt_transport_direction_id_.set(rt_t, direction_id != direction_id_t{});

  if (r != route_idx_t::invalid()) {
    rt_transport_section_clasz_.emplace_back(tt.route_section_clasz_[r]);
    for (auto i = 0U; i < kNumRouteFlags; ++i) {
      rt_transport_flags_[i].set(rt_t_idx * 2, tt.route_flags_[i][r.v_ * 2]);
      rt_transport_flags_[i].set(rt_t_idx * 2 + 1,
                                 tt.route_flags_[i][r.v_ * 2 + 1]);
    }
  } else if (given_r != route_id_idx_t::invalid()) {
    rt_transport_section_clasz_.emplace_back(
        std::vector<clasz>{loader::gtfs::to_clasz(
            tt.route_ids_[src].route_id_type_.at(given_r).v_)});  // TODO

    for (auto i = 0U; i < kNumRouteFlags; ++i) {
      rt_transport_flags_[i].set(rt_t_idx * 2, flags_defaults[i]);
      rt_transport_flags_[i].set(rt_t_idx * 2 + 1, false);
    }
  } else {
    rt_transport_section_clasz_.emplace_back(std::vector<clasz>{clasz::kOther});

    for (auto i = 0U; i < kNumRouteFlags; ++i) {
      rt_transport_flags_[i].set(rt_t_idx * 2, flags_defaults[i]);
      rt_transport_flags_[i].set(rt_t_idx * 2 + 1, false);
    }
  }
  if (r != route_idx_t::invalid() && stop_seq.empty()) {
    for (auto i = 0U; i < kNumRouteFlags; ++i) {
      rt_flags_per_section_[i].emplace_back(tt.route_flags_per_section_[i][r]);
    }
  } else {
    for (auto i = 0U; i < kNumRouteFlags; ++i) {
      rt_flags_per_section_[i].emplace_back(
          std::vector<bool>{flags_defaults[i]});
      rt_transport_flags_[i].set(rt_t_idx * 2 + 1, false);
    }
  }

  assert(time_seq.empty() || time_seq.size() == location_seq.size() * 2U - 2U);
  assert(static_trip_lookup_.contains(t) ||
         additional_trips_.at(src).ids_.find(new_trip_id).has_value());
  assert(rt_transport_static_transport_[rt_transport_idx_t{rt_t_idx}] == t ||
         rt_transport_static_transport_[rt_transport_idx_t{rt_t_idx}] ==
             rt_add_trip_id_idx_t{additional_trips_.at(src).transports_.size() -
                                  1U});
  assert(additional_trips_.at(src).transports_.size() ==
         additional_trips_.at(src).ids_.strings_.size());
  assert(rt_transport_static_transport_.size() == rt_t_idx + 1U);
  assert(rt_transport_src_.size() == rt_t_idx + 1U);
  assert(rt_transport_route_id_.size() == rt_t_idx + 1U);
  assert(rt_transport_stop_times_.size() == rt_t_idx + 1U);
  assert(rt_transport_location_seq_.size() == rt_t_idx + 1U);
  assert(rt_transport_data_states_.size() == rt_t_idx + 1U);
  assert(rt_transport_trip_short_names_.size() == rt_t_idx + 1U);
  assert(rt_transport_section_clasz_.size() == rt_t_idx + 1U);
  assert(rt_transport_line_.size() == rt_t_idx + 1U);
  assert(rt_flags_per_section_[kBikesAllowed].size() == rt_t_idx + 1U);
  assert(rt_flags_per_section_[kCarsAllowed].size() == rt_t_idx + 1U);
  assert(rt_flags_per_section_[kWheelchairAccessible].size() == rt_t_idx + 1U);
  assert(rt_flags_per_section_[kReservationNotRequired].size() ==
         rt_t_idx + 1U);

  return rt_transport_idx_t{rt_t_idx};
}

bool rt_timetable::update_time(rt_transport_idx_t const rt_t,
                               stop_idx_t const stop_idx,
                               event_type const ev_type,
                               unixtime_t const new_time,
                               rt_data_state const state) {
  if (!rt_interval().contains(new_time)) {
    return false;
  }

  auto const ev_idx = event_idx(rt_t, stop_idx, ev_type);
  auto const d = unix_to_delta(new_time);

  log(log_lvl::info, "nigiri.rt.update_time",
      "Time update stop {} new state {} old state {}", stop_idx, int(state),
      int(rt_transport_data_states_[rt_t][ev_idx]));

  if (rt_transport_data_states_[rt_t][ev_idx] > state) {
    log(log_lvl::info, "nigiri.rt.update_time",
        "ignored time update, because it had lower accuracy");
    std::cerr << "old " << int(rt_transport_data_states_[rt_t][ev_idx])
              << ", new: " << int(state) << std::endl;
    return false;
  }

  rt_transport_stop_times_[rt_t][ev_idx] = d;
  rt_transport_data_states_[rt_t][ev_idx] = state;

  coverage_.extend(delta_to_unix(base_day_, d));
  return true;
}

void rt_timetable::set_track(rt_transport_idx_t const rt_t,
                             stop_idx_t const stop_idx,
                             event_type const ev_type,
                             std::string_view const track) {
  if (track.empty()) {
    return;
  }
  utl::verify(stop_idx < rt_transport_location_seq_[rt_t].size(),
              "set_track: invalid stop_idx {} (n_stops={})", stop_idx,
              rt_transport_location_seq_[rt_t].size());
  auto bucket = rt_transport_track_sequence_[rt_t];
  if (bucket.empty()) {
    bucket.grow(rt_transport_stop_times_[rt_t].size(), track_idx_t::invalid());
  }
  auto const ev_idx = stop_idx * 2 - (ev_type == event_type::kArr ? 1 : 0);
  bucket[static_cast<std::size_t>(ev_idx)] = track_strings_.store(track);
}

void rt_timetable::update_stop_location(rt_transport_idx_t const rt_t,
                                        stop_idx_t const stop_idx,
                                        location_idx_t const l) {
  auto const is_rt = is_rt_location(l);

  auto seq = rt_transport_location_seq_[rt_t];
  seq[stop_idx] = stop{seq[stop_idx]}.with_location(static_location(l)).value();

  if (is_rt || !rt_stop_virts(rt_t).empty()) {
    auto locs = rt_transport_stop_virts_[rt_t];
    locs.resize(static_cast<std::uint32_t>(seq.size()),
                location_idx_t::invalid());
    locs[stop_idx] = is_rt ? l : location_idx_t::invalid();
  }

  add_location_rt_transport(l, rt_t);
  add_location_rt_transport(static_location(l), rt_t);
}

void rt_timetable::add_location_rt_transport(location_idx_t const l,
                                             rt_transport_idx_t const rt_t) {
  auto transports = location_rt_transports_[l];
  auto const it = std::lower_bound(begin(transports), end(transports), rt_t);
  if (it == end(transports) || *it != rt_t) {
    transports.insert(it, rt_t);
  }
}

location_idx_t rt_timetable::add_rt_location(location_idx_t const parent) {
  auto const l = location_idx_t{n_locations()};
  utl::verify(l < footpath::kMaxTarget, "rt location index overflow");
  rt_location_parents_.push_back(parent);
  location_rt_virts_[parent].push_back(l);
  location_rt_transports_[l];
  rt_footpaths_out_.resize(n_locations());
  rt_footpaths_in_.resize(n_locations());
  return l;
}

std::optional<std::string_view> rt_timetable::get_track(
    rt_transport_idx_t const rt_t,
    stop_idx_t const stop_idx,
    event_type const ev_type) const {
  if (to_idx(rt_t) >= rt_transport_track_sequence_.size()) {
    return std::nullopt;
  }
  utl::verify(stop_idx < rt_transport_location_seq_[rt_t].size(),
              "get_track: invalid stop_idx {} (n_stops={})", stop_idx,
              rt_transport_location_seq_[rt_t].size());
  auto const bucket = rt_transport_track_sequence_[rt_t];
  if (bucket.empty()) {
    return std::nullopt;
  }
  auto const ev_idx = stop_idx * 2 - (ev_type == event_type::kArr ? 1 : 0);
  if (ev_idx < 0 || static_cast<std::size_t>(ev_idx) >= bucket.size()) {
    return std::nullopt;
  }
  return track_strings_.try_get(bucket[static_cast<std::size_t>(ev_idx)]);
}

interval<unixtime_t> rt_timetable::static_transport_interval(
    timetable const& tt, transport const t) const {
  if (!t.is_valid()) {
    return {};
  }
  auto const n_stops =
      tt.route_location_seq_[tt.transport_route_[t.t_idx_]].size();
  assert(n_stops >= 2U);
  return {tt.event_time(t, stop_idx_t{0U}, event_type::kDep),
          tt.event_time(t, static_cast<stop_idx_t>(n_stops - 1U),
                        event_type::kArr) +
              unixtime_t::duration{1}};
}

std::string_view rt_timetable::transport_name(
    timetable const& tt, rt_transport_idx_t const t) const {
  return std::visit(utl::overloaded{[&](translation_idx_t const idx) {
                                      return tt.get_default_translation(idx);
                                    },
                                    [](std::string_view const s) { return s; }},
                    trip_short_name(tt, t));
}

void add_lb_edge(timetable const& tt,
                 rt_timetable& rtt,
                 location_idx_t const from,
                 location_idx_t const to,
                 duration_t const travel_time,
                 hash_map<location_idx_t, std::vector<footpath>>& tmp_fwd,
                 hash_map<location_idx_t, std::vector<footpath>>& tmp_bwd) {
  if (from == to) {
    return;  // e.g. from one child to another within the same parent
  }

  auto const is_fastest = [](auto&& existing, footpath const& fp) {
    auto const it = utl::find_if(
        existing, [&](footpath const& x) { return x.target() == fp.target(); });
    return std::pair{it, it == end(existing) || it->duration() > fp.duration()};
  };

  auto const update =
      [&](vecvec<location_idx_t, footpath> const& tt_lbs,
          bitvec_map<location_idx_t>& rtt_has_lbs,
          hash_map<location_idx_t, std::vector<footpath>>& rtt_lbs,
          direction const dir) {
        auto const fwd = dir == direction::kForward;
        auto const src = fwd ? to : from;  // lbs are backwards!
        auto const tgt = fwd ? from : to;
        auto const new_fp = footpath{tgt, travel_time};

        if (!is_fastest(tt_lbs[src], new_fp).second) {
          return;  // Static timetable has faster/eq. Nothing to do.
        }

        if (!rtt_has_lbs[src]) {
          // There are no values stored in the real-time timetable. Push first.
          rtt_lbs[src].push_back(new_fp);
          rtt_has_lbs.set(src, true);
          return;
        }

        // There are already values stored in the real-time timetable.
        auto& lbs = rtt_lbs[src];
        auto const [it, is_fastest_rt] = is_fastest(lbs, new_fp);
        if (!is_fastest_rt) {
          // The value stored in the rt_timetable is faster/eq. Nothing to do.
          return;
        }

        if (it != end(lbs)) {
          // The same target did exist already. Update existing.
          *it = new_fp;
          return;
        }

        // The same target did not exist yet. Push new.
        rtt_lbs[src].push_back(new_fp);
      };

  update(tt.fwd_search_lb_graph_[kDefaultProfile],
         rtt.fwd_search_lb_graph_has_edges_, tmp_fwd, direction::kForward);
  update(tt.bwd_search_lb_graph_[kDefaultProfile],
         rtt.bwd_search_lb_graph_has_edges_, tmp_bwd, direction::kBackward);
}

void rt_timetable::update_lbs(timetable const& tt) {
  auto timer = utl::scoped_timer{"update_lbs"};

  // --- UPDATE LBS ---
  auto tmp_fwd_lbs = hash_map<location_idx_t, std::vector<footpath>>{};
  auto tmp_bwd_lbs = hash_map<location_idx_t, std::vector<footpath>>{};
  for (auto rt_t = rt_transport_idx_t{0U}; rt_t != n_rt_transports(); ++rt_t) {
    auto const loc_seq = rt_transport_location_seq_[rt_t];
    auto const n_segments =
        static_cast<stop_idx_t>(rt_transport_stop_times_[rt_t].size() / 2U);
    auto const t = resolve_static(rt_t);
    auto const static_seq =
        t.is_valid()
            ? std::span{tt.route_location_seq_[tt.transport_route_[t.t_idx_]]}
            : std::span<stop::value_type const>{};

    for (auto i = stop_idx_t{0U}; i != n_segments; ++i) {
      auto const j = static_cast<stop_idx_t>(i + 1U);
      auto const travel_time =
          duration_t{event_time(rt_t, j, event_type::kArr) -
                     event_time(rt_t, i, event_type::kDep)};
      if (travel_time < duration_t{0}) {
        log(log_lvl::error, "nigiri.rt.update_time",
            "travel_time < 0: {} -> {}: dep={} - arr={}",
            loc{tt, stop{loc_seq[i]}.location_idx()},
            loc{tt, stop{loc_seq[j]}.location_idx()},
            event_time(rt_t, i, event_type::kDep),
            event_time(rt_t, j, event_type::kArr));
        continue;
      }

      // Skip if segment isn't faster in rt_timetable than in static timetable.
      auto const from = stop{loc_seq[i]}.location_idx();
      auto const to = stop{loc_seq[j]}.location_idx();
      if (static_seq.size() == loc_seq.size() &&
          stop{static_seq[i]}.location_idx() == from &&
          stop{static_seq[j]}.location_idx() == to &&
          travel_time >= (tt.event_mam(t.t_idx_, j, event_type::kArr) -
                          tt.event_mam(t.t_idx_, i, event_type::kDep))
                             .as_duration()) {
        continue;
      }

      add_lb_edge(tt, *this, tt.locations_.get_root_idx(from),
                  tt.locations_.get_root_idx(to), travel_time, tmp_fwd_lbs,
                  tmp_bwd_lbs);
    }
  }

  auto const root = [&](location_idx_t const l) {
    return tt.locations_.get_root_idx(base(l));
  };
  for (auto from = location_idx_t{0U}; from != rt_footpaths_out_.size();
       ++from) {
    for (auto const fp : rt_footpaths_out_[from]) {
      add_lb_edge(tt, *this, root(from), root(fp.target()), fp.duration(),
                  tmp_fwd_lbs, tmp_bwd_lbs);
    }
  }

  // --- COPY TO RT_TIMETABLE ---
  auto const copy =
      [&](vecvec<location_idx_t, footpath>& to,
          hash_map<location_idx_t, std::vector<footpath>> const& from) {
        auto sorted =
            std::vector<std::pair<location_idx_t, std::vector<footpath>>>{
                begin(from), end(from)};
        std::ranges::sort(
            sorted, {},
            &std::pair<location_idx_t, std::vector<footpath>>::first);
        to.clear();
        for (auto const& [l, fps] : sorted) {
          to.resize(to_idx(l));
          to.emplace_back(fps);
        }
        to.resize(tt.n_locations());
      };
  copy(fwd_search_lb_graph_, tmp_fwd_lbs);
  copy(bwd_search_lb_graph_, tmp_bwd_lbs);
}

void rt_timetable::cancel_run(rt::run const& r) {
  if (r.is_rt()) {
    rt_transport_is_cancelled_.set(to_idx(r.rt_), true);
    coverage_ = coverage_.hull(rt_transport_interval(r.rt_));
  }
  if (r.is_scheduled()) {
    coverage_ = coverage_.hull(static_transport_interval(r.t_));

    auto const bf = traffic_days(transport_traffic_days_[r.t_.t_idx_]);
    bitfields_.emplace_back(bf).set(to_idx(r.t_.day_), false);
    transport_traffic_days_[r.t_.t_idx_] = rt_bitfield_idx();

    for (auto i = r.stop_range_.from_; i != r.stop_range_.to_; ++i) {
      dispatch_stop_change(r, i, event_type::kArr, std::nullopt, false);
      dispatch_stop_change(r, i, event_type::kDep, std::nullopt, false);
    }
  }
}

}  // namespace nigiri
