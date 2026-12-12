
#include "nigiri/rt/vdv_aus.h"

#include <cassert>
#include <cctype>
#include <algorithm>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "pugixml.hpp"

#include "utl/enumerate.h"
#include "utl/erase_duplicates.h"
#include "utl/helpers/algorithm.h"
#include "utl/parser/arg_parser.h"
#include "utl/raii.h"

#include "fmt/core.h"

#include "nigiri/common/interval.h"
#include "nigiri/common/mam_dist.h"
#include "nigiri/common/parse_time.h"
#include "nigiri/for_each_meta.h"
#include "nigiri/location_routes.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/run.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

using namespace std::chrono_literals;
using namespace std::string_view_literals;

namespace nigiri::rt::vdv_aus {

constexpr auto const kExactMatchScore = 230;
constexpr auto const kFirstMatchThreshold = 0.5;
constexpr auto const kFirstMatchThresholdIncomplete = 0.7;
constexpr auto const kLineMatchBonus = std::uint32_t{kExactMatchScore};
constexpr auto const kRootMatchWindow = std::size_t{3U};
constexpr auto const kMinResolvedStops = std::size_t{2U};
constexpr auto const kAllowedTimeDiscrepancy = []() {
  auto error = 0;
  while (kExactMatchScore - error * error > 0) {
    ++error;
  }
  return error - 1;
}();  // minutes
constexpr auto const kCleanUpInterval = 1h;
constexpr auto const kMatchRetention = 8h;

// #define VDV_DEBUG
#ifdef VDV_DEBUG
#define vdv_trace(...) fmt::print(__VA_ARGS__)
#else
#define vdv_trace(...)
#endif

template <typename First, typename... Rest>
auto children(pugi::xml_node const n, First f, Rest... r) {
  if constexpr (sizeof...(Rest) == 0U) {
    return n.children(f);
  } else {
    return children(n.child(f), r...);
  }
}

template <typename First, typename... Rest>
auto child(pugi::xml_node const n, First f, Rest... r) {
  if constexpr (sizeof...(Rest) == 0U) {
    return n.child(f);
  } else {
    return child(n.child(f), r...);
  }
}

template <typename First, typename... Rest>
auto val(pugi::xml_node const n, First f, Rest... r) {
  if constexpr (sizeof...(Rest) == 0U) {
    return std::string_view{n.child_value(f)};
  } else {
    return val(n.child(f), r...);
  }
}

std::optional<bool> get_opt_bool(
    pugi::xml_node const& node,
    char const* key,
    std::optional<bool> default_to = std::nullopt) {
  auto const v = val(node, key);
  return v.empty() ? default_to : std::optional{utl::parse<bool>(v)};
}

std::optional<std::string_view> get_opt_str(
    pugi::xml_node const& node,
    char const* key,
    std::optional<std::string_view> default_to = std::nullopt) {
  auto const v = val(node, key);
  return v.empty() ? default_to : std::optional{std::string_view{v}};
}

template <typename... Formats>
std::optional<unixtime_t> get_opt_time(pugi::xml_node const& node,
                                       char const* str,
                                       Formats... formats) {
  return get_opt_str(node, str).and_then(
      [&](std::string_view child_value) -> std::optional<unixtime_t> {
        try {
          return std::optional{parse_time(child_value, formats...)};
        } catch (std::exception const& e) {
          log(log_lvl::error, "vdv_update.get_opt_time",
              "invalid time input {:?}.{:?} in {:?}: {} [{:?}]", node.name(),
              str, child_value, e.what(), node.child_value(str));
          return std::nullopt;
        }
      });
}

std::optional<unixtime_t> get_opt_time_siri(pugi::xml_node const& node,
                                            char const* str) {
  return get_opt_time(node, str, "%FT%T%Ez", "%FT%TZ");
}

std::optional<date::sys_days> parse_service_date(std::string_view const s) {
  auto in = std::istringstream{std::string{s.substr(0U, 10U)}};
  auto d = date::sys_days{};
  in >> date::parse("%F", d);
  return in.fail() ? std::nullopt : std::optional{d};
}

std::ostream& operator<<(std::ostream& out, statistics const& s) {
  out << "found runs: " << s.found_runs_ << " / " << s.total_runs_ << " ("
      << (100.0 * static_cast<double>(s.found_runs_) / s.total_runs_) << "%)\n"
      << "unsupported additional runs: " << s.unsupported_additional_runs_
      << "\nunsupported additional stops: " << s.unsupported_additional_stops_
      << "\ncurrent matches total: " << s.current_matches_total_
      << "\ncurrent matches non-empty: " << s.current_matches_non_empty_
      << "\ntotal runs: " << s.total_runs_
      << "\ncomplete runs: " << s.complete_runs_
      << "\nunique runs: " << s.unique_runs_
      << "\nmatch attempts: " << s.match_attempts_
      << "\nmatched runs: " << s.matched_runs_
      << "\nmultiple matches: " << s.multiple_matches_
      << "\nincomplete not seen before: " << s.incomplete_not_seen_before_
      << "\ncomplete after incomplete: " << s.complete_after_incomplete_
      << "\nrematched on more stops: " << s.rematched_on_more_stops_
      << "\nno transport found at stop: " << s.no_transport_found_at_stop_
      << "\ntotal stops: " << s.total_stops_
      << "\nresolved stops: " << s.resolved_stops_
      << "\nruns without stops: " << s.runs_without_stops_
      << "\nruns outside rt interval: " << s.runs_outside_rt_interval_
      << "\ncancelled runs: " << s.cancelled_runs_
      << "\nskipped vdv stops: " << s.skipped_vdv_stops_
      << "\nexcess vdv stops: " << s.excess_vdv_stops_
      << "\nupdated events: " << s.updated_events_
      << "\npropagated delays: " << s.propagated_delays_ << "\n";
  return out;
}

statistics& statistics::operator+=(statistics const& o) {
  auto const x = cista::to_tuple(*this);
  auto const y = cista::to_tuple(o);
  auto const add = [](auto& a, auto const b) {
    if constexpr (std::is_same_v<std::uint32_t, std::decay_t<decltype(b)>>) {
      a += b;
    }
  };
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((add(std::get<I>(x), std::get<I>(y))), ...);
  }(std::make_index_sequence<std::tuple_size_v<decltype(x)>>());
  return *this;
}

updater::updater(nigiri::timetable const& tt,
                 source_idx_t const src_idx,
                 xml_format const format)
    : tt_{tt}, src_idx_{src_idx}, format_{format} {}

void updater::reset_vdv_run_ids_() { matches_.clear(); }

statistics const& updater::get_cumulative_stats() const {
  return cumulative_stats_;
}

source_idx_t updater::get_src() const { return src_idx_; }
updater::xml_format updater::get_format() const { return format_; }

bool is_vdv(updater::xml_format const f) {
  return f == updater::xml_format::kVdv;
}

updater::vdv_stop::vdv_stop(location_idx_t const l,
                            std::string_view id,
                            pugi::xml_node const n,
                            xml_format const f,
                            bool const is_recorded)
    : l_{l},
      id_{id},
      dep_{is_vdv(f) ? get_opt_time(n, "Abfahrtszeit", "%FT%T")
                     : get_opt_time_siri(n, "AimedDepartureTime")},
      arr_{is_vdv(f) ? get_opt_time(n, "Ankunftszeit", "%FT%T")
                     : get_opt_time_siri(n, "AimedArrivalTime")},
      rt_dep_{
          is_vdv(f)
              ? get_opt_time(n, "IstAbfahrtPrognose", "%FT%T")
              : get_opt_time_siri(n, "ExpectedDepartureTime").or_else([&]() {
                  return get_opt_time_siri(n, "ActualDepartureTime");
                })},
      rt_arr_{is_vdv(f)
                  ? get_opt_time(n, "IstAnkunftPrognose", "%FT%T")
                  : get_opt_time_siri(n, "ExpectedArrivalTime").or_else([&]() {
                      return get_opt_time_siri(n, "ActualArrivalTime");
                    })},
      dep_track_{is_vdv(f) ? get_opt_str(n, "AbfahrtssteigText")
                           : get_opt_str(n, "DeparturePlatformName")},
      arr_track_{is_vdv(f) ? get_opt_str(n, "AnkunftssteigText")
                           : get_opt_str(n, "ArrivalPlatformName")},
      in_forbidden_{is_vdv(f) ? *get_opt_bool(n, "Einsteigeverbot", false)
                              : *get_opt_str(n,
                                             "DepartureBoardingActivity",
                                             "boarding") != "boarding"},
      out_forbidden_{is_vdv(f) ? *get_opt_bool(n, "Aussteigeverbot", false)
                               : get_opt_str(n,
                                             "ArrivalBoardingActivity",
                                             "alighting") != "alighting"},
      passing_through_{is_vdv(f) ? *get_opt_bool(n, "Durchfahrt", false)
                                 : in_forbidden_ && out_forbidden_},
      arr_canceled_{is_vdv(f) ? *get_opt_bool(n, "AnkunftFaelltAus", false)
                              : *get_opt_bool(n, "Cancellation", false)},
      dep_canceled_{is_vdv(f) ? *get_opt_bool(n, "AbfahrtFaelltAus", false)
                              : arr_canceled_},
      is_recorded_{is_recorded} {}

std::optional<std::pair<unixtime_t, event_type>> updater::vdv_stop::get_event(
    std::optional<event_type> const et) const {
  if ((!et || et == event_type::kDep) && dep_) {
    return std::pair{*dep_, event_type::kDep};
  } else if ((!et || et == event_type::kArr) && arr_) {
    return std::pair{*arr_, event_type::kArr};
  } else {
    return std::nullopt;
  }
}

vector<updater::vdv_stop> updater::resolve_stops(pugi::xml_node const vdv_run,
                                                 statistics& stats) {
  auto vdv_stops = vector<vdv_stop>{};

  auto const add_stop = [&](pugi::xml_node const stop, bool const is_recorded) {
    ++stats.total_stops_;

    auto const vdv_stop_id = std::string_view{
        stop.child_value(is_vdv(format_) ? "HaltID" : "StopPointRef")};
    auto const l = [&]() {
      auto const x = tt_.find(location_id{vdv_stop_id, src_idx_});
      if (x.has_value()) {
        return x;
      } else if (auto const underscore_pos = vdv_stop_id.find('_');
                 underscore_pos != std::string_view::npos) {
        // Extra matching code for VRR SIRI. Remove after data is fixed.
        return tt_.find(
            location_id{vdv_stop_id.substr(0, underscore_pos + 1U), src_idx_});
      } else {
        return x;
      }
    }();

    if (get_opt_bool(stop, is_vdv(format_) ? "Zusatzhalt" : "ExtraCall", false)
            .value()) {
      ++stats.unsupported_additional_stops_;
      vdv_trace("unsupported additional stop: [id: {}, name: {}]\n",
                vdv_stop_id, loc{tt_, l.value_or(location_idx_t::invalid())});
    }

    if (l.has_value()) {
      ++stats.resolved_stops_;
      vdv_stops.emplace_back(*l, vdv_stop_id, stop, format_, is_recorded);
    } else {
      vdv_stops.emplace_back(location_idx_t::invalid(), vdv_stop_id, stop,
                             format_, is_recorded);
      vdv_trace("unresolvable stop: {}\n", vdv_stop_id);
    }
  };

  if (is_vdv(format_)) {
    for (auto const stop : children(vdv_run, "IstHalt")) {
      add_stop(stop, false);
    }
  } else {
    for (auto const stop : children(vdv_run, "RecordedCalls", "RecordedCall")) {
      add_stop(stop, true);
    }
    for (auto const stop :
         children(vdv_run, "EstimatedCalls", "EstimatedCall")) {
      add_stop(stop, false);
    }
  }

  return vdv_stops;
}

auto normalize_line(std::string_view const s) {
  using namespace std::views;
  return s | filter([](auto c) { return c != ' ' && c != '-' && c != '_'; })  //
         | transform([](unsigned char c) { return std::tolower(c); });
}

bool same_line(std::string_view const a, std::string_view const b) {
  return std::ranges::equal(normalize_line(a), normalize_line(b));
}

std::string_view resolve_line(pugi::xml_node const n, bool const is_vdv) {
  auto const line = std::string_view{
      n.child_value(is_vdv ? "LinienText" : "PublishedLineName")};
  return is_vdv && std::ranges::empty(normalize_line(line))
             ? n.child_value("LinienID")
             : line;
}

bool line_matches(timetable const& tt,
                  std::string_view const line,
                  run const& r) {
  if (std::ranges::empty(normalize_line(line))) {
    return true;
  }
  auto const fr = frun{tt, nullptr, r};
  auto has_name = false;
  auto is_match = false;
  fr.for_each_trip([&](trip_idx_t, interval<stop_idx_t> const subrange) {
    if (subrange.intersect(fr.stop_range_).empty()) {
      return;
    }
    auto const name =
        fr[static_cast<stop_idx_t>(subrange.from_ - fr.stop_range_.from_)]
            .route_short_name(event_type::kDep, std::nullopt);
    if (name.empty() || name == "?") {
      return;
    }
    has_name = true;
    is_match = is_match || same_line(name, line);
    for (auto rest = name; !rest.empty() && !is_match;) {
      auto const slash = rest.find('/');
      auto const dash = rest.find(" - ");
      auto const end = std::min(slash, dash);
      is_match = same_line(rest.substr(0U, end), line);
      rest = end == std::string_view::npos
                 ? std::string_view{}
                 : rest.substr(end + (end == dash ? 3U : 1U));
    }
  });
  return !has_name || is_match;
}

using vdv_call_idx_t = cista::strong<std::uint16_t, struct _vdv_call_idx>;

struct candidate {
  using call_match_idx_t = cista::strong<std::uint32_t, struct _call_match_idx>;

  struct call_match {
    vdv_call_idx_t vdv_call_;
    stop_idx_t stop_idx_;
    std::uint32_t score_;
  };

  explicit candidate(run const& r, std::uint32_t const total_length)
      : r_{r}, total_length_{total_length} {}

  void align() {
    assert(std::ranges::is_sorted(call_matches_, {}, &call_match::vdv_call_));

    // best_seq_score[i] = best score for the sequence ending at call match i
    // best_seq_start[i] = best start for the sequence ending at call match i
    auto best_seq_score =
        vector_map<call_match_idx_t, std::uint32_t>(call_matches_.size());
    auto best_seq_start =
        vector_map<call_match_idx_t, stop_idx_t>(call_matches_.size());

    // Dynamic programming:
    // invariant = best start+score are available for i < to_idx
    // => for the next to_idx select the best from_idx
    //    WHERE from is an earlier VDV call (from_idx < call_start)
    //      AND from.stop_idx <= to.stop_idx
    auto call_start = call_match_idx_t{0U};
    for (auto to_idx = call_match_idx_t{0U}; to_idx != call_matches_.size();
         ++to_idx) {
      auto const& to = call_matches_[to_idx];
      if (to.vdv_call_ != call_matches_[call_start].vdv_call_) {
        call_start = to_idx;
      }

      best_seq_score[to_idx] = to.score_;
      best_seq_start[to_idx] = to.stop_idx_;

      for (auto from_idx = call_match_idx_t{0U}; from_idx != call_start;
           ++from_idx) {
        auto const& from = call_matches_[from_idx];
        if (from.stop_idx_ <= to.stop_idx_ &&  // == OK: >1 VDV stop VS 1 stop
            best_seq_score[from_idx] + to.score_ > best_seq_score[to_idx]) {
          best_seq_score[to_idx] = best_seq_score[from_idx] + to.score_;
          best_seq_start[to_idx] = best_seq_start[from_idx];
        }
      }

      if (best_seq_score[to_idx] > score_) {
        score_ = best_seq_score[to_idx];
        matched_stops_ = {best_seq_start[to_idx],
                          static_cast<stop_idx_t>(to.stop_idx_ + 1U)};
        r_.stop_range_.from_ = matched_stops_.from_;
      }
    }
  }

  std::uint32_t total() const {
    return score_ + (line_match_ ? kLineMatchBonus : 0U);
  }

  friend bool operator<(candidate const& a, candidate const& b) {
    return a.total() > b.total() ||
           (a.total() == b.total() &&
            (a.total_length_ < b.total_length_ ||
             (a.total_length_ == b.total_length_ && a.r_.t_ < b.r_.t_)));
  }

  friend bool operator==(candidate const& a, candidate const& b) {
    return a.score_ == b.score_ && a.total_length_ == b.total_length_;
  }

  run r_;
  std::uint32_t score_{0U};
  std::uint32_t total_length_;
  bool line_match_{true};
  interval<stop_idx_t> matched_stops_{};
  vector_map<call_match_idx_t, call_match> call_matches_;
};

void updater::match_run(run_id const& vdv_id,
                        vector<vdv_stop> const& vdv_stops,
                        statistics& stats,
                        bool const is_complete_run) {
  ++stats.match_attempts_;

  auto const& vdv_run_id = vdv_id.full_;

  matches_[vdv_run_id] = match{.n_stops_ = vdv_stops.size()};
  auto candidates = std::vector<candidate>{};

  auto const start_date = vdv_id.date_.and_then(parse_service_date);
  if (!vdv_id.run_.empty() && start_date.has_value()) {
    auto r = run{};
    resolve_static_trip_id(date::sys_days{}, tt_, src_idx_, vdv_id.run_,
                           start_date, std::nullopt,
                           [&](run const& x, trip_idx_t) {
                             r = x;
                             return utl::continue_t::kBreak;
                           });
    if (r.valid()) {
      matches_[vdv_run_id].runs_.emplace_back(r);
      return;
    }
  }

  auto const n_resolved =
      static_cast<std::uint32_t>(utl::count_if(vdv_stops, [](auto const& s) {
        return s.l_ != location_idx_t::invalid();
      }));
  if (n_resolved < kMinResolvedStops) {
    vdv_trace("[vdv_aus] too few resolved stops for {}\n", vdv_run_id);
    return;
  }

  for (auto const [call, vdv_stop] : utl::enumerate(vdv_stops)) {
    if (vdv_stop.l_ == location_idx_t::invalid()) {
      continue;
    }
    auto const has_same_root = [&, root = tt_.locations_.get_root_idx(
                                       vdv_stop.l_)](location_idx_t const x) {
      return tt_.locations_.get_root_idx(x) == root;
    };
    auto no_transport_found_at_stop = true;
    for (auto const l : tt_.locations_.equivalences_[vdv_stop.l_]) {
      auto routes = std::vector<route_idx_t>{};
      for_each_route_at_stop(tt_, l, [&](location_idx_t, route_idx_t const r) {
        routes.push_back(r);
      });
      utl::erase_duplicates(routes);
      for (auto const r : routes) {
        auto const location_seq = tt_.route_location_seq_[r];
        for (auto const [stop_idx, s] : utl::enumerate(location_seq)) {
          auto const window =
              interval{stop_idx - std::min(stop_idx, kRootMatchWindow),
                       std::min(stop_idx + kRootMatchWindow + 1U,
                                static_cast<std::size_t>(location_seq.size()))};
          if (tt_.base(stop{s}.location_idx()) != l ||
              (!has_same_root(l) &&
               utl::any_of(window, [&](std::size_t const j) {
                 return has_same_root(stop{location_seq[j]}.location_idx());
               }))) {
            continue;
          }

          auto const vdv_ev = stop_idx == 0
                                  ? vdv_stop.get_event(event_type::kDep)
                              : stop_idx == location_seq.size() - 1
                                  ? vdv_stop.get_event(event_type::kArr)
                                  : vdv_stop.get_event();
          if (!vdv_ev.has_value()) {
            continue;
          }

          auto const [vdv_time, ev_type] = *vdv_ev;
          if (!tt_.internal_interval().contains(vdv_time)) {
            continue;
          }
          auto const [vdv_day_idx, vdv_mam] = tt_.day_idx_mam(vdv_time);

          for (auto const [nigiri_ev_time_idx, nigiri_ev_time] :
               utl::enumerate(tt_.event_times_at_stop(
                   r, static_cast<stop_idx_t>(stop_idx), ev_type))) {
            auto const [error, day_shift] =
                mam_dist(vdv_mam, i32_minutes{nigiri_ev_time.mam()});
            auto const local_score =
                kExactMatchScore - error.count() * error.count();
            if (local_score < 0) {
              continue;
            }

            auto const tr = transport{
                tt_.route_transport_ranges_[r][nigiri_ev_time_idx],
                vdv_day_idx -
                    day_idx_t{nigiri_ev_time.days() - day_shift.count()}};

            if (tt_.is_transport_active(tr.t_idx_, tr.day_)) {
              auto candidate = utl::find_if(
                  candidates, [&](auto const& c) { return c.r_.t_ == tr; });

              if (candidate == end(candidates)) {
                candidates.emplace_back(
                    run{tr,
                        interval{static_cast<stop_idx_t>(stop_idx),
                                 static_cast<stop_idx_t>(location_seq.size())}},
                    location_seq.size());
                candidate = end(candidates) - 1;
              }

              candidate->call_matches_.push_back(
                  {.vdv_call_ = vdv_call_idx_t{call},
                   .stop_idx_ = static_cast<stop_idx_t>(stop_idx),
                   .score_ = static_cast<std::uint32_t>(local_score)});

              no_transport_found_at_stop = false;
            }
          }
        }
      }
    }
    if (no_transport_found_at_stop) {
      ++stats.no_transport_found_at_stop_;
    }
  }

  for (auto& c : candidates) {
    c.align();
    c.line_match_ = line_matches(
        tt_, vdv_id.line_, run{.t_ = c.r_.t_, .stop_range_ = c.matched_stops_});
  }

  utl::sort(candidates);

  auto const match_threshold =
      is_complete_run ? kFirstMatchThreshold : kFirstMatchThresholdIncomplete;
  auto const n_counted =
      !candidates.empty() && candidates.front().line_match_
          ? std::max(static_cast<std::uint32_t>(utl::count_if(
                         vdv_stops,
                         [](auto const& s) {
                           return s.l_ != location_idx_t::invalid();
                         })),
                     std::min(std::uint32_t{2U}, vdv_stops.size()))
          : vdv_stops.size();
  if (!candidates.empty() &&
      (candidates.front().total() >
       n_counted * kExactMatchScore * match_threshold + kLineMatchBonus)) {
    vdv_trace("match_run(vdv_run_id={})\n", vdv_run_id);
    matches_[vdv_run_id].runs_.emplace_back(candidates.front().r_);
  }

  [[maybe_unused]] auto const candidate_str = [&](candidate const& c) {
    return fmt::format("[line: {}, score: {}, length: {}], dbg: {}",
                       tt_.transport_name(c.r_.t_.t_idx_), c.score_,
                       c.total_length_, tt_.dbg(c.r_.t_.t_idx_));
  };

  if (matches_[vdv_run_id].runs_.empty()) {
    vdv_trace("[vdv_aus] no match for {}, best candidate: {}\n", vdv_run_id,
              candidates.empty() ? "none" : candidate_str(candidates.front()));
  } else {
    ++stats.matched_runs_;
  }
}

void update_event(rt_timetable& rtt,
                  run_stop const& rs,
                  event_type const et,
                  unixtime_t const new_time,
                  rt_data_state const state,
                  std::optional<duration_t>* delay_propagation = nullptr) {
  auto delay = new_time - rs.scheduled_time(et);
  vdv_trace("update [stop_idx: {}, loc={}] {}: {}{}{}\n", rs.stop_idx_,
            rs.get_loc(), et == event_type::kArr ? "ARR" : "DEP",
            rs.scheduled_time(et), delay.count() >= 0 ? "+" : "",
            delay.count());
  if (!rtt.update_time(rs.fr_->rt_, rs.stop_idx_, et, new_time, state)) {
    return;
  }
  rtt.dispatch_delay(*rs.fr_, rs.stop_idx_, et, delay);
  if (delay_propagation != nullptr) {
    *delay_propagation = delay;
  }
}

location_idx_t get_location_with_track(timetable const& tt,
                                       location_idx_t const scheduled,
                                       provider_idx_t const provider,
                                       std::string_view const track) {
  auto const base = tt.base(scheduled);
  auto const has_track = [&](location_idx_t const l) {
    return tt.get_default_translation(tt.locations_.platform_codes_.at(l)) ==
           track;
  };
  if (has_track(base)) {
    return scheduled;
  }

  auto const is_operated_by_provider = [&](route_idx_t const r) {
    return utl::any_of(
        tt.route_transport_ranges_[r], [&](transport_idx_t const t) {
          return utl::any_of(
              tt.transport_section_providers_[t],
              [&](provider_idx_t const p) { return p == provider; });
        });
  };
  auto const parent = tt.locations_.parents_[base];
  auto const is_in_same_station = [&](location_idx_t const l) {
    auto const l_parent = tt.locations_.parents_[l];
    return l_parent == base || (parent != location_idx_t::invalid() &&
                                (l == parent || l_parent == parent));
  };
  auto const has_same_name = [&](location_idx_t const l) {
    return tt.get_default_translation(tt.locations_.names_[l]) ==
           tt.get_default_translation(tt.locations_.names_[base]);
  };
  auto const is_provider_location_with_track = [&](location_idx_t const l) {
    return has_track(l) && (is_in_same_station(l) || has_same_name(l)) &&
           any_route_at(tt, l, is_operated_by_provider);
  };
  auto const is_unserved_station_location_with_track =
      [&](location_idx_t const l) {
        return has_track(l) && is_in_same_station(l) && !any_route_at(tt, l);
      };

  auto const& equivalent = tt.locations_.equivalences_.at(base);
  if (auto const it = utl::find_if(equivalent, is_provider_location_with_track);
      it != end(equivalent)) {
    return *it;
  }
  if (auto const it =
          utl::find_if(equivalent, is_unserved_station_location_with_track);
      it != end(equivalent)) {
    return *it;
  }
  return scheduled;
}

void monotonize(frun& fr, rt_timetable& rtt) {
  vdv_trace("---monotonizing {}, stop_range: [{}, {}[\n", fr.name({}),
            fr.stop_range_.from_, fr.stop_range_.to_);

  auto upper_bound = unixtime_t::max();
  auto const monotonize_event = [&](run_stop const& rs, event_type const et) {
    auto const t = rs.time(et);
    upper_bound = std::min(t, upper_bound);
    update_event(
        rtt, rs, et, upper_bound,
        upper_bound != t ? rt_data_state::kInconsistent : rs.data_state(et));
  };
  for (auto i = stop_idx_t{0U}; i != fr.size(); ++i) {
    auto const rs = run_stop{&fr, static_cast<stop_idx_t>(fr.size() - 1U - i)};
    if (rs.stop_idx_ != fr.size() - 1) {
      monotonize_event(rs, event_type::kDep);
    }
    if (rs.stop_idx_ != 0) {
      monotonize_event(rs, event_type::kArr);
    }
  }
}

void handle_first_last_cancelation(frun& fr, rt_timetable& rtt) {
  auto const cancel_stop = [&](auto& rs) {
    auto& stp = rtt.rt_transport_location_seq_[fr.rt_][rs.stop_idx_];
    stp = stop{stop{stp}.location_idx(), false, false, false, false}.value();
  };

  auto first = fr[0U];
  if (!first.in_allowed()) {
    cancel_stop(first);
  }

  auto last = fr[static_cast<stop_idx_t>(fr.stop_range_.size()) - 1U];
  if (!last.out_allowed()) {
    cancel_stop(last);
  }
}

void updater::update_run(rt_timetable& rtt,
                         run const& r,
                         vector<vdv_stop> const& vdv_stops,
                         bool const is_complete_run,
                         statistics& stats) {
  auto fr = rt::frun(tt_, &rtt, r);
  if (!fr.is_rt()) {
    if (!rtt.is_in_rt_interval(tt_, fr.t_)) {
      log(log_lvl::debug, "vdv_update.outside_rt_interval",
          "run outside of real-time interval {} "
          "(src={}, trip_id={}, dep={}), skipping",
          rtt.rt_interval(), src_idx_,
          tt_.trip_id_strings_[fr.trip_idx()].view(),
          fr[0].scheduled_time(event_type::kDep));
      ++stats.runs_outside_rt_interval_;
      return;
    }
    fr.rt_ = rtt.add_rt_transport(src_idx_, tt_, fr.t_);
  } else {
    rtt.rt_transport_is_cancelled_.set(to_idx(fr.rt_), false);
  }

  auto delay = std::optional<duration_t>{};

  auto const propagate_delay = [&](auto const& rs, event_type et) {
    vdv_trace("propagate [stop_idx: {}, loc: {}] {}: {}{}{}\n", rs.stop_idx_,
              rs.get_loc(), et == event_type::kArr ? "ARR" : "DEP",
              rs.scheduled_time(et), delay->count() >= 0 ? "+" : "",
              delay->count());
    if (rtt.update_time(fr.rt_, rs.stop_idx_, et,
                        rs.scheduled_time(et) + *delay,
                        rt_data_state::kPropagated)) {
      rtt.dispatch_delay(fr, rs.stop_idx_, et, *delay);
    }
    ++stats.propagated_delays_;
  };

  auto unmatched_stops = std::vector<stop_idx_t>{};
  auto const set_unmatched_stops_inconsistent = [&]() {
    for (auto const stop_idx : unmatched_stops) {
      if (stop_idx != 0) {
        rtt.set_data_state(fr.rt_, stop_idx, event_type::kArr,
                           rt_data_state::kInconsistent);
      }
      if (stop_idx != fr.stop_range_.to_ - 1) {
        rtt.set_data_state(fr.rt_, stop_idx, event_type::kDep,
                           rt_data_state::kInconsistent);
      }
    }
  };

  auto cursor = begin(vdv_stops);
  auto skipped_stops = std::vector<vdv_stop>{};
  auto const print_skipped_stops = [&]() {
    for (auto const& s [[maybe_unused]] : skipped_stops) {
      ++stats.skipped_vdv_stops_;
      vdv_trace("skipped vdv stop: {}\n", loc{tt_, s.l_});
    }
  };

  auto const is_match = [&](stop_idx_t const i, auto const call) {
    auto const l = fr[i].get_location_idx();
    if (!matches(tt_, nullptr, routing::location_match_mode::kEquivalent, l,
                 call->l_)) {
      return false;
    }
    auto const root = tt_.locations_.get_root_idx(l);
    auto const call_root = tt_.locations_.get_root_idx(call->l_);
    if (root == call_root) {
      return true;
    }
    auto const succ_stops =
        interval{std::size_t{i} + 1U,
                 std::min(std::size_t{i} + kRootMatchWindow + 1U,
                          static_cast<std::size_t>(fr.stop_range_.size()))};
    auto const succ_calls = std::span{call + 1, end(vdv_stops)}.first(
        std::min(kRootMatchWindow,
                 static_cast<std::size_t>(end(vdv_stops) - (call + 1))));
    return utl::none_of(succ_stops,
                        [&](std::size_t const j) {
                          return tt_.locations_.get_root_idx(
                                     fr[static_cast<stop_idx_t>(j)]
                                         .get_location_idx()) == call_root;
                        }) &&
           utl::none_of(succ_calls, [&](auto const& c) {
             return c.l_ != location_idx_t::invalid() &&
                    tt_.locations_.get_root_idx(c.l_) == root;
           });
  };

  vdv_trace("---updating {}, stop_range: [{}, {}[\n", fr.name({}),
            fr.stop_range_.from_, fr.stop_range_.to_);
  for (auto i = stop_idx_t{0U}; i != fr.stop_range_.size(); ++i) {
    auto const rs = fr[i];
    auto matched_arr = false;
    auto matched_dep = false;
    skipped_stops.clear();
    for (auto vdv_stop = cursor; vdv_stop != end(vdv_stops); ++vdv_stop) {
      if (vdv_stop->l_ != location_idx_t::invalid() && is_match(i, vdv_stop)) {
        if (rs.stop_idx_ != 0 && vdv_stop->arr_.has_value() &&
            (static_cast<std::uint32_t>(std::abs(
                 (vdv_stop->arr_.value() - rs.scheduled_time(event_type::kArr))
                     .count())) <= kAllowedTimeDiscrepancy)) {
          matched_arr = true;
          if (vdv_stop->rt_arr_.has_value()) {
            update_event(rtt, rs, event_type::kArr, *vdv_stop->rt_arr_,
                         vdv_stop->is_recorded_ ? rt_data_state::kObserved
                                                : rt_data_state::kPredicted,
                         &delay);
            ++stats.updated_events_;
          }
          if (vdv_stop->arr_track_.has_value()) {
            rtt.set_track(fr.rt_, rs.stop_idx_, event_type::kArr,
                          *vdv_stop->arr_track_);
          }
        }

        if (rs.stop_idx_ != fr.stop_range_.to_ - 1 &&
            vdv_stop->dep_.has_value() &&
            static_cast<std::uint32_t>(std::abs(
                (vdv_stop->dep_.value() - rs.scheduled_time(event_type::kDep))
                    .count())) <= kAllowedTimeDiscrepancy) {
          matched_dep = true;
          if (vdv_stop->rt_dep_.has_value()) {
            update_event(rtt, rs, event_type::kDep, *vdv_stop->rt_dep_,
                         vdv_stop->is_recorded_ ? rt_data_state::kObserved
                                                : rt_data_state::kPredicted,
                         &delay);
            ++stats.updated_events_;
          }
          if (vdv_stop->dep_track_.has_value()) {
            rtt.set_track(fr.rt_, rs.stop_idx_, event_type::kDep,
                          *vdv_stop->dep_track_);
          }
        }

        if (matched_arr || matched_dep) {  // stop change
          auto& stp = rtt.rt_transport_location_seq_[fr.rt_][rs.stop_idx_];
          auto const in_allowed_update = !vdv_stop->in_forbidden_ &&
                                         !vdv_stop->passing_through_ &&
                                         !vdv_stop->dep_canceled_;
          auto const out_allowed_update = !vdv_stop->out_forbidden_ &&
                                          !vdv_stop->passing_through_ &&
                                          !vdv_stop->arr_canceled_;

          stp = stop{stop{stp}.location_idx(), in_allowed_update,
                     out_allowed_update,
                     rs.get_scheduled_stop().in_allowed_wheelchair() &&
                         in_allowed_update,
                     rs.get_scheduled_stop().out_allowed_wheelchair() &&
                         out_allowed_update}
                    .value();

          auto const track = matched_dep && vdv_stop->dep_track_.has_value()
                                 ? vdv_stop->dep_track_
                             : matched_arr ? vdv_stop->arr_track_
                                           : std::nullopt;
          if (track.has_value() && !track->empty()) {
            auto const track_location = get_location_with_track(
                tt_, rs.get_scheduled_stop().location_idx(),
                rs.get_provider_idx(matched_dep ? event_type::kDep
                                                : event_type::kArr),
                *track);
            if (rtt.base(rtt.stop_location(fr.rt_, rs.stop_idx_)) !=
                tt_.base(track_location)) {
              vdv_trace("track change [stop_idx: {}]: {} -> {}\n", rs.stop_idx_,
                        loc{tt_, stop{stp}.location_idx()},
                        loc{tt_, track_location});
              rtt.update_stop_location(fr.rt_, rs.stop_idx_, track_location);
              rtt.dispatch_stop_change(fr, rs.stop_idx_, stop{stp});
            }
          }

          cursor = vdv_stop + 1;
          print_skipped_stops();
          break;
        }
      }
      skipped_stops.emplace_back(*vdv_stop);
    }
    if (!matched_arr && !matched_dep && is_complete_run &&
        rs.stop_idx_ < vdv_stops.size()) {
      vdv_trace("missing gtfs stop at stop_idx = {}: {}\n", rs.stop_idx_,
                rs.get_loc());
    }
    if (delay) {
      if (rs.stop_idx_ != 0 && !matched_arr) {
        propagate_delay(rs, event_type::kArr);
      }
      if (rs.stop_idx_ != fr.stop_range_.to_ - 1 && !matched_dep) {
        propagate_delay(rs, event_type::kDep);
      }
    }
    if (matched_arr || matched_dep) {
      if (!skipped_stops.empty()) {
        set_unmatched_stops_inconsistent();
      }
      unmatched_stops.clear();
    } else if (delay) {
      unmatched_stops.push_back(rs.stop_idx_);
    }
  }

  if (cursor != end(vdv_stops)) {
    set_unmatched_stops_inconsistent();
  }
  while (cursor != end(vdv_stops)) {
    vdv_trace("excess vdv stop: [id: {}, name: {}]\n", cursor->id_,
              loc{tt_, cursor->l_});
    ++stats.excess_vdv_stops_;
    ++cursor;
  }

  handle_first_last_cancelation(fr, rtt);
  auto const n_not_cancelled_stops = utl::count_if(
      rtt.rt_transport_location_seq_[fr.rt_],
      [](stop::value_type const s) { return !stop{s}.is_cancelled(); });
  if (n_not_cancelled_stops <= 1U) {
    rtt.cancel_run(fr);
  }

  if (!fr.is_cancelled()) {
    monotonize(fr, rtt);
  }
}

std::optional<updater::run_id> updater::resolve_run_id(
    pugi::xml_node const vdv_run) {
  switch (format_) {
    case xml_format::kVdv: {
      auto const run = val(vdv_run, "FahrtRef", "FahrtID", "FahrtBezeichner");
      auto const day = val(vdv_run, "FahrtRef", "FahrtID", "Betriebstag");
      return run_id{
          .full_ = fmt::format("{}{}", run, day),
          .run_ = run,
          .date_ = day,
      };
    }

    case xml_format::kSiri:
    case xml_format::kSiriJson: [[fallthrough]];
    default: {
      auto const dated_vehicle_journey_ref =
          child(vdv_run, "DatedVehicleJourneyRef");
      if (!dated_vehicle_journey_ref.empty()) {
        auto const run = dated_vehicle_journey_ref.child_value();
        return run_id{
            .full_ = run,
            .run_ = run,
        };
      }

      auto const framed_vehicle_journey_ref =
          child(vdv_run, "FramedVehicleJourneyRef");
      if (!framed_vehicle_journey_ref.empty()) {
        auto const run =
            val(framed_vehicle_journey_ref, "DatedVehicleJourneyRef");
        auto const day = val(framed_vehicle_journey_ref, "DataFrameRef");
        return run_id{
            .full_ = fmt::format("{}{}", run, day),
            .run_ = run,
            .date_ = day,
        };
      }

      return std::nullopt;
    }
  }
};

void updater::process_vdv_run(rt_timetable& rtt,
                              pugi::xml_node const vdv_run,
                              statistics& stats) {
  ++stats.total_runs_;
  auto const is_complete_run = *get_opt_bool(
      vdv_run,
      format_ == xml_format::kVdv ? "Komplettfahrt" : "IsCompleteStopSequence",
      false);
  if (is_complete_run) {
    ++stats.complete_runs_;
  }

  auto vdv_stops = resolve_stops(vdv_run, stats);
  auto id = resolve_run_id(vdv_run);
  if (!id.has_value()) {
    vdv_trace("vdv run without id: {}\n", vdv_run.value());
    return;
  }
  id->line_ = resolve_line(vdv_run, is_vdv(format_));

  auto const& vdv_run_id = id->full_;

  if (vdv_stops.empty()) {
    ++stats.runs_without_stops_;
    vdv_trace("vdv run without stops: {}\n", vdv_run_id);
    return;
  }

  auto const seen_before = matches_.contains(vdv_run_id);
  if (!seen_before) {
    ++stats.unique_runs_;
    if (is_complete_run) {
      match_run(*id, vdv_stops, stats, is_complete_run);
    } else {
      ++stats.incomplete_not_seen_before_;
      match_run(*id, vdv_stops, stats, is_complete_run);
      matches_[vdv_run_id].only_saw_incomplete_ = true;
    }
  }

  if (seen_before && is_complete_run &&
      matches_[vdv_run_id].only_saw_incomplete_) {
    ++stats.complete_after_incomplete_;
    match_run(*id, vdv_stops, stats, is_complete_run);
    matches_[vdv_run_id].only_saw_incomplete_ = false;
  } else if (seen_before && vdv_stops.size() > matches_[vdv_run_id].n_stops_) {
    ++stats.rematched_on_more_stops_;
    auto const only_saw_incomplete = matches_[vdv_run_id].only_saw_incomplete_;
    match_run(*id, vdv_stops, stats, is_complete_run);
    matches_[vdv_run_id].only_saw_incomplete_ = only_saw_incomplete;
  }

  auto const& runs = matches_[vdv_run_id].runs_;
  for (auto& r : runs) {
    auto const cancelled_run_selector =
        format_ == xml_format::kVdv ? "FaelltAus" : "Cancellation";
    if (get_opt_bool(vdv_run, cancelled_run_selector, false).value()) {
      rtt.cancel_run(frun{tt_, &rtt, r});
      ++stats.cancelled_runs_;
    } else {
      update_run(rtt, r, vdv_stops, is_complete_run, stats);
    }
  }

  stats.found_runs_ += runs.empty() ? 0U : 1U;

  matches_[vdv_run_id].last_accessed_ =
      std::chrono::time_point_cast<std::chrono::seconds>(
          std::chrono::system_clock::now());
}

void updater::affects_alerts(rt_timetable& rtt,
                             pugi::xml_node const affects,
                             alert_idx_t const alert) {
  for (auto affected_run :
       children(affects, "VehicleJourneys", "AffectedVehicleJourney")) {
    auto const vdv_run_id = resolve_run_id(affected_run);
    if (!vdv_run_id.has_value()) {
      continue;
    }

    auto const run_id = vdv_run_id->full_;
    auto const seen_before = matches_.contains(run_id);
    if (!seen_before) {
      continue;
    }

    for (auto const r : matches_[run_id].runs_) {
      auto fr = frun{tt_, &rtt, r};

      // NOTE: A realtime trip doesn't exist for cancelled trips, for example.
      if (!fr.is_rt()) {
        fr.rt_ = rtt.add_rt_transport(src_idx_, tt_, fr.t_);
      }

      rtt.alerts_.rt_transport_[fr.rt_].push_back(
          {location_idx_t::invalid(), alert});
    }
  }

  for (auto const affected_network :
       children(affects, "Networks", "AffectedNetwork")) {
    for (auto const affected_line :
         children(affected_network, "AffectedLine")) {
      auto const line = val(affected_line, "LineRef");
      auto const route_id = tt_.route_ids_[src_idx_].ids_.find(line);
      if (!route_id.has_value()) {
        continue;
      }
      rtt.alerts_.route_id_.push_back(
          {{src_idx_, *route_id},
           {direction_id_t::invalid(), location_idx_t::invalid(), alert}});
    }
  }

  for (auto const affected_stop_place :
       children(affects, "StopPlaces", "AffectedStopPlace")) {
    auto const stop_place_ref = val(affected_stop_place, "StopPlaceRef");
    auto const stop = tt_.find(location_id{stop_place_ref, src_idx_})
                          .value_or(location_idx_t::invalid());
    if (stop == location_idx_t::invalid()) {
      continue;
    }
    rtt.alerts_.location_.push_back({stop, alert});
  }
}

void updater::process_vdv_alert(rt_timetable& rtt,
                                pugi::xml_node const vdv_alert) {
  auto& alerts = rtt.alerts_;
  auto affects = child(vdv_alert, "Affects");

  auto const alert_idx = alert_idx_t{alerts.communication_period_.size()};

  affects_alerts(rtt, affects, alert_idx);

  auto& s = alerts.strings_;

  auto const to_translation = [&](string const& x) {
    return alert_translation{.text_ = s.store(x),
                             .language_ = alert_str_idx_t::invalid()};
  };

  // TODO: Support multiple
  auto const validity_period = child(vdv_alert, "ValidityPeriod");

  auto const validity_period_start =
      get_opt_time_siri(validity_period, "StartTime")
          .value_or(unixtime_t::min());

  auto const validity_period_end =
      get_opt_time_siri(validity_period, "EndTime").value_or(unixtime_t::max());

  auto const publication_window = child(vdv_alert, "PublicationWindow");
  auto const publication_window_start =
      get_opt_time_siri(publication_window, "StartTime")
          .value_or(validity_period_start);

  auto const publication_window_end =
      get_opt_time_siri(publication_window, "EndTime")
          .value_or(validity_period_end);

  alerts.communication_period_.emplace_back(
      {interval{validity_period_start, validity_period_end}});
  alerts.impact_period_.emplace_back(
      {interval{publication_window_start, publication_window_end}});

  alerts.cause_detail_.emplace_back(std::initializer_list<alert_translation>{});
  alerts.effect_detail_.emplace_back(
      std::initializer_list<alert_translation>{});

  if (!vdv_alert.child("InfoLinks").empty()) {
    alerts.url_.emplace_back({to_translation(val(vdv_alert, "InfoLinks"))});
  } else {
    alerts.url_.emplace_back(std::initializer_list<alert_translation>{});
  }

  alerts.header_text_.emplace_back({to_translation(val(vdv_alert, "Summary"))});
  alerts.description_text_.emplace_back(
      {to_translation(val(vdv_alert, "Description"))});

  alerts.tts_header_text_.emplace_back(
      std::initializer_list<alert_translation>{});
  alerts.tts_description_text_.emplace_back(
      std::initializer_list<alert_translation>{});
  alerts.image_alternative_text_.emplace_back(
      std::initializer_list<alert_translation>{});

  alerts.image_.emplace_back(std::initializer_list<localized_image>{});
  alerts.cause_.emplace_back(alert_cause::kUnknownCause);
  alerts.effect_.emplace_back(alert_effect::kNoEffect);
  alerts.severity_level_.emplace_back(alert_severity::kInfo);
}

void updater::clean_up() {
  auto const now = std::chrono::time_point_cast<std::chrono::seconds>(
      std::chrono::system_clock::now());
  std::erase_if(matches_, [&](auto const& i) {
    auto const& [vdv_id, match] = i;
    return now - match.last_accessed_ > kMatchRetention;
  });
  last_cleanup = now;
}

statistics updater::update(rt_timetable& rtt, pugi::xml_document const& doc) {
  if (std::chrono::system_clock::now() - last_cleanup > kCleanUpInterval) {
    clean_up();
  }

  auto stats = statistics{};

  auto const process = [&](pugi::xml_node const vdv_run) {
    if (*get_opt_bool(vdv_run, is_vdv(format_) ? "Zusatzfahrt" : "ExtraJourney",
                      false)) {
#ifdef VDV_DEBUG
      vdv_trace("unsupported additional run:\n");
      vdv_run.print(std::cout);
#endif
      ++stats.unsupported_additional_runs_;
      return;
    }
    process_vdv_run(rtt, vdv_run, stats);
  };

  switch (format_) {
    case xml_format::kVdv:
      for (auto const vdv_run : children(doc, "IstFahrt")) {
        process(vdv_run);
      }
      for (auto const vdv_run : children(doc, "AUSNachricht", "IstFahrt")) {
        process(vdv_run);
      }
      for (auto const vdv_run :
           children(doc, "DatenAbrufenAntwort", "AUSNachricht", "IstFahrt")) {
        process(vdv_run);
      }
      break;

    case xml_format::kSiri:
    case xml_format::kSiriJson:
    default:
      for (auto const vdv_run : children(
               doc, "Siri", "ServiceDelivery", "EstimatedTimetableDelivery",
               "EstimatedJourneyVersionFrame", "EstimatedVehicleJourney")) {
        process(vdv_run);
      }
      for (auto const vdv_run : children(doc, "Siri", "ServiceDelivery",
                                         "EstimatedJourneyVersionFrame",
                                         "EstimatedVehicleJourney")) {
        process(vdv_run);
      }
      for (auto const vdv_run : children(doc, "Siri", "ServiceDelivery",
                                         "EstimatedVehicleJourney")) {
        process(vdv_run);
      }
      break;
  }

  auto const sort_alerts = utl::finally{[&]() { rtt.alerts_.sort(); }};
  for (auto const vdv_alert :
       children(doc, "Siri", "ServiceDelivery", "SituationExchangeDelivery",
                "Situations", "PtSituationElement")) {
    process_vdv_alert(rtt, vdv_alert);
  }

  cumulative_stats_ += stats;
  cumulative_stats_.current_matches_total_ = matches_.size();
  cumulative_stats_.current_matches_non_empty_ = [&]() {
    auto n = 0U;
    for (auto const& [_, m] : matches_) {
      n += m.runs_.empty() ? 0U : 1U;
    }
    return n;
  }();

  return stats;
}

}  // namespace nigiri::rt::vdv_aus
