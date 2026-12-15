#include <cmath>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <thread>
#include <tuple>
#include <variant>

#include "boost/program_options.hpp"

#include "cista/hash.h"

#include "date/date.h"

#include "gtfsrt/gtfs-realtime.pb.h"

#include "utl/erase_if.h"
#include "utl/helpers/algorithm.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/logging.h"
#include "nigiri/qa/qa.h"
#include "nigiri/query_generator/generator.h"
#include "nigiri/routing/interval_estimate.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"

#ifndef _WIN32
#include <sys/resource.h>
#endif

using namespace nigiri;
using namespace nigiri::routing;

// "lat_min,lon_min,lat_max,lon_max" or "europe"
std::optional<geo::box> parse_bbox(std::string const& str) {
  if (str == "europe") {
    return geo::box{geo::latlng{36.0, -11.0}, geo::latlng{72.0, 32.0}};
  }
  auto a = geo::latlng{}, b = geo::latlng{};
  auto n = 0;
  return std::sscanf(str.c_str(), "%lf,%lf,%lf,%lf%n", &a.lat_, &a.lng_,
                     &b.lat_, &b.lng_, &n) == 4 &&
                 n == static_cast<int>(str.size())
             ? std::optional{geo::box{a, b}}
             : std::nullopt;
}

// "(lat, lon)"
std::optional<geo::latlng> parse_coord(std::string const& str) {
  auto c = geo::latlng{};
  auto n = 0;
  return std::sscanf(str.c_str(), "(%lf, %lf)%n", &c.lat_, &c.lng_, &n) == 2 &&
                 n == static_cast<int>(str.size())
             ? std::optional{c}
             : std::nullopt;
}

std::vector<nigiri::query_generation::start_dest_query> generate_queries(
    std::uint32_t const n_queries,
    nigiri::timetable const& tt,
    query_generation::generator_settings const& gs,
    std::int64_t const seed) {
  auto qg = seed > -1
                ? query_generation::generator{tt, gs,
                                              static_cast<std::uint32_t>(seed)}
                : query_generation::generator{tt, gs};
  auto queries = std::vector<nigiri::query_generation::start_dest_query>{};
  queries.reserve(n_queries);
  for (auto i = 0U; i != n_queries; ++i) {
    auto const sdq = qg.random_query();
    if (sdq.has_value()) {
      queries.emplace_back(sdq.value());
    }
  }
  return queries;
}

// Range-RAPTOR start time == first trip's departure time
// Pong start time != first trip's departure time
// -> travel time is not measured from departure
// -> give Pong some slack
constexpr auto const kCheckedMaxTravelTime = routing::kMaxTravelTime - 1_days;

// prefix + any of "+nt", "+am", "+ms" -> its McRAPTOR criteria
std::optional<routing::mc_crits> parse_mc_crits(std::string_view algo,
                                                std::string_view const prefix) {
  auto c = routing::mc_crits{};
  if (!algo.starts_with(prefix)) {
    return std::nullopt;
  }
  algo.remove_prefix(prefix.size());
  for (; !algo.empty(); algo.remove_prefix(3U)) {
    if (algo.size() < 3U || algo[0] != '+') {
      return std::nullopt;
    }
    switch (cista::hash(algo.substr(1U, 2U))) {
      case cista::hash("nt"): c.non_transit_ = true; break;
      case cista::hash("am"): c.avoided_modes_ = true; break;
      case cista::hash("ms"): c.mode_switches_ = true; break;
      default: return std::nullopt;
    }
  }
  return c;
}

struct result_set {
  std::string label_;
  routing::mc_crits mc_criteria_{};
  bool pong_{false};
  std::vector<pareto_set<routing::journey>> res_;
  // the interval each search reports as covered (routing_result::interval_)
  std::vector<interval<unixtime_t>> intervals_;
  std::vector<double> latencies_;
};

// --rt_updates n: a GTFS-RT feed (one per source) for n random runs: every 7th
// cancelled, the others delayed by 0-30 min from a random stop on, every 5th of
// those also skipping a later stop
rt_timetable make_rtt(timetable const& tt,
                      std::uint32_t const n_updates,
                      std::uint32_t const seed) {
  auto const days = tt.internal_interval_days();
  auto const n_days = static_cast<unsigned>((days.to_ - days.from_).count());
  auto rtt = rt::create_rt_timetable(tt, days.from_ + date::days{n_days / 2U});
  auto rng = std::mt19937{seed};
  auto const random = [&](unsigned const from, unsigned const to) {
    return std::uniform_int_distribution<unsigned>{from, to - 1U}(rng);
  };

  auto feeds = std::map<source_idx_t, transit_realtime::FeedMessage>{};
  for (auto i = 0U, tries = 0U; i != n_updates && tries != 100U * n_updates;
       ++tries) {
    auto const trip = trip_idx_t{random(0U, tt.n_trips())};
    auto const d = day_idx_t{random(0U, n_days)};
    if (tt.trip_transport_ranges_[trip].empty()) {
      continue;
    }
    auto const [t, stops] = tt.trip_transport_ranges_[trip].front();
    if (stops.size() < 3 || !tt.is_transport_active(t, d) ||
        !rtt.is_in_rt_interval(tt, transport{t, d})) {
      continue;
    }

    auto* const e = feeds[tt.trip_id_src_[trip]].add_entity();
    e->set_id(std::to_string(i));
    auto* const td = e->mutable_trip_update()->mutable_trip();
    td->set_trip_id(std::string{tt.trip_id_strings_[trip].view()});
    td->set_start_date(date::format(
        "%Y%m%d", days.from_ + date::days{to_idx(d)} -
                      tt.transport_first_dep_offset_[t].to_offset().first));
    if (i++ % 7U == 0U) {
      td->set_schedule_relationship(
          transit_realtime::TripDescriptor_ScheduleRelationship_CANCELED);
      continue;
    }
    auto const stop_id = [&](unsigned const s) {
      auto const l = stop{tt.route_location_seq_[tt.transport_route_[t]][s]}
                         .location_idx();
      return std::string{tt.locations_.ids_[l].view()};
    };
    auto const from = random(stops.from_, stops.to_ - 1U);
    auto const delay = static_cast<std::int32_t>(random(0U, 31U)) * 60;
    auto* const delayed = e->mutable_trip_update()->add_stop_time_update();
    delayed->set_stop_id(stop_id(from));
    delayed->mutable_arrival()->set_delay(delay);
    delayed->mutable_departure()->set_delay(delay);
    if (i % 5U == 0U && from + 2U < stops.to_) {
      auto* const skipped = e->mutable_trip_update()->add_stop_time_update();
      skipped->set_stop_id(stop_id(random(from + 1U, stops.to_ - 1U)));
      skipped->set_schedule_relationship(
          transit_realtime::
              TripUpdate_StopTimeUpdate_ScheduleRelationship_SKIPPED);
    }
  }

  for (auto& [src, feed] : feeds) {
    auto* const h = feed.mutable_header();
    h->set_gtfs_realtime_version("2.0");
    h->set_incrementality(
        transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
    h->set_timestamp(static_cast<std::uint64_t>(
        date::sys_seconds{rtt.base_day_}.time_since_epoch().count()));
    std::cout << "rt updates, source " << to_idx(src) << ":\n"
              << rt::gtfsrt_update_msg(tt, rtt, src, "benchmark", feed);
  }
  return rtt;
}

// Problems with a journey's legs (empty: valid): rides of allowed classes and
// footpaths as in the (real-time) timetable, connected, and transfers and the
// McRAPTOR criteria `c` as recomputed from the legs.
std::vector<std::string> leg_problems(timetable const& tt,
                                      rt_timetable const* rtt,
                                      query const& q,
                                      journey const& j,
                                      routing::mc_crits const c) {
  auto problems = std::vector<std::string>{};
  auto const fail = [&]<typename... Args>(fmt::format_string<Args...> f,
                                          Args&&... args) {
    problems.push_back(fmt::format(f, std::forward<Args>(args)...));
  };
  if (j.legs_.empty()) {
    fail("no legs");
    return problems;
  }
  auto const is_ontrip = std::holds_alternative<unixtime_t>(q.start_time_);
  if (is_ontrip ? (j.legs_.front().dep_time_ < j.departure_time() ||
                   j.legs_.back().arr_time_ > j.arrival_time())
                : (j.legs_.front().dep_time_ != j.departure_time() ||
                   j.legs_.back().arr_time_ != j.arrival_time())) {
    fail("legs span {}..{}, journey {}..{}", j.legs_.front().dep_time_,
         j.legs_.back().arr_time_, j.departure_time(), j.arrival_time());
  }
  auto const transfer = [&](location_idx_t const l) {
    return duration_t{adjusted_transfer_time(
        q.transfer_time_settings_, tt.locations_.transfer_time_[l].count())};
  };
  // transfers.txt rules set the changes and walks at their stops (virtual
  // locations, fix_transfer_durations): not the stop's transfer time and
  // footpaths, nor the footpath the search counted as walking
  auto const& is_rule_location = tt.transfer_rules_.is_rule_location_;
  auto const rule_at = [&](location_idx_t const l) {
    return to_idx(l) < is_rule_location.size() && is_rule_location.test(l);
  };
  auto rule_walk = false;

  auto n_rides = 0U;
  auto units = 0U;
  auto avoided = false;
  auto group = routing::mode_switches_dim::kNoGroup;
  auto switches = 0U;
  auto prev_ride_end = std::optional<std::pair<location_idx_t, unixtime_t>>{};
  for (auto i = 0U; i != j.legs_.size(); ++i) {
    auto const& l = j.legs_[i];
    if (l.arr_time_ < l.dep_time_) {
      fail("leg {} ends before it starts", i);
    }
    if (i != 0U) {
      auto const& p = j.legs_[i - 1U];
      if (p.to_ != l.from_ || p.arr_time_ > l.dep_time_) {
        fail("leg {} does not continue leg {} ({} at {} -> {} at {})", i, i - 1,
             tt.locations_.ids_[p.to_].view(), p.arr_time_,
             tt.locations_.ids_[l.from_].view(), l.dep_time_);
      }
    }
    utl::visit(
        l.uses_,
        [&](journey::run_enter_exit const& ree) {
          auto fr = rt::frun{tt, rtt, ree.r_};
          fr.stop_range_ = ree.stop_range_;
          auto const first = fr[0];
          auto const last =
              fr[static_cast<stop_idx_t>(fr.stop_range_.size() - 1U)];
          if (tt.base(first.get_location_idx()) != l.from_ ||
              tt.base(last.get_location_idx()) != l.to_ ||
              first.time(event_type::kDep) != l.dep_time_ ||
              last.time(event_type::kArr) != l.arr_time_) {
            fail("ride {} not as in the timetable", i);
          }
          if (!first.in_allowed() || !last.out_allowed()) {
            fail("ride {} boards or alights where it may not", i);
          }
          if (prev_ride_end.has_value() && prev_ride_end->first == l.from_ &&
              !rule_at(l.from_) &&
              l.dep_time_ - prev_ride_end->second < transfer(l.from_)) {
            fail("ride {}: transfer at {} shorter than {}", i,
                 tt.locations_.ids_[l.from_].view(), transfer(l.from_));
          }
          prev_ride_end = {l.to_, l.arr_time_};
          auto const cl = tt.route_clasz_[tt.transport_route_[fr.t_.t_idx_]];
          if (!is_allowed(q.allowed_claszes_, cl)) {
            fail("ride {}: class {} not allowed", i, static_cast<unsigned>(cl));
          }
          avoided |= is_allowed(q.avoided_claszes_, cl);
          auto const g = routing::mode_switches_dim::group(cl);
          switches = std::min(
              switches +
                  (group != routing::mode_switches_dim::kNoGroup && group != g
                       ? 1U
                       : 0U),
              routing::mode_switches_dim::kMaxSwitches);
          group = g;
          ++n_rides;
        },
        [&](footpath const& fp) {
          if (l.from_ == l.to_) {
            return;  // a same-stop transfer: no walk
          }
          if (rule_at(l.from_) || rule_at(l.to_)) {
            rule_walk = true;
            return;
          }
          auto const fps = tt.locations_.footpaths_out_[q.prf_idx_][l.from_];
          auto const it = utl::find_if(
              fps, [&](footpath const& x) { return x.target() == l.to_; });
          auto const need =
              it == end(fps)
                  ? fp.duration()
                  : duration_t{adjusted_transfer_time(q.transfer_time_settings_,
                                                      it->duration().count())};
          if (it == end(fps) || l.arr_time_ - l.dep_time_ < need) {
            fail("footpath {} {} -> {} not in the timetable or too short", i,
                 tt.locations_.ids_[l.from_].view(),
                 tt.locations_.ids_[l.to_].view());
          }
          units = routing::non_transit_dim::add(
              units,
              static_cast<std::uint32_t>((l.arr_time_ - l.dep_time_).count()));
        },
        [&](offset const& o) {
          units = routing::non_transit_dim::add(
              units, static_cast<std::uint32_t>(o.duration().count()));
        });
  }
  if (n_rides != 0U && j.transfers_ != n_rides - 1U) {
    fail("transfers {} with {} rides", j.transfers_, n_rides);
  }
  if ((c.non_transit_ && !rule_walk &&
       j.non_transit_minutes_ != units * routing::non_transit_dim::kBin) ||
      (c.avoided_modes_ && j.uses_avoided_mode_ != avoided) ||
      (c.mode_switches_ && j.mode_switches_ != switches)) {
    fail("criteria {}/{}/{} recomputed from the legs {}/{}/{}",
         j.non_transit_minutes_, j.uses_avoided_mode_, j.mode_switches_,
         units * routing::non_transit_dim::kBin, avoided, switches);
  }
  return problems;
}

// bmrapp against the range McRAPTOR with the same criteria or more (its front
// over bmrapp's criteria), cut down by the restriction (bmrap_common.h) with
// its own 2-criteria journeys as the anchors, for every journey the reference
// can decide: one anchored at d with n trips iff one of its anchors available
// at d with at most n trips arrives within its covered interval (any anchor it
// never saw arrives later). Differing legs are only counted.
struct restricted_diff {
  std::uint64_t mismatches_{0U}, compared_{0U}, other_legs_{0U};
};
restricted_diff compare_restricted(result_set const& bm,
                                   result_set const& ref,
                                   direction const search_dir) {
  auto const fwd = search_dir == direction::kForward;
  auto const is_better = [&](unixtime_t const a, unixtime_t const b) {
    return fwd ? a < b : a > b;
  };
  auto const c = bm.mc_criteria_;
  auto d = restricted_diff{};
  for (auto i = 0U; i != bm.res_.size(); ++i) {
    auto const& itv = ref.intervals_[i];
    auto const window =
        interval<unixtime_t>{std::max(itv.from_, bm.intervals_[i].from_),
                             std::min(itv.to_, bm.intervals_[i].to_)};
    auto const edge = fwd ? itv.to_ : itv.from_;
    auto const anchors = routing::anchors_of(ref.res_[i]);
    auto const is_ontrip = itv.from_ == itv.to_;
    auto const outside = [&](journey const& j) {
      return fwd ? routing::outside_restriction<direction::kForward>(
                       anchors, routing::triple_of(j))
                 : routing::outside_restriction<direction::kBackward>(
                       anchors, routing::triple_of(j));
    };
    auto const set = [&](pareto_set<journey> const& res, bool const filter) {
      auto v = std::vector<journey const*>{};
      for (auto const& j : res) {
        auto const is_decidable =
            j.travel_time() < kCheckedMaxTravelTime &&
            (is_ontrip || (window.contains(j.start_time_) &&
                           utl::any_of(
                               anchors,
                               [&](routing::triple const& y) {
                                 return !is_better(y.dep_, j.start_time_) &&
                                        y.trips_ <= j.trips() &&
                                        !is_better(edge, y.arr_);
                               })));
        // restricted Pareto set: Pareto-optimal over c in the whole set (one
        // per tie), then restricted
        if (is_decidable &&
            !(filter && (outside(j) || utl::any_of(res, [&](journey const& o) {
                           return o.dominates(j, c) &&
                                  (!j.dominates(o, c) || &o < &j);
                         })))) {
          v.push_back(&j);
        }
      }
      utl::sort(v, [&](journey const* a, journey const* b) {
        return a->criteria(c) < b->criteria(c);
      });
      return v;
    };
    auto const b = set(bm.res_[i], false);
    auto const r = set(ref.res_[i], true);
    auto problems = std::vector<std::string>{};
    d.compared_ += b.size();
    for (auto const* x : b) {
      auto const it = utl::find_if(r, [&](journey const* y) {
        return x->criteria(c) == y->criteria(c);
      });
      if (it == end(r)) {
        problems.push_back(fmt::format("only {}: {}", bm.label_, *x));
      } else if ((*it)->legs_ != x->legs_) {
        ++d.other_legs_;
      }
    }
    for (auto const* y : r) {
      if (utl::none_of(b, [&](journey const* x) {
            return x->criteria(c) == y->criteria(c);
          })) {
        problems.push_back(fmt::format("only {}: {}", ref.label_, *y));
      }
    }
    if (!problems.empty()) {
      fmt::println("query #{} {} vs {}: {} restricted mismatches", i, bm.label_,
                   ref.label_, problems.size());
      for (auto const& p : problems) {
        fmt::println("  === MISMATCH: {} ===", p);
      }
    }
    d.mismatches_ += problems.size();
  }
  return d;
}

// every journey of a cell through leg_problems(); returns the invalid ones
std::uint64_t validate_legs(
    timetable const& tt,
    rt_timetable const* rtt,
    result_set const& cell,
    std::vector<nigiri::query_generation::start_dest_query> const& queries) {
  auto invalid = std::uint64_t{0U};
  for (auto i = 0U; i != cell.res_.size(); ++i) {
    for (auto const& j : cell.res_[i]) {
      if (!j.is_reconstructed_) {
        continue;  // keep_last_ontrip_: past the interval, for compare_results
      }
      auto const problems =
          leg_problems(tt, rtt, queries[i].q_, j, cell.mc_criteria_);
      if (!problems.empty()) {
        if (invalid < 10U) {
          fmt::println("query #{} {}: invalid legs: {}", i, cell.label_,
                       fmt::join(problems, "; "));
        }
        ++invalid;
      }
    }
  }
  return invalid;
}

std::uint64_t compare_results(
    timetable const& tt,
    result_set const& ref,
    result_set const& cmp,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    direction const search_dir,
    unsigned const min_connection_count,
    bool const in_common_interval = false) {
  auto mismatches = std::uint64_t{0U};

  auto const crits = ref.mc_criteria_.is_subset_of(cmp.mc_criteria_)
                         ? ref.mc_criteria_
                         : cmp.mc_criteria_;
  auto const is_pong_vs_range = ref.pong_ != cmp.pong_;

  auto const max_start_window = [&](query const& q) {
    return search_dir == direction::kForward
               ? interval_estimator<direction::kForward>{tt, q}.max_interval()
               : interval_estimator<direction::kBackward>{tt, q}.max_interval();
  };

  auto const n_reconstructed = [](pareto_set<journey> const& set) {
    return static_cast<unsigned>(utl::count_if(
        set, [](journey const& j) { return j.is_reconstructed_; }));
  };

  auto const start_interval = [](pareto_set<journey> const& set) {
    auto r = interval<unixtime_t>{};
    for (auto const& j : set) {
      if (j.is_reconstructed_) {
        r.extend(j.start_time_);
      }
    }
    return r;
  };

  auto const print_front = [](std::string const& name,
                              std::vector<journey const*> const& front) {
    fmt::print("  {}: ", name);
    for (auto const* j : front) {
      fmt::print(
          "[dep={} arr={} transfers={} cost={} avoided_modes={} "
          "mode_switches={}] ",
          j->departure_time(), j->arrival_time(), j->transfers_,
          j->non_transit_minutes_, j->uses_avoided_mode_, j->mode_switches_);
    }
    fmt::println("");
  };

  for (auto i = std::size_t{0U}; i != ref.res_.size(); ++i) {
    auto const& r = ref.res_[i];
    auto const& c = cmp.res_[i];
    auto start_window = max_start_window(queries[i].q_);
    if (in_common_interval) {
      start_window = start_window.intersect(ref.intervals_[i])
                         .intersect(cmp.intervals_[i]);
    }
    auto const common = start_interval(r).intersect(start_interval(c));
    auto const filtered_pareto_front = [&](pareto_set<journey> const& set) {
      auto v = std::vector<journey const*>{};
      for (auto const& j : set) {
        if (j.is_reconstructed_ &&  // last on-trip, used to dominate interval
            j.travel_time() < kCheckedMaxTravelTime &&  // slack for pong
            start_window.contains(j.start_time_) &&  // range search limit
            (!is_pong_vs_range || common.contains(j.start_time_)) &&
            utl::none_of(set, [&](journey const& o) {
              return o.dominates(j, crits) &&
                     (!j.dominates(o, crits) || &o < &j);
            })) {
          v.push_back(&j);
        }
      }
      utl::sort(v, [&](journey const* a, journey const* b) {
        return a->criteria(crits) < b->criteria(crits);
      });
      return v;
    };
    auto const r_front = filtered_pareto_front(r);
    auto const c_front = filtered_pareto_front(c);
    auto const criteria = [&](journey const* j) { return j->criteria(crits); };
    auto misses = std::uint64_t{
        std::ranges::equal(r_front, c_front, {}, criteria, criteria) ? 0U : 1U};

    auto const n_r = n_reconstructed(r);
    auto const n_c = n_reconstructed(c);
    if (is_pong_vs_range) {
      // >= min_connection_count reached by one but not the other
      if (r_front.size() >= min_connection_count &&
          n_c < min_connection_count) {
        misses += min_connection_count - n_c;
      }
      if (c_front.size() >= min_connection_count &&
          n_r < min_connection_count) {
        misses += min_connection_count - n_r;
      }
    }

    if (misses != 0U) {
      fmt::println("query #{} mismatches={} ({} n={}, {} n={})", i, misses,
                   ref.label_, n_r, cmp.label_, n_c);
      print_front(ref.label_, r_front);
      print_front(cmp.label_, c_front);
    }

    mismatches += misses;
  }

  return mismatches;
}

// bmrapp against a 2-criteria cell (bmrap's check): the two scan different
// windows, so within the intersection of the intervals both report, the
// 2-criteria side's (departure, arrival, transfers) front has to be contained
// in bmrapp's journeys and must not be beaten by any of them.
std::uint64_t compare_bmrapp(
    timetable const& tt,
    result_set const& bm,
    result_set const& two,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    direction const search_dir,
    unsigned const min_connection_count) {
  auto const front_dominates = [](journey const& a, journey const& b) {
    return a.departure_time() >= b.departure_time() &&
           a.arrival_time() <= b.arrival_time() && a.transfers_ <= b.transfers_;
  };
  auto const max_window = [&](query const& q) {
    return search_dir == direction::kForward
               ? interval_estimator<direction::kForward>{tt, q}.max_interval()
               : interval_estimator<direction::kBackward>{tt, q}.max_interval();
  };
  auto const filtered = [&](pareto_set<journey> const& set,
                            interval<unixtime_t> const& window) {
    auto v = std::vector<journey const*>{};
    for (auto const& j : set) {
      if (j.is_reconstructed_ && j.travel_time() < kCheckedMaxTravelTime &&
          window.contains(j.start_time_)) {
        v.push_back(&j);
      }
    }
    return v;
  };
  // (departure, arrival, transfers) pareto front of a set, one per tie
  auto const front = [&](std::vector<journey const*> const& v) {
    auto out = std::vector<journey const*>{};
    for (auto const* a : v) {
      if (utl::none_of(v, [&](journey const* b) {
            return front_dominates(*b, *a) &&
                   (!front_dominates(*a, *b) || b < a);
          })) {
        out.push_back(a);
      }
    }
    return out;
  };

  auto mismatches = std::uint64_t{0U};
  for (auto i = std::size_t{0U}; i != bm.res_.size(); ++i) {
    auto window = max_window(queries[i].q_);
    for (auto const& itv : {bm.intervals_[i], two.intervals_[i]}) {
      // on-trip, search.h reports {t, t}: the query minute
      window = {std::max(window.from_, itv.from_),
                std::min(window.to_, std::max(itv.to_, itv.from_ + 1_minutes))};
    }
    if (window.from_ >= window.to_) {
      continue;  // nothing both covered
    }
    auto const b = filtered(bm.res_[i], window);
    auto const t = filtered(two.res_[i], window);

    auto misses = std::uint64_t{0U};
    auto problems = std::vector<std::string>{};
    // under-delivering: the 2-criteria side reaches min_connection_count
    // where bmrapp does not (bmrapp counts criteria variants)
    auto const n_bm = static_cast<unsigned>(utl::count_if(
        bm.res_[i], [](journey const& j) { return j.is_reconstructed_; }));
    if (t.size() >= min_connection_count && n_bm < min_connection_count) {
      misses += min_connection_count - n_bm;
    }
    for (auto const* a : front(t)) {
      if (utl::none_of(b, [&](journey const* x) {
            return a->criteria({}) == x->criteria({});
          })) {
        ++misses;
        problems.push_back(
            fmt::format("{} lacks {} [{}]", bm.label_, two.label_, *a));
      }
      for (auto const* x : b) {
        if (front_dominates(*x, *a) && !front_dominates(*a, *x)) {
          ++misses;
          problems.push_back(fmt::format("{} [{}] beats {} [{}]", bm.label_, *x,
                                         two.label_, *a));
        }
      }
    }
    if (misses != 0U) {
      fmt::println(
          "query #{} mismatches={} ({} n={} itv={}, {} n={} itv={}, compared "
          "in {})",
          i, misses, bm.label_, b.size(), bm.intervals_[i], two.label_,
          t.size(), two.intervals_[i], window);
      for (auto const& p : problems) {
        fmt::println("  === MISMATCH: {} ===", p);
      }
    }
    mismatches += misses;
  }
  return mismatches;
}

// --warmup: each state runs one query before the measurement (serially: perf
// only, a correctness check can skip it)
auto warmup = true;

// one worker thread per state, pulling queries from a shared counter
template <typename WorkerState, typename SearchFn>
std::vector<double> run_load(
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    std::string const& tag,
    std::vector<WorkerState*> const& states,
    SearchFn search_one) {
  if (warmup) {
    for (auto* s : states) {
      search_one(*s, queries.back().q_, queries.size() - 1U);
    }
  }

  auto next = std::atomic<std::size_t>{0};
  auto done = std::atomic<std::size_t>{0};
  auto lat = std::vector<double>(queries.size(), -1.0);
  auto const t0 = std::chrono::steady_clock::now();
  auto workers = std::vector<std::thread>{};
  for (auto* ws : states) {
    workers.emplace_back([&, ws]() {
      for (auto i = next.fetch_add(1); i < queries.size();
           i = next.fetch_add(1)) {
        try {
          auto const q0 = std::chrono::steady_clock::now();
          search_one(*ws, queries[i].q_, i);
          lat[i] = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - q0)
                       .count();
          done.fetch_add(1);
        } catch (std::exception const& e) {
          std::cerr << "q#" << i << " FAILED: " << e.what() << std::endl;
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  auto const d = done.load();
  auto const qps =
      d * 1000.0 / static_cast<double>(std::max<std::int64_t>(ms, 1));

  auto l = lat;
  std::erase_if(l, [](double const x) { return x < 0.0; });
  utl::sort(l);
  auto const q = [&](double const p) {  // nearest rank
    return l.empty() ? 0.0
                     : l[static_cast<std::size_t>(
                             std::max(std::ceil(p * l.size()), 1.0)) -
                         1U];
  };
  auto const avg =
      l.empty() ? 0.0 : std::accumulate(begin(l), end(l), 0.0) / l.size();
  fmt::print(
      "| {:<46} | {:>6.1f} | {:>6.0f} | {:>6.0f} | {:>6.0f} | "
      "{:>6.0f} | {:>6.0f} |\n",
      tag, qps, avg, q(0.50), q(0.90), q(0.99), l.empty() ? 0.0 : l.back());
  return lat;
}

// --stats_path: one JSON line per (cell, query) - latency, result count, the
// query window and covered interval (unix minutes) and the algo stats
auto stats_out = std::ofstream{};

void dump_stats(
    std::string const& tag,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    result_set const& out,
    std::vector<std::map<std::string, std::uint64_t>> const& stats) {
  if (!stats_out.is_open()) {
    return;
  }
  auto const minutes = [](unixtime_t const t) {
    return t.time_since_epoch().count();
  };
  for (auto i = 0U; i != queries.size(); ++i) {
    auto const window = utl::visit(
        queries[i].q_.start_time_,
        [](interval<unixtime_t> const x) { return x; },
        [](unixtime_t const t) { return interval<unixtime_t>{t, t}; });
    auto line = fmt::format(
        R"({{"cell":"{}","i":{},"ms":{:.1f},"n":{},"q":[{},{}],"itv":[{},{}])",
        tag, i, out.latencies_[i], out.res_[i].size(), minutes(window.from_),
        minutes(window.to_), minutes(out.intervals_[i].from_),
        minutes(out.intervals_[i].to_));
    for (auto const& [k, v] : stats[i]) {
      line += fmt::format(R"(,"{}":{})", k, v);
    }
    stats_out << line << "}\n";
  }
  stats_out.flush();
}

template <typename AlgoState>
struct worker_state {
  template <typename... Args>
  explicit worker_state(Args&&... args)
      : rs_{std::make_unique<AlgoState>(std::forward<Args>(args)...)} {}

  search_state ss_;
  std::unique_ptr<AlgoState> rs_;
};

template <typename WorkerState,
          typename Search,
          typename... WorkerStateCtorArgs>
result_set run_cell(
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    result_set out,
    std::vector<unsigned> const& n_parallel,
    Search&& search,
    WorkerStateCtorArgs const&... ctor_args) {
  out.res_.resize(queries.size());
  out.intervals_.resize(queries.size());

  auto states = std::vector<std::unique_ptr<WorkerState>>{};
  for (auto i = 0U; i != *std::max_element(begin(n_parallel), end(n_parallel));
       ++i) {
    states.push_back(std::make_unique<WorkerState>(ctor_args...));
  }

  for (auto const n : n_parallel) {
    auto pool = std::vector<WorkerState*>{};
    for (auto i = 0U; i != n; ++i) {
      pool.push_back(states[i].get());
    }
    auto stats =
        std::vector<std::map<std::string, std::uint64_t>>(queries.size());
    auto const tag = out.label_ + "-" + std::to_string(n);
    out.latencies_ = run_load<WorkerState>(
        queries, tag, pool,
        [&](WorkerState& w, routing::query q, std::size_t const i) {
          auto const r = search(w, std::move(q));
          out.res_[i] = *r.journeys_;
          out.intervals_[i] = r.interval_;
          stats[i] = r.algo_stats_;
        });
    dump_stats(tag, queries, out, stats);
  }

  return out;
}

void print_memory_usage() {
#ifndef _WIN32
  auto r = rusage{};
  getrusage(RUSAGE_SELF, &r);
  std::cout << "\n--- memory usage ---\nrusage.ru_maxrss: "
            << static_cast<double>(r.ru_maxrss) / (1024 * 1024) << " GiB\n";
#endif
}

int main(int argc, char* argv[]) {
  setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);  // line buffering for CI

  namespace bpo = boost::program_options;

  auto tt_path = std::filesystem::path{};
  auto n_queries = std::uint32_t{100U};
  auto gs = query_generation::generator_settings{};
  auto interval_size = duration_t::rep{};
  auto bbox_str = std::string{};
  auto intermodal_start_str = std::string{};
  auto intermodal_dest_str = std::string{};
  auto max_transfers = std::uint32_t{kMaxTransfers};
  auto prf_idx = std::uint32_t{0};
  auto start_coord_str = std::string{};
  auto dest_coord_str = std::string{};
  auto start_loc_val = location_idx_t::value_t{0U};
  auto dest_loc_val = location_idx_t::value_t{0U};
  auto seed = std::int64_t{0};
  auto min_transfer_time = duration_t::rep{};
  auto qa_path = std::filesystem::path{};
  auto stats_path = std::filesystem::path{};
  auto paging = false;
  auto n_rt_updates = std::uint32_t{0U};
  auto intermodal_max_duration = std::uint16_t{0U};
  auto algos = std::vector<std::string>{"range", "pong"};
  auto modes = std::vector<std::string>{"s2s", "c2c"};
  auto dirs = std::vector<std::string>{"fwd"};
  auto threads_v =
      std::vector<unsigned>{std::max(std::thread::hardware_concurrency(), 1U)};
  auto gpu_states_v = std::vector<unsigned>{2U};
#if defined(NIGIRI_CUDA)
  auto mc_limits = routing::gpu::gpu_mcraptor_limits{};
#endif

  bpo::options_description desc("Allowed options");
  desc.add_options()("help,h", "produce this help message")  //
      ("tt_path,p", bpo::value(&tt_path)->required(),
       "path to a binary file containing a serialized nigiri timetable")  //
      ("algo,a", bpo::value(&algos)->multitoken(),
       "algorithms: range | pong | mcraptor[+nt][+am][+ms] | "
       "bmrapp[+nt][+am][+ms], each optionally @cpu | @gpu (default: range "
       "pong; without a suffix on every engine of the build), McRAPTOR "
       "criteria in addition to time and transfers: nt = non-transit minutes, "
       "am = avoided modes, ms = mode switches; bmrapp is the BM-RAPTOR "
       "profile search, which must equal a mcraptor cell with the same "
       "criteria or more (its front over bmrapp's criteria) cut down by the "
       "restricted-set definition (compare_restricted()); every axis is a "
       "vector -- the run is the full cross product of algos (x engines) x "
       "modes x dirs (x threads/states within an engine) against the "
       "once-loaded timetable, one PROFILE throughput/latency line per point; "
       "every cell's legs are validated (leg_problems()) and every cell within "
       "a (mode, dir) is checked pairwise against every other for agreement "
       "on the intersection of the final search intervals, exiting non-zero "
       "on any divergence")  //
      ("modes", bpo::value(&modes)->multitoken(),
       "<start>2<dest> query modes with s = station, c = coordinate: "
       "s2s | s2c | c2s | c2c (default: s2s c2c); c = intermodal offsets "
       "(walk)")  //
      ("dirs", bpo::value(&dirs)->multitoken(),
       "search directions: fwd | bwd | fwd-opp | bwd-opp (default: fwd); bwd "
       "flips the generated queries (start/dest swapped, vias reversed) and "
       "searches backward = arriveBy with the interval as arrival window; the "
       "interval extension flags are forced to the search direction (fwd: "
       "later only, bwd: earlier only), overriding -e/-l; -opp extends against "
       "it instead (fwd: earlier, bwd: later), as a later page does")  //
      ("threads", bpo::value(&threads_v)->multitoken(),
       "CPU worker thread counts to sweep (default: hardware "
       "concurrency)")  //
      ("gpu_states", bpo::value(&gpu_states_v)->multitoken(),
       "concurrent GPU pipeline counts to sweep (default: 2)")  //
#if defined(NIGIRI_CUDA)
      ("mc_et_tasks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.et_tasks_ = x; }),
       "GPU mcraptor state: et task slots per round (default: built in)")  //
      ("mc_bag_pool_blocks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.bag_pool_blocks_ = x; }),
       "GPU mcraptor state: bag pool blocks (default: sized from the "
       "timetable)")  //
      ("mc_breadcrumbs",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.breadcrumbs_ = x; }),
       "GPU mcraptor state: breadcrumb arena per start time (default: sized "
       "from the timetable)")  //
#endif
      ("seed,s", bpo::value<std::int64_t>(&seed)->default_value(seed),
       "query generator RNG seed, -1 for a random seed")  //
      ("num_queries,n", bpo::value(&n_queries)->default_value(n_queries),
       "number of queries to generate/process")(
          "interval_size,i",
          bpo::value<duration_t::rep>(&interval_size)->default_value(60U, "60"),
          "the initial size of the search interval in minutes, set to 0 for "
          "ontrip queries")  //
      ("bounding_box,b", bpo::value<std::string>(&bbox_str),
       "limit randomized locations to a bounding box, "
       "format: lat_min,lon_min,lat_max,lon_max\ne.g., 36.0,-11.0,72.0,32.0\n"
       "(available via \"-b europe\")")  //
      ("intermodal_start",
       bpo::value<std::string>(&intermodal_start_str)->default_value("walk"),
       "first-mile transport mode for coordinate-* --modes: "
       "walk | bicycle | car")  //
      ("intermodal_dest",
       bpo::value<std::string>(&intermodal_dest_str)->default_value("walk"),
       "last-mile transport mode for *-coordinate --modes: "
       "walk | bicycle | car")  //
      ("intermodal_max_duration",
       bpo::value<std::uint16_t>(&intermodal_max_duration)->default_value(0U),
       "longest first/last mile in minutes (0: the mode's default, 15)")  //
      ("max_transfers,t",
       bpo::value<std::uint32_t>(&max_transfers)->default_value(kMaxTransfers),
       "maximum number of transfers during routing")  //
      ("min_connection_count,m",
       bpo::value<std::uint32_t>(&gs.min_connection_count_)->default_value(5U),
       "the minimum number of connections to find with each query")  //
      ("extend_interval_earlier,e",
       bpo::value<bool>(&gs.extend_interval_earlier_)
           ->default_value(true, "true"),
       "allows extension of the search interval into the past")  //
      ("extend_interval_later,l",
       bpo::value<bool>(&gs.extend_interval_later_)
           ->default_value(true, "true"),
       "allows extension of the search interval into the future")  //
      ("profile_idx", bpo::value<std::uint32_t>(&prf_idx)->default_value(0U),
       "footpath profile index")  //
      ("allowed_claszes",
       bpo::value<clasz_mask_t>(&gs.allowed_claszes_)
           ->default_value(routing::all_clasz_allowed()),
       "")  //
      ("min_transfer_time",
       bpo::value<duration_t::rep>(&min_transfer_time)->default_value(0U),
       "minimum transfer time in minutes")  //
      ("transfer_time_factor",
       bpo::value<float>(&gs.transfer_time_settings_.factor_)
           ->default_value(1.0F),
       "multiply all transfer times by this factor")  //
      ("vias", bpo::value<unsigned>(&gs.n_vias_)->default_value(0U),
       "number of via stops")  //
      ("start_coord", bpo::value<std::string>(&start_coord_str),
       "start coordinate for random queries, format: \"(LAT, LON)\", "  //
       "where LAT/LON are given in decimal degrees")  //
      ("dest_coord", bpo::value<std::string>(&dest_coord_str),
       "destination coordinate for random queries, format: \"(LAT, LON)\", "  //
       "where LAT/LON are given in decimal degrees")  //
      ("start_loc", bpo::value<location_idx_t::value_t>(&start_loc_val),
       "start location for random queries")  //
      ("dest_loc", bpo::value<location_idx_t::value_t>(&dest_loc_val),
       "destination location for random queries")  //
      ("stats_path", bpo::value(&stats_path),
       "write per-query latency, interval and algo stats as JSON lines")  //
      ("warmup", bpo::value(&warmup)->default_value(warmup),
       "run each state once before measuring (perf only: skip it for "
       "correctness checks)")  //
      ("rt_updates", bpo::value(&n_rt_updates)->default_value(n_rt_updates),
       "search with a real-time timetable: a synthetic GTFS-RT feed for this "
       "many random runs (seeded), delayed, with skipped stops or "
       "cancelled")  //
      ("paging", bpo::value(&paging)->default_value(paging),
       "per cell (last engine only), also follow motis' page cursors from each "
       "query's reported interval: forth in its extension direction, then back "
       "(prev(next(x)) for fwd), which must equal x on the intersection of "
       "their intervals")  //
      ("qa_path,q", bpo::value(&qa_path),
       "path to write the journey criteria to for qa");
  bpo::variables_map vm;
  bpo::store(bpo::command_line_parser(argc, argv).options(desc).run(), vm);

  // process program options - begin
  if (vm.count("help") != 0U) {
    std::cout << desc << "\n";
    return 0;
  }

  bpo::notify(vm);
  if (!stats_path.empty()) {
    stats_out.open(stats_path);
    utl::verify(stats_out.is_open(), "cannot open {}", stats_path.string());
  }

  std::cout << "loading timetable...\n";
  auto tt = *nigiri::timetable::read(tt_path);
  tt.resolve();

  gs.interval_size_ = duration_t{interval_size};

  if (!bbox_str.empty()) {
    gs.bbox_ = parse_bbox(bbox_str);
    if (!gs.bbox_.has_value()) {
      std::cout << "Error: malformed bounding box input\n";
      return 1;
    }
  }

  // transport modes of the first/last mile for coordinate-* / *-coordinate
  // --modes (the match modes themselves come from the mode tokens)
  auto const intermodal_start_mode =
      query_generation::to_transport_mode(intermodal_start_str);
  auto const intermodal_dest_mode =
      query_generation::to_transport_mode(intermodal_dest_str);
  if (!intermodal_start_mode || !intermodal_dest_mode) {
    std::cerr << "Error: unknown intermodal start/dest mode\n";
    return 1;
  }
  gs.start_mode_ = *intermodal_start_mode;
  gs.dest_mode_ = *intermodal_dest_mode;
  if (intermodal_max_duration != 0U) {
    gs.start_mode_.max_duration_ = intermodal_max_duration;
    gs.dest_mode_.max_duration_ = intermodal_max_duration;
  }

  gs.max_transfers_ = max_transfers > std::numeric_limits<std::uint8_t>::max()
                          ? std::numeric_limits<std::uint8_t>::max()
                          : max_transfers;

  gs.transfer_time_settings_.min_transfer_time_ = duration_t{min_transfer_time};
  gs.transfer_time_settings_.default_ =
      min_transfer_time == 0U && gs.transfer_time_settings_.factor_ == 1.0F;

  if (vm.count("profile_idx") != 0) {
    if (prf_idx >= kNProfiles) {
      std::cout << "Error: profile idx exceeds numeric limits\n";
      return 1;
    }
    gs.prf_idx_ = prf_idx;
  }

  if (!start_coord_str.empty()) {
    gs.start_match_mode_ = location_match_mode::kIntermodal;
    auto const start_coord = parse_coord(start_coord_str);
    if (start_coord.has_value()) {
      gs.start_ = start_coord.value();
    } else {
      std::cout << "Error: Invalid start coordinate\n";
      return 1;
    }
  }

  if (!dest_coord_str.empty()) {
    gs.dest_match_mode_ = location_match_mode::kIntermodal;
    auto const dest_coord = parse_coord(dest_coord_str);
    if (dest_coord.has_value()) {
      gs.dest_ = dest_coord.value();
    } else {
      std::cout << "Error: Invalid destination coordinate\n";
      return 1;
    }
  }

  if (start_loc_val != 0U) {
    gs.start_match_mode_ = location_match_mode::kEquivalent;
    gs.start_ = location_idx_t{start_loc_val};
  }

  if (dest_loc_val != 0U) {
    gs.dest_match_mode_ = location_match_mode::kEquivalent;
    gs.dest_ = location_idx_t{dest_loc_val};
  }
  // process program options - end

  // ---- benchmark matrix: algos (x engines) x modes x dirs (x threads/states)
  for (auto const& d : dirs) {
    if (d != "fwd" && d != "bwd" && d != "fwd-opp" && d != "bwd-opp") {
      std::cerr << "invalid dir \"" << d
                << "\", expected fwd | bwd | fwd-opp | bwd-opp\n";
      return 1;
    }
  }

#if defined(NIGIRI_CUDA)
  auto const all_engines = std::vector<std::string>{"cpu", "gpu"};
#else
  auto const all_engines = std::vector<std::string>{"cpu"};
#endif
  struct algo_engines {
    std::string algo_;
    std::vector<std::string> engines_;
  };
  auto runs = std::vector<algo_engines>{};
  for (auto const& a : algos) {
    auto const at = a.find('@');
    auto const algo = a.substr(0U, at);
    if (algo != "range" && algo != "pong" &&
        !parse_mc_crits(algo, "mcraptor") && !parse_mc_crits(algo, "bmrapp")) {
      std::cerr << "invalid algo \"" << a
                << "\", expected range | pong | mcraptor[+nt][+am][+ms] | "
                   "bmrapp[+nt][+am][+ms], optionally @cpu | @gpu\n";
      return 1;
    }
    auto const engine =
        at == std::string::npos ? std::string{} : a.substr(at + 1U);
    if (!engine.empty() && utl::find(all_engines, engine) == end(all_engines)) {
      std::cerr << "invalid engine in \"" << a
                << "\", expected @cpu | @gpu (NIGIRI_CUDA builds only)\n";
      return 1;
    }
    runs.push_back({algo, engine.empty() ? all_engines
                                         : std::vector<std::string>{engine}});
  }

  if (paging && interval_size == 0) {
    std::cerr << "--paging requires --interval_size > 0\n";
    return 1;
  }

  for (auto const& m : modes) {
    auto const sc = std::string_view{"sc"};
    if (m.size() != 3U || m[1] != '2' || !sc.contains(m[0]) ||
        !sc.contains(m[2])) {
      std::cerr << "invalid mode \"" << m
                << "\", expected s2s | s2c | c2s | c2c\n";
      return 1;
    }
  }

  auto rtt = std::optional<rt_timetable>{};
  if (n_rt_updates != 0U) {
    rtt.emplace(make_rtt(
        tt, n_rt_updates,
        seed < 0 ? std::random_device{}() : static_cast<std::uint32_t>(seed)));
  }
  auto const* const rtt_ptr = rtt.has_value() ? &*rtt : nullptr;

#if defined(NIGIRI_CUDA)
  auto gpu_tt = std::optional<routing::gpu::gpu_timetable>{};
  if (utl::any_of(runs, [](algo_engines const& r) {
        return utl::find(r.engines_, "gpu") != end(r.engines_);
      })) {
    gpu_tt.emplace(tt);
    if (rtt.has_value()) {
      rtt->gpu_rtt_.ptr_ = routing::gpu::make_gpu_rtt(tt, *rtt);
    }
  }
#endif

  auto const get_mode = [](char const m) {
    return m == 's' ? location_match_mode::kEquivalent
                    : location_match_mode::kIntermodal;
  };

  // PRINT TABLE HEADER
  fmt::print("| {:<46} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} |\n",
             "config", "q/s", "avg ms", "median", "q90", "q99", "max");
  fmt::print(
      "| {0:-<46} | {0:->5}: | {0:->5}: | {0:->5}: | {0:->5}: | "
      "{0:->5}: | {0:->5}: |\n",
      "");

  // threw (q#i FAILED): the comparisons skip its empty result
  auto const n_failed = [](result_set const& c) {
    return static_cast<std::uint64_t>(
        utl::count_if(c.latencies_, [](double const ms) { return ms < 0.0; }));
  };

  auto summary = std::vector<std::string>{};
  auto total = std::uint64_t{0U};
  auto qa_cell = std::optional<result_set>{};
  auto qa_n_cpu_cells = 0U;

  // COMBINE ALL SELECTED MODES: s2s|c2c|...
  for (auto const& mode : modes) {
    auto rs = gs;
    rs.start_match_mode_ = get_mode(mode[0]);
    rs.dest_match_mode_ = get_mode(mode[2]);

    auto const fwd_qs = generate_queries(n_queries, tt, rs, seed);
    if (fwd_qs.empty()) {
      std::cerr << "no queries generated for mode " << mode << "\n";
      return 1;
    }

    // ... WITH ALL SELECTED DIRS: fwd|bwd
    for (auto const& dir_str : dirs) {
      auto const dir = dir_str.starts_with("fwd") ? direction::kForward
                                                  : direction::kBackward;
      // extend against the search direction (bmrapp's opposed path)
      auto const opposed = dir_str.ends_with("-opp");

      auto qs = fwd_qs;
      for (auto& sdq : qs) {
        if (dir == direction::kBackward) {
          sdq.q_.flip_dir();
        }
        sdq.q_.extend_interval_earlier_ =
            (dir == direction::kBackward) != opposed;
        sdq.q_.extend_interval_later_ = (dir == direction::kForward) != opposed;
        sdq.q_.keep_last_ontrip_ = true;  // for compare_results
      }

      auto cells = std::vector<result_set>{};
      for (auto const& r : runs) {
        auto const& algo = r.algo_;
        // pong is a range algorithm: on-trip (-i 0) runs search.h, as in motis
        auto const use_pong = algo == "pong" && interval_size != 0;
        auto const bmrapp_mc = parse_mc_crits(algo, "bmrapp");
        auto const parsed_mc = parse_mc_crits(algo, "mcraptor");
        auto const use_bmrap = bmrapp_mc.has_value();
        auto const is_mc = parsed_mc.has_value() || use_bmrap;
        auto const mc =
            bmrapp_mc.value_or(parsed_mc.value_or(routing::mc_crits{}));
        auto const label =
            mode + "-" + dir_str + "-" +
            (use_bmrap ? algo
                       : (is_mc ? "mcraptor" : algo) +
                             std::string{mc.non_transit_ ? "+nt" : ""} +
                             (mc.avoided_modes_ ? "+am" : "") +
                             (mc.mode_switches_ ? "+ms" : ""));

        auto const run = [&]<typename AlgoState, typename Criteria = void>(
                             decltype(qs) const& qv, std::string const& engine,
                             std::vector<unsigned> const& n_parallel,
                             auto const&... ctor_args) {
          return run_cell<worker_state<AlgoState>>(
              qv,
              result_set{.label_ = label + "-" + engine,
                         .mc_criteria_ = mc,
                         .pong_ = (use_pong && qv.front().q_.is_aligned(dir)) ||
                                  use_bmrap},
              n_parallel,
              [&](worker_state<AlgoState>& w,
                  routing::query q) -> routing::routing_result {
                if constexpr (std::is_void_v<Criteria>) {
                  // Criteria = void => plain bi-criteria
                  return use_pong && q.is_aligned(dir)
                             ? routing::pong_search(tt, rtt_ptr, w.ss_, *w.rs_,
                                                    std::move(q), dir)
                             : routing::raptor_search(tt, rtt_ptr, w.ss_,
                                                      *w.rs_, std::move(q),
                                                      dir);
                } else {
                  // Criteria != void => McRAPTOR (or bmrapp)
                  if (use_bmrap) {
                    return routing::bmrap_search<Criteria>(
                        tt, rtt_ptr, w.ss_, *w.rs_, std::move(q), dir);
                  }
                  return routing::raptor_search<Criteria>(
                      tt, rtt_ptr, w.ss_, *w.rs_, std::move(q), dir);
                }
              },
              ctor_args...);
        };

        auto const run_engine = [&](std::string const& engine,
                                    decltype(qs) const& qv,
                                    std::string const& suffix) {
#if defined(NIGIRI_CUDA)
          if (engine == "gpu") {
            return is_mc
                       ? routing::with_mc_criteria(
                             mc,
                             [&](auto c) {
                               return run.template operator()<
                                   routing::gpu::gpu_raptor_state, decltype(c)>(
                                   qv, engine + suffix, gpu_states_v, *gpu_tt,
                                   mc_limits);
                             })
                       : run.template
                         operator()<routing::gpu::gpu_raptor_state>(
                             qv, engine + suffix, gpu_states_v, *gpu_tt);
          }
#endif
          return is_mc ? routing::with_mc_criteria(
                             mc,
                             [&](auto c) {
                               return run.template
                               operator()<routing::raptor_state, decltype(c)>(
                                   qv, engine + suffix, threads_v);
                             })
                       : run.template operator()<routing::raptor_state>(
                             qv, engine + suffix, threads_v);
        };

        try {
          for (auto const& engine : r.engines_) {
            auto cell = run_engine(engine, qs, "");
            if (engine == "cpu") {
              ++qa_n_cpu_cells;
              if (vm.count("qa_path")) {
                qa_cell = cell;
              }
            }

            // the drivers are shared and CPU = GPU is checked per cell: the
            // last engine (GPU if run) pages
            if (paging && engine == r.engines_.back()) {
              // motis' page cursors: LATER [to, to + w), EARLIER [from - w,
              // from), each extending away from the page it came from
              auto const page = [&](result_set const& c, decltype(qs) const& qv,
                                    bool const later) {
                auto out = qv;
                for (auto i = 0U; i != out.size(); ++i) {
                  auto& q = out[i].q_;
                  auto const itv =
                      c.latencies_[i] < 0.0
                          ? std::get<interval<unixtime_t>>(q.start_time_)
                          : c.intervals_[i];
                  q.start_time_ =
                      later
                          ? interval{itv.to_, itv.to_ + gs.interval_size_}
                          : interval{itv.from_ - gs.interval_size_, itv.from_};
                  q.extend_interval_earlier_ = !later;
                  q.extend_interval_later_ = later;
                }
                return out;
              };
              auto const later = qs.front().q_.extend_interval_later_;
              auto const forth_qs = page(cell, qs, later);
              auto const forth =
                  run_engine(engine, forth_qs, later ? "-next" : "-prev");
              auto const back_qs = page(forth, forth_qs, !later);
              auto const back = run_engine(engine, back_qs,
                                           later ? "-next-prev" : "-prev-next");
              auto const mismatches = compare_results(
                  tt, cell, back, qs, dir, gs.min_connection_count_, true);
              auto const invalid = validate_legs(tt, rtt_ptr, forth, forth_qs) +
                                   validate_legs(tt, rtt_ptr, back, back_qs);
              auto const failed = n_failed(forth) + n_failed(back);
              summary.push_back(fmt::format(
                  "{:<24} vs {:<24} n={:<6} mismatches={:<4} invalid={:<4} "
                  "failed={:<4} {}",
                  cell.label_, back.label_, qs.size(), mismatches, invalid,
                  failed,
                  mismatches + invalid + failed == 0U ? "PASS" : "FAIL"));
              total += mismatches + invalid + failed;
            }

            cells.push_back(std::move(cell));
          }
        } catch (std::exception const& e) {
          // e.g. GPU state allocation OOM -- report + fail instead of dying
          std::cerr << "RUN " << label << " failed: " << e.what() << "\n";
          summary.push_back(
              fmt::format("{:<24} EXCEPTION: {}", label, e.what()));
          ++total;
        }
      }

      if (cells.size() == 1U) {
        summary.push_back(fmt::format("{:<24} n={:<6} benchmark only",
                                      cells.front().label_, qs.size()));
      }
      auto const is_mcraptor = [](result_set const& c) {
        return c.label_.find("-mcraptor") != std::string::npos;
      };
      auto const is_bmrapp = [](result_set const& c) {
        return c.label_.find("-bmrapp") != std::string::npos;
      };
      for (auto const& c : cells) {
        auto const invalid = validate_legs(tt, rtt_ptr, c, qs);
        summary.push_back(fmt::format("{:<24} legs: invalid={:<4} {}", c.label_,
                                      invalid,
                                      invalid == 0U ? "PASS" : "FAIL"));
        total += invalid;

        auto const failed = n_failed(c);
        summary.push_back(fmt::format("{:<24} queries: failed={:<4} {}",
                                      c.label_, failed,
                                      failed == 0U ? "PASS" : "FAIL"));
        total += failed;
      }
      for (auto a = std::size_t{0U}; a < cells.size(); ++a) {
        for (auto b = a + 1U; b < cells.size(); ++b) {
          auto const& bm = is_bmrapp(cells[a]) ? cells[a] : cells[b];
          auto const& ref = is_bmrapp(cells[a]) ? cells[b] : cells[a];
          if (is_bmrapp(bm) && is_mcraptor(ref) &&
              bm.mc_criteria_.is_subset_of(ref.mc_criteria_)) {
            auto const d = compare_restricted(bm, ref, dir);
            summary.push_back(fmt::format(
                "{:<24} vs {:<24} n={:<6} mismatches={:<4} {} ({} journeys "
                "compared, {} with other legs)",
                bm.label_, ref.label_, qs.size(), d.mismatches_,
                d.mismatches_ == 0U ? "PASS" : "FAIL", d.compared_,
                d.other_legs_));
            total += d.mismatches_;
            continue;
          }
          auto const& ca = cells[a].mc_criteria_;
          auto const& cb = cells[b].mc_criteria_;
          if (!ca.is_subset_of(cb) && !cb.is_subset_of(ca)) {
            continue;  // criteria not nested: not comparable
          }
          // two restricted sets have no subset relation (the restriction is
          // not closed under dominance): bmrapp only compares with 2-criteria
          // cells here
          auto const ra = is_bmrapp(cells[a]);
          auto const rb = is_bmrapp(cells[b]);
          if (((ra || rb) && ca != cb && ca != routing::mc_crits{} &&
               cb != routing::mc_crits{}) ||
              (ra != rb && (ra ? cb : ca) != routing::mc_crits{})) {
            continue;
          }
          // bmrapp against a 2-criteria cell (plain bmrapp, too): their
          // intervals differ (mc variants count towards min_connection_count)
          if (ra != rb || (ra && ca != cb)) {
            auto const bm_is_a = ra && (!rb || ca != routing::mc_crits{});
            auto const& bm = bm_is_a ? cells[a] : cells[b];
            auto const& other = bm_is_a ? cells[b] : cells[a];
            auto const mismatches = compare_bmrapp(tt, bm, other, qs, dir,
                                                   gs.min_connection_count_);
            summary.push_back(
                fmt::format("{:<24} vs {:<24} n={:<6} mismatches={:<4} {}",
                            bm.label_, other.label_, qs.size(), mismatches,
                            mismatches == 0U ? "PASS" : "FAIL"));
            total += mismatches;
            continue;
          }
          auto const mismatches = compare_results(
              tt, cells[a], cells[b], qs, dir, gs.min_connection_count_);
          summary.push_back(
              fmt::format("{:<24} vs {:<24} n={:<6} mismatches={:<4} {}",
                          cells[a].label_, cells[b].label_, qs.size(),
                          mismatches, mismatches == 0U ? "PASS" : "FAIL"));
          total += mismatches;
        }
      }
    }
  }

  std::cout << "\n=== SUMMARY ===\n";
  for (auto const& s : summary) {
    std::cout << s << "\n";
  }
  print_memory_usage();

  if (vm.count("qa_path")) {
    if (qa_n_cpu_cells != 1U || !qa_cell.has_value()) {
      std::cerr << "--qa_path requires exactly one cpu (mode, dir, algo) cell "
                   "(single-element --algo/--modes/--dirs)\n";
      return 1;
    }
    auto bm_crit = nigiri::qa::benchmark_criteria{};
    for (auto i = std::size_t{0U}; i != qa_cell->res_.size(); ++i) {
      auto jc = vector<nigiri::qa::criteria_t>{};
      for (auto const& j : qa_cell->res_[i]) {
        if (!j.is_reconstructed_) {
          continue;  // outside the search interval
        }
        jc.emplace_back(
            static_cast<double>(j.start_time_.time_since_epoch().count()),
            static_cast<double>(j.dest_time_.time_since_epoch().count()),
            static_cast<double>(j.transfers_));
      }
      utl::sort(jc);
      auto const latency =
          i < qa_cell->latencies_.size() ? qa_cell->latencies_[i] : 0.0;
      bm_crit.qc_.emplace_back(
          i,
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::duration<double, std::milli>{
                  std::max(latency, 0.0)}),
          jc);
    }
    bm_crit.write(qa_path);
  }

  return total == 0U ? 0 : 1;
}
