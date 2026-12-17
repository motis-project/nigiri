#include "nigiri/routing/result_checks.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <utility>

#include "fmt/format.h"
#include "fmt/ranges.h"

#include "utl/helpers/algorithm.h"
#include "utl/visit.h"

#include "nigiri/for_each_meta.h"
#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/interval_estimate.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/transfers.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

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
  auto const via_stay = [&](location_idx_t const l) {
    auto const v = utl::find_if(q.via_stops_, [&](via_stop const& x) {
      return matches(tt, nullptr, location_match_mode::kEquivalent, x.location_,
                     l);
    });
    return v == end(q.via_stops_) ? duration_t{0} : v->stay_;
  };
  auto const front_gap = j.legs_.front().dep_time_ - j.departure_time();
  auto const back_gap = j.arrival_time() - j.legs_.back().arr_time_;
  if (is_ontrip ? (front_gap < duration_t{0} || back_gap < duration_t{0})
                : ((front_gap != duration_t{0} &&
                    front_gap != via_stay(j.legs_.front().from_)) ||
                   (back_gap != duration_t{0} &&
                    back_gap != via_stay(j.legs_.back().to_)))) {
    fail("legs span {}..{}, journey {}..{}", j.legs_.front().dep_time_,
         j.legs_.back().arr_time_, j.departure_time(), j.arrival_time());
  }
  auto const transfer = [&](location_idx_t const l) {
    return duration_t{adjusted_transfer_time(
        q.transfer_time_settings_, tt.locations_.transfer_time_[l].count())};
  };

  auto const& is_rule_location = tt.transfer_rules_.is_rule_location_;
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
    if (rt::base(tt, rtt, l.from_) != l.from_ ||
        rt::base(tt, rtt, l.to_) != l.to_) {
      fail("leg {} names a virtual location", i);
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
              fr[static_cast<stop_idx_t>(fr.stop_range_.size() - 1)];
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
              !is_rule_location[l.from_] &&
              l.dep_time_ - prev_ride_end->second < transfer(l.from_)) {
            fail("ride {}: transfer at {} shorter than {}", i,
                 tt.locations_.ids_[l.from_].view(), transfer(l.from_));
          }
          prev_ride_end = {l.to_, l.arr_time_};
          auto const cl =
              fr.is_rt() ? rtt->rt_transport_section_clasz_[fr.rt_][0]
                         : tt.route_clasz_[tt.transport_route_[fr.t_.t_idx_]];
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
          if (rt::base(tt, rtt, fp.target()) != fp.target()) {
            fail("footpath {} targets a virtual location", i);
          }
          if (l.from_ == l.to_) {
            return;  // a same-stop transfer: no walk
          }
          if (is_rule_location[l.from_] || is_rule_location[l.to_]) {
            rule_walk = true;
            return;
          }
          auto const need = get_footpath_duration(
              tt, rtt, q.prf_idx_, q.transfer_time_settings_,
              direction::kForward, l.dep_time_, l.from_, l.to_);
          if (!need.has_value() ||
              l.arr_time_ - l.dep_time_ < need->duration_) {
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
  if (j.transfers_ != (n_rides == 0U ? 0U : n_rides - 1U)) {
    fail("transfers {} with {} rides", j.transfers_, n_rides);
  }
  if ((c.non_transit_ ? !rule_walk && j.non_transit_minutes_ !=
                                          units * routing::non_transit_dim::kBin
                      : j.non_transit_minutes_ != 0U) ||
      (c.avoided_modes_ ? j.uses_avoided_mode_ != avoided
                        : j.uses_avoided_mode_) ||
      (c.mode_switches_ ? j.mode_switches_ != switches
                        : j.mode_switches_ != 0U)) {
    fail("criteria {}/{}/{} recomputed from the legs {}/{}/{}",
         j.non_transit_minutes_, j.uses_avoided_mode_, j.mode_switches_,
         units * routing::non_transit_dim::kBin, avoided, switches);
  }
  return problems;
}

check_result legs_problems(timetable const& tt,
                           rt_timetable const* rtt,
                           query const& q,
                           pareto_set<journey> const& js,
                           mc_crits const c) {
  auto d = check_result{};
  for (auto const& j : js) {
    if (!j.is_reconstructed_) {
      continue;
    }
    ++d.compared_;
    if (auto const p = leg_problems(tt, rtt, q, j, c); !p.empty()) {
      d.problems_.push_back(fmt::format("{}: {}", j, fmt::join(p, "; ")));
    }
  }
  d.mismatches_ = d.problems_.size();
  return d;
}

check_result same_problems(pareto_set<journey> const& a,
                           pareto_set<journey> const& b,
                           direction const search_dir,
                           std::optional<interval<unixtime_t>> const window,
                           bool const with_legs,
                           std::string_view const a_label,
                           std::string_view const b_label) {
  auto const less = [&](journey const* x, journey const* y) {
    return x->criteria() != y->criteria() ? x->criteria() < y->criteria()
                                          : with_legs && x->legs_ < y->legs_;
  };
  auto const sorted = [&](pareto_set<journey> const& set) {
    auto v = std::vector<journey const*>{};
    for (auto const& j : set) {
      auto const anchor = search_dir == direction::kForward ? j.departure_time()
                                                            : j.arrival_time();
      if (j.is_reconstructed_ &&
          (!window.has_value() || window->contains(anchor))) {
        v.push_back(&j);
      }
    }
    utl::sort(v, less);
    return v;
  };
  auto const x = sorted(a);
  auto const y = sorted(b);
  auto d = check_result{};
  d.compared_ = x.size();
  auto only_x = std::vector<journey const*>{};
  auto only_y = std::vector<journey const*>{};
  std::ranges::set_difference(x, y, std::back_inserter(only_x), less);
  std::ranges::set_difference(y, x, std::back_inserter(only_y), less);
  for (auto const* j : only_x) {
    d.problems_.push_back(fmt::format("only {}: {}", a_label, *j));
  }
  for (auto const* j : only_y) {
    d.problems_.push_back(fmt::format("only {}: {}", b_label, *j));
  }
  d.mismatches_ = d.problems_.size();
  return d;
}

check_result window_problems(query const& q,
                             direction const search_dir,
                             pareto_set<journey> const& js,
                             interval<unixtime_t> const reported,
                             std::string_view const label) {
  auto d = check_result{};
  auto const* const iv = std::get_if<interval<unixtime_t>>(&q.start_time_);
  if (iv == nullptr) {
    return d;
  }
  if ((!q.extend_interval_earlier_ && reported.from_ < iv->from_) ||
      (!q.extend_interval_later_ && reported.to_ > iv->to_)) {
    d.problems_.push_back(fmt::format("{}: reported interval {} beyond {}",
                                      label, reported, *iv));
  }
  for (auto const& j : js) {
    if (!j.is_reconstructed_) {
      continue;
    }
    ++d.compared_;
    auto const anchor = search_dir == direction::kForward ? j.departure_time()
                                                          : j.arrival_time();
    if ((!q.extend_interval_earlier_ && anchor < iv->from_) ||
        (!q.extend_interval_later_ && anchor >= iv->to_)) {
      d.problems_.push_back(fmt::format("{}: outside {}: {}", label, *iv, j));
    }
  }
  d.mismatches_ = d.problems_.size();
  return d;
}

check_result front_problems(timetable const& tt,
                            query const& q,
                            direction const search_dir,
                            pareto_set<journey> const& ref,
                            pareto_set<journey> const& cmp,
                            mc_crits const crits,
                            bool const is_pong_vs_range,
                            unsigned const min_connection_count,
                            std::string_view const ref_label,
                            std::string_view const cmp_label) {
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

  auto const start_window =
      search_dir == direction::kForward
          ? interval_estimator<direction::kForward>{tt, q}.max_interval()
          : interval_estimator<direction::kBackward>{tt, q}.max_interval();
  auto const common = start_interval(ref).intersect(start_interval(cmp));
  auto const filtered_pareto_front = [&](pareto_set<journey> const& set) {
    auto v = std::vector<journey const*>{};
    for (auto const& j : set) {
      if (j.is_reconstructed_ &&  // last on-trip, used to dominate interval
          j.travel_time() < kCheckedMaxTravelTime &&  // slack for pong
          start_window.contains(j.start_time_) &&  // range search limit
          (!is_pong_vs_range || common.contains(j.start_time_)) &&
          utl::none_of(set, [&](journey const& o) {
            return o.dominates(j, crits) && (!j.dominates(o, crits) || &o < &j);
          })) {
        v.push_back(&j);
      }
    }
    utl::sort(v, [&](journey const* a, journey const* b) {
      return a->criteria(crits) < b->criteria(crits);
    });
    return v;
  };
  auto const r_front = filtered_pareto_front(ref);
  auto const c_front = filtered_pareto_front(cmp);
  auto const criteria = [&](journey const* j) { return j->criteria(crits); };
  auto misses = std::uint64_t{
      std::ranges::equal(r_front, c_front, {}, criteria, criteria) ? 0U : 1U};

  auto const n_r = n_reconstructed(ref);
  auto const n_c = n_reconstructed(cmp);
  if (is_pong_vs_range) {
    // >= min_connection_count reached by one but not the other
    if (r_front.size() >= min_connection_count && n_c < min_connection_count) {
      misses += min_connection_count - n_c;
    }
    if (c_front.size() >= min_connection_count && n_r < min_connection_count) {
      misses += min_connection_count - n_r;
    }
  }

  auto problems = std::vector<std::string>{};
  if (misses != 0U) {
    auto const deref =
        std::views::transform([](journey const* j) { return *j; });
    problems.push_back(fmt::format("{} n={}: {}", ref_label, n_r,
                                   fmt::join(r_front | deref, "; ")));
    problems.push_back(fmt::format("{} n={}: {}", cmp_label, n_c,
                                   fmt::join(c_front | deref, "; ")));
  }

  return {.problems_ = std::move(problems),
          .mismatches_ = misses,
          .compared_ = r_front.size()};
}

// bmrapp against the range McRAPTOR with the same criteria or more (its front
// over bmrapp's criteria), cut down by the restriction (bmrap_common.h) with
// its own 2-criteria journeys as the anchors, for every journey the reference
// can decide: one anchored at d with n trips iff one of its anchors available
// at d with at most n trips arrives within its covered interval (any anchor it
// never saw arrives later). Differing legs are only counted.
check_result restricted_problems(pareto_set<journey> const& bm,
                                 interval<unixtime_t> const bm_iv,
                                 pareto_set<journey> const& ref,
                                 interval<unixtime_t> const ref_iv,
                                 direction const search_dir,
                                 mc_crits const c,
                                 std::string_view const bm_label,
                                 std::string_view const ref_label) {
  auto const fwd = search_dir == direction::kForward;
  auto const is_better = [&](unixtime_t const a, unixtime_t const b) {
    return fwd ? a < b : a > b;
  };
  auto const window = interval<unixtime_t>{std::max(ref_iv.from_, bm_iv.from_),
                                           std::min(ref_iv.to_, bm_iv.to_)};
  auto const edge = fwd ? ref_iv.to_ : ref_iv.from_;
  auto const anchors = routing::anchors_of(ref);
  auto const is_ontrip = ref_iv.from_ == ref_iv.to_;
  auto const outside = [&](journey const& j) {
    return fwd ? routing::outside_restriction<direction::kForward>(
                     anchors, routing::triple_of(j))
               : routing::outside_restriction<direction::kBackward>(
                     anchors, routing::triple_of(j));
  };
  auto const set = [&](pareto_set<journey> const& res, bool const is_ref) {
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
          !(is_ref && (outside(j) || utl::any_of(res, [&](journey const& o) {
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
  auto const b = set(bm, false);
  auto const r = set(ref, true);
  auto d = check_result{};
  auto& problems = d.problems_;
  d.compared_ = b.size();
  for (auto const* x : b) {
    auto const it = utl::find_if(
        r, [&](journey const* y) { return x->criteria(c) == y->criteria(c); });
    if (it == end(r)) {
      problems.push_back(fmt::format("only {}: {}", bm_label, *x));
    } else if ((*it)->legs_ != x->legs_) {
      ++d.other_legs_;
    }
  }
  for (auto const* y : r) {
    if (utl::none_of(b, [&](journey const* x) {
          return x->criteria(c) == y->criteria(c);
        })) {
      problems.push_back(fmt::format("only {}: {}", ref_label, *y));
    }
  }
  d.mismatches_ = problems.size();
  return d;
}

// bmrapp against a 2-criteria cell (bmrap's check): the two scan different
// windows, so within the intersection of the intervals both report, the
// 2-criteria side's (departure, arrival, transfers) front has to be contained
// in bmrapp's journeys and must not be beaten by any of them.
check_result bmrapp_problems(timetable const& tt,
                             query const& q,
                             direction const search_dir,
                             pareto_set<journey> const& bm,
                             interval<unixtime_t> const bm_iv,
                             pareto_set<journey> const& bicrit,
                             interval<unixtime_t> const bicrit_iv,
                             unsigned const min_connection_count,
                             std::string_view const bm_label,
                             std::string_view const bicrit_label) {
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
            return b->dominates(*a, {}) && (!a->dominates(*b, {}) || b < a);
          })) {
        out.push_back(a);
      }
    }
    return out;
  };

  auto window =
      search_dir == direction::kForward
          ? interval_estimator<direction::kForward>{tt, q}.max_interval()
          : interval_estimator<direction::kBackward>{tt, q}.max_interval();
  for (auto const& iv : {bm_iv, bicrit_iv}) {
    // on-trip, search.h reports {t, t}: the query minute
    window = {std::max(window.from_, iv.from_),
              std::min(window.to_, std::max(iv.to_, iv.from_ + 1_minutes))};
  }
  if (window.from_ >= window.to_) {
    return {};  // nothing both covered
  }
  auto const b = filtered(bm, window);
  auto const t = filtered(bicrit, window);

  auto misses = std::uint64_t{0U};
  auto problems = std::vector<std::string>{};
  // under-delivering: the 2-criteria side reaches min_connection_count
  // where bmrapp does not (bmrapp counts criteria variants)
  auto const n_bm = static_cast<unsigned>(
      utl::count_if(bm, [](journey const& j) { return j.is_reconstructed_; }));
  if (t.size() >= min_connection_count && n_bm < min_connection_count) {
    misses += min_connection_count - n_bm;
  }
  for (auto const* a : front(t)) {
    if (utl::none_of(b, [&](journey const* x) {
          return a->criteria({}) == x->criteria({});
        })) {
      ++misses;
      problems.push_back(
          fmt::format("{} lacks {} [{}]", bm_label, bicrit_label, *a));
    }
    for (auto const* x : b) {
      if (x->dominates(*a, {}) && !a->dominates(*x, {})) {
        ++misses;
        problems.push_back(fmt::format("{} [{}] beats {} [{}]", bm_label, *x,
                                       bicrit_label, *a));
      }
    }
  }
  return {.problems_ = std::move(problems),
          .mismatches_ = misses,
          .compared_ = b.size()};
}

// From a fixed time t: exactly the range search (complete in the criteria)
// over the start times a journey from t within the travel time limit can
// use, as journeys from t
check_result ontrip_problems(
    timetable const& tt,
    query const& q,
    direction const search_dir,
    pareto_set<journey> const& js,
    std::function<pareto_set<journey>(query const&)> const& search_range,
    std::string_view const label) {
  auto const* const t = std::get_if<unixtime_t>(&q.start_time_);
  if (t == nullptr) {
    return {};
  }
  auto const ext = tt.external_interval();
  auto range_q = q;
  range_q.start_time_ =
      search_dir == direction::kForward
          ? interval<unixtime_t>{*t, std::min(*t + q.max_travel_time_ +
                                                  duration_t{1},
                                              ext.to_)}
          : interval<unixtime_t>{std::max(*t - q.max_travel_time_, ext.from_),
                                 *t + duration_t{1}};
  range_q.min_connection_count_ = 0U;
  auto const fastest_direct = get_fastest_direct(tt, range_q, search_dir);
  auto from_t = pareto_set<journey>{};
  for (auto j : search_range(range_q)) {
    j.start_time_ = *t;
    if (j.travel_time() < fastest_direct &&
        j.travel_time() <= q.max_travel_time_) {
      from_t.add(std::move(j));
    }
  }
  return same_problems(from_t, js, search_dir, std::nullopt, false,
                       "range from t", label);
}

query inward_query(query q,
                   interval<unixtime_t> const iv,
                   direction const search_dir) {
  auto const fwd = search_dir == direction::kForward;
  auto const end = fwd ? iv.to_ : iv.from_;
  q.start_time_ = interval{end, end};
  q.extend_interval_earlier_ = fwd;
  q.extend_interval_later_ = !fwd;
  q.min_connection_count_ = std::max(q.min_connection_count_, 1U);
  return q;
}

// Every journey with a ride comes back from a backward McRAPTOR (same
// criteria, complete) started at its far end: one at least as good. Catches
// invalid journeys and the other direction losing one; runs the backward code
// paths for every test.
check_result backward_problems(
    timetable const& tt,
    rt_timetable const* rtt,
    query const& q,
    pareto_set<journey> const& js,
    std::function<pareto_set<journey>(query const&)> const& search_backward,
    std::string_view const label) {
  auto const has_ride = [](journey const& j) {
    return utl::any_of(j.legs_, [](journey::leg const& l) {
      return std::holds_alternative<journey::run_enter_exit>(l.uses_);
    });
  };
  // a virtual start (leg alternatives, refreshes) is no destination
  if (utl::any_of(q.start_, [&](offset const& o) {
        return rt::base(tt, rtt, o.target()) != o.target();
      })) {
    return {};
  }
  auto const is_ontrip = std::holds_alternative<unixtime_t>(q.start_time_);
  auto d = check_result{};
  auto by_far_end = std::map<unixtime_t, std::vector<journey const*>>{};
  for (auto const& j : js) {
    if (j.is_reconstructed_ && has_ride(j)) {
      by_far_end[j.dest_time_].push_back(&j);
    }
  }
  auto bwd_q = q.flip();
  for (auto const& [t, xs] : by_far_end) {
    bwd_q.start_time_ = t;
    bwd_q.max_travel_time_ =
        std::ranges::max(xs | std::views::transform(&journey::travel_time));
    bwd_q.max_transfers_ =
        std::ranges::max(xs | std::views::transform(&journey::transfers_));
    auto const bwd = search_backward(bwd_q);
    for (auto const* x : xs) {
      ++d.compared_;
      if (utl::none_of(bwd, [&](journey const& b) {
            return is_ontrip
                       ? b.departure_time() >= x->departure_time() &&
                             b.arrival_time() <= x->arrival_time() &&
                             b.transfers_ <= x->transfers_ &&
                             b.non_transit_minutes_ <=
                                 x->non_transit_minutes_ &&
                             b.uses_avoided_mode_ <= x->uses_avoided_mode_ &&
                             b.mode_switches_ <= x->mode_switches_
                       : b.departure_time() == x->departure_time() &&
                             b.arrival_time() == x->arrival_time() &&
                             b.transfers_ == x->transfers_ &&
                             b.mc_criteria() == x->mc_criteria();
          })) {
        d.problems_.push_back(
            fmt::format("{}: not found backward: {}", label, *x));
      }
    }
  }
  d.mismatches_ = d.problems_.size();
  return d;
}

}  // namespace nigiri::routing
