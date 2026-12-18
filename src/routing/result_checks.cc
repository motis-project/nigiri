#include "nigiri/routing/result_checks.h"

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <utility>

#include "fmt/format.h"
#include "fmt/ranges.h"

#include "utl/helpers/algorithm.h"
#include "utl/overloaded.h"
#include "utl/sorted_diff.h"
#include "utl/to_vec.h"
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

  if (!j.is_reconstructed_) {
    fail("not reconstructed");
  }

  if (j.legs_.empty()) {
    fail("no legs");
    return problems;
  }

  auto const via_stay = [&](location_idx_t const l) {
    auto const v = utl::find_if(q.via_stops_, [&](via_stop const& x) {
      return matches(tt, nullptr, location_match_mode::kEquivalent, x.location_,
                     l);
    });
    return v == end(q.via_stops_) ? duration_t{0} : v->stay_;
  };

  auto const front_gap = j.legs_.front().dep_time_ - j.departure_time();
  auto const back_gap = j.arrival_time() - j.legs_.back().arr_time_;

  if (q.is_ontrip() ? (front_gap < duration_t{0} || back_gap < duration_t{0})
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

auto filter_checked_travel_time() {
  return std::views::filter(
      [](journey const& j) { return j.travel_time() < kCheckedMaxTravelTime; });
}

auto filter_common_window(
    query_context const& qc,
    std::initializer_list<interval<unixtime_t>> const ivs = {}) {
  auto w = qc.dir_ == direction::kForward
               ? interval_estimator<direction::kForward>{qc.tt_, qc.q_}
                     .max_interval()
               : interval_estimator<direction::kBackward>{qc.tt_, qc.q_}
                     .max_interval();
  for (auto const& iv : ivs) {
    w = {std::max(w.from_, iv.from_),
         std::min(w.to_, std::max(iv.to_, iv.from_ + 1_minutes))};
  }
  return std::views::filter(
      [w](journey const& j) { return w.contains(j.start_time_); });
}

auto filter_pareto_front(result_view const& x, mc_crits const c) {
  return std::views::filter([&x, c](journey const& j) {
    return utl::none_of(x.journeys_,
                        [&](journey const& o) {
                          return o.dominates(j, c) &&
                                 (!j.dominates(o, c) || &o < &j);
                        }) &&
           utl::none_of(x.last_ontrip_, [&](journey const& o) {
             return o.dominates(j, c) && !j.dominates(o, c);
           });
  });
}

auto filter_restricted(std::vector<triple> const& anchors,
                       direction const search_dir) {
  return std::views::filter([&anchors, search_dir](journey const& j) {
    return search_dir == direction::kForward
               ? !outside_restriction<direction::kForward>(anchors,
                                                           triple_of(j))
               : !outside_restriction<direction::kBackward>(anchors,
                                                            triple_of(j));
  });
}

auto common_front(query_context const& qc,
                  result_view const& x,
                  result_view const& other,
                  mc_crits const c) {
  return x.journeys_  //
         | filter_common_window(qc, {x.interval_, other.interval_})  //
         | filter_checked_travel_time()  //
         | filter_pareto_front(x, c);
}

query repeat_query(query q,
                   interval<unixtime_t> const iv,
                   direction const search_dir) {
  auto const fwd = search_dir == direction::kForward;
  q.start_time_ = iv;
  q.extend_interval_earlier_ = fwd;
  q.extend_interval_later_ = !fwd;
  q.min_connection_count_ = 0U;
  return q;
}

pareto_set<journey> last_ontrip(
    query const& q,
    interval<unixtime_t> const reported,
    direction const search_dir,
    std::function<pareto_set<journey>(query const&)> const& search) {
  if (q.is_ontrip()) {
    return {};
  }
  auto oq = q;
  oq.start_time_ = search_dir == direction::kForward
                       ? reported.to_
                       : reported.from_ - duration_t{1};
  return search(oq);
}

check_result check_legs(timetable const& tt,
                        rt_timetable const* rtt,
                        query const& q,
                        pareto_set<journey> const& js,
                        mc_crits const c) {
  auto r = check_result{};
  for (auto const& j : js) {
    ++r.compared_;
    if (auto const p = leg_problems(tt, rtt, q, j, c); !p.empty()) {
      r.problems_.push_back(fmt::format("{}: {}", j, fmt::join(p, "; ")));
    }
  }
  return r;
}

check_result check_window(query const& q, result_view const x) {
  auto r = check_result{};

  auto const* const iv = std::get_if<interval<unixtime_t>>(&q.start_time_);
  if (iv == nullptr) {
    return r;
  }

  auto const reported = x.interval_;
  if ((!q.extend_interval_earlier_ && reported.from_ < iv->from_) ||
      (!q.extend_interval_later_ && reported.to_ > iv->to_)) {
    r.problems_.push_back(fmt::format(
        "{}: extended interval into the wrong direction: {}, query {}",
        x.label_, reported, *iv));
  }

  if ((reported.from_ > iv->from_ || reported.to_ < iv->to_) &&
      !std::ranges::empty(x.last_ontrip_ | filter_checked_travel_time())) {
    r.problems_.push_back(fmt::format(
        "{}: reported interval {} does not cover the query interval {}, "
        "but the last on-trip search finds journeys",
        x.label_, reported, *iv));
  }

  for (auto const& j : x.journeys_) {
    ++r.compared_;
    if (!reported.contains(j.start_time_)) {
      r.problems_.push_back(fmt::format(
          "{}: outside its reported interval {}: {}", x.label_, reported, j));
    }
  }

  return r;
}

check_result check_non_dominated(result_view const x, mc_crits const c) {
  auto r = check_result{};
  for (auto const& j : x.journeys_) {
    ++r.compared_;
    auto const dominator = utl::find_if(x.journeys_, [&](journey const& o) {
      return &o != &j && o.dominates(j, c);
    });
    if (dominator != end(x.journeys_)) {
      r.problems_.push_back(
          fmt::format("{}: {} dominated by {}", x.label_, j, *dominator));
    }
  }
  return r;
}

check_result check_diff(auto&& a,
                        auto&& b,
                        mc_crits const c,
                        bool const with_legs,
                        std::string_view const a_label,
                        std::string_view const b_label) {
  auto const less = [&](journey const* x, journey const* y) {
    return x->criteria(c) != y->criteria(c) ? x->criteria(c) < y->criteria(c)
                                            : with_legs && x->legs_ < y->legs_;
  };
  auto const sorted = [&](auto&& range) {
    auto v = utl::to_vec(range, [](journey const& j) { return &j; });
    utl::sort(v, less);
    return v;
  };
  auto const x = sorted(a);
  auto const y = sorted(b);
  auto r = check_result{};
  utl::sorted_diff(
      x, y, less, [](journey const*, journey const*) { return true; },
      utl::overloaded{[&](utl::op const o, journey const* j) {
                        r.problems_.push_back(fmt::format(
                            "only {}: {}",
                            o == utl::op::kDel ? a_label : b_label, *j));
                      },
                      [](journey const*, journey const*) {}});
  r.compared_ = x.size();
  return r;
}

check_result check_same_journeys(query_context const& qc,
                                 result_view const a,
                                 result_view const b,
                                 bool const with_legs) {
  return check_diff(
      a.journeys_ | filter_common_window(qc, {a.interval_, b.interval_}),
      b.journeys_ | filter_common_window(qc, {a.interval_, b.interval_}),
      mc_crits::all(), with_legs, a.label_, b.label_);
}

check_result check_same_interval(result_view const a, result_view const b) {
  auto r = check_result{};
  if (a.interval_ != b.interval_) {
    r.problems_.push_back(fmt::format("intervals {}: {} vs {}: {}", a.label_,
                                      a.interval_, b.label_, b.interval_));
  }
  return r;
}

check_result check_same_front(query_context const& qc,
                              result_view const a,
                              result_view const b,
                              mc_crits const c) {
  return check_diff(common_front(qc, a, b, c), common_front(qc, b, a, c), c,
                    false, a.label_, b.label_);
}

check_result check_restricted_front(query_context const& qc,
                                    result_view const restricted,
                                    result_view const unrestricted,
                                    mc_crits const c) {
  return check_diff(common_front(qc, restricted, unrestricted, c),
                    common_front(qc, unrestricted, restricted, c)  //
                        | filter_restricted(restricted.anchors_, qc.dir_),
                    c, false, restricted.label_, unrestricted.label_);
}

check_result check_no_early_stop(query_context const& qc,
                                 result_view const a,
                                 result_view const b) {
  auto r = check_result{};
  auto const min = qc.q_.min_connection_count_;
  auto const n_front = [&](result_view const& x) {
    return std::ranges::distance(x.journeys_  //
                                 | filter_common_window(qc)  //
                                 | filter_pareto_front(x, {}));
  };
  auto const check = [&](result_view const x, result_view const y) {
    if (x.journeys_.size() < min && n_front(y) > n_front(x)) {
      r.problems_.push_back(fmt::format(
          "min_connection_count={}: {} has {} in {}, {} has more bicriteria "
          "journeys ({} vs {})",
          min, x.label_, x.journeys_.size(), x.interval_, y.label_, n_front(y),
          n_front(x)));
    }
  };
  if (!qc.q_.is_ontrip()) {
    check(a, b);
    check(b, a);
  }
  return r;
}

// From a fixed time t: exactly the range search (unrestricted in the criteria)
// over the start times a journey from t within the travel time limit can
// use, as journeys from t
check_result check_ontrip(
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
  auto const none = pareto_set<journey>{};
  auto const no_anchors = std::vector<triple>{};
  return check_same_journeys(
      {tt, q, search_dir}, {from_t, none, no_anchors, {*t, *t}, "range from t"},
      {js, none, no_anchors, {*t, *t}, label}, false);
}

// Every journey with a ride comes back from a backward McRAPTOR (same
// criteria, unrestricted) started at its far end: one at least as good. Catches
// invalid journeys and the other direction losing one; runs the backward code
// paths for every test.
check_result check_backward(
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
  auto r = check_result{};
  auto by_far_end = std::map<unixtime_t, std::vector<journey const*>>{};
  for (auto const& j : js) {
    if (has_ride(j)) {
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
      ++r.compared_;
      if (utl::none_of(bwd, [&](journey const& b) {
            return q.is_ontrip()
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
        r.problems_.push_back(
            fmt::format("{}: not found backward: {}", label, *x));
      }
    }
  }
  return r;
}

}  // namespace nigiri::routing
