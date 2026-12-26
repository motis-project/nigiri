#include "nigiri/fares.h"

#include <cstdint>
#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>

#include "utl/enumerate.h"
#include "utl/erase_duplicates.h"
#include "utl/erase_if.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/to_vec.h"
#include "utl/verify.h"

#include "nigiri/routing/journey.h"
#include "nigiri/rt/frun.h"
#include "nigiri/timetable.h"

namespace nigiri {

namespace sv = std::views;
namespace sr = std::ranges;
using routing::journey;

bool contains(auto&& range, auto&& needle) {
  return sr::find(range, needle) != std::end(range);
}

std::ostream& operator<<(
    std::ostream& out, fares::fare_transfer_rule::fare_transfer_type const t) {
  using fare_transfer_type = fares::fare_transfer_rule::fare_transfer_type;
  switch (t) {
    case fare_transfer_type::kAPlusAB: return out << "A+AB";
    case fare_transfer_type::kAPlusABPlusB: return out << "A+AB+B";
    case fare_transfer_type::kAB: return out << "AB";
  }
  throw utl::fail("unknown fare transfer type {}", fmt::underlying(t));
}

std::ostream& operator<<(std::ostream& out,
                         fares::fare_media::fare_media_type t) {
  using fare_media_type = fares::fare_media::fare_media_type;
  switch (t) {
    case fare_media_type::kNone: return out << "NONE";
    case fare_media_type::kPaper: return out << "PAPER";
    case fare_media_type::kCard: return out << "CARD";
    case fare_media_type::kContactless: return out << "CONTACTLESS";
    case fare_media_type::kApp: return out << "APP";
  }
  throw utl::fail("unknown fare media type {}", fmt::underlying(t));
}

location_idx_t parent(timetable const& tt, location_idx_t const l) {
  return tt.locations_.parents_[l] == location_idx_t::invalid()
             ? l
             : tt.locations_.parents_[l];
}

network_idx_t get_network(rt::frun const& a) {
  auto const& tt = *a.tt_;
  auto const src = tt.trip_id_src_[a.trip_idx()];
  auto const& f = tt.fares_[src];
  auto const route_id = tt.trip_route_id_[a.trip_idx()];
  return utl::lookup(f.route_networks_, route_id)
      .value_or(network_idx_t::invalid());
}

sparse_vecvec<location_idx_t, area_idx_t>::const_bucket get_areas(
    timetable const& tt, location_idx_t const l) {
  auto const l_areas = tt.location_areas_.at(l);
  return l_areas.empty() ? tt.location_areas_.at(parent(tt, l)) : l_areas;
}

bool join(timetable const& tt,
          routing::journey::leg const& a_l,
          routing::journey::leg const& b_l) {
  auto const r_a = std::get<routing::journey::run_enter_exit>(a_l.uses_);
  auto const r_b = std::get<routing::journey::run_enter_exit>(b_l.uses_);
  auto const a = rt::frun{tt, nullptr, r_a.r_};
  auto const b = rt::frun{tt, nullptr, r_b.r_};

  if (!a.is_scheduled() || !b.is_scheduled() ||
      tt.trip_id_src_[a.trip_idx()] != tt.trip_id_src_[b.trip_idx()]) {
    return false;
  }

  auto const src = tt.trip_id_src_[a.trip_idx()];
  auto const& fare = tt.fares_[src];

  // Leg join rules require network to be defined.
  auto const network_a = get_network(a);
  auto const network_b = get_network(b);
  if (network_a == network_idx_t::invalid() ||
      network_b == network_idx_t::invalid()) {
    return false;
  }

  // Search for matching join rule matching both stops.
  auto const from = a[r_a.stop_range_.to_ - 1U].get_location_idx();
  auto const from_station = parent(tt, from);
  auto const to = b[r_b.stop_range_.from_].get_location_idx();
  auto const to_station = parent(tt, to);
  return utl::find_if(
             fare.fare_leg_join_rules_,
             [&](fares::fare_leg_join_rule const& jr) {
               auto const networks_match =
                   jr.from_network_ == network_a && jr.to_network_ == network_b;
               auto const stops_match =
                   (jr.from_stop_ == location_idx_t::invalid() &&
                    jr.to_stop_ == location_idx_t::invalid()) ||
                   ((jr.from_stop_ == from_station || jr.from_stop_ == from) &&
                    (jr.to_stop_ == to_station || jr.to_stop_ == to));
               return networks_match && stops_match;
             }) != end(fare.fare_leg_join_rules_);
}

using joined_legs_t = std::vector<std::vector<journey::leg const*>>;

joined_legs_t join_legs(timetable const& tt, journey const& j) {
  auto const is_transit = [](journey::leg const& l) {
    return std::holds_alternative<journey::run_enter_exit>(l.uses_);
  };
  auto const address = [](journey::leg const& l) { return &l; };
  auto const can_join = [&](journey::leg const* a, journey::leg const* b) {
    return join(tt, *a, *b);
  };

  auto joined_legs = joined_legs_t{};
  for (auto const legs : j.legs_ | sv::filter(is_transit) |
                             sv::transform(address) | sv::chunk_by(can_join)) {
    joined_legs.emplace_back(legs.begin(), legs.end());
  }
  return joined_legs;
}

timeframe_group_idx_t match_timeframe(timetable const& tt,
                                      fares const& f,
                                      location_idx_t const l,
                                      transport_idx_t const t,
                                      unixtime_t const time) {
  if (f.timeframes_.empty()) {
    return timeframe_group_idx_t::invalid();
  }
  auto const stop_tz = tt.locations_.location_timezones_.at(l);
  auto const& tz = tt.timezones_.at(
      stop_tz == timezone_idx_t::invalid()
          ? tt.providers_[tt.transport_section_providers_.at(t).at(0)].tz_
          : stop_tz);
  auto const base_day = std::chrono::time_point_cast<date::days>(
      to_local_time(tz, tt.internal_interval_days().from_));
  auto const local_time = to_local_time(tz, time);
  auto const day = std::chrono::time_point_cast<date::days>(local_time);
  auto const day_idx = static_cast<std::size_t>((day - base_day).count());
  for (auto i = timeframe_group_idx_t{0U}; i != f.timeframes_.size(); ++i) {
    for (auto const& tf : f.timeframes_[i]) {
      if (day + tf.start_time_ <= local_time &&
          local_time < day + tf.end_time_ &&  //
          day_idx < tf.service_.size() && tf.service_.test(day_idx)) {
        return i;
      }
    }
  }
  return timeframe_group_idx_t::invalid();
}

fare_leg match_leg_rule(timetable const& tt,
                        rt_timetable const* rtt,
                        effective_fare_leg_t const& joined_legs) {
  auto const& first = joined_legs.front();
  auto const& last = joined_legs.back();

  auto const [first_r, first_stop_range] =
      std::get<journey::run_enter_exit>(first->uses_);
  auto const first_trip = rt::frun{tt, rtt, first_r};

  auto const [last_r, last_stop_range] =
      std::get<journey::run_enter_exit>(last->uses_);
  auto const last_trip = rt::frun{tt, rtt, last_r};

  auto const from = first_trip[first_stop_range.from_];
  auto const to = last_trip[last_stop_range.to_ - 1];

  auto const src = first_trip.is_scheduled()
                       ? tt.trip_id_src_[first_trip.trip_idx()]
                       : first_trip.id().src_;
  auto const& f = tt.fares_[src];

  if (!first_trip.is_scheduled() || !last_trip.is_scheduled()) {
    return {src, joined_legs, {}};
  }

  auto const from_network = get_network(first_trip);
  auto const to_network = get_network(last_trip);
  auto const network =
      from_network == to_network ? from_network : network_idx_t::invalid();

  auto const from_tf =
      match_timeframe(tt, f, from.get_location_idx(), from.fr_->t_.t_idx_,
                      from.time(event_type::kDep));

  auto const to_tf =
      match_timeframe(tt, f, to.get_location_idx(), to.fr_->t_.t_idx_,
                      to.time(event_type::kArr));

  auto const any_stop = [&](auto&& pred) {
    return utl::any_of(joined_legs, [&](journey::leg const* l) {
      auto const ree = std::get<journey::run_enter_exit>(l->uses_);
      auto const fr = rt::frun{tt, rtt, ree.r_};
      return utl::any_of(ree.stop_range_,
                         [&](stop_idx_t const i) { return pred(fr[i]); });
    });
  };

  auto const has_area = [&](area_idx_t const x) {
    return any_stop([&](rt::run_stop const& s) {
      return contains(get_areas(tt, s.get_location_idx()), x);
    });
  };

  auto const has_other_area =
      [&](vecvec<area_set_idx_t, area_idx_t>::const_bucket const& exact_areas) {
        return any_stop([&](rt::run_stop const& s) {
          auto const stop_areas = get_areas(tt, s.get_location_idx());
          return utl::any_of(stop_areas, [&](area_idx_t const x) {
            return !contains(exact_areas, x);
          });
        });
      };

  auto const for_each_area = [&](location_idx_t const l, auto&& fn) {
    auto const areas = get_areas(tt, l);
    if (areas.empty()) {
      fn(area_idx_t::invalid());
    } else {
      for (auto const a : areas) {
        fn(a);
      }
    }
  };

  auto const area_set_matches = [&](fares::fare_leg_rule const& r) {
    return (r.contains_area_set_id_ == area_set_idx_t::invalid() ||
            utl::all_of(f.area_sets_[r.contains_area_set_id_], has_area)) &&
           (r.contains_exactly_area_set_id_ == area_set_idx_t::invalid() ||
            (utl::all_of(f.area_sets_[r.contains_exactly_area_set_id_],
                         has_area) &&
             !has_other_area(f.area_sets_[r.contains_exactly_area_set_id_])));
  };

  auto const in_set = [](auto const& s, auto const v) {
    return s.find(v) != s.end();
  };

  auto const opts = [&](auto const val, auto const& concrete) {
    using T = std::decay_t<decltype(val)>;
    auto const n =
        val != T::invalid() &&
                !in_set(concrete, val)  //  true for feeds with rule priority
            ? 2U
            : 1U;
    return std::array{val, T::invalid()} | sv::take(n);
  };
  auto const no_concrete = hash_set<timeframe_group_idx_t>{};

  auto matching_rules = std::vector<fares::fare_leg_rule>{};
  for_each_area(from.get_location_idx(), [&](area_idx_t const from_area) {
    for_each_area(to.get_location_idx(), [&](area_idx_t const to_area) {
      auto const x = fares::fare_leg_rule{.network_ = network,
                                          .from_area_ = from_area,
                                          .to_area_ = to_area,
                                          .from_timeframe_group_ = from_tf,
                                          .to_timeframe_group_ = to_tf};

      auto const nets = opts(x.network_, f.concrete_networks_);
      auto const froms = opts(x.from_area_, f.concrete_from_areas_);
      auto const tos = opts(x.to_area_, f.concrete_to_areas_);
      auto const from_tfs = opts(x.from_timeframe_group_, no_concrete);
      auto const to_tfs = opts(x.to_timeframe_group_, no_concrete);

      for (auto const nw : nets) {
        for (auto const fa : froms) {
          for (auto const ta : tos) {
            for (auto const ftg : from_tfs) {
              for (auto const ttg : to_tfs) {
                auto const group = utl::lookup(
                    f.fare_leg_rule_keys_,
                    fares::fare_leg_rule_key{.network_ = nw,
                                             .from_area_ = fa,
                                             .to_area_ = ta,
                                             .from_timeframe_group_ = ftg,
                                             .to_timeframe_group_ = ttg});
                if (!group.has_value()) {
                  continue;
                }
                for (auto const& r : f.fare_leg_rule_groups_[*group]) {
                  if (area_set_matches(r)) {
                    matching_rules.push_back(r);
                  }
                }
              }
            }
          }
        }
      }
    });
  });
  utl::sort(matching_rules, [&](fares::fare_leg_rule const& a,
                                fares::fare_leg_rule const& b) {
    auto const ap = f.fare_products_[a.fare_product_].front();
    auto const bp = f.fare_products_[b.fare_product_].front();
    auto const a_rider_not_default =
        ap.rider_category_ == rider_category_idx_t::invalid() ||
        !f.rider_categories_[ap.rider_category_].is_default_fare_category_;
    auto const b_rider_not_default =
        bp.rider_category_ == rider_category_idx_t::invalid() ||
        !f.rider_categories_[bp.rider_category_].is_default_fare_category_;
    return std::tuple{-a.rule_priority_, a_rider_not_default,
                      ap.rider_category_, ap.amount_,
                      tt.strings_.get(ap.name_)} <
           std::tuple{-b.rule_priority_, b_rider_not_default,
                      bp.rider_category_, bp.amount_,
                      tt.strings_.get(bp.name_)};
  });

  if (!matching_rules.empty()) {
    auto const highest_prio = matching_rules.front().rule_priority_;
    utl::erase_if(matching_rules, [&](fares::fare_leg_rule const x) {
      return x.rule_priority_ < highest_prio;
    });
  }

  return {src, joined_legs, std::move(matching_rules)};
}

std::vector<fares::fare_leg_rule> get_matching_rules(
    std::vector<fares::fare_leg_rule> const& rules,
    leg_group_idx_t const leg_group,
    std::vector<leg_group_idx_t> const& concrete) {
  auto matching = rules | sv::filter([&](fares::fare_leg_rule const& x) {
                    return leg_group == leg_group_idx_t::invalid()
                               // unset=wildcard leg group matches if no other
                               // transfer rule names it
                               ? !sr::binary_search(concrete, x.leg_group_idx_)
                               // otherwise: exact match
                               : leg_group == x.leg_group_idx_;
                  });
  return {begin(matching), end(matching)};
}

using transfer_match_t = std::pair<std::vector<fares::fare_leg_rule>,
                                   std::vector<fares::fare_leg_rule>>;
std::optional<transfer_match_t> match_transfer_rule(
    fares::fare_transfer_rule const& r,
    fare_leg const& from,
    fare_leg const& a,
    fare_leg const& b,
    std::vector<leg_group_idx_t> const& concrete_from,
    std::vector<leg_group_idx_t> const& concrete_to) {
  using duration_limit_type = fares::fare_transfer_rule::duration_limit_type;

  auto const get_start_time = [&]() {
    switch (r.duration_limit_type_) {
      case duration_limit_type::kCurrDepNextDep:
      case duration_limit_type::kCurrDepNextArr:
        return from.joined_leg_.front()->dep_time_;

      case duration_limit_type::kCurrArrNextArr:
      case duration_limit_type::kCurrArrNextDep:
        return from.joined_leg_.back()->arr_time_;
    }
    throw utl::fail("unknown duration limit type {}",
                    fmt::underlying(r.duration_limit_type_));
  };

  auto const get_end_time = [&]() {
    switch (r.duration_limit_type_) {
      case duration_limit_type::kCurrDepNextDep:
      case duration_limit_type::kCurrArrNextDep:
        return b.joined_leg_.front()->dep_time_;

      case duration_limit_type::kCurrArrNextArr:
      case duration_limit_type::kCurrDepNextArr:
        return b.joined_leg_.back()->arr_time_;
    }
    throw utl::fail("unknown duration limit type {}",
                    fmt::underlying(r.duration_limit_type_));
  };

  auto const transfer_limit_ok =
      (r.duration_limit_ == fares::fare_transfer_rule::kNoDurationLimit ||
       r.duration_limit_ >= (get_end_time() - get_start_time()));
  if (!transfer_limit_ok) {
    return std::nullopt;
  }

  auto from_rules =
      get_matching_rules(a.rule_, r.from_leg_group_, concrete_from);
  if (r.filter_fare_product_ != fare_product_idx_t::invalid()) {
    utl::erase_if(from_rules, [&](fares::fare_leg_rule const& x) {
      return x.fare_product_ != r.filter_fare_product_;
    });
  }
  if (from_rules.empty()) {
    return std::nullopt;
  }

  auto to_rules = get_matching_rules(b.rule_, r.to_leg_group_, concrete_to);
  if (to_rules.empty()) {
    return std::nullopt;
  }

  return transfer_match_t{std::move(from_rules), std::move(to_rules)};
}

bool is_applicable(fares const& f,
                   fare_profile const& pr,
                   fares::fare_product const& p) {
  auto const rider_ok = p.rider_category_ == rider_category_idx_t::invalid() ||
                        (pr.rider_category_ == rider_category_idx_t::invalid()
                             ? f.rider_categories_.size() == 1U ||
                                   f.rider_categories_[p.rider_category_]
                                       .is_default_fare_category_
                             : p.rider_category_ == pr.rider_category_);
  auto const media_ok = p.media_ == fare_media_idx_t::invalid() ||
                        f.fare_media_[p.media_].type_ ==
                            fares::fare_media::fare_media_type::kNone ||
                        pr.media_ == fare_media_idx_t::invalid() ||
                        p.media_ == pr.media_;
  return rider_ok && media_ok;
}

// min price over all product rows of that product (applicable for the profile)
std::optional<fares::fare_product> cheapest(
    fares const& f,
    fare_profile const& pr,
    fare_media_idx_t const media,
    fare_product_idx_t const p,
    std::optional<fares::fare_product> const& init = std::nullopt) {
  auto min = init;
  for (auto const& x : f.fare_products_[p]) {
    if (is_applicable(f, pr, x) &&
        (media == fare_media_idx_t::invalid() ||
         x.media_ == fare_media_idx_t::invalid() || x.media_ == media) &&
        (!min || x.amount_ < min->amount_)) {
      min = x;
    }
  }
  return min;
}

// min price over all matching rules + their products applicable for the profile
std::optional<fares::fare_product> cheapest(fares const& f,
                                            fare_profile const& pr,
                                            fare_media_idx_t const media,
                                            fare_leg const& l) {
  auto min = std::optional<fares::fare_product>{};
  for (auto const& rule : l.rule_) {
    min = cheapest(f, pr, media, rule.fare_product_, min);
  }
  return min;
}

void for_each_fare_transfer_product(fares const& f,
                                    fare_profile const& pr,
                                    fare_media_idx_t const media,
                                    fare_transfer const& t,
                                    auto&& buy_fn) {
  using ftt = fares::fare_transfer_rule::fare_transfer_type;

  // Buy leg products according to the transfer rule.
  if (t.rules_.front().fare_transfer_type_ != ftt::kAB) {
    buy_fn(cheapest(f, pr, media, t.legs_.front()));
  }

  for (auto const [i, r] : utl::enumerate(t.rules_)) {
    auto const next = cheapest(f, pr, media, t.legs_[i + 1U]);

    // Buy the transfer product for each transfer.
    if (r.fare_product_ != fare_product_idx_t::invalid()) {
      auto transfer = cheapest(f, pr, media, r.fare_product_);
      if (transfer.has_value()) {
        transfer->amount_ = std::max(
            transfer->amount_, next.has_value() ? -next->amount_ : cost_t{0});
      }
      buy_fn(transfer);
    }
    if (r.fare_transfer_type_ == ftt::kAPlusABPlusB) {
      buy_fn(next);
    }
  }
}

void for_each_cheapest_product(fares const& f,
                               fare_profile const& pr,
                               fare_media_idx_t const media,
                               fare_transfer const& t,
                               auto&& buy_fn) {
  if (!t.rules_.empty()) {
    // fare transfer rule
    for_each_fare_transfer_product(f, pr, media, t, buy_fn);
  } else {
    // single leg
    buy_fn(cheapest(f, pr, media, t.legs_.front()));
  }
}

std::optional<cost_t> price_of(fares const& f,
                               fare_profile const& pr,
                               fare_media_idx_t const media,
                               fare_transfer const& t) {
  auto sum = cost_t{0};
  auto missing = false;
  auto const add = [&](std::optional<fares::fare_product> const& x) {
    if (x.has_value()) {
      sum += x->amount_;
    } else {
      missing = true;
    }
  };
  for_each_cheapest_product(f, pr, media, t, add);
  return !t.rules_.empty() && missing ? std::nullopt : std::optional{sum};
}

std::optional<fare_media_idx_t> transfer_media(fares const& f,
                                               fare_profile const& pr,
                                               fare_transfer const& t) {
  using fmb = fares::fare_transfer_rule::fare_media_behavior;
  if (f.fare_media_.empty() ||
      utl::all_of(t.rules_, [](fares::fare_transfer_rule const& r) {
        return r.fare_media_behavior_ == fmb::kAnyMedia;
      })) {
    return fare_media_idx_t::invalid();
  }
  auto best = std::optional<std::pair<cost_t, fare_media_idx_t>>{};
  for (auto m = fare_media_idx_t{0U}; m != f.fare_media_.size(); ++m) {
    auto const price = price_of(f, pr, m, t);
    if (price.has_value() && (!best || *price < best->first)) {
      best = std::pair{*price, m};
    }
  }
  return best.transform([](auto const& x) { return x.second; });
}

std::optional<cost_t> price_of(fares const& f,
                               fare_profile const& pr,
                               fare_transfer const& t) {
  return transfer_media(f, pr, t).and_then(
      [&](fare_media_idx_t const m) { return price_of(f, pr, m, t); });
}

using from_leg_idx_t = cista::strong<std::uint32_t, struct _from_leg_idx>;
using candidate_idx_t = cista::strong<std::uint32_t, struct _candidate_idx>;

constexpr auto const kStandaloneLeg = candidate_idx_t{0U};
using fare_candidates_t = vecvec<from_leg_idx_t, fare_transfer>;

fare_candidates_t collect_candidates(fares const& f,
                                     std::span<fare_leg const> legs) {
  auto const concrete = [&](auto const leg_group) {
    auto groups = utl::to_vec(
        f.fare_transfer_rules_  //
        | sv::transform(leg_group)  //
        | sv::filter([](auto x) { return x != leg_group_idx_t::invalid(); }));
    utl::erase_duplicates(groups);
    return groups;
  };

  auto const concrete_from =
      concrete(&fares::fare_transfer_rule::from_leg_group_);
  auto const concrete_to = concrete(&fares::fare_transfer_rule::to_leg_group_);

  auto cands = fare_candidates_t{};
  for (auto i = 0U; i != legs.size(); ++i) {
    // kStandaloneLeg candiate
    cands.emplace_back(std::array{fare_transfer{{}, {legs[i]}}});

    // fare transfers
    for (auto c = 0U; c != cands.back().size(); ++c) {
      auto const t = cands.back()[c];
      auto const next = i + t.legs_.size();
      if (next == legs.size()) {
        continue;
      }
      for (auto const& r : f.fare_transfer_rules_) {
        auto const same_rule = sr::distance(
            t.rules_  //
            | sv::reverse  //
            | sv::take_while([&](auto const& x) { return x == r; }));
        if (r.transfer_count_ != -1 && same_rule >= r.transfer_count_) {
          continue;
        }
        auto m = match_transfer_rule(r, legs[i], t.legs_.back(), legs[next],
                                     concrete_from, concrete_to);
        if (!m.has_value()) {
          continue;
        }
        auto extended = t;
        extended.rules_.push_back(r);
        extended.legs_.back().rule_ = std::move(m->first);
        extended.legs_.push_back(legs[next]);
        extended.legs_.back().rule_ = std::move(m->second);
        cands.back().push_back(std::move(extended));
      }
    }
  }
  return cands;
}

std::vector<fare_profile> collect_profiles(fares const& f,
                                           fare_candidates_t const& cands) {
  auto profiles = std::vector<fare_profile>{{}};  // idx=0 = default
  auto const add_profiles = [&](fare_product_idx_t const p) {
    if (p == fare_product_idx_t::invalid()) {
      return;
    }
    for (auto const& x : f.fare_products_[p]) {
      auto const pr = fare_profile{x.rider_category_, x.media_};
      if (!contains(profiles, pr)) {
        profiles.push_back(pr);
      }
    }
  };
  for (auto const start : cands) {
    for (auto const& t : start) {
      if (!t.rules_.empty()) {
        for (auto const& r : t.rules_) {
          add_profiles(r.fare_product_);
        }
      } else {
        for (auto const& r : t.legs_.front().rule_) {
          add_profiles(r.fare_product_);
        }
      }
    }
  }
  return profiles;
}

std::pair<cost_t, std::vector<candidate_idx_t>> cheapest_cover(
    fares const& f, fare_profile const& pr, fare_candidates_t const& cands) {
  // Cheapest cover of legs [i, n) by standalone legs and transfers.
  struct cover {
    cost_t cost_;
    candidate_idx_t candidate_;
  };
  auto const n = cands.size();
  auto best = std::vector<cover>(n + 1U, {{}, candidate_idx_t{0U}});
  for (auto i = n; i-- != 0U;) {
    best[i] = {std::numeric_limits<cost_t>::max(), candidate_idx_t::invalid()};
    for (auto const [c, t] : utl::enumerate(cands[from_leg_idx_t{i}])) {
      auto const price = price_of(f, pr, t);
      if (!price.has_value()) {
        continue;
      }
      auto const cost = *price + best[i + t.legs_.size()].cost_;
      auto const is_better = best[i].candidate_ == kStandaloneLeg
                                 ? cost <= best[i].cost_
                                 : cost < best[i].cost_;
      if (is_better) {
        best[i] = {cost, candidate_idx_t{c}};
      }
    }
  }

  auto entries = std::vector<candidate_idx_t>{};
  for (auto i = 0U; i != n;
       i += cands[from_leg_idx_t{i}][to_idx(entries.back())].legs_.size()) {
    entries.push_back(best[i].candidate_);
  }
  return {best[0].cost_, std::move(entries)};
}

fare_option::traveler buy(fares const& f,
                          fare_profile const& pr,
                          std::vector<fare_transfer> const& transfers,
                          cost_t const total) {
  auto traveler =
      fare_option::traveler{pr, std::nullopt, string_idx_t::invalid()};
  auto currencies = std::vector<string_idx_t>{};
  auto const add = [&](std::optional<fares::fare_product> const& x) {
    if (x.has_value()) {
      currencies.push_back(x->currency_code_);
    }
  };
  for (auto const& t : transfers) {
    for_each_cheapest_product(
        f, pr, transfer_media(f, pr, t).value_or(fare_media_idx_t::invalid()),
        t, add);
  }
  if (sr::adjacent_find(currencies, sr::not_equal_to{}) == currencies.end()) {
    traveler.total_ = total;
    traveler.currency_ =
        currencies.empty() ? string_idx_t::invalid() : currencies.front();
  }
  return traveler;
}

std::vector<fare_option> get_fare_options(timetable const& tt,
                                          rt_timetable const* rtt,
                                          journey const& j) {
  auto const fare_legs =
      utl::to_vec(join_legs(tt, j), [&](effective_fare_leg_t const& l) {
        return match_leg_rule(tt, rtt, l);
      });

  auto options = std::vector<fare_option>{};
  auto const same_src = [](auto&& a, auto&& b) { return a.src_ == b.src_; };
  for (auto const src_legs : fare_legs | sv::chunk_by(same_src)) {
    auto const& f = tt.fares_[src_legs.front().src_];
    auto const cands = collect_candidates(f, src_legs);
    auto const profiles = collect_profiles(f, cands);
    auto const first_option = options.size();
    auto covers = std::vector<std::vector<candidate_idx_t>>{};
    for (auto const& pr : profiles) {
      auto const [total, cover] = cheapest_cover(f, pr, cands);
      auto const k = static_cast<std::size_t>(
          std::distance(begin(covers), utl::find(covers, cover)));
      if (k == covers.size()) {
        auto transfers = std::vector<fare_transfer>{};
        auto start = 0U;
        for (auto const c : cover) {
          transfers.push_back(cands[from_leg_idx_t{start}][to_idx(c)]);
          start += transfers.back().legs_.size();
        }
        options.push_back({{}, std::move(transfers)});
        covers.emplace_back(cover);
      }
      auto& o = options[first_option + k];
      o.travelers_.push_back(buy(f, pr, o.transfers_, total));
    }
  }
  return options;
}

}  // namespace nigiri
