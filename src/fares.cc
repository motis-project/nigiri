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

network_idx_t get_network(fares const& f, rt::frun const& fr) {
  auto const route_id = fr.tt_->trip_route_id_[fr.trip_idx()];
  return utl::lookup(f.route_networks_, route_id)
      .value_or(network_idx_t::invalid());
}

sparse_vecvec<location_idx_t, area_idx_t>::const_bucket get_areas(
    timetable const& tt, location_idx_t const l) {
  auto const l_areas = tt.location_areas_.at(l);
  return l_areas.empty() ? tt.location_areas_.at(parent(tt, l)) : l_areas;
}

bool join(timetable const& tt,
          rt_timetable const* rtt,
          fares const& f,
          routing::journey::leg const& a_l,
          routing::journey::leg const& b_l) {
  auto const r_a = std::get<routing::journey::run_enter_exit>(a_l.uses_);
  auto const r_b = std::get<routing::journey::run_enter_exit>(b_l.uses_);
  auto const a = rt::frun{tt, rtt, r_a.r_};
  auto const b = rt::frun{tt, rtt, r_b.r_};

  if (!a.is_scheduled() || !b.is_scheduled()) {
    return false;
  }

  // Leg join rules require network to be defined.
  auto const network_a = get_network(f, a);
  auto const network_b = get_network(f, b);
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
             f.fare_leg_join_rules_, [&](fares::fare_leg_join_rule const& jr) {
               auto const networks_match =
                   jr.from_network_ == network_a && jr.to_network_ == network_b;
               auto const stops_match =
                   jr.from_stop_ == location_idx_t::invalid() &&
                           jr.to_stop_ == location_idx_t::invalid()
                       ? from_station == to_station
                       : (jr.from_stop_ == from_station ||
                          jr.from_stop_ == from) &&
                             (jr.to_stop_ == to_station || jr.to_stop_ == to);
               return networks_match && stops_match;
             }) != end(f.fare_leg_join_rules_);
}

bool is_transit(journey::leg const& l) {
  return std::holds_alternative<journey::run_enter_exit>(l.uses_);
}

timeframe_group_idx_t match_timeframe(timetable const& tt,
                                      fares const& f,
                                      location_idx_t const l,
                                      transport_idx_t const t,
                                      unixtime_t const time) {
  auto const stop_tz = tt.locations_.location_timezones_.at(l);
  auto const& tz = tt.timezones_.at(
      stop_tz == timezone_idx_t::invalid()
          ? tt.providers_[tt.transport_section_providers_.at(t).at(0)].tz_
          : stop_tz);
  auto const base_day = std::chrono::time_point_cast<date::days>(
      to_local_time(tz, tt.internal_interval_days().from_));
  for (auto i = timeframe_group_idx_t{0U}; i != f.timeframes_.size(); ++i) {
    for (auto const& tf : f.timeframes_[i]) {
      auto const local_time = to_local_time(tz, time);
      auto const day = std::chrono::time_point_cast<date::days>(local_time);
      auto const day_idx = static_cast<std::size_t>((day - base_day).count());
      if (day + tf.start_time_ <= local_time &&
          local_time < day + tf.end_time_ &&  //
          day_idx < tf.service_.size() && tf.service_.test(day_idx)) {
        return i;
      }
    }
  }
  return timeframe_group_idx_t::invalid();
}

std::vector<fares::fare_leg_rule> match_leg_rule(
    timetable const& tt,
    rt_timetable const* rtt,
    fares const& f,
    effective_fare_leg_t const& effective_leg) {
  auto const& first = effective_leg.front();
  auto const& last = effective_leg.back();

  auto const [first_r, first_stop_range] =
      std::get<journey::run_enter_exit>(first.uses_);
  auto const first_trip = rt::frun{tt, rtt, first_r};

  auto const [last_r, last_stop_range] =
      std::get<journey::run_enter_exit>(last.uses_);
  auto const last_trip = rt::frun{tt, rtt, last_r};

  auto const from = first_trip[first_stop_range.from_];
  auto const to = last_trip[last_stop_range.to_ - 1];

  if (!first_trip.is_scheduled() || !last_trip.is_scheduled()) {
    return {};
  }

  auto const from_network = get_network(f, first_trip);
  auto const to_network = get_network(f, last_trip);
  auto const network =
      from_network == to_network ? from_network : network_idx_t::invalid();

  auto const from_tf =
      match_timeframe(tt, f, from.get_location_idx(), from.fr_->t_.t_idx_,
                      from.time(event_type::kDep));

  auto const to_tf =
      match_timeframe(tt, f, to.get_location_idx(), to.fr_->t_.t_idx_,
                      to.time(event_type::kArr));

  auto const any_stop = [&](auto&& pred) {
    return sr::any_of(
        effective_leg | sv::filter(is_transit), [&](journey::leg const& l) {
          auto const ree = std::get<journey::run_enter_exit>(l.uses_);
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

  auto const opts = [&](auto const val, auto const& concrete) {
    using T = std::decay_t<decltype(val)>;
    auto const n = val != T::invalid() && !concrete.contains(val) ? 2U : 1U;
    return std::array{val, T::invalid()} | sv::take(n);
  };
  auto const no_concrete = hash_set<timeframe_group_idx_t>{};

  auto matching_rules = std::vector<fares::fare_leg_rule>{};
  for_each_area(from.get_location_idx(), [&](area_idx_t const from_area) {
    for_each_area(to.get_location_idx(), [&](area_idx_t const to_area) {
      auto const nets = opts(network, f.concrete_networks_);
      auto const froms = opts(from_area, f.concrete_from_areas_);
      auto const tos = opts(to_area, f.concrete_to_areas_);
      auto const from_tfs = opts(from_tf, no_concrete);
      auto const to_tfs = opts(to_tf, no_concrete);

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
  utl::erase_duplicates(matching_rules);
  auto const sort_key = [&](fares::fare_leg_rule const& r) {
    auto const p = f.fare_products_[r.fare_product_].front();
    auto const rider_not_default =
        p.rider_category_ == rider_category_idx_t::invalid() ||
        !f.rider_categories_[p.rider_category_].is_default_fare_category_;
    return std::tuple{-r.rule_priority_, rider_not_default, p.rider_category_,
                      p.price_.amount_, tt.strings_.get(p.name_)};
  };
  utl::sort(matching_rules,
            [&](fares::fare_leg_rule const& a, fares::fare_leg_rule const& b) {
              return sort_key(a) < sort_key(b);
            });

  if (!matching_rules.empty()) {
    auto const highest_prio = matching_rules.front().rule_priority_;
    utl::erase_if(matching_rules, [&](fares::fare_leg_rule const x) {
      return x.rule_priority_ < highest_prio;
    });
  }

  return matching_rules;
}

std::vector<fares::fare_leg_rule> get_matching_rules(
    std::span<fares::fare_leg_rule const> rules,
    leg_group_idx_t const leg_group,
    hash_set<leg_group_idx_t> const& concrete) {
  auto matching = rules | sv::filter([&](fares::fare_leg_rule const& x) {
                    return leg_group == leg_group_idx_t::invalid()
                               // unset=wildcard leg group matches if no other
                               // transfer rule names it
                               ? !concrete.contains(x.leg_group_idx_)
                               // otherwise: exact match
                               : leg_group == x.leg_group_idx_;
                  });
  return {begin(matching), end(matching)};
}

using transfer_match_t = std::pair<std::vector<fares::fare_leg_rule>,
                                   std::vector<fares::fare_leg_rule>>;
std::optional<transfer_match_t> match_transfer_rule(
    fares const& f,
    fares::fare_transfer_rule const& r,
    effective_fare_leg_t const& from,
    std::span<fares::fare_leg_rule const> a_rules,
    effective_fare_leg_t const& b,
    std::span<fares::fare_leg_rule const> b_rules) {
  using duration_limit_type = fares::fare_transfer_rule::duration_limit_type;

  auto const curr_dep =
      r.duration_limit_type_ == duration_limit_type::kCurrDepNextDep ||
      r.duration_limit_type_ == duration_limit_type::kCurrDepNextArr;
  auto const next_dep =
      r.duration_limit_type_ == duration_limit_type::kCurrDepNextDep ||
      r.duration_limit_type_ == duration_limit_type::kCurrArrNextDep;
  auto const start = curr_dep ? from.front().dep_time_ : from.back().arr_time_;
  auto const end = next_dep ? b.front().dep_time_ : b.back().arr_time_;

  auto const transfer_limit_ok =
      (r.duration_limit_ == fares::fare_transfer_rule::kNoDurationLimit ||
       r.duration_limit_ >= end - start);
  if (!transfer_limit_ok) {
    return std::nullopt;
  }

  auto from_rules = get_matching_rules(a_rules, r.from_leg_group_,
                                       f.concrete_from_leg_groups_);
  if (r.filter_fare_product_ != fare_product_idx_t::invalid()) {
    utl::erase_if(from_rules, [&](fares::fare_leg_rule const& x) {
      return x.fare_product_ != r.filter_fare_product_;
    });
  }
  if (from_rules.empty()) {
    return std::nullopt;
  }

  auto to_rules =
      get_matching_rules(b_rules, r.to_leg_group_, f.concrete_to_leg_groups_);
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

auto leg_products(std::span<fares::fare_leg_rule const> rules) {
  return rules | sv::transform(&fares::fare_leg_rule::fare_product_);
}

// min price over all product rows of the products (applicable for the profile)
std::optional<fare_product_ref> cheapest(fares const& f,
                                         fare_profile const& pr,
                                         fare_media_idx_t const media,
                                         auto&& products) {
  auto min = std::optional<fare_product_ref>{};
  for (auto const p : products) {
    for (auto const& x : f.fare_products_[p]) {
      if (is_applicable(f, pr, x) &&
          (media == fare_media_idx_t::invalid() ||
           x.media_ == fare_media_idx_t::invalid() || x.media_ == media) &&
          (!min || x.price_.amount_ < min->product_->price_.amount_ ||
           (x.price_.amount_ == min->product_->price_.amount_ &&
            x.media_ == pr.media_ && min->product_->media_ != pr.media_))) {
        min = fare_product_ref{p, &x};
      }
    }
  }
  return min;
}

struct fare_candidate {
  fare_transfer transfer_;
  std::vector<std::vector<fares::fare_leg_rule>> leg_rules_;
};

bool covered_by_transfer(fare_transfer const& t,
                         effective_fare_leg_idx_t const l) {
  using ftt = fares::fare_transfer_rule::fare_transfer_type;
  if (t.rules_.empty()) {
    return false;
  }
  auto const i = to_idx(l - t.legs_.from_);
  return i == 0U ? t.rules_.front().fare_transfer_type_ == ftt::kAB
                 : t.rules_[i - 1U].fare_transfer_type_ != ftt::kAPlusABPlusB;
}

void for_each_cheapest_product(fares const& f,
                               fare_profile const& pr,
                               fare_media_idx_t const media,
                               fare_candidate const& t,
                               auto&& buy_fn) {
  using ftt = fares::fare_transfer_rule::fare_transfer_type;
  auto const& legs = t.transfer_.legs_;
  for (auto const l : legs) {
    auto const i = to_idx(l - legs.from_);

    // Buy the transfer product for each transfer.
    if (i != 0U) {
      auto const& rule = t.transfer_.rules_[i - 1U];
      auto const product = rule.fare_product_;
      auto const continues_rule = i != 1U && t.transfer_.rules_[i - 2U] == rule;
      if (product != fare_product_idx_t::invalid() && !continues_rule) {
        auto const bought_at =
            i == 1U && rule.fare_transfer_type_ == ftt::kAB ? legs.from_ : l;
        buy_fn(bought_at, cheapest(f, pr, media, sv::single(product)));
      }
    }

    // Buy leg products according to the transfer rule.
    if (!covered_by_transfer(t.transfer_, l)) {
      buy_fn(l, cheapest(f, pr, media, leg_products(t.leg_rules_[i])));
    }
  }
}

constexpr auto const kUnpriced = std::numeric_limits<cost_t>::max() / 1024;

std::optional<cost_t> price_of(fares const& f,
                               fare_profile const& pr,
                               fare_media_idx_t const media,
                               fare_candidate const& t) {
  auto sum = cost_t{0};
  auto missing = false;
  auto const add = [&](effective_fare_leg_idx_t,
                       std::optional<fare_product_ref> const& x) {
    if (x.has_value()) {
      sum += x->product_->price_.amount_;
    } else {
      missing = true;
    }
  };
  for_each_cheapest_product(f, pr, media, t, add);
  return !t.transfer_.rules_.empty() && missing
             ? std::nullopt
             : std::optional{missing ? sum + kUnpriced
                                     : std::max(sum, cost_t{0})};
}

std::optional<std::pair<cost_t, fare_media_idx_t>> cheapest_media(
    fares const& f, fare_profile const& pr, fare_candidate const& t) {
  using fmb = fares::fare_transfer_rule::fare_media_behavior;
  auto const priced = [&](fare_media_idx_t const m) {
    return price_of(f, pr, m, t).transform([&](cost_t const c) {
      return std::pair{c, m};
    });
  };
  if (f.fare_media_.empty() ||
      utl::all_of(t.transfer_.rules_, [](fares::fare_transfer_rule const& r) {
        return r.fare_media_behavior_ == fmb::kAnyMedia;
      })) {
    return priced(fare_media_idx_t::invalid());
  }
  auto best = std::optional<std::pair<cost_t, fare_media_idx_t>>{};
  for (auto m = fare_media_idx_t{0U}; m != f.fare_media_.size(); ++m) {
    auto const x = priced(m);
    if (x.has_value() && (!best || x->first < best->first)) {
      best = x;
    }
  }
  return best;
}

using candidate_idx_t = cista::strong<std::uint32_t, struct _candidate_idx>;

constexpr auto const kStandaloneLeg = candidate_idx_t{0U};
using fare_candidates_t = vecvec<effective_fare_leg_idx_t, fare_candidate>;
using cover_t = std::vector<fare_candidate const*>;

fare_candidates_t collect_candidates(fares const& f,
                                     feed_fares const& s,
                                     leg_rules_t const& leg_rules) {
  auto cands = fare_candidates_t{};
  for (auto i = effective_fare_leg_idx_t{0U}; i != s.legs_.size(); ++i) {
    // kStandaloneLeg candiate
    cands.emplace_back(std::array{
        fare_candidate{{{}, {i, i + 1U}}, {utl::to_vec(leg_rules[i])}}});

    // fare transfers
    for (auto c = 0U; c != cands.back().size(); ++c) {
      auto const t = cands.back()[c];
      auto const next = t.transfer_.legs_.to_;
      if (next == s.legs_.size()) {
        continue;
      }
      for (auto const& r : f.fare_transfer_rules_) {
        auto const same_rule = sr::distance(
            t.transfer_.rules_  //
            | sv::reverse  //
            | sv::take_while([&](auto const& x) { return x == r; }));
        if (r.transfer_count_ != -1 && same_rule >= r.transfer_count_) {
          continue;
        }
        auto m = match_transfer_rule(f, r, s.legs_[i], t.leg_rules_.back(),
                                     s.legs_[next], leg_rules[next]);
        if (!m.has_value()) {
          continue;
        }
        auto extended = t;
        extended.transfer_.rules_.push_back(r);
        ++extended.transfer_.legs_.to_;
        extended.leg_rules_.back() = std::move(m->first);
        extended.leg_rules_.push_back(std::move(m->second));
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
      for (auto const& r : t.transfer_.rules_) {
        add_profiles(r.fare_product_);
      }
      for (auto const& r : t.leg_rules_.front()) {
        add_profiles(r.fare_product_);
      }
    }
  }
  return profiles;
}

cover_t cheapest_cover(fares const& f,
                       fare_profile const& pr,
                       fare_candidates_t const& cands) {
  // Cheapest cover of legs [i, n) by standalone legs and transfers.
  struct cover {
    cost_t cost_;
    candidate_idx_t candidate_;
  };
  auto const n = effective_fare_leg_idx_t{cands.size()};
  auto best = vector_map<effective_fare_leg_idx_t, cover>(cands.size() + 1U);
  for (auto i = n; i-- != effective_fare_leg_idx_t{0U};) {
    best[i] = {std::numeric_limits<cost_t>::max(), candidate_idx_t::invalid()};
    for (auto const [c, t] : utl::enumerate(cands[i])) {
      auto const price = cheapest_media(f, pr, t);
      if (!price.has_value()) {
        continue;
      }
      auto const cost = price->first + best[t.transfer_.legs_.to_].cost_;
      auto const is_better = best[i].candidate_ == kStandaloneLeg
                                 ? cost <= best[i].cost_
                                 : cost < best[i].cost_;
      if (is_better) {
        best[i] = {cost, candidate_idx_t{c}};
      }
    }
  }

  auto entries = cover_t{};
  for (auto i = effective_fare_leg_idx_t{0U}; i != n;
       i = entries.back()->transfer_.legs_.to_) {
    entries.push_back(&cands[i][to_idx(best[i].candidate_)]);
  }
  return entries;
}

fare_profile price_profile(fares const& f,
                           fare_profile const& pr,
                           cover_t const& cover) {
  auto p = pr;
  auto const n_legs =
      cover.empty() ? 0U : to_idx(cover.back()->transfer_.legs_.to_);
  p.fare_leg_products_.resize(n_legs);
  auto total = cost_t{0};
  auto transfer_total = cost_t{0};
  auto currencies = std::vector<string_idx_t>{};
  auto const buy = [&](effective_fare_leg_idx_t const l,
                       std::optional<fare_product_ref> const& x) {
    if (x.has_value()) {
      p.fare_leg_products_[l].picked_.push_back(*x);
      transfer_total += x->product_->price_.amount_;
      currencies.push_back(x->product_->price_.currency_);
    }
  };
  for (auto const* t : cover) {
    auto const media = cheapest_media(f, pr, *t)
                           .transform([](auto const& x) { return x.second; })
                           .value_or(fare_media_idx_t::invalid());
    transfer_total = cost_t{0};
    for_each_cheapest_product(f, pr, media, *t, buy);
    total += std::max(transfer_total, cost_t{0});
    auto& first_leg_products = p.fare_leg_products_[t->transfer_.legs_.from_];
    first_leg_products.unpriced_ =
        t->transfer_.rules_.empty() && first_leg_products.picked_.empty();
    for (auto const l : t->transfer_.legs_) {
      if (covered_by_transfer(t->transfer_, l)) {
        continue;
      }
      auto& products_at_leg = p.fare_leg_products_[l];
      auto const& rules = t->leg_rules_[to_idx(l - t->transfer_.legs_.from_)];
      for (auto const product : leg_products(rules)) {
        auto const is_listed = [&](fare_product_ref const& x) {
          return x.product_idx_ == product;
        };
        if (product == fare_product_idx_t::invalid() ||
            utl::any_of(products_at_leg.picked_, is_listed) ||
            utl::any_of(products_at_leg.alternatives_, is_listed)) {
          continue;
        }
        if (auto const x = cheapest(f, pr, fare_media_idx_t::invalid(),
                                    sv::single(product));
            x.has_value()) {
          products_at_leg.alternatives_.push_back(*x);
        }
      }
      sr::stable_sort(
          products_at_leg.alternatives_, {},
          [](fare_product_ref const& x) { return x.product_->price_.amount_; });
    }
  }
  if (sr::adjacent_find(currencies, sr::not_equal_to{}) == currencies.end()) {
    p.total_ = price{total, currencies.empty() ? string_idx_t::invalid()
                                               : currencies.front()};
  }
  return p;
}

fare_option to_fare_option(cover_t const& cover) {
  auto o = fare_option{};
  for (auto const* t : cover) {
    o.transfers_.push_back(t->transfer_);
    for (auto const l : t->transfer_.legs_) {
      auto const& rules = t->leg_rules_[to_idx(l - t->transfer_.legs_.from_)];
      o.leg_rules_.emplace_back(
          covered_by_transfer(t->transfer_, l)
              ? std::span<fares::fare_leg_rule const>{}
              : std::span<fares::fare_leg_rule const>{rules});
    }
  }
  return o;
}

std::vector<feed_fares> get_feed_fares(timetable const& tt,
                                       rt_timetable const* rtt,
                                       journey const& j) {
  auto const src = [&](journey::leg const& l) {
    auto const fr =
        rt::frun{tt, rtt, std::get<journey::run_enter_exit>(l.uses_).r_};
    return fr.is_scheduled() ? tt.trip_id_src_[fr.trip_idx()] : fr.id().src_;
  };
  auto const same_src = [&](journey::leg const& a, journey::leg const& b) {
    return src(a) == src(b);
  };

  auto feeds = std::vector<feed_fares>{};
  for (auto const src_legs :
       j.legs_ | sv::filter(is_transit) | sv::chunk_by(same_src)) {
    auto const& f = tt.fares_[src(src_legs.front())];
    if (f.fare_leg_rule_groups_.empty()) {
      continue;
    }
    auto& s = feeds.emplace_back(src(src_legs.front()));
    auto const can_join = [&](journey::leg const& a, journey::leg const& b) {
      return join(tt, rtt, f, a, b);
    };
    for (auto const legs : src_legs | sv::chunk_by(can_join)) {
      s.legs_.emplace_back(&legs.front(), &legs.back() + 1);
    }
    auto leg_rules = leg_rules_t{};
    for (auto const& l : s.legs_) {
      leg_rules.emplace_back(match_leg_rule(tt, rtt, f, l));
    }
    auto const cands = collect_candidates(f, s, leg_rules);
    auto const profiles = collect_profiles(f, cands);
    auto covers = std::vector<cover_t>{};
    for (auto const& pr : profiles) {
      auto const cover = cheapest_cover(f, pr, cands);
      auto const k = static_cast<std::size_t>(
          std::distance(begin(covers), utl::find(covers, cover)));
      if (k == covers.size()) {
        s.options_.push_back(to_fare_option(cover));
        covers.emplace_back(cover);
      }
      s.options_[k].profiles_.push_back(price_profile(f, pr, cover));
    }
  }
  return feeds;
}

}  // namespace nigiri
