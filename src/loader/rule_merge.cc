#include "nigiri/loader/rule_merge.h"

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "utl/concat.h"
#include "utl/erase_duplicates.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/zip.h"

#include "nigiri/loader/transfer_rules.h"
#include "nigiri/common/merge_sorted.h"
#include "nigiri/rt/frun.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

void add_same_stops(timetable const& tt,
                    same_stops_t& same_stops,
                    route_idx_t const a,
                    route_idx_t const b) {
  auto const& parents = tt.locations_.parents_;
  auto const add = [&](location_idx_t const l, location_idx_t const m) {
    if (l != location_idx_t::invalid()) {
      auto& v = same_stops[l];
      if (utl::find(v, m) == end(v)) {
        v.push_back(m);
      }
    }
  };
  auto const seq_a = tt.route_location_seq_[a];
  auto const seq_b = tt.route_location_seq_[b];
  for (auto const [sa, sb] : utl::zip(seq_a, seq_b)) {
    auto const x = stop{sa}.location_idx();
    auto const y = stop{sb}.location_idx();
    if (x != y) {
      add(x, y);
      add(y, x);
      add(parents[x], y);
      add(parents[y], x);
    }
  }
}

std::span<location_idx_t const> same_as(same_stops_t const& same_stops,
                                        location_idx_t const l) {
  auto const it = same_stops.find(l);
  return it == end(same_stops) ? std::span<location_idx_t const>{}
                               : std::span{it->second};
}

void copy_rules(timetable const& tt,
                copied_rules_t& copied_rules,
                transport_idx_t const from,
                transport_idx_t const to) {
  auto own = std::vector<trip_rules>{};
  get_transport_rules(tt, from, own);
  auto const copied_from = utl::lookup(copied_rules, from);
  if (!copied_from &&
      utl::all_of(own, [](trip_rules const& x) { return x.empty(); })) {
    return;
  }

  // The rules at the stops of `from` as scheduled. Not copied: a rule at a
  // stop `from` only reaches by a track change in real time (e.g. a platform of
  // its station it does not stop at).
  auto rules = std::vector<std::pair<transfer_rule_side_idx, stop_idx_t>>{};
  auto const seq = tt.route_location_seq_[tt.transport_route_[from]];
  auto sig = signature_t{};
  for (auto i = stop_idx_t{0U}; i != seq.size(); ++i) {
    get_stop_signature(tt, from, own, i, stop{seq[i]}.location_idx(), sig);
    for (auto const r : sig) {
      rules.emplace_back(r, i);
    }
  }
  if (copied_from) {
    utl::concat(rules, *copied_from);
  }
  if (rules.empty()) {
    return;
  }

  // Duplicates that keep days of their own pass copied rules on in circles:
  // each transport holds every rule once.
  auto& v = copied_rules[to];
  utl::concat(v, rules);
  utl::erase_duplicates(v);
}

void write_merged_rules(timetable& tt,
                        same_stops_t const& same_stops,
                        copied_rules_t const& copied_rules) {
  auto& tr = tt.transfer_rules_;

  // rule -> survivor trips
  auto copied_to =
      std::vector<std::pair<transfer_rule_side_idx,
                            std::pair<trip_idx_t, location_idx_t>>>{};
  for (auto const& [t, rules] : copied_rules) {
    auto const fr = rt::frun::from_t(tt, nullptr, {t, day_idx_t{0U}});
    for (auto const& [r, i] : rules) {
      auto const stp = fr[i];
      copied_to.push_back(
          {r, {stp.get_trip_idx(r.ev_type()), stp.get_location_idx()}});
    }
  }
  utl::sort(copied_to);

  // Where this rule applies in the survivor trips.
  auto const stops = [&](location_idx_t const s,  //
                         transfer_rule const& r,  //
                         transfer_rule_side_idx const x,
                         std::vector<location_idx_t>& v) {
    v.clear();
    v.push_back(s);
    if (r.trip(x.ev_type()) == trip_idx_t::invalid()) {
      // route qualified rules r@s
      // unqualified rules *@s
      utl::concat(v, same_as(same_stops, s));
    }
    for (auto const& [trip, l] : values_of(copied_to, x)) {
      // merged trip t'@l - unless the rule applies there (station of l)
      if (!tt.locations_.is_self_or_parent(s, l)) {
        v.push_back(l);
      }
    }
    utl::erase_duplicates(v);
  };

  // Copy rules to survivors.
  auto entries = vector<qualified_side<trip_idx_t>>{};
  auto from = std::vector<location_idx_t>{};
  auto to = std::vector<location_idx_t>{};
  auto const n_rules = tr.rules_.size();
  for (auto i = 0U; i != n_rules; ++i) {
    auto const rule = transfer_rule_idx_t{i};
    auto const r = tr.rules_[rule];
    auto const first = transfer_rule_idx_t{tr.rules_.size()};
    stops(r.from_stop_, r, {rule, event_type::kArr}, from);
    stops(r.to_stop_, r, {rule, event_type::kDep}, to);
    for (auto const from_stop : from) {
      for (auto const to_stop : to) {
        if (from_stop != r.from_stop_ || to_stop != r.to_stop_) {
          auto copy = r;
          copy.from_stop_ = from_stop;
          copy.to_stop_ = to_stop;
          tr.rules_.push_back(copy);
        }
      }
    }

    auto const copies = interval{first, transfer_rule_idx_t{tr.rules_.size()}};
    for (auto const ev : {event_type::kArr, event_type::kDep}) {
      for (auto const& [trip, l] :
           values_of(copied_to, transfer_rule_side_idx{rule, ev})) {
        auto const add = [&](transfer_rule_idx_t const c) {
          auto const stop = tr.rules_[c].stop(ev);
          if (tt.locations_.is_self_or_parent(stop, l)) {
            entries.push_back({trip, tt.locations_.get_root_idx(stop),
                               transfer_rule_side_idx{c, ev}});
          }
        };
        add(rule);
        for (auto const c : copies) {
          add(c);
        }
      }
    }
  }
  store_rule_lookups(tt, {transfer_rule_idx_t{n_rules},
                          transfer_rule_idx_t{tr.rules_.size()}});
  merge_sorted(tr.trip_rules_, entries);
}

}  // namespace nigiri::loader
