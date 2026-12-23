#pragma once

#include <optional>

#include "utl/helpers/algorithm.h"

#include "nigiri/rt/frun.h"
#include "nigiri/rt/run.h"
#include "nigiri/string_store.h"
#include "nigiri/timetable.h"
#include "nigiri/transfer_rules.h"
#include "nigiri/types.h"

namespace nigiri {

using alert_str_idx_t = cista::strong<std::uint32_t, struct _alert_string_idx>;
using alert_idx_t = cista::strong<std::uint32_t, struct _alert_idx>;

enum class alert_cause : std::uint8_t {
  kUnknownCause,
  kOtherCause,
  kTechnicalProblem,
  kStrike,
  kDemonstration,
  kAccident,
  kHoliday,
  kWeather,
  kMaintenance,
  kConstruction,
  kPoliceActivity,
  kMedicalEmergency,
  kSpecialEvent
};

std::string_view to_str(alert_cause);
std::ostream& operator<<(std::ostream&, alert_cause);

enum class alert_effect : std::uint8_t {
  kNoService,
  kReducedService,
  kSignificantDelays,
  kDetour,
  kAdditionalService,
  kModifiedService,
  kOtherEffect,
  kUnknownEffect,
  kStopMoved,
  kNoEffect,
  kAccessibilityIssue
};

std::string_view to_str(alert_effect);
std::ostream& operator<<(std::ostream&, alert_effect);

enum class alert_severity : std::uint8_t {
  kUnknownSeverity,
  kInfo,
  kWarning,
  kSevere
};

std::string_view to_str(alert_severity);
std::ostream& operator<<(std::ostream&, alert_severity);

struct alert_translation {
  alert_str_idx_t text_;
  alert_str_idx_t language_;
};

struct localized_image {
  alert_str_idx_t url_;
  alert_str_idx_t media_type_;
  alert_str_idx_t language_;
};

enum class alert_stop_match : std::uint8_t {
  kStopMatch,  // only alerts for the stop (or its parents)
  kStopMatchOrNoStop  // + alerts that name no stop (trip, route, agency)
};

struct alerts {
  struct by_route_id {
    CISTA_COMPARABLE()
    direction_id_t direction_;
    location_idx_t l_;
    alert_idx_t alert_;
  };
  struct by_agency {
    CISTA_COMPARABLE()
    route_type_t route_type_;
    location_idx_t l_;
    alert_idx_t alert_;
  };
  struct by_rt_transport {
    CISTA_COMPARABLE()
    location_idx_t l_;
    alert_idx_t alert_;
  };
  struct by_trip {
    CISTA_COMPARABLE()
    location_idx_t l_;
    alert_idx_t alert_;
    transport t_{transport::invalid()};
  };
  using by_route = by_rt_transport;
  using by_route_type = by_rt_transport;

  bool impacts(alert_idx_t const a, interval<unixtime_t> const& time) const {
    auto const periods = impact_period_[a];
    return periods.empty() ||
           utl::any_of(periods, [&](auto&& p) { return p.overlaps(time); });
  }

  // r.stop_range_ with one stop: alerts for that stop of every trip there,
  //   arrival to departure. More stops: alerts of every trip ridden (at least
  //   two of its stops), first departure to last arrival of its part.
  //   The alert period is checked against it.
  // match:
  //   - kStopMatchOrNoStop: for a stop, also alerts that name no stop
  //     => used for stop times
  //   - kStopMatch: only alerts for the stop, for the run only alerts that
  //     name no stop => used for itineraries (leg vs. from/to/intermediate)
  hash_set<alert_idx_t> get_alerts(timetable const& tt,
                                   rt_timetable const& rtt,
                                   rt::run const& r,
                                   alert_stop_match const match) const {
    auto alerts = hash_set<alert_idx_t>{};
    auto fr = rt::frun{tt, &rtt, r};
    if (!fr.is_scheduled()) {
      return alerts;
    }

    auto const is_stop = r.stop_range_.size() == 1;
    fr.stop_range_ = {stop_idx_t{0U}, fr.size()};  // all trips of the run
    fr.for_each_trip([&](trip_idx_t const t,
                         interval<stop_idx_t> const trip_stops) {
      auto const s = trip_stops.intersect(r.stop_range_);
      if (s.size() < (is_stop ? 1 : 2)) {
        return;
      }
      auto const first = rt::run_stop{.fr_ = &fr, .stop_idx_ = s.from_};
      auto const last = rt::run_stop{
          .fr_ = &fr, .stop_idx_ = static_cast<stop_idx_t>(s.to_ - 1U)};
      auto const from = first.time(is_stop && s.from_ != 0 ? event_type::kArr
                                                           : event_type::kDep);
      auto const to = last.time(
          is_stop && s.to_ != fr.size() ? event_type::kDep : event_type::kArr);
      auto const l =
          is_stop ? first.get_location_idx() : location_idx_t::invalid();
      auto const trip_alerts =
          get_alerts(tt, tt.trip_id_src_[t], t, r, l,
                     interval<unixtime_t>{from, to + duration_t{1}}, match);
      alerts.insert(begin(trip_alerts), end(trip_alerts));
    });
    return alerts;
  }

  // For flex (without run): explicit time window.
  hash_set<alert_idx_t> get_alerts(timetable const& tt,
                                   source_idx_t const src,
                                   trip_idx_t const t,
                                   rt::run const& r,
                                   location_idx_t const l,
                                   interval<unixtime_t> const& time,
                                   alert_stop_match const match) const {
    auto const route_id_idx = tt.trip_route_id_[t];
    auto const route_type = tt.route_ids_[src].route_id_type_[route_id_idx];
    auto const agency = tt.route_ids_[src].route_id_provider_[route_id_idx];
    auto const direction = tt.trip_direction_id_.test(t);
    auto const parent =
        l == location_idx_t::invalid() ? l : tt.locations_.parents_[l];
    auto const grandparent = parent == location_idx_t::invalid()
                                 ? location_idx_t::invalid()
                                 : tt.locations_.parents_[parent];
    auto const matches_location = [&](location_idx_t const x) {
      return x == l ||
             (match == alert_stop_match::kStopMatchOrNoStop &&
              x == location_idx_t::invalid()) ||
             (parent != location_idx_t::invalid() && parent == x) ||
             (grandparent != location_idx_t::invalid() && grandparent == x);
    };

    auto alerts = hash_set<alert_idx_t>{};

    if (r.is_rt()) {
      for (auto const& a : rt_transport_[r.rt_]) {
        if (matches_location(a.l_) && impacts(a.alert_, time)) {
          alerts.insert(a.alert_);
        }
      }
    }

    for (auto const& a : values_of(trip_, t)) {
      if ((!a.t_.is_valid() || a.t_ == r.t_) && matches_location(a.l_) &&
          impacts(a.alert_, time)) {
        alerts.insert(a.alert_);
      }
    }

    for (auto const& a :
         values_of(route_id_,
                   pair<source_idx_t, route_id_idx_t>{src, route_id_idx})) {
      if ((a.direction_ == direction_id_t::invalid() ||
           a.direction_ == direction) &&
          matches_location(a.l_) && impacts(a.alert_, time)) {
        alerts.insert(a.alert_);
      }
    }

    for (auto const& a : values_of(agency_, agency)) {
      if ((a.route_type_ == route_type_t::invalid() ||
           a.route_type_ == route_type) &&
          matches_location(a.l_) && impacts(a.alert_, time)) {
        alerts.insert(a.alert_);
      }
    }

    for (auto const& a : values_of(
             route_type_, pair<source_idx_t, route_type_t>{src, route_type})) {
      if (matches_location(a.l_) && impacts(a.alert_, time)) {
        alerts.insert(a.alert_);
      }
    }

    for (auto const x : {l, parent}) {
      if (x != location_idx_t::invalid()) {
        for (auto const a : values_of(location_, x)) {
          if (impacts(a, time)) {
            alerts.insert(a);
          }
        }
      }
    }

    return alerts;
  }

  void sort() {
    utl::sort(trip_);
    utl::sort(route_id_);
    utl::sort(agency_);
    utl::sort(route_type_);
    utl::sort(location_);
  }

  paged_vecvec<rt_transport_idx_t, by_rt_transport> rt_transport_;
  vector<pair<trip_idx_t, by_trip>> trip_;
  vector<pair<pair<source_idx_t, route_id_idx_t>, by_route_id>> route_id_;
  vector<pair<provider_idx_t, by_agency>> agency_;
  vector<pair<pair<source_idx_t, route_type_t>, by_route_type>> route_type_;
  vector<pair<location_idx_t, alert_idx_t>> location_;

  vecvec<alert_idx_t, interval<unixtime_t>> communication_period_;
  vecvec<alert_idx_t, interval<unixtime_t>> impact_period_;
  vecvec<alert_idx_t, alert_translation> cause_detail_;
  vecvec<alert_idx_t, alert_translation> effect_detail_;
  vecvec<alert_idx_t, alert_translation> url_;
  vecvec<alert_idx_t, alert_translation> header_text_;
  vecvec<alert_idx_t, alert_translation> description_text_;
  vecvec<alert_idx_t, alert_translation> tts_header_text_;
  vecvec<alert_idx_t, alert_translation> tts_description_text_;
  vecvec<alert_idx_t, alert_translation> image_alternative_text_;
  vecvec<alert_idx_t, localized_image> image_;
  vector_map<alert_idx_t, alert_cause> cause_;
  vector_map<alert_idx_t, alert_effect> effect_;
  vector_map<alert_idx_t, alert_severity> severity_level_;
  string_store<alert_str_idx_t> strings_;
};

}  // namespace nigiri
