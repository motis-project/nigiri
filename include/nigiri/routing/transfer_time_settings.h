#pragma once

#include "nigiri/types.h"

namespace nigiri {
struct rt_timetable;
}

namespace nigiri::routing {

struct transfer_time_settings {
  bool operator==(transfer_time_settings const& o) const {
    return use_arrival_uncertainty_ == o.use_arrival_uncertainty_ &&
           use_departure_uncertainty_ == o.use_departure_uncertainty_ &&
           default_ == o.default_ &&
           (default_ ||
            std::tie(min_transfer_time_, additional_time_, factor_) ==
                std::tie(o.min_transfer_time_, o.additional_time_, o.factor_));
  }

  bool use_uncertainty(event_type const ev) const {
    return ev == event_type::kArr ? use_arrival_uncertainty_
                                 : use_departure_uncertainty_;
  }

  bool default_{true};
  duration_t min_transfer_time_{0};
  duration_t additional_time_{0};
  float factor_{1.0F};
  bool use_arrival_uncertainty_{false};
  bool use_departure_uncertainty_{false};
};

bool has_transfer_uncertainty(rt_timetable const*,
                              transfer_time_settings const&);

template <typename T>
inline constexpr T adjusted_transfer_time(
    transfer_time_settings const& settings, T const duration) {
  if (settings.default_) {
    return duration;
  } else {
    return static_cast<T>(settings.additional_time_.count()) +
           std::max(
               static_cast<T>(settings.min_transfer_time_.count()),
               static_cast<T>(static_cast<float>(duration) * settings.factor_));
  }
}

template <typename Rep>
inline constexpr std::chrono::duration<Rep, std::ratio<60>>
adjusted_transfer_time(
    transfer_time_settings const& settings,
    std::chrono::duration<Rep, std::ratio<60>> const duration) {
  if (settings.default_) {
    return duration;
  } else {
    return std::chrono::duration<Rep, std::ratio<60>>{
        static_cast<Rep>(settings.additional_time_.count()) +
        std::max(static_cast<Rep>(settings.min_transfer_time_.count()),
                 static_cast<Rep>(static_cast<float>(duration.count()) *
                                  settings.factor_))};
  }
}

}  // namespace nigiri::routing
