#pragma once

#include "utl/visit.h"

#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing {

template <direction SearchDir>
struct interval_estimator {
  explicit interval_estimator(timetable const& tt, query const& q)
      : tt_{tt}, q_{q} {

    auto const start_itv = utl::visit(
        q.start_time_,
        [](unixtime_t const& ut) { return interval<unixtime_t>{ut, ut}; },
        [](interval<unixtime_t> iut) { return iut; });

    auto const interval =
        q.fastest_direct_.value_or(kUnreachableDirect) != kUnreachableDirect
            ? std::chrono::days{1}
            : std::chrono::days{2};
    data_type_max_interval_ = {
        std::max(
            std::chrono::round<std::chrono::days>(start_itv.from_ - interval),
            std::chrono::round<std::chrono::days>(
                start_itv.from_ +
                (start_itv.to_ - start_itv.from_ - kMaxSearchIntervalSize) /
                    2)),
        std::min(
            std::chrono::round<std::chrono::days>(start_itv.to_ + interval),
            std::chrono::round<std::chrono::days>(
                start_itv.from_ +
                (start_itv.to_ - start_itv.from_ + kMaxSearchIntervalSize) /
                    2))};
  }

  interval<unixtime_t> initial(interval<unixtime_t> const& itv) const {
    if (q_.min_connection_count_ == 0 ||
        (!q_.extend_interval_earlier_ && !q_.extend_interval_later_)) {
      return itv;
    }

    auto new_itv = itv;
    auto const ext = 1_hours * q_.min_connection_count_;

    if (can_extend_bad_dir(itv)) {
      if constexpr (SearchDir == direction::kForward) {
        if (can_extend_earlier(itv)) {
          new_itv.from_ -= 1_hours;
        } else {
          new_itv.to_ += 1_hours;
        }
        new_itv.to_ += ext;
      } else {
        if (can_extend_later(itv)) {
          new_itv.to_ += 1_hours;
        } else {
          new_itv.from_ -= 1_hours;
        }
        new_itv.from_ -= ext;
      }
    } else {
      if constexpr (SearchDir == direction::kForward) {
        if (q_.extend_interval_earlier_) {
          new_itv.from_ -= 1_hours + ext;
        }
      } else {
        if (q_.extend_interval_later_) {
          new_itv.to_ += 1_hours + ext;
        }
      }
    }

    clamp(new_itv);

    return new_itv;
  }

  interval<unixtime_t> max_interval() const {
    auto itv = interval<unixtime_t>{unixtime_t::min(), unixtime_t::max()};
    clamp(itv);
    return itv;
  }

  interval<unixtime_t> extension(interval<unixtime_t> const& itv,
                                 std::uint32_t const num_con_req) const {
    if (num_con_req == 0 ||
        (!q_.extend_interval_earlier_ && !q_.extend_interval_later_)) {
      return itv;
    }

    auto new_itv = itv;
    auto const ext = itv.size() * num_con_req;

    if (can_extend_both_dir(itv)) {
      new_itv.from_ -= ext / 2;
      new_itv.to_ += ext / 2;
    } else {
      if (q_.extend_interval_earlier_) {
        new_itv.from_ -= ext;
      }
      if (q_.extend_interval_later_) {
        new_itv.to_ += ext;
      }
    }

    clamp(new_itv);

    return new_itv;
  }

private:
  bool can_extend_earlier(interval<unixtime_t> const& itv) const {
    return q_.extend_interval_earlier_ &&
           itv.from_ != tt_.external_interval().from_;
  }

  bool can_extend_later(interval<unixtime_t> const& itv) const {
    return q_.extend_interval_later_ && itv.to_ != tt_.external_interval().to_;
  }

  bool can_extend_bad_dir(interval<unixtime_t> const& itv) const {
    if constexpr (SearchDir == direction::kForward) {
      return can_extend_later(itv);
    } else {
      return can_extend_earlier(itv);
    }
  }

  bool can_extend_both_dir(interval<unixtime_t> const& itv) const {
    return can_extend_earlier(itv) && can_extend_later(itv);
  }

  void clamp(interval<unixtime_t>& itv) const {
    itv.from_ = tt_.external_interval().clamp(itv.from_);
    itv.to_ = tt_.external_interval().clamp(itv.to_);
    itv.from_ = data_type_max_interval_.clamp(itv.from_);
    itv.to_ = data_type_max_interval_.clamp(itv.to_);
    if (q_.max_interval_) {
      itv.from_ = q_.max_interval_->clamp(itv.from_);
      itv.to_ = q_.max_interval_->clamp(itv.to_);
    }
  }

  timetable const& tt_;
  query const& q_;
  interval<unixtime_t> data_type_max_interval_;
};

}  // namespace nigiri::routing