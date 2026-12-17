#include "nigiri/routing/query.h"

#include <algorithm>

#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/for_each_meta.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

day_idx_t base_day(timetable const& tt, query const& q) {
  auto const i = utl::visit(
      q.start_time_, [](interval<unixtime_t> const x) { return x; },
      [](unixtime_t const t) { return interval<unixtime_t>{t, t}; });
  return day_idx_t{std::chrono::duration_cast<date::days>(
                       std::chrono::round<std::chrono::days>(
                           i.from_ + (i.to_ - i.from_) / 2) -
                       tt.internal_interval().from_)
                       .count()};
}

bool query::operator==(query const& o) const {
  auto const eq = [](auto&& a, auto&& b) {
    using T = std::decay_t<decltype(a)>;
    if constexpr (std::is_floating_point_v<T>) {
      return std::abs(a - b) < 0.0001;
    } else {
      return a == b;
    }
  };
  return [&]<std::size_t... I>(std::index_sequence<I...>) {
    return (eq(std::get<I>(cista::to_tuple(o)),
               std::get<I>(cista::to_tuple(*this))) &&
            ...);
  }(std::make_index_sequence<
             std::tuple_size_v<decltype(cista::to_tuple(*this))>>());
}

void sanitize_via_stops(timetable const& tt, query& q) {
  while (q.via_stops_.size() >= 2) {
    auto updated = false;
    for (auto i = 0U; i < q.via_stops_.size() - 1; ++i) {
      auto& a = q.via_stops_[i];
      auto& b = q.via_stops_[i + 1];
      if (matches(tt, nullptr, location_match_mode::kEquivalent, a.location_,
                  b.location_)) {
        a.stay_ += b.stay_;
        q.via_stops_.erase(q.via_stops_.begin() + i + 1);
        updated = true;
        break;
      }
    }
    if (!updated) {
      break;
    }
  }
}

bool query::is_aligned(direction const search_dir) const {
  return std::holds_alternative<unixtime_t>(start_time_) ||
         (search_dir == direction::kForward ? extend_interval_later_
                                            : extend_interval_earlier_);
}

query query::flip() const {
  auto f = *this;
  f.flip_dir();
  return f;
}

void query::flip_dir() {
  std::swap(start_, destination_);
  std::swap(td_start_, td_dest_);
  std::swap(start_match_mode_, dest_match_mode_);
  std::reverse(begin(via_stops_), end(via_stops_));
}

query& query::sanitize(timetable const& tt) {
  if (max_travel_time_.count() < 0 || max_travel_time_ > kMaxTravelTime) {
    max_travel_time_ = kMaxTravelTime;
  }
  max_transfers_ = std::min(max_transfers_, kMaxTransfers);
  sanitize_via_stops(tt, *this);
  utl::verify(via_stops_.size() <= kMaxVias,
              "too many via stops: {}, limit: {}", via_stops_.size(), kMaxVias);
  utl::sort(start_);
  utl::sort(destination_);
  return *this;
}

}  // namespace nigiri::routing