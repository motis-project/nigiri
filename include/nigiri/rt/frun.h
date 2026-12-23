#pragma once

#include <functional>
#include <iosfwd>

#include "utl/pairwise.h"

#include "geo/latlng.h"

#include "nigiri/common/interval.h"
#include "nigiri/rt/run.h"
#include "nigiri/stop.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri {
enum class rt_data_state : std::uint8_t;
struct shapes_storage;
struct rt_timetable;
struct timetable;
}  // namespace nigiri

namespace nigiri::rt {

struct frun;

struct run_stop {
  stop get_stop() const;
  stop get_scheduled_stop() const;
  geo::latlng pos() const;
  loc get_loc() const;
  location_idx_t get_location_idx() const;
  std::string_view get_location_id() const;
  location_idx_t get_scheduled_location_idx() const;
  std::string_view name(lang_t const&) const;
  std::string_view track(lang_t const&) const;
  std::optional<std::string_view> get_track_override(event_type) const;
  std::string_view id() const;
  std::pair<date::sys_days, duration_t> get_trip_start(event_type) const;
  provider_idx_t get_provider_idx(event_type) const;
  provider const& get_provider(event_type) const;
  trip_idx_t get_trip_idx(event_type) const;
  route_id_idx_t get_route_id_idx(event_type) const;
  std::pair<timetable::route_ids const*, route_id_idx_t> get_route(
      event_type) const;
  std::string_view get_route_id(event_type) const;
  direction_id_t get_direction_id(event_type) const;
  std::optional<route_type_t> route_type(event_type) const;
  category_idx_t get_category(event_type) const;
  std::string_view route_short_name(event_type, lang_t const&) const;
  std::string_view route_long_name(event_type, lang_t const&) const;
  std::string_view route_url(event_type, lang_t const&) const;
  std::string_view trip_short_name(event_type, lang_t const&) const;
  std::string_view display_name(event_type, lang_t const&) const;
  run_stop get_first_trip_stop(event_type) const;
  run_stop get_last_trip_stop(event_type) const;

  unixtime_t scheduled_time(event_type) const;
  unixtime_t time(event_type) const;
  duration_t delay(event_type) const;
  rt_data_state data_state(event_type) const;
  bool has_rt_data(event_type) const;
  timezone_idx_t get_tz(event_type) const;
  std::optional<std::string> get_tz_name(event_type) const;

  std::string_view direction(lang_t const&, event_type) const;

  attribute_combination_idx_t get_attribute_combination(event_type) const;

  clasz get_clasz(event_type) const;
  clasz get_scheduled_clasz(event_type) const;

  bool is_flag_set(route_flag, event_type) const;

  route_color get_route_color(event_type) const;

  std::optional<date::sys_days> looped_calendar_since(event_type) const;

  bool in_allowed() const;
  bool out_allowed() const;
  bool in_allowed_wheelchair() const;
  bool out_allowed_wheelchair() const;
  bool is_cancelled() const;

  bool in_allowed(bool const is_wheelchair) const;
  bool out_allowed(bool const is_wheelchair) const;

  template <enum direction SearchDir>
  bool can_start(bool const is_wheelchair) const {
    if constexpr (SearchDir == direction::kForward) {
      return is_wheelchair ? in_allowed_wheelchair() : in_allowed();
    } else {
      return is_wheelchair ? out_allowed_wheelchair() : out_allowed();
    }
  }

  template <enum direction SearchDir>
  bool can_finish(bool const is_wheelchair) const {
    if constexpr (SearchDir == direction::kForward) {
      return is_wheelchair ? out_allowed_wheelchair() : out_allowed();
    } else {
      return is_wheelchair ? in_allowed_wheelchair() : in_allowed();
    }
  }

  stop_idx_t section_idx(event_type) const;

  timetable const& tt() const;
  rt_timetable const* rtt() const;

  void print(std::ostream&, bool first = false, bool last = false) const;
  bool operator==(run_stop const&) const = default;
  friend std::ostream& operator<<(std::ostream&, run_stop const&);

  frun const* fr_{nullptr};
  stop_idx_t stop_idx_{0U};
};

// Full run. Same as `run` data structure, extended with timetable and
// rt_timetable to be able to look up additional info.
struct frun : public run {
  struct iterator {
    using difference_type = stop_idx_t;
    using value_type = run_stop;
    using pointer = run_stop;
    using reference = run_stop;
    using iterator_category = std::bidirectional_iterator_tag;

    iterator& operator++();
    iterator operator++(int);

    iterator& operator--();
    iterator operator--(int);

    bool operator==(iterator const) const;
    bool operator!=(iterator) const;

    run_stop operator*() const;

    run_stop rs_;
  };
  using const_iterator = iterator;

  std::string_view name(lang_t const&) const;
  debug dbg() const;

  frun(timetable const&, rt_timetable const*, run);

  iterator begin() const;
  iterator end() const;

  friend iterator begin(frun const&);
  friend iterator end(frun const&);

  std::reverse_iterator<iterator> rbegin() const;
  std::reverse_iterator<iterator> rend() const;

  friend std::reverse_iterator<iterator> rbegin(frun const&);
  friend std::reverse_iterator<iterator> rend(frun const&);

  stop_idx_t first_valid(stop_idx_t from = 0U) const;
  stop_idx_t last_valid() const;

  stop_idx_t size() const;

  run_stop operator[](stop_idx_t) const;

  trip_id id() const;
  trip_idx_t trip_idx() const;
  clasz get_clasz() const;
  bool is_cancelled() const;

  template <typename Fn>
  void for_each_trip(Fn&& callback) const {
    if (t_.t_idx_ == transport_idx_t::invalid()) {
      callback(trip_idx_t::invalid(), stop_range_);
      return;
    }
    auto curr_trip_idx = trip_idx_t::invalid();
    auto curr_from = stop_idx_t{0U};
    for (auto const [from, to] :
         utl::pairwise(interval{stop_idx_t{0U}, stop_range_.to_})) {
      auto const trip_idx =
          (*this)[static_cast<stop_idx_t>(from - stop_range_.from_)]  //
              .get_trip_idx(event_type::kDep);
      if (trip_idx == curr_trip_idx) {
        continue;
      }
      if (from != 0U) {
        callback(curr_trip_idx, interval{curr_from, to});
      }
      curr_trip_idx = trip_idx;
      curr_from = from;
    }
    callback(curr_trip_idx, interval{curr_from, stop_range_.to_});
  }

  void for_each_shape_point(
      shapes_storage const*,
      interval<stop_idx_t> const,
      std::function<void(geo::latlng const&)> const&) const;

  friend std::ostream& operator<<(std::ostream&, frun const&);

  static frun from_rt(timetable const&,
                      rt_timetable const*,
                      rt_transport_idx_t const);

  static frun from_t(timetable const&, rt_timetable const*, transport const);

  timetable const* tt_;
  rt_timetable const* rtt_;
};

}  // namespace nigiri::rt
