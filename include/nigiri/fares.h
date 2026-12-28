#pragma once

#include <compare>
#include <span>

#include "nigiri/common/interval.h"
#include "nigiri/routing/journey.h"
#include "nigiri/string_store.h"
#include "nigiri/types.h"

namespace nigiri {

// ============
// FARE STORAGE
// ------------

using fare_media_idx_t = cista::strong<std::uint32_t, struct _fare_media_idx>;
using fare_product_idx_t =
    cista::strong<std::uint32_t, struct _fare_product_idx>;
using fare_leg_join_rule_idx_t =
    cista::strong<std::uint32_t, struct _fare_leg_join_rule_idx>;
using rider_category_idx_t =
    cista::strong<std::uint32_t, struct _rider_category_idx>;
using area_idx_t = cista::strong<std::uint32_t, struct _area_idx_t>;
using network_idx_t = cista::strong<std::uint32_t, struct _network_idx_t>;
using timeframe_group_idx_t =
    cista::strong<std::uint32_t, struct _timeframe_group_idx_t>;
using leg_group_idx_t = cista::strong<std::uint32_t, struct _leg_group_idx_t>;
using area_set_idx_t = cista::strong<std::uint32_t, struct _area_set_idx_t>;

// Cost in thousandths of the currency unit:
// exact for all currencies (ISO 4217 minor units <= 3)
using cost_t = std::int64_t;

struct price {
  cost_t amount_;
  string_idx_t currency_;
};

struct area {
  string_idx_t id_;
  string_idx_t name_;
};

struct fares {
  struct fare_media {
    enum class fare_media_type : std::uint8_t {
      kNone,
      kPaper,
      kCard,
      kContactless,
      kApp
    };
    friend std::ostream& operator<<(std::ostream&, fare_media_type);
    string_idx_t name_;
    fare_media_type type_;
  };

  struct fare_product {
    price price_;
    string_idx_t name_;
    fare_media_idx_t media_;
    rider_category_idx_t rider_category_{rider_category_idx_t::invalid()};
  };

  struct fare_leg_rule {
    std::strong_ordering operator<=>(fare_leg_rule const&) const = default;

    std::int32_t rule_priority_{0};
    network_idx_t network_;
    area_idx_t from_area_;
    area_idx_t to_area_;
    timeframe_group_idx_t from_timeframe_group_;
    timeframe_group_idx_t to_timeframe_group_;
    fare_product_idx_t fare_product_{fare_product_idx_t::invalid()};
    leg_group_idx_t leg_group_idx_{leg_group_idx_t::invalid()};
    area_set_idx_t contains_exactly_area_set_id_{area_set_idx_t::invalid()};
    area_set_idx_t contains_area_set_id_{area_set_idx_t::invalid()};
  };

  struct fare_leg_join_rule {
    CISTA_FRIEND_COMPARABLE(fare_leg_join_rule)
    network_idx_t from_network_;
    network_idx_t to_network_;
    location_idx_t from_stop_{location_idx_t::invalid()};
    location_idx_t to_stop_{location_idx_t::invalid()};
  };

  struct fare_transfer_rule {
    static constexpr auto const kNoDurationLimit =
        i32_minutes{std::numeric_limits<i32_minutes::rep>::max()};

    enum class duration_limit_type : std::uint8_t {
      kCurrDepNextArr,
      kCurrDepNextDep,
      kCurrArrNextDep,
      kCurrArrNextArr
    };

    enum class fare_transfer_type : std::uint8_t {
      kAPlusAB,  // fare_leg_rules.fare_product_id +
                 // fare_transfer_rules.fare_product_id
      kAPlusABPlusB,  // fare_leg_rules.fare_product_id +
                      // fare_transfer_rules.fare_product_id +
                      // fare_leg_rules.fare_product_id
      kAB  // fare_transfer_rules.fare_product_id
    };

    enum class fare_media_behavior : std::uint8_t { kSameMedia, kAnyMedia };

    friend std::ostream& operator<<(std::ostream&, fare_transfer_type);

    bool operator==(fare_transfer_rule const&) const = default;

    leg_group_idx_t from_leg_group_{leg_group_idx_t::invalid()};
    leg_group_idx_t to_leg_group_{leg_group_idx_t::invalid()};
    std::int8_t transfer_count_{-1};
    i32_minutes duration_limit_{kNoDurationLimit};
    duration_limit_type duration_limit_type_{
        duration_limit_type::kCurrDepNextArr};
    fare_transfer_type fare_transfer_type_{fare_transfer_type::kAPlusAB};
    fare_product_idx_t fare_product_{fare_product_idx_t::invalid()};
    fare_media_behavior fare_media_behavior_{fare_media_behavior::kSameMedia};
    fare_product_idx_t filter_fare_product_{fare_product_idx_t::invalid()};
  };

  struct rider_category {
    string_idx_t name_;
    string_idx_t eligibility_url_;
    bool is_default_fare_category_;
  };

  struct timeframe {
    duration_t start_time_;
    duration_t end_time_;
    bitfield service_;
    string_idx_t service_id_;
  };

  struct network {
    string_idx_t id_;
    string_idx_t name_;
  };

  struct fare_leg_rule_key {
    network_idx_t network_;
    area_idx_t from_area_;
    area_idx_t to_area_;
    timeframe_group_idx_t from_timeframe_group_;
    timeframe_group_idx_t to_timeframe_group_;
  };

  using fare_leg_rule_group_idx_t =
      cista::strong<std::uint32_t, struct _fare_leg_rule_group_idx_t>;

  vector_map<leg_group_idx_t, string_idx_t> leg_group_name_;
  vector_map<fare_media_idx_t, fare_media> fare_media_;
  vecvec<fare_product_idx_t, fare_product> fare_products_;
  vector_map<fare_product_idx_t, string_idx_t> fare_product_id_;
  vecvec<fare_leg_rule_group_idx_t, fare_leg_rule> fare_leg_rule_groups_;
  hash_map<fare_leg_rule_key, fare_leg_rule_group_idx_t> fare_leg_rule_keys_;
  vector<fare_leg_join_rule> fare_leg_join_rules_;
  vector<fare_transfer_rule> fare_transfer_rules_;
  vector_map<rider_category_idx_t, rider_category> rider_categories_;
  vecvec<timeframe_group_idx_t, timeframe> timeframes_;
  vector_map<timeframe_group_idx_t, string_idx_t> timeframe_id_;
  hash_map<route_id_idx_t, network_idx_t> route_networks_;
  vector_map<network_idx_t, network> networks_;
  vecvec<area_set_idx_t, area_idx_t> area_sets_;
  vector_map<area_set_idx_t, string_idx_t> area_set_ids_;

  hash_set<network_idx_t> concrete_networks_;
  hash_set<area_idx_t> concrete_from_areas_;
  hash_set<area_idx_t> concrete_to_areas_;
  hash_set<leg_group_idx_t> concrete_from_leg_groups_;
  hash_set<leg_group_idx_t> concrete_to_leg_groups_;
};

// ================
// FARE COMPUTATION
// ----------------

struct timetable;

using effective_fare_leg_t = std::span<routing::journey::leg const>;
using effective_fare_leg_idx_t =
    cista::strong<std::uint32_t, struct _effective_fare_leg_idx>;
using leg_rules_t = vecvec<effective_fare_leg_idx_t, fares::fare_leg_rule>;

struct fare_transfer {
  std::vector<fares::fare_transfer_rule> rules_;  // empty=single, no transfer
  interval<effective_fare_leg_idx_t> legs_;
};

bool covered_by_transfer(fare_transfer const&, effective_fare_leg_idx_t);

struct picked_product {
  fare_product_idx_t product_idx_;
  fares::fare_product const* product_;
};

struct fare_profile {
  bool operator==(fare_profile const& o) const {
    return rider_category_ == o.rider_category_ && media_ == o.media_;
  }

  rider_category_idx_t rider_category_{rider_category_idx_t::invalid()};
  fare_media_idx_t media_{fare_media_idx_t::invalid()};
  std::optional<price> total_{std::nullopt};
  std::vector<effective_fare_leg_idx_t> unpriced_legs_{};
  vector_map<effective_fare_leg_idx_t, std::optional<picked_product>>
      picked_leg_products_{};
  vector_map<effective_fare_leg_idx_t, std::optional<picked_product>>
      picked_transfer_products_{};
};

struct fare_option {
  std::vector<fare_profile> profiles_;
  std::vector<fare_transfer> transfers_;
  leg_rules_t leg_rules_;
};

struct feed_fares {
  source_idx_t src_;
  vector_map<effective_fare_leg_idx_t, effective_fare_leg_t> legs_;
  std::vector<fare_option> options_;
};

std::vector<feed_fares> get_feed_fares(timetable const&,
                                       rt_timetable const*,
                                       routing::journey const&);

}  // namespace nigiri