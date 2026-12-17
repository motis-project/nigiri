#include "nigiri/loader/init_finish.h"

#include <algorithm>
#include <numeric>

#include "utl/enumerate.h"

#include "geo/box.h"

#include "nigiri/loader/apply_transfer_rules.h"
#include "nigiri/loader/build_footpaths.h"
#include "nigiri/loader/build_lb_graph.h"
#include "nigiri/loader/compress_stop_times.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/loader/merge_duplicates.h"
#include "nigiri/loader/register.h"
#include "nigiri/flex.h"
#include "nigiri/logging.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

void register_special_stations(timetable& tt, import_context& ctx) {
  tt.languages_.store("");  // enable kDefaultLang
  tt.register_translation(std::string_view{""});  // enable kEmptyTranslation
  for (auto const& name : special_stations_names) {
    auto const name_translation = tt.register_translation(name);
    register_location(tt, ctx,
                      location{tt,
                               source_idx_t::invalid(),
                               name,
                               name_translation,
                               kEmptyTranslation,
                               kEmptyTranslation,
                               kEmptyTranslation,
                               {0.0, 0.0},
                               location_type::kStation,
                               location_idx_t::invalid(),
                               timezone_idx_t::invalid(),
                               0_minutes});
  }
  tt.location_routes_.resize(tt.n_locations());
  register_bitfield(tt, ctx, bitfield{});  // bitfield_idx 0 = 000...00 bitfield
  tt.attribute_combinations_.add_back_sized(0U);  // combination 0 = empty
}

void build_location_tree(timetable& tt) {
  for (auto l = location_idx_t{0U}; l != tt.n_locations(); ++l) {
    if (tt.locations_.is_virt(l)) {
      continue;
    }
    auto box = geo::box{};
    box.extend(tt.locations_.coordinates_[l]);
    tt.locations_.rtree_.insert(box.min_.lnglat_float(),
                                box.max_.lnglat_float(), l);
  }
}

void break_parent_cycles(timetable& tt, import_context& ctx) {
  auto& parents = tt.locations_.parents_;
  auto n_broken = 0U;
  for (auto l = location_idx_t{0U}; l != tt.n_locations(); ++l) {
    auto const root = tt.locations_.get_root_idx(l);
    auto const parent = parents[root];
    if (parent == location_idx_t::invalid()) {
      continue;
    }
    auto siblings = ctx.children_[parent];
    siblings.erase(std::remove(begin(siblings), end(siblings), root),
                   end(siblings));
    parents[root] = location_idx_t::invalid();
    ++n_broken;
  }

  if (n_broken != 0U) {
    log(log_lvl::error, "nigiri.loader.parent_cycles",
        "removed {} parent cycles", n_broken);
  }
}

void assign_stops_to_flex_areas(timetable& tt) {
  for (auto const [i, bbox] : utl::enumerate(tt.flex_area_bbox_)) {
    auto const flex_area = flex_area_idx_t{i};
    tt.flex_area_locations_.emplace_back(
        std::initializer_list<location_idx_t>{});
    tt.locations_.rtree_.search(
        bbox.min_.lnglat_float(), bbox.max_.lnglat_float(),
        [&](auto, auto, location_idx_t const l) {
          if (is_in_flex_area(tt, flex_area, tt.locations_.coordinates_[l])) {
            tt.flex_area_locations_.back().push_back(l);
          }
          return true;
        });
  }
}

void assign_importance(timetable& tt) {
  auto& importance = tt.locations_.location_importance_;
  importance.resize(tt.n_locations());

  for (auto i = 0U; i != tt.n_locations(); ++i) {
    auto const l = location_idx_t{i};

    auto transport_counts = std::array<unsigned, kNumClasses>{};
    for (auto const& r : tt.location_routes_[l]) {
      for (auto const tr : tt.route_transport_ranges_[r]) {
        auto const clasz = static_cast<std::underlying_type_t<nigiri::clasz>>(
            tt.route_section_clasz_[r][0]);
        transport_counts[clasz] +=
            tt.bitfields_[tt.transport_traffic_days_[tr]].count();
      }
    }

    constexpr auto const prio =
        std::array<float, kNumClasses>{/* Air */ 20,
                                       /* HighSpeed */ 20,
                                       /* LongDistance */ 20,
                                       /* Coach */ 20,
                                       /* Night */ 20,
                                       /* RegionalFast */ 16,
                                       /* Regional */ 15,
                                       /* Suburban */ 10,
                                       /* Subway */ 10,
                                       /* Tram */ 3,
                                       /* Bus  */ 2,
                                       /* Ship  */ 10,
                                       /* ODM */ 1,
                                       /* Funicular */ 0,
                                       /* AerialLift */ 0,
                                       /* Other */ 0,
                                       /* Trolleybus */ 2};
    auto& x = importance[tt.locations_.get_root_idx(l)];
    for (auto const [clasz, t_count] : utl::enumerate(transport_counts)) {
      x += prio[clasz] * static_cast<float>(t_count);
    }
    tt.locations_.max_importance_ = std::max(tt.locations_.max_importance_, x);
  }
}

// Based on https://www.w3.org/TR/WCAG20/#relativeluminancedef
float luminance(color_t color) {
  constexpr auto max = static_cast<float>(std::numeric_limits<uint8_t>::max());
  auto const r = (color.v_ >> 16 & 0xFF) / max;
  auto const g = (color.v_ >> 8 & 0xFF) / max;
  auto const b = (color.v_ & 0xFF) / max;

  auto const color_lum = [](float channel) -> float {
    return channel <= 0.03928f ? channel / 12.92f
                               : std::pow((channel + 0.055f) / 1.055f, 2.4f);
  };
  auto const red_lum = color_lum(r);
  auto const green_lum = color_lum(g);
  auto const blue_lum = color_lum(b);

  return 0.2126f * red_lum + 0.7152f * green_lum + 0.0722f * blue_lum;
}

// Based on contrast ratio formula from https://www.w3.org/TR/WCAG20/
float contrast_ratio(color_t a, color_t b) {
  auto const a_lum = luminance(a);
  auto const b_lum = luminance(b);

  auto const [lighter, darker] =
      a_lum > b_lum ? std::tuple{a_lum, b_lum} : std::tuple{b_lum, a_lum};

  return (lighter + 0.05f) / (darker + 0.05f);
}

void correct_color_contrast(timetable& tt) {
  for (auto& ids : tt.route_ids_) {
    for (auto& colors : ids.route_id_colors_) {
      constexpr auto white = color_t(0xFFFFFFFF);
      constexpr auto black = color_t(0xFF000000);

      if (colors.color_ != 0 && colors.text_color_ != 0) {
        auto const ratio = contrast_ratio(colors.color_, colors.text_color_);

        if (ratio < 2.0f) {
          auto const better = contrast_ratio(colors.color_, black) >
                                      contrast_ratio(colors.color_, white)
                                  ? black
                                  : white;
          colors.text_color_ = better;
        }
      }

      if (colors.color_ == 0 && colors.text_color_ != 0) {
        colors.color_ = contrast_ratio(colors.text_color_, black) >
                                contrast_ratio(colors.text_color_, white)
                            ? black
                            : white;
      }

      if (colors.color_ != 0 && colors.text_color_ == 0) {
        colors.text_color_ = contrast_ratio(colors.color_, black) >
                                     contrast_ratio(colors.color_, white)
                                 ? black
                                 : white;
      }
    }
  }
}

void rebuild_route_traffic_days(timetable& tt, import_context& ctx) {
  tt.route_traffic_days_.resize(tt.n_routes());

  for (auto r = route_idx_t{0U}; r != tt.n_routes(); ++r) {
    auto combined = bitfield{};
    auto const& seq = tt.route_location_seq_[r];
    auto const stop_count = static_cast<stop_idx_t>(seq.size());

    for (auto const t : tt.route_transport_ranges_[r]) {
      auto max_delta = std::int16_t{0};
      for (auto s = stop_idx_t{0U}; s != stop_count; ++s) {
        if (s != 0U) {
          max_delta = std::max(max_delta,
                               tt.event_mam(r, t, s, event_type::kArr).days());
        }
        if (s + 1U != stop_count) {
          max_delta = std::max(max_delta,
                               tt.event_mam(r, t, s, event_type::kDep).days());
        }
      }

      auto const& trans_bf = tt.bitfields_[tt.transport_traffic_days_[t]];
      for (auto d = std::int16_t{0}; d <= max_delta; ++d) {
        combined |= (trans_bf << static_cast<std::size_t>(d));
      }
    }

    tt.route_traffic_days_[r] = register_bitfield(tt, ctx, combined);
  }
}

void finalize(timetable& tt,
              import_context& ctx,
              finalize_options const& opt,
              shapes_storage* shapes) {
  tt.location_routes_.resize(tt.n_locations());
  break_parent_cycles(tt, ctx);

  {
    auto const timer = scoped_timer{"loader.compact_trip_ids"};
    tt.locations_.children_ = make_sparse_vecvec(ctx.children_);
    for (auto const [src, trips] : utl::enumerate(ctx.route_id_trips_)) {
      tt.route_ids_[source_idx_t{src}].route_id_trips_ =
          cista::raw::make_vecvec(trips);
    }
    tt.location_group_locations_ =
        cista::raw::make_vecvec(ctx.location_group_locations_);
    tt.location_location_groups_ =
        make_sparse_vecvec(ctx.location_location_groups_);
    tt.location_group_transports_ =
        cista::raw::make_vecvec(ctx.location_group_transports_);
    tt.flex_area_transports_ =
        cista::raw::make_vecvec(ctx.flex_area_transports_);
    tt.location_areas_ = make_sparse_vecvec(ctx.location_areas_);
    tt.location_ticketing_identifier_ =
        make_sparse_vecvec(ctx.location_ticketing_identifier_);
    tt.trip_ticketing_identifier_ =
        make_sparse_vecvec(ctx.trip_ticketing_identifier_);
    tt.trip_stop_seq_numbers_ =
        make_sparse_vecvec(std::move(ctx.trip_stop_seq_numbers_));
    ctx.route_id_trips_ = {};
    ctx.location_group_locations_ = {};
    ctx.location_location_groups_ = {};
    ctx.location_group_transports_ = {};
    ctx.flex_area_transports_ = {};
    ctx.location_areas_ = {};
    ctx.location_ticketing_identifier_ = {};
    ctx.trip_ticketing_identifier_ = {};
  }
  {
    auto const timer = scoped_timer{"loader.sort_trip_ids"};
    tt.trip_id_to_idx_.resize(tt.n_trips());
    std::iota(begin(tt.trip_id_to_idx_), end(tt.trip_id_to_idx_),
              trip_idx_t{0U});
    std::sort(
        begin(tt.trip_id_to_idx_), end(tt.trip_id_to_idx_),
        [&](trip_idx_t const a, trip_idx_t const b) {
          return std::tuple{tt.trip_id_src_[a], tt.trip_id_strings_[a].view()} <
                 std::tuple{tt.trip_id_src_[b], tt.trip_id_strings_[b].view()};
        });
  }
  {
    auto const timer = scoped_timer{"loader.sort_providers"};
    std::sort(begin(tt.provider_id_to_idx_), end(tt.provider_id_to_idx_),
              [&](provider_idx_t const a, provider_idx_t const b) {
                return std::tie(tt.providers_[a].src_, tt.providers_[a].id_) <
                       std::tie(tt.providers_[b].src_, tt.providers_[b].id_);
              });
  }
  if (opt.merge_dupes_intra_src_ || opt.merge_dupes_inter_src_ ||
      opt.merge_identical_) {
    merge_duplicates(tt, ctx, shapes, opt.merge_threshold_,
                     opt.merge_dupes_intra_src_, opt.merge_dupes_inter_src_,
                     opt.merge_identical_, opt.merge_stats_dir_, opt.src_tags_);
  }
  auto walks = build_footpaths(tt, ctx, opt);
  apply_transfer_rules(tt, ctx, shapes, walks);
  {
    auto const timer = scoped_timer{"loader.compress_stop_times"};
    compress_stop_times(tt, ctx);
  }
  {
    auto const timer = scoped_timer{"loader.lb_graph"};
    for (auto prf = profile_idx_t{0U}; prf != kNProfiles; ++prf) {
      if (!tt.locations_.footpaths_out_[prf].empty()) {
        build_lb_graph<direction::kForward>(tt, prf);
        build_lb_graph<direction::kBackward>(tt, prf);
      }
    }
  }
  {
    auto const timer = scoped_timer{"loader.compact_trip_transport_ranges"};
    tt.trip_transport_ranges_ = make_sparse_vecvec(ctx.trip_transport_ranges_);
    tt.locations_.equivalences_ = cista::raw::make_vecvec(ctx.equivalences_);
    ctx.trip_transport_ranges_ = {};
    ctx.equivalences_ = {};
    ctx.children_ = {};
  }
  rebuild_route_traffic_days(tt, ctx);
  build_location_tree(tt);
  assign_stops_to_flex_areas(tt);
  assign_importance(tt);
  correct_color_contrast(tt);

  log(log_lvl::info, "nigiri.loader.finalize",
      "{} locations ({}% of idx space used)", tt.n_locations(),
      static_cast<double>(tt.n_locations()) / footpath::kMaxTarget * 100.0);
}

void finalize(timetable& tt,
              import_context& ctx,
              bool const merge_dupes_intra_src,
              bool const merge_dupes_inter_src,
              std::uint16_t const max_footpath_length) {
  finalize(tt, ctx,
           {.merge_dupes_intra_src_ = merge_dupes_intra_src,
            .merge_dupes_inter_src_ = merge_dupes_inter_src,
            .max_footpath_length_ = max_footpath_length});
}

}  // namespace nigiri::loader
