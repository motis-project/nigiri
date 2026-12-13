#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <string>

#include "nigiri/routing/raptor/raptor_stats.h"

namespace nigiri::routing {

inline std::uint64_t to_ms(std::chrono::steady_clock::duration const d) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(d).count());
}

struct bmrap_stats {
  std::map<std::string, std::uint64_t> to_map() const {
    auto const mc = mc_ping_ + mc_pong_;
    auto m = std::map<std::string, std::uint64_t>{
        {"bmrapp_steps", steps_},
        {"bmrapp_anchor_recomputes", anchor_recomputes_},
        {"bmrapp_anchors", anchors_},
        {"bmrapp_aligned", aligned_ ? 1U : 0U},
        {"bmrapp_exit", exit_},
        {"bmrapp_pong_missing", pong_missing_},
        {"bmrapp_mc_pong_skipped", mc_pong_skipped_},
        {"bmrapp_mc_labels", mc.n_earliest_arrival_updated_by_route_ +
                                 mc.n_earliest_arrival_updated_by_footpath_},
        {"bmrapp_realized", realized_},
        {"bmrapp_unrealized", unrealized_},
        {"bmrapp_restricted_away", restricted_away_},
        {"bmrapp_ms_lb", to_ms(lb_time_)},
        {"bmrapp_ms_setup", to_ms(setup_time_)},
        {"bmrapp_ms_range", to_ms(range_time_)},
        {"bmrapp_ms_ping", to_ms(ping_time_)},
        {"bmrapp_ms_pong", to_ms(pong_time_)},
        {"bmrapp_ms_fwd_bounds", to_ms(fwd_bounds_time_)},
        {"bmrapp_ms_slacked_pong", to_ms(slacked_pong_time_)},
        {"bmrapp_ms_mc_ping", to_ms(mc_ping_time_)},
        {"bmrapp_ms_mc_pong", to_ms(mc_pong_time_)},
        {"bmrapp_ms_realize", to_ms(realize_time_)}};
    auto const add = [&](std::string const& prefix, raptor_stats const& r) {
      for (auto const& [k, v] : r.to_map()) {
        m[prefix + k] = v;
      }
    };
    add("ping_", ping_);
    add("pong_", pong_);
    add("slacked_pong_", slacked_pong_);
    add("mc_ping_", mc_ping_);
    add("mc_pong_", mc_pong_);
    return m;
  }

  std::uint64_t steps_{0U};
  std::uint64_t anchor_recomputes_{0U};
  std::uint64_t anchors_{0U};
  bool aligned_{false};
  std::uint64_t exit_{0U};  // 0=cond 2=anchors
  std::uint64_t pong_missing_{0U};
  std::uint64_t mc_pong_skipped_{0U};
  std::uint64_t realized_{0U};
  std::uint64_t unrealized_{0U};
  std::uint64_t restricted_away_{0U};
  raptor_stats ping_;
  raptor_stats pong_;
  raptor_stats slacked_pong_;
  raptor_stats mc_ping_;
  raptor_stats mc_pong_;
  std::chrono::steady_clock::duration lb_time_{};
  std::chrono::steady_clock::duration setup_time_{};
  std::chrono::steady_clock::duration range_time_{};
  std::chrono::steady_clock::duration ping_time_{};
  std::chrono::steady_clock::duration pong_time_{};
  std::chrono::steady_clock::duration fwd_bounds_time_{};
  std::chrono::steady_clock::duration slacked_pong_time_{};
  std::chrono::steady_clock::duration mc_ping_time_{};
  std::chrono::steady_clock::duration mc_pong_time_{};
  std::chrono::steady_clock::duration realize_time_{};
};

}  // namespace nigiri::routing
