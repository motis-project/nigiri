#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <string>

namespace nigiri::routing {

inline std::uint64_t to_ms(std::chrono::steady_clock::duration const d) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(d).count());
}

struct bmrap_stats {
  std::map<std::string, std::uint64_t> to_map() const {
    return {{"bmrap_steps", steps_},
            {"bmrap_anchor_recomputes", anchor_recomputes_},
            {"bmrap_anchors", anchors_},
            {"bmrap_exit", exit_},
            {"bmrap_ms_range", to_ms(range_time_)},
            {"bmrap_ms_ping", to_ms(ping_time_)},
            {"bmrap_ms_pong", to_ms(pong_time_)},
            {"bmrap_ms_slacked_pong", to_ms(slacked_pong_time_)},
            {"bmrap_ms_mc_ping", to_ms(mc_ping_time_)},
            {"bmrap_ms_mc_pong", to_ms(mc_pong_time_)},
            {"bmrap_ms_realize", to_ms(realize_time_)}};
  }

  std::uint64_t steps_{0U};
  std::uint64_t anchor_recomputes_{0U};
  std::uint64_t anchors_{0U};
  std::uint64_t exit_{0U};  // 0=cond 2=anchors
  std::chrono::steady_clock::duration setup_time_{};
  std::chrono::steady_clock::duration range_time_{};
  std::chrono::steady_clock::duration ping_time_{};
  std::chrono::steady_clock::duration pong_time_{};
  std::chrono::steady_clock::duration slacked_pong_time_{};
  std::chrono::steady_clock::duration mc_ping_time_{};
  std::chrono::steady_clock::duration mc_pong_time_{};
  std::chrono::steady_clock::duration realize_time_{};
};

}  // namespace nigiri::routing
