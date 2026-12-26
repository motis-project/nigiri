#pragma once

#include <cstdint>
#include <array>
#include <functional>

#include "nigiri/loader/import_context.h"
#include "nigiri/loader/merge_duplicates.h"
#include "nigiri/loader/transfer_rules.h"
#include "nigiri/td_footpath.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

struct finalize_options {
  bool merge_dupes_intra_src_{true};
  bool merge_dupes_inter_src_{true};
  bool merge_identical_{false};
  std::uint16_t max_footpath_length_{20};
  merge_threshold_t merge_threshold_{uniform_merge_threshold(duration_t{1})};
  std::filesystem::path merge_stats_dir_{};
  vector_map<source_idx_t, std::string> src_tags_{};
  std::function<void(timetable&,
                     mutable_fws_multimap<location_idx_t, footpath>&)>
      compute_walks_{};

  std::array<float, kNProfiles> lb_graph_footpath_factor_{1.0F, 1.0F, 1.0F,
                                                          1.0F, 1.0F};
};

// walks between stops incl. transfer times
mutable_fws_multimap<location_idx_t, footpath> build_footpaths(
    timetable&, import_context&, finalize_options const&);

}  // namespace nigiri::loader
