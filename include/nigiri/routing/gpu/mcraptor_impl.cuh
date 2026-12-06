#pragma once

#include <cstdint>
#include <limits>

#include "nigiri/routing/gpu/cccl.cuh"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_breadcrumb.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/query.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_td.cuh"
#include "nigiri/routing/gpu/device_times.h"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/journey_pod.h"
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/stride.cuh"
#include "nigiri/routing/gpu/transit_phase.cuh"
#include "nigiri/routing/gpu/types.cuh"

namespace nigiri::routing::gpu {

// ---- result --------------------------------------------------------

// For reconstruction: always copy 64 journeys as optimistic guess
// -> if the real number is higher: do a second round trip to copy all.
inline constexpr auto kNSpeculativeJourneyCopy = std::uint32_t{64U};

// Result of the GPU device-side reconstruction: breadcrumb chain
inline constexpr auto kMaxRides = kMaxTransfers + 1U;
struct gpu_mc_journey {
  reconstruction_result state_;
  std::uint8_t n_rides_;
  std::uint8_t transfers_;
  stored_criteria_t criteria_;
  location_idx_t dest_l_;
  delta_t dest_time_;
  mc_breadcrumb chain_[kMaxRides];
};

// ----  label ----------------------------------------------------------

using mc_label_t = std::uint64_t;  // raw storage for atomic access

struct mc_label {
  static constexpr auto kEmptySlot = ~mc_label_t{0};  // the 0xFF fill

  static constexpr auto kBreadcrumbBits = 27U;

  // - no predecessor (round k=0 labels)
  // - dest pruning bag labels
  // - append_breadcrumb(): full -> overflow
  static constexpr auto kNoBreadcrumb =
      std::uint32_t{(1U << kBreadcrumbBits) - 1U};

  // of a label from an earlier start time (prune-only)
  static constexpr auto kDemoted = kNoBreadcrumb - 1U;

  // round_: 0 .. kMaxTransfers + 1
  static constexpr auto kRoundBits = 4U;
  static_assert(kMaxTransfers + 1U < (1U << kRoundBits));

  CISTA_CUDA_COMPAT static mc_label of(mc_label_t const raw) {
    return cuda::std::bit_cast<mc_label>(raw);
  }
  CISTA_CUDA_COMPAT mc_label_t raw() const {
    return cuda::std::bit_cast<mc_label_t>(*this);
  }

  std::uint64_t breadcrumb_ : kBreadcrumbBits;
  std::uint64_t by_route_ : 1;
  std::uint64_t round_ : kRoundBits;
  std::uint64_t criteria_ : 16;  // mc_criteria's bits
  std::uint64_t arr_key_ : 16;  // to_key(arrival): smaller is better
};
static_assert(sizeof(mc_label) == sizeof(mc_label_t));

// How labels are stored:
// - up to kBagInlineSize labels per location: inline
// - after that: inline + in the bag pool (chained blocks of kBagPoolBlockSize)
// - at most kMaxBagPoolBlocks blocks per location (the reconstruction also
//   reserves kMaxBagSlots journeys per destination)
using bag_n_slots_t = std::uint16_t;
inline constexpr auto kBagInlineSize = 8U;
inline constexpr auto kBagPoolBlockSize = 16U;
inline constexpr auto kBagPoolMin = 1U << 20U;  // ~138 MB
inline constexpr auto kBagPoolMax = 1U << 22U;  // ~553 MB
inline constexpr auto kMaxBagPoolBlocks = 63U;
inline constexpr auto kMaxBagSlots =
    kBagInlineSize + kMaxBagPoolBlocks * kBagPoolBlockSize;  // 1016
static_assert(kMaxBagSlots <= std::numeric_limits<bag_n_slots_t>::max());

// Each label (except round k=0 labels) references a breadcrumb which gets
// allocated from the breadcrumb arena with an atomicAdd bump.
inline constexpr auto kArenaSizeLocationFactorHeuristic = 32U;
inline constexpr auto kArenaMin = 8'000'000U;  // 128 MB
inline constexpr auto kArenaMax = 36'000'000U;  // 576 MB
static_assert(kArenaMax < mc_label::kDemoted);

// dest bag (pruning frontier) entries; full: weaker pruning only
inline constexpr auto kDestBagSize = 64U;

// ----  et tasks / boardings -------------------------------------------

// et tasks (boardable stops of marked routes) with stored boardings
// when full, the remaining tasks become lookups (in pairwise route scan)
inline constexpr auto kEtTaskMax = 24U << 20U;  // 24M: 96 MB task list

// boardings stored per round, compact: only the ones found;
// when full, the remaining tasks become lookups (in pairwise route scan)
inline constexpr auto kBoardingMax = 20U << 20U;  // 20M: 210 MB

// inline/register route bag entries per lane in the warp scan
// for >kSmallRouteBagSize fallback (in pairwise route scan)
inline constexpr auto kSmallRouteBagSize = 2U;

// a stop's boardings in the pairwise scan; more fails the query (canary)
inline constexpr auto kStopBoardingsMax = 64U;

// an entry of the boardings pool (board_pool)
using board_idx_t = cista::strong<std::uint32_t, struct _board_idx>;

// if is_stored(): references board pool [first_, first_ + size_)
// if !is_stored() => lookup necessary
//  - no space in et task list
//  - no space in board pool
//  - more than kSmallRouteBagSize boardings at the stop
struct board_ref {
  static constexpr auto kSizeBits = 3U;
  static constexpr auto kFirstBits = 32U - kSizeBits;
  static constexpr auto kNotStored = (1U << kSizeBits) - 1U;
  static_assert(kSmallRouteBagSize < kNotStored);
  static_assert(kBoardingMax <= 1U << kFirstBits);

  CISTA_CUDA_COMPAT bool is_stored() const { return size_ != kNotStored; }
  CISTA_CUDA_COMPAT board_idx_t first() const { return board_idx_t{first_}; }

  std::uint32_t first_ : kFirstBits;
  std::uint32_t size_ : kSizeBits;
};
static_assert(sizeof(board_ref) == 4U);

struct board_pool {
  d_vecmap_view<route_stop_idx_t, board_ref> ref_;
  std::uint32_t* used_size_;
  d_vecmap_view<board_idx_t, packed_trip_t> trips_;
  d_vecmap_view<board_idx_t, breadcrumb_idx_t> parents_;
  d_vecmap_view<board_idx_t, stored_criteria_t> criteria_;
};

// ----  pairwise scan ---------------------------------------------------

struct pairwise_boarding {
  packed_trip_t trip_;
  breadcrumb_idx_t parent_;
  stop_idx_t board_stop_;
  stored_criteria_t criteria_;  // carried criteria
  std::uint32_t last_;
};
static_assert(sizeof(pairwise_boarding) == 16U);

// 32 KB per warp
// 5070 Ti: 105 MB (70 SMs x 48 warps)
// 1660S: 22 MB (22 SMs x 32 warps)
inline constexpr auto kPairwiseBufferSize = 2048U;
inline constexpr auto kLargeRouteWarps = 4U;
inline constexpr auto kHugeRouteStops = 128U;
inline constexpr auto kLargeRouteChunksMax = 64U;
enum class route_size {
  kSmall,  // prefix scan
  kLarge,  // pairwise scan: one warp per route
  kHuge  // pairwise scan: blocks of kLargeRouteWarps warps per route
};

// ----  canary -----------------------------------------------------------

// none: no pool block (0xFF-filled links), slot, td egress group or lookup
inline constexpr auto kNoIdx = ~0U;

// canary bits
inline constexpr auto kOverflowBag = 1U << 0U;
inline constexpr auto kOverflowArena = 1U << 1U;
inline constexpr auto kOverflowRouteBag = 1U << 2U;

// counters (one device array, read back with the journeys)
inline constexpr auto kCounterOverflow = 0U;  // canary bits
inline constexpr auto kCounterBreadcrumbs = 1U;  // used this start time
inline constexpr auto kCounterBagPool = 2U;  // pool blocks used
inline constexpr auto kNCounters = 3U;

// ----  McRAPTOR -----------------------------------------------------------

template <direction SearchDir, typename Criteria>
struct mcraptor_impl {
  static constexpr auto kFwd = SearchDir == direction::kForward;
  static constexpr auto kIntermodalTarget =
      get_special_station(special_station::kEnd);
  static constexpr auto kArrEv = kFwd ? event_type::kArr : event_type::kDep;
  static constexpr auto kDepEv = kFwd ? event_type::kDep : event_type::kArr;

  __device__ __forceinline__ bool is_better_or_eq(auto a, auto b) const {
    return kFwd ? a <= b : a >= b;
  }
  __device__ __forceinline__ auto dir(auto a) const {
    return (kFwd ? 1 : -1) * a;
  }

  // ---- criteria (mc_criteria.h), as the CPU's labels -----------------------
  __device__ __forceinline__ static bool dominates(
      std::uint32_t const a_key,
      criteria_bits_t const a_criteria,
      std::uint32_t const b_key,
      criteria_bits_t const b_criteria) {
    return a_key <= b_key && Criteria::dominates(a_criteria, b_criteria);
  }

  // label v rejects a candidate (by-route ones only by by-route labels);
  // separate: the same-stop transfer is banned, the kinds do not compare
  __device__ __forceinline__ static bool rejects(mc_label_t const raw,
                                                 std::uint32_t const arr_key,
                                                 criteria_bits_t const criteria,
                                                 std::uint32_t const round,
                                                 bool const by_route,
                                                 bool const separate) {
    auto const v = mc_label::of(raw);
    return raw != mc_label::kEmptySlot && v.round_ <= round &&
           (separate ? v.by_route_ == by_route : !by_route || v.by_route_) &&
           dominates(v.arr_key_, v.criteria_, arr_key, criteria);
  }
  // a candidate evicts label v (by-transfer ones only by-transfer labels)
  __device__ __forceinline__ static bool evicts(mc_label_t const raw,
                                                std::uint32_t const arr_key,
                                                criteria_bits_t const criteria,
                                                std::uint32_t const round,
                                                bool const by_route,
                                                bool const separate) {
    auto const v = mc_label::of(raw);
    return raw != mc_label::kEmptySlot && v.round_ >= round &&
           (separate ? v.by_route_ == by_route : by_route || !v.by_route_) &&
           dominates(arr_key, criteria, v.arr_key_, v.criteria_);
  }

  // biased arrival key, the round times' (smaller is better)
  CISTA_CUDA_COMPAT static std::uint32_t to_key(delta_t const t) {
    return device_times<SearchDir, 1U>::to_key(t);
  }
  CISTA_CUDA_COMPAT static delta_t from_key(std::uint32_t const k) {
    return device_times<SearchDir, 1U>::from_key(static_cast<std::uint16_t>(k));
  }

  // ---- bags ----------------------------------------------------------------

  // Cursor over a bag's slots: inline, then the block chain. Lock-free reads
  // are safe: a free block links to kNoIdx, so the cursor never leaves the
  // chain, and slots not reachable yet read as empty.
  struct bag_cursor {
    // nullptr: not reachable (yet)
    __device__ mc_label_t* slot(std::uint32_t const i) {
      if (i < kBagInlineSize) {
        return inline_ + i;
      }
      auto const ord = (i - kBagInlineSize) / kBagPoolBlockSize;
      if (blk_ == kNoIdx || ord < ord_) {
        ord_ = 0U;
        blk_ = *head_;
      }
      while (ord_ != ord && blk_ != kNoIdx) {
        blk_ = next_[blk_];
        ++ord_;
      }
      return blk_ == kNoIdx
                 ? nullptr
                 : pool_ + static_cast<std::size_t>(blk_) * kBagPoolBlockSize +
                       (i - kBagInlineSize) % kBagPoolBlockSize;
    }
    __device__ mc_label_t operator[](std::uint32_t const i) {
      auto const* const s = slot(i);
      return s == nullptr ? mc_label::kEmptySlot : *s;
    }
    __device__ std::uint32_t size() const { return n_slots_; }

    mc_label_t* inline_;
    mc_label_t* pool_;
    std::uint32_t const* next_;
    std::uint32_t const* head_;
    std::uint32_t n_slots_;
    std::uint32_t ord_{0U}, blk_{kNoIdx};
  };
  __device__ __forceinline__ bag_cursor
  bag_slots(location_idx_t const l) const {
    return {
        .inline_ = &bags_[static_cast<std::size_t>(to_idx(l)) * kBagInlineSize],
        .pool_ = bag_pool_.data(),
        .next_ = bag_chain_next_.data(),
        .head_ = &bag_chain_head_[l],
        .n_slots_ = bag_n_slots_[l]};
  }

  // true iff inserted
  __device__ bool bag_insert(location_idx_t const l,
                             std::uint32_t const arr_key,
                             criteria_bits_t const criteria,
                             std::uint32_t const round,
                             bool const by_route,
                             mc_breadcrumb const* const breadcrumb) {
    auto const separate = no_transfer(l);

    // Lock-free reject pre-scan (most candidates are dominated)
    // Parallel atomic domination updates are fine due to transitivity:
    // X = new label, Y = stale dominating, Z = dominated Y in the meantime
    // (Y <= X AND Z <= Y) => Z <= X
    {
      auto const scan = [&](mc_label_t const* const p, unsigned const cnt) {
        for (auto j = 0U; j < cnt; j += 4U) {
          mc_label_t v[4];  // four loads in flight at a time

#pragma unroll
          for (auto q = 0U; q != 4U; ++q) {
            v[q] = j + q < cnt ? p[j + q] : mc_label::kEmptySlot;
          }

#pragma unroll
          for (auto q = 0U; q != 4U; ++q) {
            if (rejects(v[q], arr_key, criteria, round, by_route, separate)) {
              return true;
            }
          }
        }

        return false;
      };

      // Check inline labels
      auto const n = static_cast<unsigned>(bag_n_slots_[l]);
      if (scan(&bags_[static_cast<std::size_t>(to_idx(l)) * kBagInlineSize],
               umin(n, kBagInlineSize))) {
        return false;
      }

      // Check pool block chain.
      if (n > kBagInlineSize) {
        auto blk = bag_chain_head_[l];
        for (auto base = kBagInlineSize; base < n && blk != kNoIdx;
             base += kBagPoolBlockSize) {
          if (scan(bag_pool_.data() +
                       static_cast<std::size_t>(blk) * kBagPoolBlockSize,
                   umin(n - base, kBagPoolBlockSize))) {
            return false;
          }
          blk = bag_chain_next_[blk];
        }
      }
    }

    return locked(&bag_locks_[l], [&] {
      auto bag = bag_slots(l);
      auto const n_slots = bag.size();
      auto free_slot = kNoIdx;
      for (auto i = 0U; i != n_slots; ++i) {
        auto& v = *bag.slot(i);
        if (rejects(v, arr_key, criteria, round, by_route, separate)) {
          return false;
        }
        if (evicts(v, arr_key, criteria, round, by_route, separate)) {
          v = mc_label::kEmptySlot;
        }
        if (v == mc_label::kEmptySlot && free_slot == kNoIdx) {
          free_slot = i;
        }
      }
      // grow, appending a pool block when the tail is full
      if (free_slot == kNoIdx && n_slots < kMaxBagSlots) {
        if (n_slots < kBagInlineSize ||
            (n_slots - kBagInlineSize) % kBagPoolBlockSize != 0U) {
          free_slot = n_slots;
        } else if (auto const b = atomicAdd(bag_pool_count_, 1U);
                   b < bag_chain_next_.size()) {
          // the scan above left the cursor on the tail block
          if (n_slots == kBagInlineSize) {
            bag_chain_head_[l] = b;
          } else {
            bag_chain_next_[bag.blk_] = b;
          }
          free_slot = n_slots;
        }
      }
      if (free_slot == kNoIdx) {
        // inline + blocks full of non-dominated labels, or pool exhausted
        atomicOr(overflow_, kOverflowBag);
        return false;
      }
      auto breadcrumb_idx = mc_label::kNoBreadcrumb;
      if (breadcrumb != nullptr) {
        breadcrumb_idx = append_breadcrumb(*breadcrumb);
        if (breadcrumb_idx == mc_label::kNoBreadcrumb) {
          return false;  // arena overflow (canary set)
        }
      }
      *bag.slot(free_slot) = mc_label{.breadcrumb_ = breadcrumb_idx,
                                      .by_route_ = by_route,
                                      .round_ = round,
                                      .criteria_ = criteria,
                                      .arr_key_ = arr_key}
                                 .raw();
      if (free_slot + 1U > n_slots) {
        bag_n_slots_[l] = static_cast<bag_n_slots_t>(free_slot + 1U);
      }
      return true;
    });
  }

  // f() under a spin lock, fenced (acquire / release). Pre-Volta (no
  // independent thread scheduling), a lane spinning past a holder of its own
  // warp would starve it: there, the retry loop is warp-uniform (a vote), so
  // each round's holders run f and release before the warp retries.
  template <typename Fn>
  __device__ static bool locked(std::uint32_t* const lock, Fn&& f) {
    auto l = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>{*lock};
#if __CUDA_ARCH__ >= 700
    while (true) {
      if (auto expected = 0U; l.compare_exchange_strong(
              expected, 1U, cuda::std::memory_order_acquire)) {
        auto const r = f();
        l.store(0U, cuda::std::memory_order_release);
        return r;
      }
      __nanosleep(32);  // back off from a contended lock
    }
#else
    auto const active = __activemask();
    auto r = false;
    auto done = false;
    while (__any_sync(active, !done)) {
      if (auto expected = 0U;
          !done && l.compare_exchange_strong(expected, 1U,
                                             cuda::std::memory_order_acquire)) {
        r = f();
        l.store(0U, cuda::std::memory_order_release);
        done = true;
      }
    }
    return r;
#endif
  }

  // mc_label::kNoBreadcrumb on arena overflow (insert dropped, canary set)
  __device__ breadcrumb_idx_t append_breadcrumb(mc_breadcrumb const& entry) {
    auto const idx = atomicAdd(n_breadcrumbs_, 1U);
    // breadcrumbs_.size() < mc_label::kDemoted (verified on allocation)
    if (idx >= breadcrumbs_.size()) {
      atomicOr(overflow_, kOverflowArena);
      return mc_label::kNoBreadcrumb;
    }
    breadcrumbs_[idx] = entry;
    return idx;
  }

  // ---- destination frontier (pruning only, persists across start times) ---

  // destination frontier: no next switch, so without the mode group margin
  __device__ __forceinline__ static bool finished_dominates(
      std::uint32_t const a_key,
      criteria_bits_t const a_criteria,
      std::uint32_t const b_key,
      criteria_bits_t const b_criteria) {
    return a_key <= b_key &&
           Criteria::finished_dominates(a_criteria, b_criteria);
  }

  __device__ bool dest_dominates(std::uint32_t const round,
                                 std::uint32_t const arr_key,
                                 criteria_bits_t const criteria) const {
    // cheap necessary conditions before the frontier scan
    if (dest_best_key_[round] > arr_key ||
        dest_best_total_[round] > arr_key + Criteria::ordered(criteria)) {
      return false;
    }
    for (auto i = 0U; i != kDestBagSize; ++i) {
      auto const raw = dest_bag_[i];
      auto const v = mc_label::of(raw);
      if (raw != mc_label::kEmptySlot && v.round_ <= round &&
          finished_dominates(v.arr_key_, v.criteria_, arr_key, criteria)) {
        return true;
      }
    }
    return false;
  }

  __device__ void dest_bag_add(std::uint32_t const round,
                               std::uint32_t const arr_key,
                               criteria_bits_t const criteria) {
    locked(dest_lock_, [&] {
      auto free_slot = kNoIdx;
      for (auto i = 0U; i != kDestBagSize; ++i) {
        auto const raw = dest_bag_[i];
        if (raw == mc_label::kEmptySlot) {
          free_slot = free_slot == kNoIdx ? i : free_slot;
          continue;
        }
        auto const v = mc_label::of(raw);
        if (v.round_ <= round &&
            finished_dominates(v.arr_key_, v.criteria_, arr_key, criteria)) {
          return false;
        }
        if (v.round_ >= round &&
            finished_dominates(arr_key, criteria, v.arr_key_, v.criteria_)) {
          dest_bag_[i] = mc_label::kEmptySlot;
          free_slot = free_slot == kNoIdx ? i : free_slot;
        }
      }
      if (free_slot == kNoIdx) {
        return false;  // full of non-dominated entries: weaker pruning only
      }
      dest_bag_[free_slot] = mc_label{.breadcrumb_ = mc_label::kNoBreadcrumb,
                                      .by_route_ = false,
                                      .round_ = round,
                                      .criteria_ = criteria,
                                      .arr_key_ = arr_key}
                                 .raw();
      for (auto r = round; r != kMaxTransfers + 2U; ++r) {
        dest_best_key_[r] = min(dest_best_key_[r], arr_key);
        dest_best_total_[r] =
            min(dest_best_total_[r], arr_key + Criteria::ordered(criteria));
      }
      return true;
    });
  }

  // ---- rounds (CPU execute) ------------------------------------------------

  __device__ void init_arrivals() {
    auto const gid = get_global_thread_id();
    if (gid == 0U) {
      *any_marked_ = 0U;  // for round 1's marking (converged())
    }
    for (auto i = gid; i < starts_.size(); i += get_global_stride()) {
      auto const l = starts_[i].l_;
      if (bag_insert(l, to_key(starts_[i].arr_),
                     Criteria::after_walk(0U, starts_[i].walk_), 0U, false,
                     nullptr)) {
        touched_.mark(l);
        station_mark_.mark(l);
      }
    }
  }

  // the routes / rt transports at last round's improved stops
  __device__ void mark_routes() {
    mark_from_locations(station_mark_, tt_.location_routes_, route_mark_,
                        any_marked_,
                        [&](unsigned const l, route_idx_t const r) {
                          auto const l_lb = lb_[location_idx_t{l}];
                          return l_lb != kUnreachable && mc_may_board(r, l_lb);
                        });
  }

  // false: no lookup of r at a stop with lower bound l_lb returns a trip
  // (get_earliest_transport gives up once event + l_lb is not better than
  // worst_at_dest_; labels are not before start_time_, bwd: not after)
  __device__ bool mc_may_board(route_idx_t const r,
                               std::uint16_t const l_lb) const {
    if (worst_at_dest_ == kInvalidDelta<SearchDir>) {
      return true;
    }
    auto const day_of = [&](int const x) {
      return static_cast<int>(base_.v_) +
             (x >= 0 ? x / 1440 : (x - 1439) / 1440);
    };
    auto const start_day = day_of(start_time_);
    auto const last_day =
        day_of(static_cast<int>(worst_at_dest_) - dir(static_cast<int>(l_lb)));
    auto const days = kFwd ? interval<int>{start_day, last_day + 1}
                           : interval<int>{last_day, start_day + 1};
    return days.to_ - days.from_ > 63 ||  // wide: no filter
           tt_.route_active_on_any_day(r, days);
  }
  __device__ void mark_rt_transports() {
    mark_from_locations(station_mark_, rtt_.location_rt_transports_,
                        rt_transport_mark_, any_marked_);
  }

  // nothing marked since any_marked_'s reset: the search converged
  __device__ bool converged() const {
    if (*any_marked_ != 0U) {
      return false;
    }
    if (get_global_thread_id() == 0U) {
      *done_ = 1U;
    }
    return true;
  }

  // CPU swap + zero_out: the routes board from prev_station_mark_
  __device__ void begin_transit_phase() {
    prev_station_mark_.swap_reset(station_mark_);
    if (get_global_thread_id() == 0U) {
      *et_task_count_ = 0U;
      *board_.used_size_ = 0U;
      *route_list_count_ = 0U;
      *large_route_count_ = 0U;
      *huge_route_count_ = 0U;
    }
  }

  // the footpaths read the scan's marks and write station_mark_
  __device__ void begin_footpath_phase() {
    prev_station_mark_.swap_reset(station_mark_);
  }

  // ---- route scan (CPU update_route) ---------------------------------------

  __device__ __forceinline__ location_idx_t
  base_of(location_idx_t const l) const {
    return tt_.base_of(rtt_, l);
  }
  __device__ __forceinline__ int transfer_time(location_idx_t const l) const {
    return tt_.transfer_time(rtt_, l);
  }
  // transfer rules ban the same-stop transfer: arrivals by transport only walk
  __device__ __forceinline__ bool no_transfer(location_idx_t const l) const {
    return transfer_time(l) == static_cast<int>(kNoTransferAllowed.count());
  }

  // 0 at a non-intermodal destination (or a virt of it) and where the
  // same-stop transfer is banned (those labels do not board)
  __device__ __forceinline__ int transfer_buffer(location_idx_t const l) const {
    return (!is_intermodal_dest() && is_dest_[base_of(l)]) || no_transfer(l)
               ? 0
               : dir(adjusted_transfer_time(transfer_time_settings_,
                                            transfer_time(l)));
  }

  __device__ __forceinline__ bool is_intermodal_dest() const {
    return !dist_to_end_.empty();
  }

  __device__ bool alight(unsigned const k,
                         location_idx_t const l,
                         delta_t const by_transport,
                         criteria_bits_t const carried,
                         clasz const cl,
                         mc_breadcrumb breadcrumb) {
    auto const l_lb = lb_[l];
    auto const ride_key = to_key(by_transport);
    auto const worst_key = to_key(worst_at_dest_);
    if (ride_key >= worst_key || l_lb == kUnreachable ||
        ride_key + l_lb >= worst_key) {
      return false;
    }
    auto const ride_criteria = Criteria::after_ride(carried, cl, ctx_);
    if (dest_dominates(k, ride_key + l_lb, ride_criteria)) {
      return false;
    }
    breadcrumb.arr_ = clamp(by_transport + transfer_buffer(l));
    if (!bag_insert(l, to_key(breadcrumb.arr_), ride_criteria, k, true,
                    &breadcrumb)) {
      return false;
    }
    touched_.mark(l);
    station_mark_.mark(l);
    // no buffer at a station destination; a virt arrives at its base
    auto const dest_l = is_intermodal_dest() ? l : base_of(l);
    if (is_dest_[dest_l]) {
      if (dest_l != l) {
        breadcrumb.arr_ = by_transport;
        if (bag_insert(dest_l, ride_key, ride_criteria, k, false,
                       &breadcrumb)) {
          touched_.mark(dest_l);
        }
      }
      dest_bag_add(k, ride_key, ride_criteria);
    }
    return true;
  }

  // Route bag: pareto over (trip order, carried criteria), merged as the CPU
  // board() (same trip and criteria: board closest to the exit).
  template <unsigned K>
  struct route_bag {
    static constexpr auto kCapacity = K;

    __device__ __forceinline__ static criteria_bits_t criteria(
        std::uint32_t const board_extras) {
      return board_extras & 0xFFFFU;
    }
    __device__ __forceinline__ static std::uint32_t pack_board_extras(
        stop_idx_t const board, criteria_bits_t const ex) {
      return (static_cast<std::uint32_t>(board) << 16U) | ex;
    }
    __device__ __forceinline__ std::uint32_t board_stop(
        unsigned const i) const {
      return board_extras_[i] >> 16U;
    }
    // loop bound over the slots: the register bags all K (constant indices
    // keep them in registers), the large ones (local memory) only used_size_: a
    // full unroll of those bloats the kernel
    __device__ __forceinline__ unsigned slots() const {
      return K > kSmallRouteBagSize ? used_size_ : K;
    }

    // false if full
    __device__ bool add(packed_trip_t const trip,
                        breadcrumb_idx_t const parent,
                        std::uint32_t const board_extras) {
      auto const ex = criteria(board_extras);
      for (auto i = 0U; i != slots(); ++i) {
        if (i < used_size_ && trips_[i] == trip &&
            criteria(board_extras_[i]) == ex) {
          parents_[i] = parent;
          board_extras_[i] = board_extras;
          return true;
        }
        if (i < used_size_ && trips_[i] <= trip &&
            Criteria::dominates(criteria(board_extras_[i]), ex)) {
          return true;  // dominated: not-earlier trip, criteria no better
        }
      }
      auto w = 0U;
      for (auto i = 0U; i != slots(); ++i) {
        if (i < used_size_ &&
            !(trip <= trips_[i] &&
              Criteria::dominates(ex, criteria(board_extras_[i])))) {
          trips_[w] = trips_[i];
          parents_[w] = parents_[i];
          board_extras_[w] = board_extras_[i];
          ++w;
        }
      }
      used_size_ = w;
      if (used_size_ == K) {
        return false;
      }
      trips_[used_size_] = trip;
      parents_[used_size_] = parent;
      board_extras_[used_size_] = board_extras;
      ++used_size_;
      return true;
    }

    // the scan operator: later boardings b absorb a (ties go to b); false if
    // more than K
    __device__ static bool combine(route_bag const& a, route_bag& b) {
      auto r = route_bag{};
      for (auto bi = 0U; bi != K; ++bi) {
        auto keep = bi < b.used_size_;
        for (auto ai = 0U; ai != K; ++ai) {
          if (ai < a.used_size_ && a.trips_[ai] <= b.trips_[bi] &&
              Criteria::dominates(criteria(a.board_extras_[ai]),
                                  criteria(b.board_extras_[bi])) &&
              !(a.trips_[ai] == b.trips_[bi] &&
                criteria(a.board_extras_[ai]) ==
                    criteria(b.board_extras_[bi]))) {
            keep = false;
          }
        }
        if (keep) {
          r.copy_from(b, bi);
        }
      }
      for (auto ai = 0U; ai != K; ++ai) {
        auto keep = ai < a.used_size_;
        for (auto bi = 0U; bi != K; ++bi) {
          if (bi < b.used_size_ && b.trips_[bi] <= a.trips_[ai] &&
              Criteria::dominates(criteria(b.board_extras_[bi]),
                                  criteria(a.board_extras_[ai]))) {
            keep = false;
          }
        }
        if (keep) {
          if (r.used_size_ == K) {
            return false;
          }
          r.copy_from(a, ai);
        }
      }
      b = r;
      return true;
    }

    __device__ __forceinline__ void copy_from(route_bag const& o,
                                              unsigned const i) {
      trips_[used_size_] = o.trips_[i];
      parents_[used_size_] = o.parents_[i];
      board_extras_[used_size_] = o.board_extras_[i];
      ++used_size_;
    }

    __device__ __forceinline__ route_bag shuffled(auto&& f) const {
      auto r = route_bag{};
      for (auto i = 0U; i != K; ++i) {
        r.trips_[i] = f(trips_[i]);
        r.parents_[i] = f(parents_[i]);
        r.board_extras_[i] = f(board_extras_[i]);
      }
      r.used_size_ = f(used_size_);
      return r;
    }
    __device__ route_bag shfl_up(unsigned const d) const {
      return shuffled(
          [&](auto const x) { return __shfl_up_sync(kAllLanes, x, d); });
    }
    __device__ route_bag bcast(int const src) const {
      return shuffled(
          [&](auto const x) { return __shfl_sync(kAllLanes, x, src); });
    }

    // route_stop's boardings (et_run_lookups' output, never lookup here)
    // <-> route bag; the entries are at the slot offset, the board stop is
    // the route stop's (stop_idx)
    __device__ __forceinline__ void load(board_pool const& pool,
                                         route_stop_idx_t const route_stop,
                                         stop_idx_t const stop_idx) {
      auto const ref = pool.ref_[route_stop];
      used_size_ = ref.size_;
      auto const first = ref.first();
      for (auto i = 0U; i != slots(); ++i) {
        if (i < used_size_) {
          trips_[i] = pool.trips_[first + i];
          parents_[i] = pool.parents_[first + i];
          board_extras_[i] =
              pack_board_extras(stop_idx, pool.criteria_[first + i]);
        }
      }
    }
    __device__ __forceinline__ void store(board_pool const& pool,
                                          route_stop_idx_t const route_stop,
                                          board_idx_t const first) const {
      pool.ref_[route_stop] = {.first_ = to_idx(first), .size_ = used_size_};
      for (auto i = 0U; i != used_size_; ++i) {
        pool.trips_[first + i] = trips_[i];
        pool.parents_[first + i] = parents_[i];
        pool.criteria_[first + i] =
            static_cast<stored_criteria_t>(criteria(board_extras_[i]));
      }
    }

    packed_trip_t trips_[K];  // device_timetable::pack_et
    breadcrumb_idx_t parents_[K];  // of the boarded label
    std::uint32_t board_extras_[K];  // [board stop_idx:16 | criteria:16]
    unsigned used_size_;
  };

  // the section ridden into scan position p (> 0): between the stop before
  // and p's stop, as CPU raptor's section filters
  __device__ __forceinline__ static unsigned section_into(unsigned const n,
                                                          unsigned const p) {
    return kFwd ? p - 1U : n - 1U - p;
  }

  // the earliest trip of every round-(k-1) label into the bag; false if more
  // than K
  template <unsigned K>
  __device__ bool board(unsigned const k,
                        route_idx_t const r,
                        stop_idx_t const stop_idx,
                        route_bag<K>& bag) {
    auto const stop_seq = tt_.route_location_seq_[r];
    auto const l = stop{stop_seq[stop_idx]}.location_idx();
    auto const l_lb = lb_[l];
    auto const banned = no_transfer(l);
    // the earliest trip is monotone in the arrival (FIFO): a lookup holds for
    // the same arrival and while its trip is still catchable
    auto et = transport{};
    auto et_key = kNoIdx;  // arrival of the last lookup
    auto et_dep_key = 0U;  // its trip's departure (0: none)
    auto labels = bag_slots(l);
    auto next = labels[0U];  // inline slot: always readable
    for (auto sl = 0U; sl != labels.size(); ++sl) {
      auto const raw = next;
      if (sl + 1U != labels.size()) {
        next = labels[sl + 1U];  // in flight while this label is processed
      }
      auto const lab = mc_label::of(raw);
      auto const key = static_cast<std::uint32_t>(lab.arr_key_);
      auto const ex = static_cast<criteria_bits_t>(lab.criteria_);
      // not of the last round, banned from boarding, or even the optimistic
      // completion is dominated
      if (raw == mc_label::kEmptySlot || lab.round_ != k - 1U ||
          lab.breadcrumb_ == mc_label::kDemoted || (lab.by_route_ && banned) ||
          dest_dominates(k, key + l_lb, ex)) {
        continue;
      }
      if (key != et_key && !(et_key <= key && key <= et_dep_key)) {
        auto const [day, mam] = split_day_mam(base_, from_key(key));
        et = get_earliest_transport(r, stop_idx, day, mam, l_lb);
        et_key = key;
        et_dep_key =
            et.is_valid()
                ? to_key(tt_.time_at_stop(base_, r, et, stop_idx, kDepEv))
                : 0U;
      }
      if (et.is_valid() &&
          !bag.add(tt_.pack_et<SearchDir>(r, et, base_), lab.breadcrumb_,
                   route_bag<K>::pack_board_extras(stop_idx, ex))) {
        return false;
      }
    }
    return true;
  }

  template <bool IsWheelchair, unsigned K>
  __device__ bool alight_all(unsigned const k,
                             route_idx_t const r,
                             unsigned const n,
                             unsigned const p,
                             route_bag<K> const& bag) {
    if (p == 0U || bag.used_size_ == 0U) {
      return false;
    }
    auto const stop_idx = static_cast<stop_idx_t>(kFwd ? p : n - 1U - p);
    auto const stop_seq = tt_.route_location_seq_[r];
    auto const stp = stop{stop_seq[stop_idx]};
    if (!stp.can_finish<SearchDir>(IsWheelchair)) {
      return false;
    }
    auto const l = stp.location_idx();
    auto const cl = tt_.route_clasz_[r];
    auto any = false;
    for (auto i = 0U; i != bag.slots(); ++i) {
      if (i < bag.used_size_) {
        auto const t = tt_.unpack_et<SearchDir>(r, bag.trips_[i], base_);
        any |= alight(k, l, tt_.time_at_stop(base_, r, t, stop_idx, kArrEv),
                      route_bag<K>::criteria(bag.board_extras_[i]), cl,
                      {.transport_ = to_idx(t.t_idx_),
                       .parent_ = bag.parents_[i],
                       .day_ = t.day_,
                       .board_ = static_cast<stop_idx_t>(bag.board_stop(i)),
                       .alight_ = stop_idx});
      }
    }
    return any;
  }

  // et phase 1 (transit_phase.cuh)
  __device__ void et_build_route_list() {
    list_marked_routes(route_mark_, route_list_, route_list_count_,
                       any_marked_);
  }

  // et phase 2: the boardable stops of this round's routes (route_list_) into
  // et_task_list_ (the last stop never boards). Resets the boardings of every
  // stop of these routes, the route scans read them all: et_run_lookups fills
  // the tasks' slots, a task without a slot is marked kNotStored.
  template <bool IsWheelchair>
  __device__ void et_collect_tasks() {
    collect_route_stop_tasks<route_stop_idx_t>(
        tt_, route_list_.first(*route_list_count_), et_task_count_,
        [&](route_idx_t, auto const& seq, unsigned const s,
            route_stop_idx_t const route_stop, route_stop_idx_t& task) {
          board_.ref_[route_stop] = {};
          task = route_stop;
          if (kFwd ? s + 1U == seq.size() : s == 0U) {
            return false;
          }
          auto const stp = stop{seq[s]};
          auto const l = stp.location_idx();
          return stp.can_start<SearchDir>(IsWheelchair) &&
                 prev_station_mark_[l] && lb_[l] != kUnreachable;
        },
        [&](unsigned const pos, route_stop_idx_t const route_stop) {
          if (pos < et_task_list_.size()) {
            et_task_list_[pos] = route_stop;
          } else {  // no slot: the route scans look this stop up themselves
            board_.ref_[route_stop] = {.first_ = 0U,
                                       .size_ = board_ref::kNotStored};
          }
        });
  }

  // et phase 3: one thread per boardable stop stores its boardings compactly
  // (up to kSmallRouteBagSize; not stored if they did not fit or the pool is
  // full)
  __device__ void et_run_lookups(unsigned const k) {
    auto const n_tasks = *et_task_count_;
    auto const n_slots =
        umin(n_tasks, static_cast<unsigned>(et_task_list_.size()));
    for (auto i = get_global_thread_id(); i < n_slots;
         i += get_global_stride()) {
      auto const route_stop = et_task_list_[i];
      auto const r = tt_.route_of_stop_[route_stop];
      auto const stop_idx = static_cast<stop_idx_t>(
          to_idx(route_stop - tt_.route_stop_offset(r)));
      auto bag = route_bag<kSmallRouteBagSize>{};
      auto const fits = board(k, r, stop_idx, bag);
      auto const first =
          board_idx_t{fits && bag.used_size_ != 0U
                          ? atomicAdd(board_.used_size_, bag.used_size_)
                          : 0U};
      if (fits &&
          to_idx(first) + bag.used_size_ <= board_.trips_.data_.size()) {
        bag.store(board_, route_stop, first);
      } else {
        board_.ref_[route_stop] = {.first_ = 0U,
                                   .size_ = board_ref::kNotStored};
      }
    }
  }

  // The route bag before position p is a pareto prefix over the stops'
  // boardings: a Kogge-Stone shuffle scan gives every lane its state.
  // board_at(p, bag) adds p's boardings (false: more than K), alight_at(p, bag)
  // alights there, killed_at(p) forbids riding into p (section filter). False
  // if a bag needs more than K; the caller rescans (inserts are idempotent).
  // Branches and
  // the return are warp-uniform.
  template <unsigned K>
  __device__ bool scan_prefix(unsigned const n,
                              unsigned const lane,
                              bool& marked,
                              auto&& board_at,
                              auto&& alight_at,
                              auto&& killed_at) {
    using bag_t = route_bag<K>;
    // lanes 0..i
    auto const upto = [](unsigned const i) {
      return i + 1U >= kWarpSize ? kAllLanes : (2U << i) - 1U;
    };
    auto carry = bag_t{};
    for (auto base = 0U; base < n; base += kWarpSize) {
      auto const p = base + lane;
      auto const kills =
          __ballot_sync(kAllLanes, p != 0U && p < n && killed_at(p));
      // a kill in [base, p] cuts the carry off p
      auto const carry_cut = (kills & upto(lane)) != 0U;
      auto inclusive = bag_t{};
      // the last stop never boards
      auto too_large = p + 1U < n && !board_at(p, inclusive);
      // no boardings in this chunk: the state everywhere is the carry
      if (!__any_sync(kAllLanes, inclusive.used_size_ != 0U || too_large)) {
        if (p < n && !carry_cut) {
          marked |= alight_at(p, carry);
        }
        if (kills != 0U) {
          carry = bag_t{};
        }
        continue;
      }
      for (auto d = 1U; d < kWarpSize; d <<= 1U) {
        auto const other = inclusive.shfl_up(d);
        // `other` ends at lane - d: it reaches p unless (lane - d, lane] kills
        if (lane >= d && (kills & upto(lane) & ~upto(lane - d)) == 0U) {
          too_large |= !bag_t::combine(other, inclusive);
        }
      }
      auto exclusive = inclusive.shfl_up(1U);
      if (lane == 0U || test_bit(&kills, lane)) {
        exclusive.used_size_ = 0U;
      }
      if (!carry_cut) {
        too_large |= !bag_t::combine(carry, exclusive);  // state before p
      }
      auto next_carry = inclusive.bcast(static_cast<int>(kWarpSize - 1U));
      if (kills == 0U) {
        too_large |= !bag_t::combine(carry, next_carry);
      }
      if (__any_sync(kAllLanes, too_large)) {
        return false;
      }
      if (p < n) {
        marked |= alight_at(p, exclusive);
      }
      carry = next_carry;
    }
    return true;
  }

  // Pairwise scan, for routes and rt runs the prefix scan cannot handle (small
  // route bag overflow, or boardings not stored: et_tasks / pool full).
  // A boarding rides until a later boarding replaces it OR a kill section.
  //   1. stop stride: its boardings, loaded from the boarding pool, or (not
  //      stored) looked up by this thread from the stop's labels
  //   2. boarding stride: the last stop it rides to
  //   3. stop stride: alight the boardings that cover it (new labels)
  // Size parameter: kLarge / rt runs: warp per route, kHuge: block per route.
  template <route_size Size>
  __device__ bool scan_pairwise(unsigned const n,
                                unsigned const lane,
                                bool const kills,
                                auto&& board_at,
                                auto&& alight_at,
                                auto&& killed_at) {
    using bag_t = route_bag<kStopBoardingsMax>;
    constexpr auto kNumWarps =
        Size == route_size::kHuge ? kLargeRouteWarps : 1U;
    constexpr auto kThreads = kNumWarps * kWarpSize;
    auto const sync = [] {
      if constexpr (kNumWarps == 1U) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    };
    auto const warp = kNumWarps == 1U
                          ? get_global_warp_id()
                          : static_cast<unsigned>(blockIdx.x) * kNumWarps;
    if ((warp + kNumWarps) * kPairwiseBufferSize > pairwise_.size()) {
      atomicOr(overflow_, kOverflowRouteBag);
      return false;
    }
    auto* const boardings = pairwise_.data() + warp * kPairwiseBufferSize;
    __shared__ unsigned s_warp_total[kNumWarps == 1U ? 1U : kNumWarps];
    __shared__ unsigned
        s_chunk_end[kNumWarps == 1U ? 1U : kLargeRouteChunksMax];
    auto const position = [&](stop_idx_t const stop) {
      auto const s = static_cast<unsigned>(stop);
      return kFwd ? s : n - 1U - s;
    };
    // the first kill section in (from, to], to + 1 if none
    auto const first_kill = [&](unsigned const from, unsigned const to) {
      auto p = from + 1U;
      while (kills && p <= to && !killed_at(p)) {
        ++p;
      }
      return kills ? p : to + 1U;
    };

    // 1. the boardings of all stops (the last one never boards)
    auto n_boardings = 0U;
    auto chunk_end = 0U;  // lane c: the boardings up to and including chunk c
    for (auto base = 0U; base < n; base += kThreads) {
      auto const p = base + lane;
      bag_t bag;  // entries beyond used_size_ are never read: no zeroing
      bag.used_size_ = 0U;
      if (p + 1U < n && !board_at(p, bag)) {
        atomicOr(overflow_, kOverflowRouteBag);
      }
      auto const wl = lane % kWarpSize;
      auto end = bag.used_size_;  // inclusive prefix sum over the threads
      for (auto d = 1U; d < kWarpSize; d <<= 1U) {
        auto const v = __shfl_up_sync(kAllLanes, end, d);
        end += wl >= d ? v : 0U;
      }
      auto total = __shfl_sync(kAllLanes, end, kWarpSize - 1U);
      if constexpr (kNumWarps != 1U) {  // add the block's earlier warps
        if (wl == kWarpSize - 1U) {
          s_warp_total[lane / kWarpSize] = end;
        }
        __syncthreads();
        total = 0U;
        for (auto w = 0U; w != kNumWarps; ++w) {
          auto const wt = s_warp_total[w];
          end += w < lane / kWarpSize ? wt : 0U;
          total += wt;
        }
        __syncthreads();  // s_warp_total is reused by the next chunk
      }
      if (n_boardings + total > kNumWarps * kPairwiseBufferSize) {
        atomicOr(overflow_, kOverflowRouteBag);
        return false;
      }
      for (auto i = 0U; i != bag.used_size_; ++i) {
        boardings[n_boardings + end - bag.used_size_ + i] = {
            bag.trips_[i], bag.parents_[i],
            static_cast<stop_idx_t>(bag.board_stop(i)),
            static_cast<stored_criteria_t>(
                bag_t::criteria(bag.board_extras_[i])),
            0U};
      }
      n_boardings += total;
      if constexpr (kNumWarps == 1U) {
        if (lane == base / kWarpSize) {
          chunk_end = n_boardings;
        }
      } else if (lane == 0U && base / kThreads < kLargeRouteChunksMax) {
        s_chunk_end[base / kThreads] = n_boardings;
      }
    }
    sync();

    // 2. the last position each boarding b rides to (its own: it never rides):
    // before the first kill section, at most to the stop of a later boarding
    // that replaces b, and not at all if an earlier one (not identical, with no
    // kill section in between) replaces it
    for (auto x = lane; x < n_boardings; x += kThreads) {
      auto const b = boardings[x];
      auto const px = position(b.board_stop_);
      auto const ex = b.criteria_;
      auto last = first_kill(px, n - 1U) - 1U;
      for (auto y = 0U; y != n_boardings && last != px; ++y) {
        auto const o = boardings[y];
        auto const py = position(o.board_stop_);
        if (py > px && py >= last) {
          break;  // sorted by position: no later one lowers last
        }
        auto const o_ex = o.criteria_;
        if (py == px || o.trip_ > b.trip_ || !Criteria::dominates(o_ex, ex)) {
          continue;
        }
        if (py > px) {
          last = umin(last, py);
        } else if ((o.trip_ != b.trip_ || o_ex != ex) &&
                   first_kill(py, px) > px) {
          last = px;
        }
      }
      boardings[x].last_ = last;
    }
    sync();

    // 3. alight: lanes over positions
    auto marked = false;
    for (auto base = 0U; base < n; base += kThreads) {
      // sorted by position: none after this chunk's boardings boards before p
      auto const c = base / kThreads;
      auto x_end = n_boardings;
      if constexpr (kNumWarps == 1U) {
        x_end = c < kWarpSize
                    ? __shfl_sync(kAllLanes, chunk_end, static_cast<int>(c))
                    : n_boardings;
      } else {
        x_end = c < kLargeRouteChunksMax ? s_chunk_end[c] : n_boardings;
      }
      auto const p = base + lane;
      if (p >= n) {
        continue;
      }
      for (auto x = 0U; x != x_end; ++x) {
        auto const b = boardings[x];
        if (position(b.board_stop_) < p && p <= b.last_) {
          marked |= alight_at(
              p,
              route_bag<1U>{.trips_ = {b.trip_},
                            .parents_ = {b.parent_},
                            .board_extras_ = {route_bag<1U>::pack_board_extras(
                                b.board_stop_, b.criteria_)},
                            .used_size_ = 1U});
        }
      }
    }
    return marked;
  }

  // A warp per marked route. Routes not fitting the small route bags go to
  // large_routes_ for the kLarge / kHuge instantiations: the pairwise scan (its
  // registers do not slow down this one).
  template <bool IsWheelchair, route_size Size>
  __device__ void loop_routes(unsigned const k) {
    constexpr auto kLarge = Size != route_size::kSmall;  // pairwise scan
    constexpr auto kHuge = Size == route_size::kHuge;  // a block per route
    auto const lane = get_lane_id();
    auto marked = false;
    // kSmall: the marked routes (et_build_route_list), kLarge / kHuge: the ones
    // the kSmall scan put to large_routes_
    auto const n_routes = kHuge    ? *huge_route_count_
                          : kLarge ? *large_route_count_
                                   : *route_list_count_;
    for (auto idx = kHuge ? static_cast<unsigned>(blockIdx.x)
                          : get_global_warp_id();
         idx < n_routes; idx += kHuge ? gridDim.x : get_global_warp_stride()) {
      auto const i = kHuge    ? large_routes_[large_routes_.size() - 1U - idx]
                     : kLarge ? large_routes_[idx]
                              : route_list_[idx];
      auto const r = route_idx_t{i};
      if (allowed_claszes_ != all_clasz_allowed() &&
          !is_allowed(allowed_claszes_, tt_.route_clasz_[r])) {
        continue;
      }
      // wheelchair: not accessible on any section -> skip, on some -> kill
      auto section_mask = 0U;
      if (IsWheelchair && !tt_.filters_->wheelchair_.allows(
                              i, kWheelchairSections, section_mask)) {
        continue;
      }
      auto const n = static_cast<unsigned>(tt_.route_location_seq_[r].size());
      auto const route_stop_offset = tt_.route_stop_offset(r);
      auto const killed_at = [&](unsigned const p) {
        return section_mask != 0U && tt_.filters_->section_killed(
                                         section_mask, r, section_into(n, p));
      };
      // the boardings stored by et_run_lookups; the pairwise scan looks up the
      // others
      auto const board_at = [&](unsigned const p, auto& bag) {
        auto const stop_idx = static_cast<stop_idx_t>(kFwd ? p : n - 1U - p);
        auto const route_stop = route_stop_offset + stop_idx;
        if (auto const ref = board_.ref_[route_stop];
            !ref.is_stored() || ref.size_ > bag.kCapacity) {
          return kLarge && board(k, r, stop_idx, bag);
        }
        bag.load(board_, route_stop, stop_idx);
        return true;
      };
      auto const alight_at = [&](unsigned const p, auto const& bag) {
        return alight_all<IsWheelchair>(k, r, n, p, bag);
      };
      if constexpr (kLarge) {
        marked |= scan_pairwise<Size>(n, kHuge ? threadIdx.x : lane,
                                      section_mask != 0U, board_at, alight_at,
                                      killed_at);
      } else if (!scan_prefix<1U>(n, lane, marked, board_at, alight_at,
                                  killed_at) &&
                 !scan_prefix<kSmallRouteBagSize>(n, lane, marked, board_at,
                                                  alight_at, killed_at) &&
                 lane == 0U) {
        if (n >= kHugeRouteStops) {  // from the end: for kHuge
          large_routes_[large_routes_.size() - 1U -
                        atomicAdd(huge_route_count_, 1U)] = i;
        } else {
          large_routes_[atomicAdd(large_route_count_, 1U)] = i;
        }
      }
      if constexpr (kHuge) {
        __syncthreads();  // the block's buffer serves the next route
      } else {
        __syncwarp();
      }
    }
    if (__any_sync(kAllLanes, marked) && lane == 0U && !*any_marked_) {
      atomicOr(any_marked_, 1U);
    }
  }

  // ---- rt scan (CPU update_rt_transport) -----------------------------------

  // a warp per marked rt transport
  template <bool IsWheelchair>
  __device__ void update_rt_transports(unsigned const k) {
    auto const lane = get_lane_id();
    auto marked = false;
    for_each_marked_word(
        rt_transport_mark_.blocks_,
        [&](unsigned const w, std::uint32_t const bits) {
          for_each_set_bit(bits, [&](unsigned const b) {
            auto const i = w * kWarpSize + b;

            auto const rt_t = rt_transport_idx_t{i};
            if (allowed_claszes_ != all_clasz_allowed() &&
                !is_allowed(allowed_claszes_, rtt_.rt_transport_clasz_[rt_t])) {
              return;
            }
            auto section_mask = 0U;
            if (IsWheelchair && !rtt_.filters_->wheelchair_.allows(
                                    i, kWheelchairSections, section_mask)) {
              return;
            }
            auto const n = static_cast<unsigned>(
                rtt_.rt_transport_location_seq_[rt_t].size());
            auto const killed_at = [&](unsigned const p) {
              return section_mask != 0U &&
                     rtt_.filters_->section_killed(section_mask, rt_t,
                                                   section_into(n, p));
            };
            auto const board_at = [&](unsigned const p, auto& bag) {
              return rt_board<IsWheelchair>(k, rt_t, n, p, bag);
            };
            auto const alight_at = [&](unsigned const p, auto const& bag) {
              return rt_alight_all<IsWheelchair>(k, rt_t, n, p, bag);
            };
            // no large kernel: the pairwise scan right away (rt runs are few)
            if (!scan_prefix<1U>(n, lane, marked, board_at, alight_at,
                                 killed_at) &&
                !scan_prefix<kSmallRouteBagSize>(n, lane, marked, board_at,
                                                 alight_at, killed_at)) {
              marked |= scan_pairwise<route_size::kLarge>(
                  n, lane, section_mask != 0U, board_at, alight_at, killed_at);
            }
            __syncwarp();
          });
        });
    if (__any_sync(kAllLanes, marked) && lane == 0U && !*any_marked_) {
      atomicOr(any_marked_, 1U);
    }
  }

  // the round-(k-1) labels that catch the run at p (a single trip: the route
  // bag holds just the carried criteria); false if more than K
  template <bool IsWheelchair, unsigned K>
  __device__ bool rt_board(unsigned const k,
                           rt_transport_idx_t const rt_t,
                           unsigned const n,
                           unsigned const p,
                           route_bag<K>& bag) {
    auto const stop_idx = static_cast<stop_idx_t>(kFwd ? p : n - 1U - p);
    auto const stop_seq = rtt_.rt_transport_location_seq_[rt_t];
    auto const stp = stop{stop_seq[stop_idx]};
    auto const l = stp.location_idx();
    auto const l_lb = lb_[l];
    if (p + 1U == n || !stp.can_start<SearchDir>(IsWheelchair) ||
        !prev_station_mark_[l] || l_lb == kUnreachable) {
      return true;
    }
    auto const dep_key =
        to_key(rtt_.time_at_stop(base_, rt_t, stop_idx, kDepEv));
    auto const banned = no_transfer(l);
    auto labels = bag_slots(l);
    for (auto sl = 0U; sl != labels.size(); ++sl) {
      auto const raw = labels[sl];
      auto const lab = mc_label::of(raw);
      auto const key = static_cast<std::uint32_t>(lab.arr_key_);
      auto const ex = static_cast<criteria_bits_t>(lab.criteria_);
      // not of the last round, misses this run, or even the optimistic
      // completion is dominated
      if (raw == mc_label::kEmptySlot || lab.round_ != k - 1U ||
          lab.breadcrumb_ == mc_label::kDemoted || key > dep_key ||
          (lab.by_route_ && banned) || dest_dominates(k, key + l_lb, ex)) {
        continue;
      }
      if (!bag.add(0U, lab.breadcrumb_,
                   route_bag<K>::pack_board_extras(stop_idx, ex))) {
        return false;
      }
    }
    return true;
  }

  template <bool IsWheelchair, unsigned K>
  __device__ bool rt_alight_all(unsigned const k,
                                rt_transport_idx_t const rt_t,
                                unsigned const n,
                                unsigned const p,
                                route_bag<K> const& bag) {
    if (p == 0U || bag.used_size_ == 0U) {
      return false;
    }
    auto const stop_idx = static_cast<stop_idx_t>(kFwd ? p : n - 1U - p);
    auto const stop_seq = rtt_.rt_transport_location_seq_[rt_t];
    auto const stp = stop{stop_seq[stop_idx]};
    if (!stp.can_finish<SearchDir>(IsWheelchair)) {
      return false;
    }
    auto const l = stp.location_idx();
    auto const by_transport = rtt_.time_at_stop(base_, rt_t, stop_idx, kArrEv);
    auto const cl = rtt_.rt_transport_clasz_[rt_t];
    auto any = false;
    for (auto i = 0U; i != bag.slots(); ++i) {
      if (i < bag.used_size_) {
        any |= alight(k, l, by_transport,
                      route_bag<K>::criteria(bag.board_extras_[i]), cl,
                      {.transport_ = to_idx(rt_t),
                       .parent_ = bag.parents_[i],
                       .day_ = day_idx_t::invalid(),
                       .board_ = static_cast<stop_idx_t>(bag.board_stop(i)),
                       .alight_ = stop_idx});
      }
    }
    return any;
  }

  // ---- footpaths (CPU update_footpaths) ------------------------------------

  // a walk keeps the ride's breadcrumb, only the arrival changes
  __device__ __forceinline__ mc_breadcrumb
  walk_breadcrumb(std::uint32_t const te_breadcrumb, delta_t const arr) const {
    auto breadcrumb = breadcrumbs_[te_breadcrumb];
    breadcrumb.arr_ = arr;
    return breadcrumb;
  }

  __device__ void relax_egress(unsigned const k,
                               std::uint32_t const dur,
                               std::uint32_t const walk,
                               delta_t const te_arr,
                               criteria_bits_t const te_criteria,
                               std::uint32_t const te_breadcrumb) {
    auto const end_arr = clamp(te_arr + dir(static_cast<int>(dur)));
    auto const end_key = to_key(end_arr);
    if (end_key >= to_key(worst_at_dest_)) {
      return;  // window bound
    }
    auto const end_criteria = Criteria::after_walk(te_criteria, walk);
    auto const breadcrumb = walk_breadcrumb(te_breadcrumb, end_arr);
    if (bag_insert(kIntermodalTarget, end_key, end_criteria, k, false,
                   &breadcrumb)) {
      touched_.mark(kIntermodalTarget);
      dest_bag_add(k, end_key, end_criteria);
    }
  }

  // td durations (incl. waiting) verbatim, static ones adjusted
  __device__ void relax_fp(unsigned const k,
                           location_idx_t const source,
                           location_idx_t const target,
                           int const dur,
                           std::uint32_t const walk,
                           delta_t const te_arr,
                           criteria_bits_t const te_criteria,
                           std::uint32_t const te_breadcrumb) {
    if (target == source) {
      return;
    }
    auto const fp_arr = clamp(te_arr + dir(dur));
    auto const fp_key = to_key(fp_arr);
    auto const target_lb = lb_[target];
    auto const worst_key = to_key(worst_at_dest_);
    if (fp_key >= worst_key || target_lb == kUnreachable ||
        fp_key + target_lb >= worst_key) {
      return;
    }
    auto const fp_criteria = Criteria::after_walk(te_criteria, walk);
    if (dest_dominates(k, fp_key + target_lb, fp_criteria)) {
      return;
    }
    auto const breadcrumb = walk_breadcrumb(te_breadcrumb, fp_arr);
    if (!bag_insert(target, fp_key, fp_criteria, k, false, &breadcrumb)) {
      return;
    }
    touched_.mark(target);
    station_mark_.mark(target);
    if (is_dest_[target]) {
      dest_bag_add(k, fp_key, fp_criteria);
    }
  }

  // index of l in the sorted td egress list (kNoIdx = none)
  __device__ __forceinline__ std::uint32_t td_dest_group_of(
      location_idx_t const l) const {
    auto lo = std::uint32_t{0U};
    auto hi = static_cast<std::uint32_t>(td_dest_locs_.size());
    while (lo < hi) {
      auto const mid = lo + (hi - lo) / 2U;
      if (td_dest_locs_[mid] < l) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    return (lo < td_dest_locs_.size() && td_dest_locs_[lo] == l) ? lo : kNoIdx;
  }

  __device__ __forceinline__ bool has_td_fps(location_idx_t const l,
                                             bool const out) const {
    return rtt_.has_td_fps(prf_idx_, l, out);
  }

  // rt virts have none
  __device__ __forceinline__ bool has_static_fps(location_idx_t const l) const {
    return to_idx(l) <
           (kFwd ? tt_.footpaths_out_ : tt_.footpaths_in_)[prf_idx_].size();
  }
  __device__ __forceinline__ auto static_fps(location_idx_t const l) const {
    auto const x = has_static_fps(l) ? l : location_idx_t{0U};
    return kFwd ? tt_.footpaths_out_[prf_idx_][x]
                : tt_.footpaths_in_[prf_idx_][x];
  }
  // between locations of one stop (virts) a footpath is a transfer, no walk
  __device__ __forceinline__ std::uint32_t walk(location_idx_t const from,
                                                location_idx_t const to,
                                                int const dur) const {
    return base_of(from) == base_of(to) ? 0U : static_cast<std::uint32_t>(dur);
  }

  // Egress and footpaths from stop i's round-k by-route arrivals. The static
  // footpaths are strided (first, step) so a warp can share a hub; the rest
  // is done by first == 0.
  __device__ void relax_stop(unsigned const k,
                             location_idx_t const l,
                             unsigned const first,
                             unsigned const step) {
    // forward: all of l's static footpaths replaced, backward: those from
    // sources with td footpaths (skipped below)
    auto const use_td_fps = has_td_fps(l, kFwd);
    auto const fps = static_fps(l);
    auto const n_fps = (kFwd && use_td_fps) || !has_static_fps(l)
                           ? 0U
                           : static_cast<unsigned>(fps.size());
    auto const egress_ok =
        is_intermodal_dest() && dist_to_end_[l] != kUnreachable;
    auto const td_grp = is_intermodal_dest() ? td_dest_group_of(l) : kNoIdx;
    if (n_fps == 0U && !egress_ok && td_grp == kNoIdx && !use_td_fps) {
      return;
    }
    auto const buf = transfer_buffer(l);
    auto labels = bag_slots(l);
    // a hub's lanes share the trip count (by-route labels lie below every
    // lane's n_slots) and reconverge per label, so the label reads coalesce
    auto const warp = step != 1U;
    auto const n =
        warp ? __shfl_sync(kAllLanes, labels.size(), 0) : labels.size();
    for (auto sl = 0U; sl != n; ++sl) {
      if (warp) {
        __syncwarp();
      }
      auto const raw = labels[sl];
      auto const lab = mc_label::of(raw);
      if (raw == mc_label::kEmptySlot || lab.round_ != k || !lab.by_route_ ||
          lab.breadcrumb_ == mc_label::kDemoted) {
        continue;
      }
      // without the transfer buffer
      auto const te_arr = clamp(from_key(lab.arr_key_) - buf);
      auto const te_criteria = static_cast<criteria_bits_t>(lab.criteria_);
      auto const te_breadcrumb = static_cast<std::uint32_t>(lab.breadcrumb_);
      if (first == 0U) {
        if (egress_ok) {
          relax_egress(k, dist_to_end_[l], dist_to_end_[l], te_arr, te_criteria,
                       te_breadcrumb);
        }
        if (td_grp != kNoIdx) {
          auto const offsets = td_dest_[td_dest_group_idx_t{td_grp}];
          auto const rr = d_get_td_duration<SearchDir>(
              offsets, 0U, static_cast<std::uint32_t>(offsets.size()),
              tt_.to_unix(base_, te_arr));
          if (rr.valid_) {
            relax_egress(
                k, static_cast<std::uint32_t>(rr.duration_.count()),
                static_cast<std::uint32_t>(offsets[rr.idx_].duration_.count()),
                te_arr, te_criteria, te_breadcrumb);
          }
        }
        if (use_td_fps) {
          d_for_each_td_footpath<SearchDir>(
              kFwd ? rtt_.td_->out_[prf_idx_][l] : rtt_.td_->in_[prf_idx_][l],
              tt_.to_unix(base_, te_arr),
              [&](location_idx_t const target, duration_t const d,
                  duration_t const walk) {
                relax_fp(k, l, target, static_cast<int>(d.count()),
                         static_cast<std::uint32_t>(walk.count()), te_arr,
                         te_criteria, te_breadcrumb);
              });
        }
      }
      for (auto f = first; f < n_fps; f += step) {
        if (!kFwd && use_td_fps && has_td_fps(fps[f].target(), true)) {
          continue;
        }
        auto const dur = adjusted_transfer_time(transfer_time_settings_,
                                                fps[f].duration().count());
        auto const target = fps[f].target();
        relax_fp(k, l, target, dur, walk(l, target, dur), te_arr, te_criteria,
                 te_breadcrumb);
      }
    }
  }

  // one warp per stop mark word: a lane per stop, hubs by the whole warp
  __device__ void update_footpaths(unsigned const k) {
    constexpr auto const kWarpFpThreshold = 4U;
    auto const lane = get_lane_id();
    for_each_marked_word(
        prev_station_mark_.blocks_,
        [&](unsigned const w, std::uint32_t const bits) {
          // the scan's stops stay marked for the next round (CPU: no swap
          // before the footpaths; raptor_impl re-marks them by the same-stop
          // transfer)
          if (lane == 0U) {
            atomicOr(&station_mark_.blocks_[w], bits);
          }
          auto const l = location_idx_t{w * kWarpSize + lane};
          auto const mine = test_bit(&bits, lane);
          auto const hub = mine && !has_td_fps(l, kFwd) && has_static_fps(l) &&
                           static_fps(l).size() > kWarpFpThreshold;
          if (mine && !hub) {
            relax_stop(k, l, 0U, 1U);
          }
          for_each_set_bit(__ballot_sync(kAllLanes, hub),
                           [&](unsigned const b) {
                             relax_stop(k, location_idx_t{w * kWarpSize + b},
                                        lane, kWarpSize);
                           });
        });

    // rt footpaths (rt virts): a flat list, all at once (as raptor_impl)
    for (auto x = get_global_thread_id(); x < rtt_.rt_footpaths_.size();
         x += get_global_stride()) {
      auto const& e = rtt_.rt_footpaths_[x];
      auto const src = kFwd ? e.from_ : e.fp_.target();
      auto const dst = kFwd ? e.fp_.target() : e.from_;
      if (!prev_station_mark_[src]) {
        continue;
      }
      auto const buf = transfer_buffer(src);
      auto const dur = adjusted_transfer_time(transfer_time_settings_,
                                              e.fp_.duration().count());
      auto labels = bag_slots(src);
      for (auto sl = 0U; sl != labels.size(); ++sl) {
        auto const raw = labels[sl];
        auto const lab = mc_label::of(raw);
        if (raw == mc_label::kEmptySlot || lab.round_ != k || !lab.by_route_ ||
            lab.breadcrumb_ == mc_label::kDemoted) {
          continue;
        }
        relax_fp(k, src, dst, dur, walk(src, dst, dur),
                 clamp(from_key(lab.arr_key_) - buf),
                 static_cast<criteria_bits_t>(lab.criteria_),
                 static_cast<std::uint32_t>(lab.breadcrumb_));
      }
    }
  }

  // next start time: the bags stay, their labels only prune; new arena
  __device__ void demote_bags() {
    if (get_global_thread_id() == 0U) {
      *n_breadcrumbs_ = 0U;
    }
    for_each_marked_bit(touched_.blocks_, false, [&](unsigned const i) {
      auto const l = location_idx_t{i};
      auto bag = bag_slots(l);
      for (auto i = 0U; i != bag.size(); ++i) {
        auto* const s = bag.slot(i);
        if (s != nullptr && *s != mc_label::kEmptySlot) {
          auto lab = mc_label::of(*s);
          lab.breadcrumb_ = mc_label::kDemoted;
          *s = lab.raw();
        }
      }
    });
  }

  // new query / interval: empty the touched bags, free their blocks
  __device__ void clear_bags() {
    if (get_global_thread_id() == 0U) {
      *n_breadcrumbs_ = 0U;
    }
    for_each_marked_bit(touched_.blocks_, true, [&](unsigned const i) {
      auto const l = location_idx_t{i};
      auto* const slots =
          &bags_[static_cast<std::size_t>(to_idx(l)) * kBagInlineSize];
      for (auto s = 0U; s != umin(bag_n_slots_[l], kBagInlineSize); ++s) {
        slots[s] = mc_label::kEmptySlot;
      }
      // free the chain: blocks back to empty slots, linking to kNoIdx
      for (auto blk = bag_chain_head_[l]; blk != kNoIdx;) {
        auto* const p =
            &bag_pool_[static_cast<std::size_t>(blk) * kBagPoolBlockSize];
        for (auto s = 0U; s != kBagPoolBlockSize; ++s) {
          p[s] = mc_label::kEmptySlot;
        }
        auto const next = bag_chain_next_[blk];
        bag_chain_next_[blk] = kNoIdx;
        blk = next;
      }
      bag_chain_head_[l] = kNoIdx;
      bag_n_slots_[l] = 0U;
    });
  }

  // ---- reconstruction: the breadcrumb chain, legs on the host -------------

  __device__ void collect_chain(location_idx_t const dest_l,
                                mc_label const lab,
                                gpu_mc_journey* out) const {
    out->dest_l_ = dest_l;
    out->dest_time_ = from_key(lab.arr_key_);
    out->transfers_ = static_cast<std::uint8_t>(lab.round_ - 1U);
    out->criteria_ = static_cast<stored_criteria_t>(lab.criteria_);
    auto n = 0U;
    for (auto li = static_cast<std::uint32_t>(lab.breadcrumb_);
         li != mc_label::kNoBreadcrumb; li = breadcrumbs_[li].parent_) {
      if (n == kMaxRides) {
        out->state_ = reconstruction_result::kReconstructionFailed;
        return;
      }
      out->chain_[n++] = breadcrumbs_[li];
    }
    out->n_rides_ = static_cast<std::uint8_t>(n);
    out->state_ = n != 0U ? reconstruction_result::kOk
                          : reconstruction_result::kReconstructionFailed;
  }

  // ---- helpers -----------------------------------------------------------

  __device__ transport
  get_earliest_transport(route_idx_t const r,
                         stop_idx_t const stop_idx,
                         day_idx_t const day_at_stop,
                         minutes_after_midnight_t const mam_at_stop,
                         std::uint16_t const l_lb) const {
    // window pruning with the lb projection (CPU form)
    return tt_.get_earliest_transport<SearchDir>(
        rtt_, r, stop_idx, day_at_stop, mam_at_stop,
        [&](day_idx_t const day, auto const mam) {
          return is_better_or_eq(worst_at_dest_,
                                 to_delta(base_, day, mam) + dir(l_lb));
        });
  }

  // ---- members ----------------------------------------------------------

  std::uint32_t* any_marked_;
  std::uint32_t* done_;
  std::uint32_t* overflow_;
  device_timetable tt_;
  // empty (n_rt_transports_ == 0) unless the query carries an rt_timetable
  device_rt_timetable rtt_;
  transfer_time_settings transfer_time_settings_;
  clasz_mask_t allowed_claszes_;
  mc_context ctx_;
  profile_idx_t prf_idx_;
  day_idx_t base_;
  delta_t worst_at_dest_;
  delta_t start_time_{0};  // this search's start (labels not before, bwd after)

  cuda::std::span<mc_start_label const> starts_;

  device_bitvec<std::uint64_t const> is_dest_;
  d_vecmap_view<location_idx_t, std::uint16_t const> dist_to_end_;
  // td egress offsets (q.td_dest_), sparse groups; empty = none
  cuda::std::span<location_idx_t const> td_dest_locs_;
  d_vecvec_view<td_dest_offsets_t> td_dest_;
  // lower bounds to the destination (pruning only; projection = key + lb)
  d_vecmap_view<location_idx_t, std::uint16_t const> lb_;

  cuda::std::span<mc_label_t> bags_;  // n_locations x kBagInlineSize
  cuda::std::span<mc_label_t> bag_pool_;  // chained blocks of kBagPoolBlockSize
  // per location: its chain's first block; per block: the next (kNoIdx:
  // none / end, free)
  d_vecmap_view<location_idx_t, std::uint32_t> bag_chain_head_;
  cuda::std::span<std::uint32_t> bag_chain_next_;
  std::uint32_t* bag_pool_count_;  // bump allocator
  // per bag: used-slot bound (under the bag lock), spinlock
  d_vecmap_view<location_idx_t, bag_n_slots_t> bag_n_slots_;
  d_vecmap_view<location_idx_t, std::uint32_t> bag_locks_;
  cuda::std::span<mc_label_t> dest_bag_;  // kDestBagSize
  std::uint32_t* dest_lock_;
  // per round: min key / min key + criteria of the dest frontier (racy reads
  // only weaken pruning)
  cuda::std::span<std::uint32_t> dest_best_key_;
  cuda::std::span<std::uint32_t> dest_best_total_;
  cuda::std::span<mc_breadcrumb> breadcrumbs_;  // arena
  std::uint32_t* n_breadcrumbs_;

  device_bitvec<std::uint32_t> touched_;
  device_bitvec<std::uint32_t> station_mark_;
  device_bitvec<std::uint32_t> prev_station_mark_;
  device_bitvec<std::uint32_t> route_mark_;
  device_bitvec<std::uint32_t> rt_transport_mark_;

  // marked routes this round, boardable route stops (et phase)
  cuda::std::span<std::uint32_t> route_list_;
  std::uint32_t* route_list_count_;
  // routes not fitting the small route bags this round (loop_routes)
  cuda::std::span<std::uint32_t> large_routes_;
  std::uint32_t* large_route_count_;
  std::uint32_t* huge_route_count_;  // listed from large_routes_' end
  cuda::std::span<route_stop_idx_t> et_task_list_;
  std::uint32_t* et_task_count_;

  board_pool board_;
  cuda::std::span<pairwise_boarding> pairwise_;
};

}  // namespace nigiri::routing::gpu
