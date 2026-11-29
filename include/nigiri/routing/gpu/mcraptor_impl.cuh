#pragma once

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

// GPU McRAPTOR, structured as the CPU one (raptor/mcraptor.cc):
//  * A label is one u64 (mc_label), inserted under a per-stop lock. Round-k
//    inserts never evict round-(k-1) labels and footpath inserts never evict
//    by-route labels, so what a phase reads is stable while it writes.
//  * Range search keeps the bags across start times: a new start time demotes
//    the labels to prune-only (breadcrumb = kMcDemoted) and resets the arena.
//  * Route scan: a warp per route / rt run, a prefix scan over the stops'
//    boardings (sequential on overflow).
// A capacity overflow sets a canary the host checks after every query.

// ---- packed label ----------------------------------------------------------
// Bag slots hold labels raw: the lock-free reads (bag_insert's reject
// pre-scan) must see a label whole, and a struct copy may be split into two
// 32-bit accesses. mc_label decodes and encodes them; nothing orders labels as
// integers, so the field order is free.
using mc_label_t = std::uint64_t;

inline constexpr auto kMcEmptySlot = ~mc_label_t{0};  // the 0xFF fill
inline constexpr auto kMcNoBreadcrumb = std::uint32_t{(1U << 27U) - 1U};

struct mc_label {
  CISTA_CUDA_COMPAT static mc_label of(mc_label_t const raw) {
    return cuda::std::bit_cast<mc_label>(raw);
  }
  CISTA_CUDA_COMPAT mc_label_t raw() const {
    return cuda::std::bit_cast<mc_label_t>(*this);
  }

  std::uint64_t breadcrumb_ : 27;  // arena index, kMcNoBreadcrumb, kMcDemoted
  std::uint64_t by_route_ : 1;
  std::uint64_t round_ : 4;
  std::uint64_t extras_ : 16;  // mc_criteria's bits
  std::uint64_t arr_key_ : 16;  // to_key(arrival): smaller is better
};
static_assert(sizeof(mc_label) == sizeof(mc_label_t));
// Capacities, preallocated: exceeding one fails the query (canary).
// Inline slots per stop; larger bags chain blocks from a global pool.
inline constexpr auto kMcBagCap = 8U;
inline constexpr auto kMcBagBlock = 16U;  // slots per chained block
// pool blocks (132 B each): n_locations / 2, clamped
inline constexpr auto kMcBagPoolMin = 1U << 20U;  // ~138 MB
inline constexpr auto kMcBagPoolMax = 1U << 22U;  // ~553 MB
// u8 bag_n_slots_: inline 8 + 15 blocks; more trips the bag canary
inline constexpr auto kMcMaxBagSlots = 248U;
// breadcrumbs per start time (16 B each): per location, clamped (DE all
// criteria needs up to ~21)
inline constexpr auto kMcArenaPerLocation = 32U;
inline constexpr auto kMcArenaMin = 8'000'000U;  // 128 MB
inline constexpr auto kMcArenaMax = 32'000'000U;  // 512 MB
static_assert(kMcBagCap + kMcBagBlock <= 255U);  // u8 bag_n_slots_
// breadcrumb of a label from an earlier start time (prune-only)
inline constexpr auto kMcDemoted = kMcNoBreadcrumb - 1U;
static_assert(kMcArenaMax < kMcDemoted);  // 27-bit breadcrumb index
// journeys copied back with the count (more need a second sync)
inline constexpr auto kMcRecPrefix = std::uint32_t{64U};
// a destination label's breadcrumbs (label -> start); the host builds the
// legs with mc_add_legs
inline constexpr auto kMcMaxRides = kMaxTransfers + 1U;
struct gpu_mc_journey {
  reconstruction_result state_;
  std::uint8_t n_rides_;
  std::uint8_t transfers_;
  std::uint16_t extras_;
  location_idx_t dest_l_;
  delta_t dest_time_;
  mc_breadcrumb chain_[kMcMaxRides];
};
inline constexpr auto kMcDestCap = 64U;  // dest frontier entries
inline constexpr auto kMcPrefixK = 4U;  // route-bag entries per lane
// the same for the routes overflowing it (their own kernel, see loop_routes)
inline constexpr auto kMcOverflowK = 12U;
inline constexpr auto kMcRouteBagCap = 64U;  // sequential / rt route bag
// A route stop's stop bag: its entries live in the slot of the round's et
// task, not per route stop. {} = empty, overflow = more than kMcPrefixK
// boardings or no task slot (the sequential scan looks the stop up itself).
struct stop_bag_ref {
  static constexpr auto kOverflow = 7U;
  CISTA_CUDA_COMPAT bool overflow() const { return size_ == kOverflow; }

  static constexpr auto kMaxSlots = 1U << 29U;

  std::uint32_t slot_ : 29;
  std::uint32_t size_ : 3;
};
static_assert(sizeof(stop_bag_ref) == 4U);
static_assert(kMcPrefixK < stop_bag_ref::kOverflow);
static_assert(kMcEtTaskMax <= stop_bag_ref::kMaxSlots);
// none: no pool block (0xFF-filled links), slot, td egress group or lookup
inline constexpr auto kMcInvalid = ~0U;

// a round-0 label: arrival at the seeded stop, minutes walked to it
struct mc_seed {
  location_idx_t l_;
  delta_t arr_;
  std::uint16_t walk_;
};

// guided searches: mc_guide_entry, mc_guide_target (mc_criteria.h)
inline constexpr auto kMcGuideTargetCap = 64U;

// one copy (gpu_mcraptor_state::impl::guide_copy)
struct mc_guide_copy {
  mc_guide_entry* labels_;
  std::uint32_t* begin_;  // n_locations
  std::uint32_t* n_;  // n_locations, 0 = no label
  std::uint32_t* count_;
  std::uint32_t* overflow_;
  std::uint32_t cap_;
};

// canary bits
inline constexpr auto kMcOverflowBag = 1U;
inline constexpr auto kMcOverflowArena = 2U;
inline constexpr auto kMcOverflowRouteBag = 4U;

template <direction SearchDir, typename Criteria>
struct mcraptor_impl {
  static constexpr bool kHasExtras = Criteria::kAny;
  // arrival-only route bags hold a single trip
  static constexpr auto kPrefixK = kHasExtras ? kMcPrefixK : 1U;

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
  // the extras field-wise (mc_criteria), never as integers
  __device__ __forceinline__ static bool dominates(
      std::uint32_t const a_key,
      criteria_bits_t const a_extras,
      std::uint32_t const b_key,
      criteria_bits_t const b_extras) {
    return a_key <= b_key && Criteria::dominates(a_extras, b_extras);
  }

  // label v rejects a candidate (by-route ones only by by-route labels);
  // separate: the same-stop transfer is banned, the kinds do not compare
  __device__ __forceinline__ static bool rejects(mc_label_t const raw,
                                                 std::uint32_t const arr_key,
                                                 criteria_bits_t const extras,
                                                 std::uint32_t const round,
                                                 bool const by_route,
                                                 bool const separate) {
    auto const v = mc_label::of(raw);
    return raw != kMcEmptySlot && v.round_ <= round &&
           (separate ? v.by_route_ == by_route : !by_route || v.by_route_) &&
           dominates(v.arr_key_, v.extras_, arr_key, extras);
  }
  // a candidate evicts label v (by-transfer ones only by-transfer labels)
  __device__ __forceinline__ static bool evicts(mc_label_t const raw,
                                                std::uint32_t const arr_key,
                                                criteria_bits_t const extras,
                                                std::uint32_t const round,
                                                bool const by_route,
                                                bool const separate) {
    auto const v = mc_label::of(raw);
    return raw != kMcEmptySlot && v.round_ >= round &&
           (separate ? v.by_route_ == by_route : by_route || !v.by_route_) &&
           dominates(arr_key, extras, v.arr_key_, v.extras_);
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
  // are safe: a free block links to kMcInvalid, so the cursor never leaves the
  // chain, and slots not reachable yet read as empty.
  struct bag_cursor {
    // nullptr: not reachable (yet)
    __device__ mc_label_t* slot(std::uint32_t const i) {
      if (i < kMcBagCap) {
        return inline_ + i;
      }
      auto const ord = (i - kMcBagCap) / kMcBagBlock;
      if (blk_ == kMcInvalid || ord < ord_) {
        ord_ = 0U;
        blk_ = *head_;
      }
      while (ord_ != ord && blk_ != kMcInvalid) {
        blk_ = next_[blk_];
        ++ord_;
      }
      return blk_ == kMcInvalid
                 ? nullptr
                 : pool_ + static_cast<std::size_t>(blk_) * kMcBagBlock +
                       (i - kMcBagCap) % kMcBagBlock;
    }
    __device__ mc_label_t operator[](std::uint32_t const i) {
      auto const* const s = slot(i);
      return s == nullptr ? kMcEmptySlot : *s;
    }
    __device__ std::uint32_t size() const { return n_slots_; }

    mc_label_t* inline_;
    mc_label_t* pool_;
    std::uint32_t const* next_;
    std::uint32_t const* head_;
    std::uint32_t n_slots_;
    std::uint32_t ord_{0U}, blk_{kMcInvalid};
  };
  __device__ __forceinline__ bag_cursor
  bag_slots(location_idx_t const l) const {
    return {.inline_ = &bags_[static_cast<std::size_t>(to_idx(l)) * kMcBagCap],
            .pool_ = bag_pool_.data(),
            .next_ = bag_chain_next_.data(),
            .head_ = &bag_chain_head_[l],
            .n_slots_ = bag_n_slots_[l]};
  }

  // true iff inserted
  __device__ bool bag_insert(location_idx_t const l,
                             std::uint32_t const arr_key,
                             criteria_bits_t const extras,
                             std::uint32_t const round,
                             bool const by_route,
                             mc_breadcrumb const* const breadcrumb) {
    auto const separate = no_transfer(l);
    // Lock-free reject pre-scan (most candidates are dominated): a stale label
    // was evicted by one that dominates the candidate too.
    {
      auto pre = bag_slots(l);
      for (auto i = 0U; i != pre.size(); ++i) {
        if (rejects(pre[i], arr_key, extras, round, by_route, separate)) {
          return false;
        }
      }
    }
    return locked(&bag_locks_[l], [&] {
      auto bag = bag_slots(l);
      auto const n_slots = bag.size();
      auto free_slot = kMcInvalid;
      for (auto i = 0U; i != n_slots; ++i) {
        auto& v = *bag.slot(i);
        if (rejects(v, arr_key, extras, round, by_route, separate)) {
          return false;
        }
        if (evicts(v, arr_key, extras, round, by_route, separate)) {
          v = kMcEmptySlot;
        }
        if (v == kMcEmptySlot && free_slot == kMcInvalid) {
          free_slot = i;
        }
      }
      // grow, appending a pool block when the tail is full
      if (free_slot == kMcInvalid && n_slots < kMcMaxBagSlots) {
        if (n_slots < kMcBagCap || (n_slots - kMcBagCap) % kMcBagBlock != 0U) {
          free_slot = n_slots;
        } else if (auto const b = atomicAdd(bag_pool_count_, 1U);
                   b < bag_chain_next_.size()) {
          // the scan above left the cursor on the tail block
          if (n_slots == kMcBagCap) {
            bag_chain_head_[l] = b;
          } else {
            bag_chain_next_[bag.blk_] = b;
          }
          free_slot = n_slots;
        }
      }
      if (free_slot == kMcInvalid) {
        // inline + blocks full of non-dominated labels, or pool exhausted
        atomicOr(overflow_, kMcOverflowBag);
        return false;
      }
      auto breadcrumb_idx = kMcNoBreadcrumb;
      if (breadcrumb != nullptr) {
        breadcrumb_idx = append_breadcrumb(*breadcrumb);
        if (breadcrumb_idx == kMcNoBreadcrumb) {
          return false;  // arena overflow (canary set)
        }
      }
      *bag.slot(free_slot) = mc_label{.breadcrumb_ = breadcrumb_idx,
                                      .by_route_ = by_route,
                                      .round_ = round,
                                      .extras_ = extras,
                                      .arr_key_ = arr_key}
                                 .raw();
      if (free_slot + 1U > n_slots) {
        bag_n_slots_[l] = static_cast<std::uint8_t>(free_slot + 1U);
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

  // kMcNoBreadcrumb on arena overflow (insert dropped, canary set)
  __device__ std::uint32_t append_breadcrumb(mc_breadcrumb const& entry) {
    auto const idx = atomicAdd(n_breadcrumbs_, 1U);
    // breadcrumbs_.size() < kMcDemoted (verified on allocation)
    if (idx >= breadcrumbs_.size()) {
      atomicOr(overflow_, kMcOverflowArena);
      return kMcNoBreadcrumb;
    }
    breadcrumbs_[idx] = entry;
    return idx;
  }

  // ---- destination frontier (pruning only, persists across start times) ---

  // destination frontier: no next switch, so without the mode group margin
  __device__ __forceinline__ static bool finished_dominates(
      std::uint32_t const a_key,
      criteria_bits_t const a_extras,
      std::uint32_t const b_key,
      criteria_bits_t const b_extras) {
    return a_key <= b_key && Criteria::finished_dominates(a_extras, b_extras);
  }

  __device__ bool dest_dominates(std::uint32_t const round,
                                 std::uint32_t const arr_key,
                                 criteria_bits_t const extras) const {
    // cheap necessary conditions before the frontier scan
    if (dest_best_key_[round] > arr_key ||
        dest_best_total_[round] > arr_key + Criteria::ordered(extras)) {
      return false;
    }
    for (auto i = 0U; i != kMcDestCap; ++i) {
      auto const raw = dest_bag_[i];
      auto const v = mc_label::of(raw);
      // strict: a tie survives (see basic_mcraptor::dest_dominates())
      if (raw != kMcEmptySlot && v.round_ <= round &&
          finished_dominates(v.arr_key_, v.extras_, arr_key, extras) &&
          !(round <= v.round_ &&
            finished_dominates(arr_key, extras, v.arr_key_, v.extras_))) {
        return true;
      }
    }
    return false;
  }

  __device__ void dest_bag_add(std::uint32_t const round,
                               std::uint32_t const arr_key,
                               criteria_bits_t const extras) {
    locked(dest_lock_, [&] {
      auto free_slot = kMcInvalid;
      for (auto i = 0U; i != kMcDestCap; ++i) {
        auto const raw = dest_bag_[i];
        if (raw == kMcEmptySlot) {
          free_slot = free_slot == kMcInvalid ? i : free_slot;
          continue;
        }
        auto const v = mc_label::of(raw);
        if (v.round_ <= round &&
            finished_dominates(v.arr_key_, v.extras_, arr_key, extras)) {
          return false;
        }
        if (v.round_ >= round &&
            finished_dominates(arr_key, extras, v.arr_key_, v.extras_)) {
          dest_bag_[i] = kMcEmptySlot;
          free_slot = free_slot == kMcInvalid ? i : free_slot;
        }
      }
      if (free_slot == kMcInvalid) {
        return false;  // full of non-dominated entries: weaker pruning only
      }
      dest_bag_[free_slot] = mc_label{.breadcrumb_ = kMcNoBreadcrumb,
                                      .by_route_ = false,
                                      .round_ = round,
                                      .extras_ = extras,
                                      .arr_key_ = arr_key}
                                 .raw();
      for (auto r = round; r != kMaxTransfers + 2U; ++r) {
        dest_best_key_[r] = min(dest_best_key_[r], arr_key);
        dest_best_total_[r] =
            min(dest_best_total_[r], arr_key + Criteria::ordered(extras));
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
                        any_marked_);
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
      *route_list_count_ = 0U;
      *overflow_route_count_ = 0U;
    }
  }

  // the footpaths read the scan's marks and write station_mark_
  __device__ void begin_footpath_phase() {
    prev_station_mark_.swap_reset(station_mark_);
  }

  // BM-RAPTOR bound pruning, see basic_mcraptor::bound_prunes(); `slack`
  // relaxes the bound by a stop's transfer buffer for footpath arrivals.
  __device__ __forceinline__ bool bound_prunes(unsigned const k,
                                               location_idx_t const l,
                                               delta_t const t,
                                               int const slack = 0) {
    if (bounds_.empty()) {
      return false;
    }
    // the CURRENT start time's trip budget limits the rounds, the row depends
    // on the matrix (see basic_mcraptor::bound_prunes())
    auto const budget =
        cur_budget_ < bounds_budget_ ? cur_budget_ : bounds_budget_;
    if (k > budget) {
      return true;
    }
    auto const row = bounds_staggered_ ? bounds_budget_ - k : budget - k;
    return !is_better_or_eq(
        t,
        clamp(static_cast<int>(
                  bounds_[static_cast<std::size_t>(row) * bounds_n_locations_ +
                          to_idx(l)]) +
              slack));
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
    auto const ride_extras = Criteria::after_ride(carried, cl, ctx_);
    if (dest_dominates(k, ride_key + l_lb, ride_extras) ||
        bound_prunes(k, l, by_transport) ||
        !guide_feasible(l, k, by_transport, ride_extras)) {
      return false;
    }
    breadcrumb.arr_ = clamp(by_transport + transfer_buffer(l));
    if (!bag_insert(l, to_key(breadcrumb.arr_), ride_extras, k, true,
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
        if (bag_insert(dest_l, ride_key, ride_extras, k, false, &breadcrumb)) {
          touched_.mark(dest_l);
        }
      }
      dest_bag_add(k, ride_key, ride_extras);
    }
    return true;
  }

  // Route bag: pareto over (trip order, carried extras), merged as the CPU
  // board() (same trip and extras: board closest to the exit).
  template <unsigned K>
  struct route_bag {
    static constexpr auto kCapacity = K;

    __device__ __forceinline__ static criteria_bits_t extras(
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

    // false if full
    __device__ bool add(std::uint32_t const trip,
                        std::uint32_t const parent,
                        std::uint32_t const board_extras) {
      auto const ex = extras(board_extras);
      for (auto i = 0U; i != K; ++i) {
        if (i < size_ && trips_[i] == trip && extras(board_extras_[i]) == ex) {
          parents_[i] = parent;
          board_extras_[i] = board_extras;
          return true;
        }
        if (i < size_ && trips_[i] <= trip &&
            Criteria::dominates(extras(board_extras_[i]), ex)) {
          return true;  // dominated: not-earlier trip, extras no better
        }
      }
      auto w = 0U;
      for (auto i = 0U; i != K; ++i) {
        if (i < size_ && !(trip <= trips_[i] &&
                           Criteria::dominates(ex, extras(board_extras_[i])))) {
          trips_[w] = trips_[i];
          parents_[w] = parents_[i];
          board_extras_[w] = board_extras_[i];
          ++w;
        }
      }
      size_ = w;
      if (size_ == K) {
        return false;
      }
      trips_[size_] = trip;
      parents_[size_] = parent;
      board_extras_[size_] = board_extras;
      ++size_;
      return true;
    }

    // the scan operator: later boardings b absorb a (ties go to b); false on
    // overflow
    __device__ static bool combine(route_bag const& a, route_bag& b) {
      auto r = route_bag{};
      for (auto bi = 0U; bi != K; ++bi) {
        auto keep = bi < b.size_;
        for (auto ai = 0U; ai != K; ++ai) {
          if (ai < a.size_ && a.trips_[ai] <= b.trips_[bi] &&
              Criteria::dominates(extras(a.board_extras_[ai]),
                                  extras(b.board_extras_[bi])) &&
              !(a.trips_[ai] == b.trips_[bi] &&
                extras(a.board_extras_[ai]) == extras(b.board_extras_[bi]))) {
            keep = false;
          }
        }
        if (keep) {
          r.copy_from(b, bi);
        }
      }
      for (auto ai = 0U; ai != K; ++ai) {
        auto keep = ai < a.size_;
        for (auto bi = 0U; bi != K; ++bi) {
          if (bi < b.size_ && b.trips_[bi] <= a.trips_[ai] &&
              Criteria::dominates(extras(b.board_extras_[bi]),
                                  extras(a.board_extras_[ai]))) {
            keep = false;
          }
        }
        if (keep) {
          if (r.size_ == K) {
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
      trips_[size_] = o.trips_[i];
      parents_[size_] = o.parents_[i];
      board_extras_[size_] = o.board_extras_[i];
      ++size_;
    }

    __device__ __forceinline__ route_bag shuffled(auto&& f) const {
      auto r = route_bag{};
      for (auto i = 0U; i != K; ++i) {
        r.trips_[i] = f(trips_[i]);
        r.parents_[i] = f(parents_[i]);
        r.board_extras_[i] = f(board_extras_[i]);
      }
      r.size_ = f(size_);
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

    // route_stop's stop bag (et_run_lookups' output, never an overflow here)
    // <-> route bag; the entries are in the task slot
    __device__ __forceinline__ void load(mcraptor_impl const& m,
                                         std::uint32_t const route_stop) {
      auto const ref = m.stop_bag_ref_[route_stop];
      size_ = ref.size_;
      auto const base = ref.slot_ * kPrefixK;
      for (auto i = 0U; i != K; ++i) {
        if (i < size_) {
          trips_[i] = m.stop_bag_trips_[base + i];
          parents_[i] = m.stop_bag_parents_[base + i];
          board_extras_[i] = m.stop_bag_board_extras_[base + i];
        }
      }
    }
    __device__ __forceinline__ void store(mcraptor_impl const& m,
                                          std::uint32_t const route_stop,
                                          std::uint32_t const slot) const {
      m.stop_bag_ref_[route_stop] = {.slot_ = slot, .size_ = size_};
      for (auto i = 0U; i != size_; ++i) {
        m.stop_bag_trips_[slot * kPrefixK + i] = trips_[i];
        m.stop_bag_parents_[slot * kPrefixK + i] = parents_[i];
        m.stop_bag_board_extras_[slot * kPrefixK + i] = board_extras_[i];
      }
    }

    std::uint32_t trips_[K];  // packed trip (device_timetable::pack_et)
    std::uint32_t parents_[K];  // breadcrumb arena index of the boarded label
    std::uint32_t board_extras_[K];  // [board stop_idx:16 | carried extras:16]
    unsigned size_;
  };

  // the section ridden into scan position p (> 0): between the stop before
  // and p's stop, as CPU raptor's section filters
  __device__ __forceinline__ static unsigned section_into(unsigned const n,
                                                          unsigned const p) {
    return kFwd ? p - 1U : n - 1U - p;
  }

  // the earliest trip of every round-(k-1) label into the bag; false on
  // overflow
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
    auto et_key = kMcInvalid;  // arrival of the last lookup
    auto et_dep_key = 0U;  // its trip's departure (0: none)
    auto labels = bag_slots(l);
    for (auto sl = 0U; sl != labels.size(); ++sl) {
      auto const raw = labels[sl];
      auto const lab = mc_label::of(raw);
      auto const key = static_cast<std::uint32_t>(lab.arr_key_);
      auto const ex = kHasExtras ? static_cast<criteria_bits_t>(lab.extras_)
                                 : criteria_bits_t{0U};
      // not of the last round, banned from boarding, or even the optimistic
      // completion is dominated
      if (raw == kMcEmptySlot || lab.round_ != k - 1U ||
          lab.breadcrumb_ == kMcDemoted || (lab.by_route_ && banned) ||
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
    if (p == 0U || bag.size_ == 0U) {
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
    for (auto i = 0U; i != K; ++i) {
      if (i < bag.size_) {
        auto const t = tt_.unpack_et<SearchDir>(r, bag.trips_[i], base_);
        any |= alight(k, l, tt_.time_at_stop(base_, r, t, stop_idx, kArrEv),
                      route_bag<K>::extras(bag.board_extras_[i]), cl,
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
  // et_task_list_ (the last stop never boards). Resets every stop bag of these
  // routes, the route scans read them all: et_run_lookups fills the tasks'
  // bags, a task without a slot is marked kOverflow.
  template <bool IsWheelchair>
  __device__ void et_collect_tasks() {
    collect_route_stop_tasks(
        tt_, route_list_.first(*route_list_count_), et_task_count_,
        [&](route_idx_t, auto const& seq, unsigned const s,
            unsigned const route_stop) {
          stop_bag_ref_[route_stop] = {};
          if (kFwd ? s + 1U == seq.size() : s == 0U) {
            return false;
          }
          auto const stp = stop{seq[s]};
          auto const l = stp.location_idx();
          return stp.can_start<SearchDir>(IsWheelchair) &&
                 prev_station_mark_[l] && lb_[l] != kUnreachable;
        },
        [&](unsigned const pos, unsigned const route_stop) {
          if (pos < et_task_list_.size()) {
            et_task_list_[pos] = route_stop;
          } else {  // no slot: the sequential scan looks this stop up itself
            stop_bag_ref_[route_stop] = {.slot_ = 0U,
                                         .size_ = stop_bag_ref::kOverflow};
          }
        });
  }

  // et phase 3: one thread per boardable stop fills its stop bag (up to
  // kPrefixK entries, an overflow if they did not fit)
  __device__ void et_run_lookups(unsigned const k) {
    auto const n_tasks = *et_task_count_;
    auto const n_slots =
        umin(n_tasks, static_cast<unsigned>(et_task_list_.size()));
    for (auto i = get_global_thread_id(); i < n_slots;
         i += get_global_stride()) {
      auto const route_stop = et_task_list_[i];
      auto const r = route_idx_t{tt_.route_of_stop_[route_stop]};
      auto const stop_idx =
          static_cast<stop_idx_t>(route_stop - tt_.route_stop_offset(r));
      auto bag = route_bag<kPrefixK>{};
      if (board(k, r, stop_idx, bag)) {
        bag.store(*this, route_stop, i);
      } else {
        stop_bag_ref_[route_stop] = {.slot_ = 0U,
                                     .size_ = stop_bag_ref::kOverflow};
      }
    }
  }

  // The route bag before position p is a pareto prefix over the stops'
  // boardings: a Kogge-Stone shuffle scan gives every lane its state.
  // board_at(p, bag) adds p's boardings (false: more than K), alight_at(p, bag)
  // alights there, killed_at(p) forbids riding into p (section filter). False
  // on a K overflow; the caller rescans (inserts are idempotent). Branches and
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
      auto overflow = p + 1U < n && !board_at(p, inclusive);
      // no boardings in this chunk: the state everywhere is the carry
      if (!__any_sync(kAllLanes, inclusive.size_ != 0U || overflow)) {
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
          overflow |= !bag_t::combine(other, inclusive);
        }
      }
      auto exclusive = inclusive.shfl_up(1U);
      if (lane == 0U || ((kills >> lane) & 1U) != 0U) {
        exclusive.size_ = 0U;
      }
      if (!carry_cut) {
        overflow |= !bag_t::combine(carry, exclusive);  // state before p
      }
      auto next_carry = inclusive.bcast(static_cast<int>(kWarpSize - 1U));
      if (kills == 0U) {
        overflow |= !bag_t::combine(carry, next_carry);
      }
      if (__any_sync(kAllLanes, overflow)) {
        return false;
      }
      if (p < n) {
        marked |= alight_at(p, exclusive);
      }
      carry = next_carry;
    }
    return true;
  }

  // fallback for routes overflowing the prefix scan; looks up again only at
  // stops that overflowed their stop bag
  template <bool IsWheelchair>
  __device__ bool scan_sequential(unsigned const k,
                                  route_idx_t const r,
                                  auto&& killed_at) {
    auto const n = static_cast<unsigned>(tt_.route_location_seq_[r].size());
    auto const route_stop_offset = tt_.route_stop_offset(r);
    auto bag = route_bag<kMcRouteBagCap>{};
    auto any = false;
    for (auto p = 0U; p != n; ++p) {
      if (p != 0U && killed_at(p)) {
        bag.size_ = 0U;
      }
      any |= alight_all<IsWheelchair>(k, r, n, p, bag);
      if (p + 1U == n) {
        break;  // the last stop never boards
      }
      auto const route_stop = route_stop_offset + (kFwd ? p : n - 1U - p);
      auto ok = true;
      if (auto const ref = stop_bag_ref_[route_stop]; ref.overflow()) {
        ok = board(k, r, static_cast<stop_idx_t>(kFwd ? p : n - 1U - p), bag);
      } else {
        for (auto i = 0U; i != ref.size_; ++i) {
          auto const j = ref.slot_ * kPrefixK + i;
          ok = ok && bag.add(stop_bag_trips_[j], stop_bag_parents_[j],
                             stop_bag_board_extras_[j]);
        }
      }
      if (!ok) {
        atomicOr(overflow_, kMcOverflowRouteBag);
      }
    }
    return any;
  }

  // A warp per marked route. Routes overflowing the prefix scans go to
  // overflow_routes_ for the Overflow instantiation: a wider scan there (its
  // registers do not slow down this one) that looks up overflowed stop bags
  // itself, then the sequential scan.
  template <bool IsWheelchair, bool Overflow>
  __device__ void loop_routes(unsigned const k) {
    auto const lane = get_global_thread_id() % kWarpSize;
    auto const n_warps = get_global_stride() / kWarpSize;
    auto marked = false;
    // the marked routes as collected by et_build_route_list(), Overflow: the
    // ones the first scan put to overflow_routes_
    auto const n_routes =
        Overflow ? *overflow_route_count_ : *route_list_count_;
    for (auto idx = get_global_thread_id() / kWarpSize; idx < n_routes;
         idx += n_warps) {
      auto const i = Overflow ? overflow_routes_[idx] : route_list_[idx];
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
      // the stop bags of et_run_lookups
      auto const board_at = [&](unsigned const p, auto& bag) {
        auto const stop_idx = static_cast<stop_idx_t>(kFwd ? p : n - 1U - p);
        auto const route_stop = route_stop_offset + stop_idx;
        if (auto const ref = stop_bag_ref_[route_stop];
            ref.overflow() || ref.size_ > bag.kCapacity) {
          return Overflow && board(k, r, stop_idx, bag);  // look it up there
        }
        bag.load(*this, route_stop);
        return true;
      };
      auto const alight_at = [&](unsigned const p, auto const& bag) {
        return alight_all<IsWheelchair>(k, r, n, p, bag);
      };
      if constexpr (Overflow) {
        if (!scan_prefix<kMcOverflowK>(n, lane, marked, board_at, alight_at,
                                       killed_at) &&
            lane == 0U) {
          marked |= scan_sequential<IsWheelchair>(k, r, killed_at);
        }
      } else if (!scan_prefix<1U>(n, lane, marked, board_at, alight_at,
                                  killed_at) &&
                 (kPrefixK == 1U ||
                  !scan_prefix<kPrefixK>(n, lane, marked, board_at, alight_at,
                                         killed_at)) &&
                 lane == 0U) {
        overflow_routes_[atomicAdd(overflow_route_count_, 1U)] = i;
      }
      __syncwarp();
    }
    if (__any_sync(kAllLanes, marked) && lane == 0U && !*any_marked_) {
      atomicOr(any_marked_, 1U);
    }
  }

  // ---- rt scan (CPU update_rt_transport) -----------------------------------

  // a warp per marked rt transport
  template <bool IsWheelchair>
  __device__ void update_rt_transports(unsigned const k) {
    auto const lane = get_global_thread_id() % kWarpSize;
    auto const n_warps = get_global_stride() / kWarpSize;
    auto marked = false;
    for (auto i = get_global_thread_id() / kWarpSize; i < rtt_.n_rt_transports_;
         i += n_warps) {
      auto const rt_t = rt_transport_idx_t{i};
      if (!rt_transport_mark_[i] ||
          (allowed_claszes_ != all_clasz_allowed() &&
           !is_allowed(allowed_claszes_, rtt_.rt_transport_clasz_[rt_t]))) {
        continue;
      }
      auto section_mask = 0U;
      if (IsWheelchair && !rtt_.filters_->wheelchair_.allows(
                              i, kWheelchairSections, section_mask)) {
        continue;
      }
      auto const n =
          static_cast<unsigned>(rtt_.rt_transport_location_seq_[rt_t].size());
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
      if (!scan_prefix<1U>(n, lane, marked, board_at, alight_at, killed_at) &&
          (kPrefixK == 1U || !scan_prefix<kPrefixK>(n, lane, marked, board_at,
                                                    alight_at, killed_at)) &&
          lane == 0U) {
        marked |= update_rt_transport<IsWheelchair>(k, rt_t, n, killed_at);
      }
      __syncwarp();
    }
    if (__any_sync(kAllLanes, marked) && lane == 0U && !*any_marked_) {
      atomicOr(any_marked_, 1U);
    }
  }

  // the round-(k-1) labels that catch the run at p (a single trip: the route
  // bag holds just the carried extras); false on overflow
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
      auto const ex = kHasExtras ? static_cast<criteria_bits_t>(lab.extras_)
                                 : criteria_bits_t{0U};
      // not of the last round, misses this run, or even the optimistic
      // completion is dominated
      if (raw == kMcEmptySlot || lab.round_ != k - 1U ||
          lab.breadcrumb_ == kMcDemoted || key > dep_key ||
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
    if (p == 0U || bag.size_ == 0U) {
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
    for (auto i = 0U; i != K; ++i) {
      if (i < bag.size_) {
        any |= alight(k, l, by_transport,
                      route_bag<K>::extras(bag.board_extras_[i]), cl,
                      {.transport_ = to_idx(rt_t),
                       .parent_ = bag.parents_[i],
                       .day_ = day_idx_t::invalid(),
                       .board_ = static_cast<stop_idx_t>(bag.board_stop(i)),
                       .alight_ = stop_idx});
      }
    }
    return any;
  }

  // fallback for runs overflowing the prefix scan
  template <bool IsWheelchair>
  __device__ bool update_rt_transport(unsigned const k,
                                      rt_transport_idx_t const rt_t,
                                      unsigned const n,
                                      auto&& killed_at) {
    auto bag = route_bag<kMcRouteBagCap>{};
    auto any = false;
    for (auto p = 0U; p != n; ++p) {
      if (p != 0U && killed_at(p)) {
        bag.size_ = 0U;
      }
      any |= rt_alight_all<IsWheelchair>(k, rt_t, n, p, bag);
      if (!rt_board<IsWheelchair>(k, rt_t, n, p, bag)) {
        atomicOr(overflow_, kMcOverflowRouteBag);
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
                               criteria_bits_t const te_extras,
                               std::uint32_t const te_breadcrumb) {
    auto const end_arr = clamp(te_arr + dir(static_cast<int>(dur)));
    auto const end_key = to_key(end_arr);
    if (end_key >= to_key(worst_at_dest_)) {
      return;  // window bound
    }
    auto const end_extras = Criteria::after_walk(te_extras, walk);
    auto const breadcrumb = walk_breadcrumb(te_breadcrumb, end_arr);
    if (bag_insert(kIntermodalTarget, end_key, end_extras, k, false,
                   &breadcrumb)) {
      touched_.mark(kIntermodalTarget);
      dest_bag_add(k, end_key, end_extras);
    }
  }

  // td durations (incl. waiting) verbatim, static ones adjusted
  __device__ void relax_fp(unsigned const k,
                           location_idx_t const source,
                           location_idx_t const target,
                           int const dur,
                           std::uint32_t const walk,
                           delta_t const te_arr,
                           criteria_bits_t const te_extras,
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
    auto const fp_extras = Criteria::after_walk(te_extras, walk);
    if (dest_dominates(k, fp_key + target_lb, fp_extras) ||
        bound_prunes(k, target, fp_arr, transfer_buffer(target)) ||
        !guide_feasible(target, k, fp_arr, fp_extras)) {
      return;
    }
    auto const breadcrumb = walk_breadcrumb(te_breadcrumb, fp_arr);
    if (!bag_insert(target, fp_key, fp_extras, k, false, &breadcrumb)) {
      return;
    }
    touched_.mark(target);
    station_mark_.mark(target);
    if (is_dest_[target]) {
      dest_bag_add(k, fp_key, fp_extras);
    }
  }

  // index of l in the sorted td egress list (kMcInvalid = none)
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
    return (lo < td_dest_locs_.size() && td_dest_locs_[lo] == l) ? lo
                                                                 : kMcInvalid;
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
    auto const td_grp = is_intermodal_dest() ? td_dest_group_of(l) : kMcInvalid;
    if (n_fps == 0U && !egress_ok && td_grp == kMcInvalid && !use_td_fps) {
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
      if (raw == kMcEmptySlot || lab.round_ != k || !lab.by_route_ ||
          lab.breadcrumb_ == kMcDemoted) {
        continue;
      }
      // without the transfer buffer
      auto const te_arr = clamp(from_key(lab.arr_key_) - buf);
      auto const te_extras = kHasExtras
                                 ? static_cast<criteria_bits_t>(lab.extras_)
                                 : criteria_bits_t{0U};
      auto const te_breadcrumb = static_cast<std::uint32_t>(lab.breadcrumb_);
      if (first == 0U) {
        if (egress_ok) {
          relax_egress(k, dist_to_end_[l], dist_to_end_[l], te_arr, te_extras,
                       te_breadcrumb);
        }
        if (td_grp != kMcInvalid) {
          auto const offsets = td_dest_[td_dest_group_idx_t{td_grp}];
          auto const rr = d_get_td_duration<SearchDir>(
              offsets, 0U, static_cast<std::uint32_t>(offsets.size()),
              tt_.to_unix(base_, te_arr));
          if (rr.valid_) {
            relax_egress(
                k, static_cast<std::uint32_t>(rr.duration_.count()),
                static_cast<std::uint32_t>(offsets[rr.idx_].duration_.count()),
                te_arr, te_extras, te_breadcrumb);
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
                         te_extras, te_breadcrumb);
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
        relax_fp(k, l, target, dur, walk(l, target, dur), te_arr, te_extras,
                 te_breadcrumb);
      }
    }
  }

  // one warp per stop mark word: a lane per stop, hubs by the whole warp
  __device__ void update_footpaths(unsigned const k) {
    constexpr auto const kWarpFpThreshold = 4U;
    auto const lane = get_global_thread_id() % kWarpSize;
    auto const n_warps = get_global_stride() / kWarpSize;
    auto const n_words =
        static_cast<unsigned>(prev_station_mark_.blocks_.size());
    for (auto w = get_global_thread_id() / kWarpSize; w < n_words;
         w += n_warps) {
      auto const bits = prev_station_mark_.blocks_[w];
      if (bits == 0U) {  // uniform: nothing writes prev_station_mark_ here
        continue;
      }
      // the scan's stops stay marked for the next round (CPU: no swap before
      // the footpaths; raptor_impl re-marks them by the same-stop transfer)
      if (lane == 0U) {
        atomicOr(&station_mark_.blocks_[w], bits);
      }
      auto const l = location_idx_t{w * kWarpSize + lane};
      auto const mine = ((bits >> lane) & 1U) != 0U;
      auto const hub = mine && !has_td_fps(l, kFwd) && has_static_fps(l) &&
                       static_fps(l).size() > kWarpFpThreshold;
      if (mine && !hub) {
        relax_stop(k, l, 0U, 1U);
      }
      for_each_set_bit(__ballot_sync(kAllLanes, hub), [&](unsigned const b) {
        relax_stop(k, location_idx_t{w * kWarpSize + b}, lane, kWarpSize);
      });
    }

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
        if (raw == kMcEmptySlot || lab.round_ != k || !lab.by_route_ ||
            lab.breadcrumb_ == kMcDemoted) {
          continue;
        }
        relax_fp(k, src, dst, dur, walk(src, dst, dur),
                 clamp(from_key(lab.arr_key_) - buf),
                 kHasExtras ? static_cast<criteria_bits_t>(lab.extras_)
                            : criteria_bits_t{0U},
                 static_cast<std::uint32_t>(lab.breadcrumb_));
      }
    }
  }

  // ---- guided searches (mc_guide_entry) ----------------------------------

  // see routing::guide_feasible(); no targets = not guided
  __device__ bool guide_feasible(location_idx_t const l,
                                 unsigned const k,
                                 delta_t const t,
                                 criteria_bits_t const criteria) const {
    return guide_targets_.empty() ||
           routing::guide_feasible<SearchDir, Criteria>(
               cuda::std::span<mc_guide_entry const>{
                   guide_.labels_ + guide_.begin_[to_idx(l)],
                   guide_.n_[to_idx(l)]},
               guide_targets_, k, t, criteria,
               adjusted_transfer_time(transfer_time_settings_,
                                      transfer_time(l)));
  }

  // copies the bags of the touched stops (after this search ran); guide_.n_
  // and guide_.count_ start at 0
  __device__ void take_guide() {
    for_each_touched(false, [&](location_idx_t const l) {
      auto bag = bag_slots(l);
      auto n = 0U;
      for (auto i = 0U; i != bag.size(); ++i) {
        auto* const s = bag.slot(i);
        n += (s != nullptr && *s != kMcEmptySlot) ? 1U : 0U;
      }
      if (n == 0U) {
        return;
      }
      auto const from = atomicAdd(guide_.count_, n);
      if (from + n > guide_.cap_) {
        atomicOr(guide_.overflow_, 1U);
        return;
      }
      auto w = from;
      for (auto i = 0U; i != bag.size(); ++i) {
        auto* const s = bag.slot(i);
        if (s != nullptr && *s != kMcEmptySlot) {
          auto const v = mc_label::of(*s);
          guide_.labels_[w++] = {
              .t_ = from_key(static_cast<std::uint32_t>(v.arr_key_)),
              .round_ = static_cast<std::uint8_t>(v.round_),
              .criteria_ = static_cast<std::uint16_t>(v.extras_)};
        }
      }
      guide_.begin_[to_idx(l)] = from;
      guide_.n_[to_idx(l)] = n;
    });
  }

  // f(l) for every touched stop; `clear` resets the touched bits
  template <typename Fn>
  __device__ void for_each_touched(bool const clear, Fn&& f) {
    for (auto w = get_global_thread_id(); w < touched_.blocks_.size();
         w += get_global_stride()) {
      auto const word = touched_.blocks_[w];
      if (word == 0U) {
        continue;
      }
      for_each_set_bit(
          word, [&](unsigned const b) { f(location_idx_t{w * 32U + b}); });
      if (clear) {
        touched_.blocks_[w] = 0U;
      }
    }
  }

  // next start time: the bags stay, their labels only prune; new arena
  __device__ void demote_bags() {
    if (get_global_thread_id() == 0U) {
      *n_breadcrumbs_ = 0U;
    }
    for_each_touched(false, [&](location_idx_t const l) {
      auto bag = bag_slots(l);
      for (auto i = 0U; i != bag.size(); ++i) {
        auto* const s = bag.slot(i);
        if (s != nullptr && *s != kMcEmptySlot) {
          auto lab = mc_label::of(*s);
          lab.breadcrumb_ = kMcDemoted;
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
    for_each_touched(true, [&](location_idx_t const l) {
      auto* const slots =
          &bags_[static_cast<std::size_t>(to_idx(l)) * kMcBagCap];
      for (auto s = 0U; s != umin(bag_n_slots_[l], kMcBagCap); ++s) {
        slots[s] = kMcEmptySlot;
      }
      // free the chain: blocks back to empty slots, linking to kMcInvalid
      for (auto blk = bag_chain_head_[l]; blk != kMcInvalid;) {
        auto* const p = &bag_pool_[static_cast<std::size_t>(blk) * kMcBagBlock];
        for (auto s = 0U; s != kMcBagBlock; ++s) {
          p[s] = kMcEmptySlot;
        }
        auto const next = bag_chain_next_[blk];
        bag_chain_next_[blk] = kMcInvalid;
        blk = next;
      }
      bag_chain_head_[l] = kMcInvalid;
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
    out->extras_ = static_cast<std::uint16_t>(kHasExtras ? lab.extras_ : 0U);
    auto n = 0U;
    for (auto li = static_cast<std::uint32_t>(lab.breadcrumb_);
         li != kMcNoBreadcrumb; li = breadcrumbs_[li].parent_) {
      if (n == kMcMaxRides) {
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

  cuda::std::span<mc_seed const> starts_;
  // --- BM-RAPTOR (see bmrap_bounds.h) ---
  cuda::std::span<delta_t const> bounds_{};
  std::uint32_t bounds_n_locations_{0U};
  std::uint8_t bounds_budget_{0U};
  bool bounds_staggered_{false};  // see bmrap_bounds::staggered_
  unsigned cur_budget_{0U};  // this start time's trip budget

  device_bitvec<std::uint64_t const> is_dest_;
  d_vecmap_view<location_idx_t, std::uint16_t> dist_to_end_;
  // td egress offsets (q.td_dest_), sparse groups; empty = none
  cuda::std::span<location_idx_t const> td_dest_locs_;
  d_vecvec_view<td_dest_offsets_t> td_dest_;
  // lower bounds to the destination (pruning only; projection = key + lb)
  d_vecmap_view<location_idx_t, std::uint16_t> lb_;

  cuda::std::span<mc_label_t> bags_;  // n_locations x kMcBagCap inline slots
  cuda::std::span<mc_label_t> bag_pool_;  // chained blocks of kMcBagBlock
  // per location: its chain's first block; per block: the next (kMcInvalid:
  // none / end, free)
  d_mutable_vecmap_view<location_idx_t, std::uint32_t> bag_chain_head_;
  cuda::std::span<std::uint32_t> bag_chain_next_;
  std::uint32_t* bag_pool_count_;  // bump allocator
  // per bag: used-slot bound (under the bag lock), spinlock
  d_mutable_vecmap_view<location_idx_t, std::uint8_t> bag_n_slots_;
  d_mutable_vecmap_view<location_idx_t, std::uint32_t> bag_locks_;
  cuda::std::span<mc_label_t> dest_bag_;  // kMcDestCap
  std::uint32_t* dest_lock_;
  // per round: min key / min key + extras of the dest frontier (racy reads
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
  // routes overflowing the prefix scans this round (loop_routes)
  cuda::std::span<std::uint32_t> overflow_routes_;
  std::uint32_t* overflow_route_count_;
  cuda::std::span<std::uint32_t> et_task_list_;
  std::uint32_t* et_task_count_;

  // per route stop (route_of_stop_ order) its stop bag's slot and size, per
  // et task slot kMcPrefixK route-bag entries (et_run_lookups -> loop_routes)
  cuda::std::span<stop_bag_ref> stop_bag_ref_;
  cuda::std::span<std::uint32_t> stop_bag_trips_;
  cuda::std::span<std::uint32_t> stop_bag_parents_;
  cuda::std::span<std::uint32_t> stop_bag_board_extras_;

  // guided searches: the copy read (or, in take_guide(), written) and this
  // search's targets (empty = not guided)
  mc_guide_copy guide_;
  cuda::std::span<mc_guide_target const> guide_targets_{};
};

}  // namespace nigiri::routing::gpu
