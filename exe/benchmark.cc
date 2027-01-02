#include <cmath>
#include <cstdio>
#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <regex>
#include <span>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>

#include "boost/program_options.hpp"

#include "date/date.h"

#include "glaze/glaze.hpp"
#include "glaze/yaml.hpp"

#include "cista/reflection/comparable.h"

#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"
#include "utl/parallel_for.h"
#include "utl/read_file.h"
#include "utl/timing.h"
#include "utl/to_vec.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/logging.h"
#include "nigiri/qa/qa.h"
#include "nigiri/query_generator/generator.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/result_checks.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_transfer_rules.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/cuda_check.cuh"
#endif

#ifndef _WIN32
#include <sys/resource.h>
#endif

using namespace nigiri;
using namespace nigiri::routing;

// "lat_min,lon_min,lat_max,lon_max" or "europe"
std::optional<geo::box> parse_bbox(std::string const& str) {
  if (str == "europe") {
    return geo::box{geo::latlng{36.0, -11.0}, geo::latlng{72.0, 32.0}};
  }
  auto a = geo::latlng{}, b = geo::latlng{};
  auto n = 0;
  return std::sscanf(str.c_str(), "%lf,%lf,%lf,%lf%n", &a.lat_, &a.lng_,
                     &b.lat_, &b.lng_, &n) == 4 &&
                 n == static_cast<int>(str.size())
             ? std::optional{geo::box{a, b}}
             : std::nullopt;
}

// "(lat, lon)"
std::optional<geo::latlng> parse_coord(std::string const& str) {
  auto c = geo::latlng{};
  auto n = 0;
  return std::sscanf(str.c_str(), "(%lf, %lf)%n", &c.lat_, &c.lng_, &n) == 2 &&
                 n == static_cast<int>(str.size())
             ? std::optional{c}
             : std::nullopt;
}

enum class engine : std::uint8_t { kCpu, kGpu };

#if defined(NIGIRI_CUDA)
constexpr auto const kEngines = std::array{engine::kCpu, engine::kGpu};
#else
constexpr auto const kEngines = std::array{engine::kCpu};
#endif

std::string_view format_as(engine const e) {
  return e == engine::kCpu ? "cpu" : "gpu";
}

enum class driver : std::uint8_t { kRange, kPong, kBmrap };

constexpr auto const kDriverNames =
    std::array<std::string_view, 3U>{"range", "pong", "bmrap"};

std::string_view format_as(driver const d) {
  return kDriverNames[static_cast<std::size_t>(d)];
}

struct algo {
  static algo parse(std::string_view const s) {
    static auto const re = std::regex{
        R"((range|pong|bmrap):(bc|mc)(\+nt)?(\+am)?(\+ms)?(?:@(cpu|gpu))?)"};
    auto m = std::cmatch{};
    if (!std::regex_match(s.data(), s.data() + s.size(), m, re)) {
      return {};
    }
    auto const d = static_cast<driver>(
        std::ranges::find(kDriverNames, m.str(1)) - begin(kDriverNames));
    auto const mc = m.str(2) == "mc";
    if ((d == driver::kPong && mc) || (d == driver::kBmrap && !mc)) {
      return {};
    }
    return {d,
            mc ? std::optional{routing::mc_crits{m[3].matched, m[4].matched,
                                                 m[5].matched}}
               : std::nullopt,
            m[6].matched
                ? std::optional{m.str(6) == "cpu" ? engine::kCpu : engine::kGpu}
                : std::nullopt};
  }

  routing::mc_crits crits() const { return mc_.value_or(routing::mc_crits{}); }

  bool is_restricted() const {
    return driver_ == driver::kBmrap && crits() != routing::mc_crits{};
  }

  bool runs_on(engine const e) const {
    return !engine_.has_value() || *engine_ == e;
  }

  friend std::string format_as(algo const& a) {
    auto const c = a.crits();
    return fmt::format(
        "{}:{}{}{}{}{}", a.driver_, a.mc_.has_value() ? "mc" : "bc",
        c.non_transit_ ? "+nt" : "", c.avoided_modes_ ? "+am" : "",
        c.mode_switches_ ? "+ms" : "",
        a.engine_.has_value() ? fmt::format("@{}", *a.engine_) : "");
  }

  driver driver_{driver::kRange};
  std::optional<routing::mc_crits> mc_{};
  std::optional<engine> engine_{};
};

struct location_modes {
  static location_modes parse(std::string_view const s) {
    auto const match = [&](std::size_t const i) {
      return i < s.size() && s[i] == 'c' ? location_match_mode::kIntermodal
                                         : location_match_mode::kEquivalent;
    };
    return {match(0U), match(2U)};
  }

  friend std::string format_as(location_modes const& m) {
    auto const c = [](location_match_mode const x) {
      return x == location_match_mode::kIntermodal ? 'c' : 's';
    };
    return fmt::format("{}2{}", c(m.start_), c(m.dest_));
  }

  location_match_mode start_{location_match_mode::kEquivalent};
  location_match_mode dest_{location_match_mode::kEquivalent};
};

struct search_dir {
  static search_dir parse(std::string_view const s) {
    return {s.starts_with("bwd") ? direction::kBackward : direction::kForward,
            s.ends_with("-opp")};
  }

  friend std::string format_as(search_dir const& d) {
    return fmt::format("{}{}", d.dir_ == direction::kForward ? "fwd" : "bwd",
                       d.opposed_ ? "-opp" : "");
  }

  direction dir_{direction::kForward};
  bool opposed_{false};
};

template <typename T>
  requires requires(std::string_view const s) { T::parse(s); }
std::istream& operator>>(std::istream& in, T& x) {
  auto s = std::string{};
  in >> s;
  x = T::parse(s);
  if (fmt::to_string(x) != s) {
    in.setstate(std::ios::failbit);
  }
  return in;
}

using queries_t = std::vector<nigiri::query_generation::start_dest_query>;

queries_t generate_queries(std::uint32_t const n_queries,
                           nigiri::timetable const& tt,
                           query_generation::generator_settings const& gs,
                           std::int64_t const seed) {
  auto qg = seed > -1
                ? query_generation::generator{tt, gs,
                                              static_cast<std::uint32_t>(seed)}
                : query_generation::generator{tt, gs};
  auto queries = queries_t{};
  queries.reserve(n_queries);
  for (auto i = 0U; i != n_queries; ++i) {
    auto const sdq = qg.random_query();
    if (sdq.has_value()) {
      queries.emplace_back(sdq.value());
    }
  }
  return queries;
}

struct backward_key {
  CISTA_FRIEND_COMPARABLE(backward_key)

  routing::mc_crits crits_;
  routing::start_time_t start_time_;
  duration_t max_travel_time_;
  std::uint8_t max_transfers_;
};

using backward_cache =
    std::vector<std::map<backward_key, pareto_set<routing::journey>>>;

struct result_set {
  bool failed(std::size_t const i) const { return !latencies_[i].has_value(); }

  result_view at(std::size_t const i) const {
    return {res_[i], last_ontrip_[i], anchors_[i], intervals_[i], label_};
  }

  std::uint64_t n_failed() const {
    return static_cast<std::uint64_t>(
        std::ranges::count(latencies_, std::optional<double>{}));
  }

  std::string label_;
  algo algo_{};
  std::vector<pareto_set<routing::journey>> res_{};
  std::vector<pareto_set<routing::journey>> last_ontrip_{};
  std::vector<std::vector<routing::triple>> anchors_{};
  std::vector<interval<unixtime_t>> intervals_{};
  std::vector<std::optional<double>> latencies_{};
};

struct rt_dump_config {
  struct feed {
    std::string url_;
    std::string protocol_{"gtfsrt"};
  };
  struct dataset {
    std::string path_;
    std::vector<feed> rt_;
  };
  struct timetable {
    std::map<std::string, dataset> datasets_;
  };
  timetable timetable_;
};

template <>
struct glz::meta<rt_dump_config::feed> {
  using T = rt_dump_config::feed;
  static constexpr auto value =
      object("url", &T::url_, "protocol", &T::protocol_);
};

template <>
struct glz::meta<rt_dump_config::dataset> {
  using T = rt_dump_config::dataset;
  static constexpr auto value = object("path", &T::path_, "rt", &T::rt_);
};

template <>
struct glz::meta<rt_dump_config::timetable> {
  using T = rt_dump_config::timetable;
  static constexpr auto value = object("datasets", &T::datasets_);
};

template <>
struct glz::meta<rt_dump_config> {
  using T = rt_dump_config;
  static constexpr auto value = object("timetable", &T::timetable_);
};

rt_timetable load_rt_dump(timetable const& tt,
                          std::filesystem::path const& dump,
                          std::filesystem::path const& config,
                          unixtime_t const now) {
  auto src_of = hash_map<std::string, source_idx_t>{};
  auto seen = std::vector<bool>(tt.n_sources());
  for (auto i = 0U; i != tt.n_trips(); ++i) {
    auto const t = trip_idx_t{i};
    auto const src = tt.trip_id_src_[t];
    if (seen[to_idx(src)]) {
      continue;
    }
    seen[to_idx(src)] = true;
    src_of.emplace(
        std::filesystem::path{
            std::string{
                tt.source_file_names_[tt.trip_debug_[t].source_file_idx_]
                    .view()}}
            .parent_path()
            .filename()
            .generic_string(),
        src);
  }

  auto const yaml = utl::read_file(config.generic_string().c_str());
  utl::verify(yaml.has_value(), "could not read {}", config.generic_string());
  auto c = rt_dump_config{};
  auto const ec =
      glz::read<glz::yaml::yaml_opts{.error_on_unknown_keys = false}>(c, *yaml);
  utl::verify(!ec, "config: {}", glz::format_error(ec, *yaml));

  utl::verify(tt.external_interval().contains(now),
              "--rt_now {} outside the timetable {}", now,
              tt.external_interval());
  auto rtt = rt::create_rt_timetable(tt, date::floor<date::days>(now));
  auto n_feeds = 0U;
  for (auto const& [tag, d] : c.timetable_.datasets_) {
    auto const src =
        src_of.find(std::filesystem::path{d.path_}.filename().generic_string());
    for (auto const& ep : d.rt_) {
      if (src == end(src_of) || ep.protocol_ != "gtfsrt") {
        continue;
      }
      auto url = ep.url_;
      std::ranges::replace_if(
          url,
          [](char const c) {
            return !(('0' <= c && c <= '9') || ('a' <= c && c <= 'z') ||
                     ('A' <= c && c <= 'Z'));
          },
          '_');
      auto const name = fmt::format("{}-{}", tag, url);
      auto const body = utl::read_file((dump / name).generic_string().c_str());
      if (body.has_value()) {
        std::cout << "rt dump " << name << ":\n"
                  << rt::gtfsrt_update_buf(tt, rtt, src->second, tag, *body)
                  << "\n";
        ++n_feeds;
      }
    }
  }

  rt::resolve_conflicts(tt, rtt);
  rtt.update_lbs(tt);

  std::cout << fmt::format("rt dump: {} feeds, now {}, {} rt transports\n",
                           n_feeds, now, rtt.n_rt_transports());
  return rtt;
}

// one worker thread per state, pulling queries from a shared counter
template <typename WorkerState>
std::int64_t run_load(std::size_t const n_queries,
                      std::vector<WorkerState*> const& states,
                      auto&& run_one) {
  auto next = std::atomic<std::size_t>{0};
  UTL_START_TIMING(total);
  auto workers = std::vector<std::thread>{};
  for (auto* ws : states) {
    workers.emplace_back([&, ws]() {
      for (auto i = next.fetch_add(1); i < n_queries; i = next.fetch_add(1)) {
        try {
          run_one(*ws, i);
        } catch (std::exception const& e) {
          std::cerr << "q#" << i << " FAILED: " << e.what() << std::endl;
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  return UTL_GET_TIMING_MS(total);
}

void print_profile(std::string const& tag,
                   std::vector<std::optional<double>> const& latencies,
                   std::int64_t const ms) {
  auto l = std::vector<double>{};
  for (auto const& x : latencies) {
    if (x.has_value()) {
      l.push_back(*x);
    }
  }
  utl::sort(l);
  auto const qps = static_cast<double>(l.size()) * 1000.0 /
                   static_cast<double>(std::max<std::int64_t>(ms, 1));
  auto const q = [&](double const p) {  // quantile as nearest rank
    return l.empty() ? 0.0
                     : l[static_cast<std::size_t>(
                             std::max(std::ceil(p * l.size()), 1.0)) -
                         1U];
  };
  auto const avg =
      l.empty() ? 0.0 : std::accumulate(begin(l), end(l), 0.0) / l.size();
  fmt::print(
      "| {:<46} | {:>6.1f} | {:>6.0f} | {:>6.0f} | {:>6.0f} | "
      "{:>6.0f} | {:>6.0f} |\n",
      tag, qps, avg, q(0.50), q(0.90), q(0.99), l.empty() ? 0.0 : l.back());
}

void dump_stats(
    std::ofstream& stats_out,
    std::string const& tag,
    queries_t const& queries,
    result_set const& out,
    std::vector<std::map<std::string, std::uint64_t>> const& stats) {
  if (!stats_out.is_open()) {
    return;
  }

  auto const minutes = [](unixtime_t const t) {
    return t.time_since_epoch().count();
  };

  for (auto i = 0U; i != queries.size(); ++i) {
    auto const window = utl::visit(
        queries[i].q_.start_time_,
        [](interval<unixtime_t> const x) { return x; },
        [](unixtime_t const t) { return interval<unixtime_t>{t, t}; });
    auto line = fmt::format(
        R"({{"cell":"{}","i":{},"ms":{},"n":{},"q":[{},{}],"itv":[{},{}])", tag,
        i,
        out.latencies_[i].has_value()
            ? fmt::format("{:.1f}", *out.latencies_[i])
            : "null",
        out.res_[i].size(), minutes(window.from_), minutes(window.to_),
        minutes(out.intervals_[i].from_), minutes(out.intervals_[i].to_));
    for (auto const& [k, v] : stats[i]) {
      line += fmt::format(R"(,"{}":{})", k, v);
    }
    stats_out << line << "}\n";
  }

  stats_out.flush();
}

template <typename AlgoState>
struct worker_state {
  explicit worker_state(std::unique_ptr<AlgoState> rs) : rs_{std::move(rs)} {}

  search_state ss_;
  std::unique_ptr<AlgoState> rs_;
};

template <typename WorkerState, typename Search, typename MakeState>
result_set run_cell(queries_t const& queries,
                    result_set out,
                    std::ofstream& stats_out,
                    std::vector<unsigned> const& n_parallel,
                    direction const dir,
                    Search&& search,
                    MakeState const& make_state) {
  out.res_.resize(queries.size());
  out.last_ontrip_.resize(queries.size());
  out.anchors_.resize(queries.size());
  out.intervals_.resize(queries.size());

  auto const states = utl::to_vec(
      std::views::iota(0U, std::ranges::max(n_parallel)),
      [&](unsigned) { return std::make_unique<WorkerState>(make_state()); });

  out.latencies_.assign(queries.size(), 0.0);
  for (auto const n : n_parallel) {
    auto const pool = utl::to_vec(std::span{states}.first(n),
                                  [](auto const& s) { return s.get(); });
    auto stats =
        std::vector<std::map<std::string, std::uint64_t>>(queries.size());
    auto const tag = out.label_ + "-" + std::to_string(n);
    auto const ms = run_load(
        queries.size(), pool, [&](WorkerState& w, std::size_t const i) {
          if (!std::exchange(out.latencies_[i], std::nullopt).has_value()) {
            return;
          }
          UTL_START_TIMING(query);
          auto const r = search(w, queries[i].q_);
          out.res_[i] = *r.journeys_;
          out.intervals_[i] = r.interval_;
          out.anchors_[i] = r.anchors_;
          stats[i] = r.algo_stats_;
          stats[i].merge(r.search_stats_.to_map());
          out.latencies_[i] =
              static_cast<double>(UTL_GET_TIMING_US(query)) / 1000.0;
        });
    print_profile(tag, out.latencies_, ms);
    dump_stats(stats_out, tag, queries, out, stats);
  }

  run_load(
      queries.size(),
      utl::to_vec(states, [](auto const& s) { return s.get(); }),
      [&](WorkerState& w, std::size_t const i) {
        if (auto const l = std::exchange(out.latencies_[i], std::nullopt)) {
          out.last_ontrip_[i] = routing::last_ontrip(
              queries[i].q_, out.intervals_[i], dir,
              [&](routing::query const& q) { return *search(w, q).journeys_; });
          out.latencies_[i] = l;
        }
      });

  return out;
}

struct check_summary {
  static std::string_view verdict(std::uint64_t const n) {
    return n == 0U ? "PASS" : "FAIL";
  }

  void push(std::string line, std::uint64_t const n) {
    lines_.push_back(std::move(line));
    total_ += n;
  }

  void cell(result_set const& c,
            std::string_view const what,
            std::uint64_t const n) {
    push(fmt::format("{:<24} {}={:<4} {}", c.label_, what, n, verdict(n)), n);
  }

  void pair(result_set const& x,
            result_set const& y,
            std::size_t const n_queries,
            routing::check_result const& r) {
    push(fmt::format("{:<24} vs {:<24} n={:<6} problems={:<4} {} ({} "
                     "journeys compared)",
                     x.label_, y.label_, n_queries, r.problems_.size(),
                     verdict(r.problems_.size()), r.compared_),
         r.problems_.size());
  }

  std::vector<std::string> lines_;
  std::uint64_t total_{0U};
};

struct context {
  engine check_engine() const {
#if defined(NIGIRI_CUDA)
    return gpu_tts_.empty() ? engine::kCpu : engine::kGpu;
#else
    return engine::kCpu;
#endif
  }

  timetable const& tt_;
  rt_timetable const* rtt_;
  std::vector<unsigned> const& threads_;
  std::vector<unsigned> const& gpu_states_;
  std::ofstream& stats_out_;
  bool backward_check_;
  bool ontrip_check_;
  bool paging_validation_;
#if defined(NIGIRI_CUDA)
  std::vector<std::unique_ptr<routing::gpu::gpu_timetable>> const& gpu_tts_;
#endif
};

template <typename Fn>
auto with_state(context const& ctx,
                [[maybe_unused]] engine const e,
                [[maybe_unused]] bool const mc,
                Fn&& fn) {
#if defined(NIGIRI_CUDA)
  if (e == engine::kGpu) {
    auto const n_devices = static_cast<unsigned>(ctx.gpu_tts_.size());
    auto next = std::atomic<unsigned>{0U};
    return fn.template operator()<routing::gpu::gpu_raptor_state>(
        utl::to_vec(ctx.gpu_states_,
                    [&](unsigned const n) { return n * n_devices; }),
        [&] {
          auto const& gtt = *ctx.gpu_tts_[next++ % n_devices];
          return std::make_unique<routing::gpu::gpu_raptor_state>(gtt, mc);
        });
  }
#endif
  return fn.template operator()<routing::raptor_state>(
      ctx.threads_, [] { return std::make_unique<routing::raptor_state>(); });
}

result_set run_algo(context const& ctx,
                    algo const& a,
                    engine const e,
                    queries_t const& qs,
                    direction const dir,
                    std::string label) {
  auto const is_pong = [&](routing::query const& q) {
    return a.driver_ == driver::kPong && !q.is_ontrip() && q.is_aligned(dir);
  };
  auto const out =
      result_set{.label_ = std::move(label),
                 .algo_ = {a.driver_ == driver::kPong && !is_pong(qs.front().q_)
                               ? driver::kRange
                               : a.driver_,
                           a.mc_}};
  return with_state(
      ctx, e, a.mc_.has_value(),
      [&]<typename State>(std::vector<unsigned> const& n_parallel,
                          auto const& make_state) {
        return run_cell<worker_state<State>>(
            qs, out, ctx.stats_out_, n_parallel, dir,
            [&](worker_state<State>& w,
                routing::query q) -> routing::routing_result {
              if (!a.mc_.has_value()) {
                return is_pong(q)
                           ? routing::pong_search(ctx.tt_, ctx.rtt_, w.ss_,
                                                  *w.rs_, std::move(q), dir)
                           : routing::raptor_search(ctx.tt_, ctx.rtt_, w.ss_,
                                                    *w.rs_, std::move(q), dir);
              }
              return routing::with_mc_criteria(
                  a.crits(), [&]<typename Criteria>(Criteria) {
                    return a.driver_ == driver::kBmrap
                               ? routing::bmrap_search<Criteria>(
                                     ctx.tt_, ctx.rtt_, w.ss_, *w.rs_,
                                     std::move(q), dir)
                               : routing::raptor_search<Criteria>(
                                     ctx.tt_, ctx.rtt_, w.ss_, *w.rs_,
                                     std::move(q), dir);
                  });
            },
            make_state);
      });
}

routing::check_result check_each(context const& ctx,
                                 result_set const& a,
                                 result_set const& b,
                                 queries_t const& qs,
                                 direction const dir,
                                 auto&& check) {
  auto r = routing::check_result{};
  for (auto i = std::size_t{0U}; i != qs.size(); ++i) {
    if (a.failed(i) || b.failed(i)) {
      continue;
    }
    auto const x =
        check(query_context{ctx.tt_, qs[i].q_, dir}, a.at(i), b.at(i));
    if (!x.problems_.empty()) {
      fmt::println("query #{} {} itv={} vs {} itv={}: {} problems", i, a.label_,
                   a.intervals_[i], b.label_, b.intervals_[i],
                   x.problems_.size());
      for (auto const& p : x.problems_) {
        fmt::println("  === PROBLEM: {} ===", p);
      }
    }
    r += x;
  }
  return r;
}

routing::check_result check_exact(query_context const& qc,
                                  result_view const a,
                                  result_view const b) {
  auto r = check_same_journeys(qc, a, b, false);
  r += check_same_interval(a, b);
  return r;
}

void check_valid(context const& ctx,
                 result_set const& c,
                 queries_t const& qs,
                 direction const dir,
                 check_summary& summary) {
  summary.cell(c, "results: invalid",
               check_each(ctx, c, c, qs, dir,
                          [&](query_context const& qc, result_view const x,
                              result_view) {
                            return routing::check_valid(qc.tt_, ctx.rtt_, qc.q_,
                                                        x, c.algo_.crits());
                          })
                   .problems_.size());
  summary.cell(c, "queries: failed", c.n_failed());
}

void check_paging(context const& ctx,
                  algo const& a,
                  engine const e,
                  result_set const& cell,
                  queries_t const& qs,
                  direction const dir,
                  check_summary& summary) {
  auto repeat_qs = qs;
  for (auto i = 0U; i != qs.size(); ++i) {
    repeat_qs[i].q_ = routing::repeat_query(
        qs[i].q_,
        cell.failed(i) ? std::get<interval<unixtime_t>>(qs[i].q_.start_time_)
                       : cell.intervals_[i],
        dir);
  }
  auto const repeat =
      run_algo(ctx, a, e, repeat_qs, dir, cell.label_ + "-repeat");
  check_valid(ctx, repeat, repeat_qs, dir, summary);
  summary.pair(cell, repeat, qs.size(),
               check_each(ctx, cell, repeat, qs, dir, check_exact));
}

void check_searches(context const& ctx,
                    result_set const& c,
                    queries_t const& qs,
                    direction const dir,
                    backward_cache& bwd_cache,
                    check_summary& summary) {
  auto const ontrip = ctx.ontrip_check_ && c.algo_.driver_ == driver::kRange;
  if (!ctx.backward_check_ && !ontrip) {
    return;
  }

  auto missing = std::atomic<std::uint64_t>{0U};
  auto ontrip_problems = std::atomic<std::uint64_t>{0U};

  auto const report = [&](std::size_t const i, routing::check_result const& x,
                          std::atomic<std::uint64_t>& n) {
    for (auto const& p : x.problems_) {
      fmt::println("query #{} {}", i, p);
    }
    n += x.problems_.size();
  };

  with_state(
      ctx, ctx.check_engine(), true,
      [&]<typename State>(std::vector<unsigned> const& n_parallel,
                          auto const& make_state) {
        using worker = std::optional<worker_state<State>>;
        utl::parallel_for_run_threadlocal<worker>(
            c.res_.size(),
            [&](worker& w, std::size_t const i) {
              if (!w.has_value()) {
                w.emplace(make_state());
              }

              auto const search = [&](routing::query const& sq,
                                      direction const d) {
                return routing::with_mc_criteria(
                    c.algo_.crits(), [&]<typename Criteria>(Criteria) {
                      return *routing::raptor_search<Criteria>(
                                  ctx.tt_, ctx.rtt_, w->ss_, *w->rs_, sq, d)
                                  .journeys_;
                    });
              };
              if (ctx.backward_check_) {
                report(i,
                       check_backward(
                           ctx.tt_, ctx.rtt_, qs[i].q_, c.at(i),
                           [&](routing::query const& bq) {
                             return utl::get_or_create(
                                 bwd_cache[i],
                                 backward_key{c.algo_.crits(), bq.start_time_,
                                              bq.max_travel_time_,
                                              bq.max_transfers_},
                                 [&] { return search(bq, flip(dir)); });
                           }),
                       missing);
              }
              if (ontrip) {
                report(i,
                       check_ontrip(
                           {ctx.tt_, qs[i].q_, dir}, c.at(i),
                           [&](routing::query const& rq) {
                             return search(rq, dir);
                           },
                           c.algo_.crits()),
                       ontrip_problems);
              }
            },
            utl::noop_progress_update{},
            utl::parallel_error_strategy::QUIT_EXEC,
            std::ranges::max(n_parallel));
      });
  if (ctx.backward_check_) {
    summary.cell(c, "backward: missing", missing.load());
  }
  if (ontrip) {
    summary.cell(c, "on-trip: problems", ontrip_problems.load());
  }
}

void check_cell(context const& ctx,
                algo const& a,
                engine const e,
                result_set const& c,
                queries_t const& qs,
                direction const dir,
                backward_cache& bwd_cache,
                check_summary& summary) {
  check_valid(ctx, c, qs, dir, summary);
  check_searches(ctx, c, qs, dir, bwd_cache, summary);
  if (ctx.paging_validation_ && e == a.engine_.value_or(kEngines.back())) {
    check_paging(ctx, a, e, c, qs, dir, summary);
  }
}

void check_pair(context const& ctx,
                result_set const& x,
                result_set const& y,
                queries_t const& qs,
                direction const dir,
                check_summary& summary) {
  auto const compare = [&](result_set const& a, result_set const& b,
                           auto&& check) {
    summary.pair(a, b, qs.size(), check_each(ctx, a, b, qs, dir, check));
  };
  auto const cx = x.algo_.crits();
  auto const cy = y.algo_.crits();
  if (x.algo_.driver_ == y.algo_.driver_ && cx == cy) {
    compare(x, y, check_exact);
    return;
  }
  auto const x_range = x.algo_.driver_ == driver::kRange;
  auto const& bm = x_range ? y : x;
  auto const& ref = x_range ? x : y;
  if (bm.algo_.is_restricted() && ref.algo_.driver_ == driver::kRange &&
      bm.algo_.crits().is_subset_of(ref.algo_.crits())) {
    compare(
        bm, ref,
        [&](query_context const& qc, result_view const a, result_view const b) {
          return check_restricted_front(qc, a, b, bm.algo_.crits());
        });
  }
  auto const bc = cx == mc_crits{} && cy == mc_crits{};
  auto const c =
      x.algo_.is_restricted() || y.algo_.is_restricted() ? mc_crits{} : cx & cy;
  compare(
      x, y,
      [&](query_context const& qc, result_view const a, result_view const b) {
        auto r = bc ? check_same_journeys(qc, a, b, false)
                    : check_same_front(qc, a, b, c);
        return r += check_no_early_stop(qc, a, b, c);
      });
}

queries_t mode_queries(timetable const& tt,
                       query_generation::generator_settings gs,
                       location_modes const& mode,
                       std::uint32_t const n_queries,
                       std::int64_t const seed,
                       std::optional<unixtime_t> const rt_now) {
  gs.start_match_mode_ = mode.start_;
  gs.dest_match_mode_ = mode.dest_;
  auto qs = generate_queries(n_queries, tt, gs, seed);
  for (auto& sdq : qs) {
    sdq.q_.strict_min_connection_count_ = true;
    if (rt_now.has_value()) {
      sdq.q_.start_time_ = utl::visit(
          sdq.q_.start_time_,
          [&](interval<unixtime_t> const i) -> start_time_t {
            return interval{*rt_now, *rt_now + i.size()};
          },
          [&](unixtime_t) -> start_time_t { return *rt_now; });
    }
  }
  return qs;
}

queries_t dir_queries(queries_t qs, search_dir const& d) {
  for (auto& sdq : qs) {
    if (d.dir_ == direction::kBackward) {
      sdq.q_.flip_dir();
    }
    sdq.q_.extend_interval_earlier_ =
        (d.dir_ == direction::kBackward) != d.opposed_;
    sdq.q_.extend_interval_later_ =
        (d.dir_ == direction::kForward) != d.opposed_;
  }
  return qs;
}

void print_memory_usage() {
#ifndef _WIN32
  auto r = rusage{};
  getrusage(RUSAGE_SELF, &r);
  std::cout << "\n--- memory usage ---\nrusage.ru_maxrss: "
            << static_cast<double>(r.ru_maxrss) / (1024 * 1024) << " GiB\n";
#endif
}

int main(int argc, char* argv[]) {
  setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);  // line buffering for CI

  namespace bpo = boost::program_options;

  auto tt_path = std::filesystem::path{};
  auto n_queries = std::uint32_t{100U};
  auto gs = query_generation::generator_settings{};
  auto interval_size = duration_t::rep{};
  auto bbox_str = std::string{};
  auto intermodal_start_str = std::string{};
  auto intermodal_dest_str = std::string{};
  auto max_transfers = std::uint32_t{kMaxTransfers};
  auto prf_idx = std::uint32_t{0};
  auto start_coord_str = std::string{};
  auto dest_coord_str = std::string{};
  auto start_loc_val = location_idx_t::value_t{0U};
  auto dest_loc_val = location_idx_t::value_t{0U};
  auto seed = std::int64_t{0};
  auto min_transfer_time = duration_t::rep{};
  auto qa_path = std::filesystem::path{};
  auto stats_path = std::filesystem::path{};
  auto paging_validation = false;
  auto backward_check = false;
  auto ontrip_check = false;
  auto rt_dump = std::filesystem::path{};
  auto rt_config = std::filesystem::path{};
  auto rt_now_str = std::string{};
  auto intermodal_max_duration = std::uint16_t{0U};
  auto algos = std::vector{algo::parse("range:bc"), algo::parse("pong:bc")};
  auto modes =
      std::vector{location_modes::parse("s2s"), location_modes::parse("c2c")};
  auto dirs = std::vector{search_dir::parse("fwd")};
  auto threads_v =
      std::vector<unsigned>{std::max(std::thread::hardware_concurrency(), 1U)};
  auto gpu_states_v = std::vector<unsigned>{2U};
#if defined(NIGIRI_CUDA)
  auto limits = routing::gpu::gpu_limits{};
#endif

  bpo::options_description desc("Allowed options");
  desc.add_options()("help,h", "produce this help message")  //
      ("tt_path,p", bpo::value(&tt_path)->required(),
       "path to a binary file containing a serialized nigiri timetable")  //
      ("algo,a", bpo::value(&algos)->multitoken(),
       "algorithms: range:bc|mc[+nt][+am][+ms] | pong:bc | "
       "bmrap:mc[+nt][+am][+ms], each optionally @cpu | @gpu (no suffix: "
       "every engine of the build; default: range:bc pong:bc); range = range "
       "search, pong = ping-pong, bmrap = BM-RAPTOR; bc = bicriteria RAPTOR, "
       "mc = McRAPTOR with these criteria in addition to arrival time and "
       "transfers: nt = non-transit minutes, am = avoided modes, ms = mode "
       "switches")  //
      ("modes", bpo::value(&modes)->multitoken(),
       "<start>2<dest> query modes with s = station, c = coordinate: "
       "s2s | s2c | c2s | c2c (default: s2s c2c); c = intermodal offsets "
       "(walk)")  //
      ("dirs", bpo::value(&dirs)->multitoken(),
       "search directions: fwd | bwd | fwd-opp | bwd-opp (default: fwd); bwd "
       "flips the generated queries (start/dest swapped, vias reversed) and "
       "searches backward = arriveBy with the interval as arrival window; the "
       "interval extension flags are forced to the search direction (fwd: "
       "later only, bwd: earlier only), overriding -e/-l; -opp extends against "
       "it instead (fwd: earlier, bwd: later), as a later page does")  //
      ("threads", bpo::value(&threads_v)->multitoken(),
       "CPU worker thread counts to sweep (default: hardware "
       "concurrency)")  //
      ("gpu_states", bpo::value(&gpu_states_v)->multitoken(),
       "concurrent GPU pipeline counts per device to sweep (default: 2)")  //
#if defined(NIGIRI_CUDA)
      ("mc_et_tasks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { limits.mc_et_tasks_ = x; }),
       "GPU mcraptor state: et task slots per round (default: built in)")  //
      ("mc_bag_pool_blocks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { limits.mc_bag_pool_blocks_ = x; }),
       "GPU mcraptor state: bag pool blocks (default: sized from the "
       "timetable)")  //
      ("mc_breadcrumbs",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { limits.mc_breadcrumbs_ = x; }),
       "GPU mcraptor state: breadcrumb arena per start time (default: sized "
       "from the timetable)")  //
#endif
      ("seed,s", bpo::value<std::int64_t>(&seed)->default_value(seed),
       "query generator RNG seed, -1 for a random seed")  //
      ("num_queries,n", bpo::value(&n_queries)->default_value(n_queries),
       "number of queries to generate/process")(
          "interval_size,i",
          bpo::value<duration_t::rep>(&interval_size)->default_value(60U, "60"),
          "the initial size of the search interval in minutes, set to 0 for "
          "ontrip queries")  //
      ("bounding_box,b", bpo::value<std::string>(&bbox_str),
       "limit randomized locations to a bounding box, "
       "format: lat_min,lon_min,lat_max,lon_max\ne.g., 36.0,-11.0,72.0,32.0\n"
       "(available via \"-b europe\")")  //
      ("intermodal_start",
       bpo::value<std::string>(&intermodal_start_str)->default_value("walk"),
       "first-mile transport mode for coordinate-* --modes: "
       "walk | bicycle | car")  //
      ("intermodal_dest",
       bpo::value<std::string>(&intermodal_dest_str)->default_value("walk"),
       "last-mile transport mode for *-coordinate --modes: "
       "walk | bicycle | car")  //
      ("intermodal_max_duration",
       bpo::value<std::uint16_t>(&intermodal_max_duration)->default_value(0U),
       "longest first/last mile in minutes (0: the mode's default, 15)")  //
      ("max_transfers,t",
       bpo::value<std::uint32_t>(&max_transfers)->default_value(kMaxTransfers),
       "maximum number of transfers during routing")  //
      ("min_connection_count,m",
       bpo::value<std::uint32_t>(&gs.min_connection_count_)->default_value(5U),
       "the minimum number of connections to find with each query")  //
      ("extend_interval_earlier,e",
       bpo::value<bool>(&gs.extend_interval_earlier_)
           ->default_value(true, "true"),
       "allows extension of the search interval into the past")  //
      ("extend_interval_later,l",
       bpo::value<bool>(&gs.extend_interval_later_)
           ->default_value(true, "true"),
       "allows extension of the search interval into the future")  //
      ("profile_idx", bpo::value<std::uint32_t>(&prf_idx)->default_value(0U),
       "footpath profile index")  //
      ("allowed_claszes",
       bpo::value<clasz_mask_t>(&gs.allowed_claszes_)
           ->default_value(routing::all_clasz_allowed()),
       "")  //
      ("min_transfer_time",
       bpo::value<duration_t::rep>(&min_transfer_time)->default_value(0U),
       "minimum transfer time in minutes")  //
      ("transfer_time_factor",
       bpo::value<float>(&gs.transfer_time_settings_.factor_)
           ->default_value(1.0F),
       "multiply all transfer times by this factor")  //
      ("vias", bpo::value<unsigned>(&gs.n_vias_)->default_value(0U),
       "number of via stops")  //
      ("start_coord", bpo::value<std::string>(&start_coord_str),
       "start coordinate for random queries, format: \"(LAT, LON)\", "  //
       "where LAT/LON are given in decimal degrees")  //
      ("dest_coord", bpo::value<std::string>(&dest_coord_str),
       "destination coordinate for random queries, format: \"(LAT, LON)\", "  //
       "where LAT/LON are given in decimal degrees")  //
      ("start_loc", bpo::value<location_idx_t::value_t>(&start_loc_val),
       "start location for random queries")  //
      ("dest_loc", bpo::value<location_idx_t::value_t>(&dest_loc_val),
       "destination location for random queries")  //
      ("stats_path", bpo::value(&stats_path),
       "write per-query latency, interval and algo stats as JSON lines")  //
      ("rt_dump", bpo::value(&rt_dump),
       "search with a real-time timetable from motis' dump_rt/ directory "
       "(the feeds of the loaded sources); every query starts at --rt_now "
       "(\"now\" queries)")  //
      ("rt_config", bpo::value(&rt_config),
       "motis config.yml of the --rt_dump: its GTFS-RT endpoints select the "
       "dump files (their dataset path the source) and are applied in motis' "
       "order (datasets by tag, endpoints as listed)")  //
      ("rt_now", bpo::value(&rt_now_str),
       "the time the --rt_dump was taken, YYYY-MM-DDTHH:MM (UTC): the day of "
       "the real-time timetable and the start of every query")  //
      ("paging_validation",
       bpo::value(&paging_validation)->default_value(paging_validation),
       "per cell (last engine only), search each query's reported interval "
       "again as a fixed interval (min_connection_count 0, extension flags "
       "against the search direction as on a later page: pong runs search.h, "
       "bmrap its opposed path): it must return exactly the same journeys "
       "and interval")  //
      ("check_backward",
       bpo::value(&backward_check)->default_value(backward_check),
       "per cell, run a backward McRAPTOR (the cell's criteria; GPU if the run "
       "has GPU cells, else CPU) from the arrival of every journey with a "
       "ride: it must find the same criteria (on-trip: one at least as good; "
       "one search per distinct arrival)")  //
      ("check_ontrip", bpo::value(&ontrip_check)->default_value(ontrip_check),
       "per on-trip cell (not bmrap), run a range search with the cell's "
       "criteria over the start times reachable from the query time t within "
       "the travel time limit (GPU if the run has GPU cells, else CPU): as "
       "journeys from t, it must equal the cell's journeys")  //
      ("qa_path,q", bpo::value(&qa_path),
       "path to write the journey criteria to for qa");
  auto vm = bpo::variables_map{};
  try {
    bpo::store(bpo::command_line_parser(argc, argv).options(desc).run(), vm);
    if (vm.count("help") == 0U) {
      bpo::notify(vm);
    }
  } catch (bpo::error const& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }

  // process program options - begin
  if (vm.count("help") != 0U) {
    std::cout << desc << "\n";
    return 0;
  }

  if (rt_dump.empty() != rt_config.empty() ||
      rt_dump.empty() != rt_now_str.empty()) {
    std::cerr << "--rt_dump, --rt_config and --rt_now go together\n";
    return 1;
  }

  auto rt_now = std::optional<unixtime_t>{};
  if (!rt_now_str.empty()) {
    auto in = std::istringstream{rt_now_str};
    auto t = unixtime_t{};
    in >> date::parse("%FT%R", t);
    if (in.fail() || in.peek() != std::char_traits<char>::eof()) {
      std::cerr << "invalid --rt_now \"" << rt_now_str
                << "\", expected YYYY-MM-DDTHH:MM (UTC)\n";
      return 1;
    }
    rt_now = t;
  }

  for (auto const& a : algos) {
    if (utl::none_of(kEngines, [&](engine const e) { return a.runs_on(e); })) {
      std::cerr << fmt::format("{}: engine not in this build\n", a);
      return 1;
    }
  }

  // --stats_path: one JSON line per (cell, query) - latency, result count, the
  // query window and covered interval (unix minutes) and the algo stats
  auto stats_out = std::ofstream{};
  if (!stats_path.empty()) {
    stats_out.open(stats_path);
    utl::verify(stats_out.is_open(), "cannot open {}", stats_path.string());
  }

  std::cout << "loading timetable...\n";
  auto tt = *nigiri::timetable::read(tt_path);
  tt.resolve();

  gs.interval_size_ = duration_t{interval_size};

  if (!bbox_str.empty()) {
    gs.bbox_ = parse_bbox(bbox_str);
    if (!gs.bbox_.has_value()) {
      std::cout << "Error: malformed bounding box input\n";
      return 1;
    }
  }

  // transport modes of the first/last mile for coordinate-* / *-coordinate
  // --modes (the match modes themselves come from the mode tokens)
  auto const intermodal_start_mode =
      query_generation::to_transport_mode(intermodal_start_str);
  auto const intermodal_dest_mode =
      query_generation::to_transport_mode(intermodal_dest_str);
  if (!intermodal_start_mode || !intermodal_dest_mode) {
    std::cerr << "Error: unknown intermodal start/dest mode\n";
    return 1;
  }
  gs.start_mode_ = *intermodal_start_mode;
  gs.dest_mode_ = *intermodal_dest_mode;
  if (intermodal_max_duration != 0U) {
    gs.start_mode_.max_duration_ = intermodal_max_duration;
    gs.dest_mode_.max_duration_ = intermodal_max_duration;
  }

  gs.max_transfers_ = max_transfers > std::numeric_limits<std::uint8_t>::max()
                          ? std::numeric_limits<std::uint8_t>::max()
                          : max_transfers;

  gs.transfer_time_settings_.min_transfer_time_ = duration_t{min_transfer_time};
  gs.transfer_time_settings_.default_ =
      min_transfer_time == 0U && gs.transfer_time_settings_.factor_ == 1.0F;

  if (vm.count("profile_idx") != 0) {
    if (prf_idx >= kNProfiles) {
      std::cout << "Error: profile idx exceeds numeric limits\n";
      return 1;
    }
    gs.prf_idx_ = prf_idx;
  }

  if (!start_coord_str.empty()) {
    gs.start_match_mode_ = location_match_mode::kIntermodal;
    auto const start_coord = parse_coord(start_coord_str);
    if (start_coord.has_value()) {
      gs.start_ = start_coord.value();
    } else {
      std::cout << "Error: Invalid start coordinate\n";
      return 1;
    }
  }

  if (!dest_coord_str.empty()) {
    gs.dest_match_mode_ = location_match_mode::kIntermodal;
    auto const dest_coord = parse_coord(dest_coord_str);
    if (dest_coord.has_value()) {
      gs.dest_ = dest_coord.value();
    } else {
      std::cout << "Error: Invalid destination coordinate\n";
      return 1;
    }
  }

  if (start_loc_val != 0U) {
    gs.start_match_mode_ = location_match_mode::kEquivalent;
    gs.start_ = location_idx_t{start_loc_val};
  }

  if (dest_loc_val != 0U) {
    gs.dest_match_mode_ = location_match_mode::kEquivalent;
    gs.dest_ = location_idx_t{dest_loc_val};
  }
  // process program options - end

  // ---- matrix: algos x modes x dirs x threads/states ----
  if (paging_validation && interval_size == 0) {
    std::cerr << "--paging_validation requires --interval_size > 0\n";
    return 1;
  }

  auto rtt = std::optional<rt_timetable>{};
  if (rt_now.has_value()) {
    rtt.emplace(load_rt_dump(tt, rt_dump, rt_config, *rt_now));
  }
  auto const* const rtt_ptr = rtt.has_value() ? &*rtt : nullptr;

#if defined(NIGIRI_CUDA)
  auto gpu_tts = std::vector<std::unique_ptr<routing::gpu::gpu_timetable>>{};
  if (utl::any_of(algos,
                  [](algo const& a) { return a.runs_on(engine::kGpu); })) {
    auto n_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_devices));
    for (auto d = 0; d != n_devices; ++d) {
      gpu_tts.emplace_back(
          std::make_unique<routing::gpu::gpu_timetable>(tt, d, limits));
      if (rtt.has_value()) {
        rtt->gpu_rtt_.ptrs_.emplace_back(
            routing::gpu::make_gpu_rtt(tt, *rtt, d));
      }
    }
  }
#endif

  // PRINT TABLE HEADER
  fmt::print("| {:<46} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} |\n",
             "config", "q/s", "avg ms", "median", "q90", "q99", "max");
  fmt::print(
      "| {0:-<46} | {0:->5}: | {0:->5}: | {0:->5}: | {0:->5}: | "
      "{0:->5}: | {0:->5}: |\n",
      "");

  auto const ctx = context{.tt_ = tt,
                           .rtt_ = rtt_ptr,
                           .threads_ = threads_v,
                           .gpu_states_ = gpu_states_v,
                           .stats_out_ = stats_out,
                           .backward_check_ = backward_check,
                           .ontrip_check_ = ontrip_check,
                           .paging_validation_ = paging_validation,
#if defined(NIGIRI_CUDA)
                           .gpu_tts_ = gpu_tts
#endif
  };
  auto summary = check_summary{};
  auto qa_cell = std::optional<result_set>{};
  auto qa_n_cpu_cells = 0U;

  // COMBINE ALL SELECTED MODES: s2s|c2c|c2s|s2c
  for (auto const& mode : modes) {
    auto const fwd_qs = mode_queries(tt, gs, mode, n_queries, seed, rt_now);
    if (fwd_qs.empty()) {
      std::cerr << fmt::format("no queries generated for mode {}\n", mode);
      return 1;
    }

    // ... WITH ALL SELECTED DIRS: fwd|bwd|fwd-opp|bwd-opp
    for (auto const& d : dirs) {
      auto const dir = d.dir_;
      auto const qs = dir_queries(fwd_qs, d);

      auto cells = std::vector<result_set>{};
      auto bwd_cache = backward_cache(qs.size());
      for (auto const& a : algos) {
        for (auto const e : kEngines) {
          if (!a.runs_on(e)) {
            continue;
          }

          auto const label =
              fmt::format("{}-{}-{}-{}", mode, d, algo{a.driver_, a.mc_}, e);
          try {
            auto cell = run_algo(ctx, a, e, qs, dir, label);

            if (e == engine::kCpu) {
              ++qa_n_cpu_cells;
              if (vm.count("qa_path")) {
                qa_cell = cell;
              }
            }

            check_cell(ctx, a, e, cell, qs, dir, bwd_cache, summary);

            cells.push_back(std::move(cell));
          } catch (std::exception const& ex) {
            // e.g. GPU state allocation OOM -- report + fail instead of dying
            std::cerr << "RUN " << label << " failed: " << ex.what() << "\n";
            summary.push(fmt::format("{:<24} EXCEPTION: {}", label, ex.what()),
                         1U);
          }
        }
      }

      if (cells.size() == 1U) {
        summary.push(fmt::format("{:<24} n={:<6} benchmark only",
                                 cells.front().label_, qs.size()),
                     0U);
      }

      for (auto a = std::size_t{0U}; a < cells.size(); ++a) {
        for (auto b = a + 1U; b < cells.size(); ++b) {
          check_pair(ctx, cells[a], cells[b], qs, dir, summary);
        }
      }
    }
  }

  std::cout << "\n=== SUMMARY ===\n";
  for (auto const& s : summary.lines_) {
    std::cout << s << "\n";
  }
  print_memory_usage();

  if (vm.count("qa_path")) {
    if (qa_n_cpu_cells != 1U || !qa_cell.has_value()) {
      std::cerr << "--qa_path requires exactly one cpu (mode, dir, algo) cell "
                   "(single-element --algo/--modes/--dirs)\n";
      return 1;
    }
    auto bm_crit = nigiri::qa::benchmark_criteria{};
    for (auto i = std::size_t{0U}; i != qa_cell->res_.size(); ++i) {
      auto jc = vector<nigiri::qa::criteria_t>{};
      for (auto const& j : qa_cell->res_[i]) {
        if (!j.is_reconstructed_) {
          continue;  // outside the search interval
        }
        jc.emplace_back(
            static_cast<double>(j.start_time_.time_since_epoch().count()),
            static_cast<double>(j.dest_time_.time_since_epoch().count()),
            static_cast<double>(j.transfers_));
      }
      utl::sort(jc);
      bm_crit.qc_.emplace_back(
          i,
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::duration<double, std::milli>{
                  qa_cell->latencies_[i].value_or(0.0)}),
          jc);
    }
    bm_crit.write(qa_path);
  }

  return summary.total_ == 0U ? 0 : 1;
}
