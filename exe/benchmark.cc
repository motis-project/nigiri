#include <cmath>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <thread>
#include <tuple>
#include <variant>

#include "boost/program_options.hpp"

#include "cista/hash.h"

#include "date/date.h"

#include "gtfsrt/gtfs-realtime.pb.h"

#include "utl/erase_if.h"
#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"
#include "utl/parallel_for.h"
#include "utl/read_file.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/logging.h"
#include "nigiri/qa/qa.h"
#include "nigiri/query_generator/generator.h"
#include "nigiri/routing/interval_estimate.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/result_checks.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"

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

std::vector<nigiri::query_generation::start_dest_query> generate_queries(
    std::uint32_t const n_queries,
    nigiri::timetable const& tt,
    query_generation::generator_settings const& gs,
    std::int64_t const seed) {
  auto qg = seed > -1
                ? query_generation::generator{tt, gs,
                                              static_cast<std::uint32_t>(seed)}
                : query_generation::generator{tt, gs};
  auto queries = std::vector<nigiri::query_generation::start_dest_query>{};
  queries.reserve(n_queries);
  for (auto i = 0U; i != n_queries; ++i) {
    auto const sdq = qg.random_query();
    if (sdq.has_value()) {
      queries.emplace_back(sdq.value());
    }
  }
  return queries;
}

// prefix + any of "+nt", "+am", "+ms" -> its McRAPTOR criteria
std::optional<routing::mc_crits> parse_mc_crits(std::string_view algo,
                                                std::string_view const prefix) {
  auto c = routing::mc_crits{};
  if (!algo.starts_with(prefix)) {
    return std::nullopt;
  }
  algo.remove_prefix(prefix.size());
  for (; !algo.empty(); algo.remove_prefix(3U)) {
    if (algo.size() < 3U || algo[0] != '+') {
      return std::nullopt;
    }
    switch (cista::hash(algo.substr(1U, 2U))) {
      case cista::hash("nt"): c.non_transit_ = true; break;
      case cista::hash("am"): c.avoided_modes_ = true; break;
      case cista::hash("ms"): c.mode_switches_ = true; break;
      default: return std::nullopt;
    }
  }
  return c;
}

struct result_set {
  std::string label_;
  std::string algo_;
  routing::mc_crits mc_criteria_{};
  bool pong_{false};
  std::vector<pareto_set<routing::journey>> res_;
  // the interval each search reports as covered (routing_result::interval_)
  std::vector<interval<unixtime_t>> intervals_;
  std::vector<double> latencies_;
};

std::pair<rt_timetable, unixtime_t> load_rt_dump(
    timetable const& tt, std::filesystem::path const& dump) {
  auto src_of = hash_map<std::string, source_idx_t>{};
  auto seen = std::vector<bool>(tt.n_sources());
  for (auto i = 0U; i != tt.n_trips(); ++i) {
    auto const t = trip_idx_t{i};
    auto const src = tt.trip_id_src_[t];
    if (seen[to_idx(src)]) {
      continue;
    }
    seen[to_idx(src)] = true;
    auto tag =
        std::filesystem::path{
            std::string{
                tt.source_file_names_[tt.trip_debug_[t].source_file_idx_]
                    .view()}}
            .parent_path()
            .filename()
            .generic_string();
    tag = tag.substr(0U, tag.find(".gtfs.zip"));
    if (auto const u = tag.find('_'); u != std::string::npos) {
      tag[u] = '-';
    }
    src_of.emplace(tag, src);
  }

  auto feeds = std::vector<
      std::tuple<source_idx_t, std::string, transit_realtime::FeedMessage>>{};
  auto now = std::uint64_t{0U};
  auto const itv = tt.external_interval();
  for (auto const& e : std::filesystem::directory_iterator{dump}) {
    auto const name = e.path().filename().generic_string();
    auto const tag = name.substr(0U, name.find("-http"));
    auto const src = src_of.find(tag);
    auto const body = utl::read_file(e.path().generic_string().c_str());
    auto msg = transit_realtime::FeedMessage{};
    if (src != end(src_of) && body.has_value() && msg.ParseFromString(*body)) {
      auto const ts = msg.header().timestamp();
      auto const t = date::sys_seconds{
          std::chrono::seconds{static_cast<std::int64_t>(ts)}};
      if (t >= itv.from_ && t < itv.to_) {
        now = std::max(now, ts);
      }
      feeds.emplace_back(src->second, name, std::move(msg));
    }
  }
  utl::verify(now != 0U,
              "--rt_dump {}: no feed of a loaded source timestamped within "
              "the timetable",
              dump.generic_string());

  auto const now_t = std::chrono::time_point_cast<i32_minutes>(
      date::sys_seconds{std::chrono::seconds{now}});
  auto rtt = rt::create_rt_timetable(tt, date::floor<date::days>(now_t));
  for (auto const& [src, name, msg] : feeds) {
    std::cout << "rt dump " << name << ":\n"
              << rt::gtfsrt_update_msg(tt, rtt, src, name, msg) << "\n";
  }
  std::cout << fmt::format("rt dump: {} feeds, now {}, {} rt transports\n",
                           feeds.size(), now_t, rtt.n_rt_transports());
  return {std::move(rtt), now_t};
}

routing::check_result check_all(result_set const& a,
                                result_set const& b,
                                auto&& check) {
  auto d = routing::check_result{};
  for (auto i = std::size_t{0U}; i != a.res_.size(); ++i) {
    auto const x = check(i);
    if (x.mismatches_ != 0U) {
      fmt::println("query #{} {} itv={} vs {} itv={}: {} mismatches", i,
                   a.label_, a.intervals_[i], b.label_, b.intervals_[i],
                   x.mismatches_);
      for (auto const& p : x.problems_) {
        fmt::println("  === MISMATCH: {} ===", p);
      }
    }
    d.mismatches_ += x.mismatches_;
    d.compared_ += x.compared_;
    d.other_legs_ += x.other_legs_;
  }
  return d;
}

// every journey of a cell through leg_problems(); returns the invalid ones
std::uint64_t validate_legs(
    timetable const& tt,
    rt_timetable const* rtt,
    result_set const& cell,
    std::vector<nigiri::query_generation::start_dest_query> const& queries) {
  return check_all(cell, cell,
                   [&](std::size_t const i) {
                     return legs_problems(tt, rtt, queries[i].q_, cell.res_[i],
                                          cell.mc_criteria_);
                   })
      .mismatches_;
}

std::uint64_t outside_window(
    result_set const& cell,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    direction const search_dir) {
  return check_all(cell, cell,
                   [&](std::size_t const i) {
                     return cell.latencies_[i] < 0.0
                                ? routing::check_result{}
                                : window_problems(
                                      queries[i].q_, search_dir, cell.res_[i],
                                      cell.intervals_[i], cell.label_);
                   })
      .mismatches_;
}

// the same journeys (with legs: also the same legs), optionally only within the
// query's interval, and the same reported intervals
routing::check_result compare_same(
    result_set const& a,
    result_set const& b,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    direction const search_dir,
    bool const in_query_interval) {
  return check_all(a, b, [&](std::size_t const i) {
    auto const* const q_iv =
        std::get_if<interval<unixtime_t>>(&queries[i].q_.start_time_);
    auto x = same_problems(a.res_[i], b.res_[i], search_dir,
                           in_query_interval && q_iv != nullptr
                               ? std::optional{*q_iv}
                               : std::nullopt,
                           false, a.label_, b.label_);
    if (!in_query_interval && a.intervals_[i] != b.intervals_[i]) {
      x.problems_.push_back(
          fmt::format("intervals {} vs {}", a.intervals_[i], b.intervals_[i]));
      ++x.mismatches_;
    }
    return x;
  });
}

// --warmup: each state runs one query before the measurement (serially: perf
// only, a correctness check can skip it)
auto warmup = false;

// one worker thread per state, pulling queries from a shared counter
template <typename WorkerState, typename SearchFn>
std::vector<double> run_load(
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    std::string const& tag,
    std::vector<WorkerState*> const& states,
    SearchFn search_one) {
  if (warmup) {
    for (auto* s : states) {
      search_one(*s, queries.back().q_, queries.size() - 1U);
    }
  }

  auto next = std::atomic<std::size_t>{0};
  auto done = std::atomic<std::size_t>{0};
  auto lat = std::vector<double>(queries.size(), -1.0);
  auto const t0 = std::chrono::steady_clock::now();
  auto workers = std::vector<std::thread>{};
  for (auto* ws : states) {
    workers.emplace_back([&, ws]() {
      for (auto i = next.fetch_add(1); i < queries.size();
           i = next.fetch_add(1)) {
        try {
          auto const q0 = std::chrono::steady_clock::now();
          search_one(*ws, queries[i].q_, i);
          lat[i] = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - q0)
                       .count();
          done.fetch_add(1);
        } catch (std::exception const& e) {
          std::cerr << "q#" << i << " FAILED: " << e.what() << std::endl;
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  auto const d = done.load();
  auto const qps =
      d * 1000.0 / static_cast<double>(std::max<std::int64_t>(ms, 1));

  auto l = lat;
  std::erase_if(l, [](double const x) { return x < 0.0; });
  utl::sort(l);
  auto const q = [&](double const p) {  // nearest rank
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
  return lat;
}

// --stats_path: one JSON line per (cell, query) - latency, result count, the
// query window and covered interval (unix minutes) and the algo stats
auto stats_out = std::ofstream{};

void dump_stats(
    std::string const& tag,
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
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
        R"({{"cell":"{}","i":{},"ms":{:.1f},"n":{},"q":[{},{}],"itv":[{},{}])",
        tag, i, out.latencies_[i], out.res_[i].size(), minutes(window.from_),
        minutes(window.to_), minutes(out.intervals_[i].from_),
        minutes(out.intervals_[i].to_));
    for (auto const& [k, v] : stats[i]) {
      line += fmt::format(R"(,"{}":{})", k, v);
    }
    stats_out << line << "}\n";
  }
  stats_out.flush();
}

template <typename AlgoState>
struct worker_state {
  template <typename... Args>
  explicit worker_state(Args&&... args)
      : rs_{std::make_unique<AlgoState>(std::forward<Args>(args)...)} {}

  search_state ss_;
  std::unique_ptr<AlgoState> rs_;
};

template <typename WorkerState,
          typename Search,
          typename... WorkerStateCtorArgs>
result_set run_cell(
    std::vector<nigiri::query_generation::start_dest_query> const& queries,
    result_set out,
    std::vector<unsigned> const& n_parallel,
    Search&& search,
    WorkerStateCtorArgs const&... ctor_args) {
  out.res_.resize(queries.size());
  out.intervals_.resize(queries.size());

  auto states = std::vector<std::unique_ptr<WorkerState>>{};
  for (auto i = 0U; i != *std::max_element(begin(n_parallel), end(n_parallel));
       ++i) {
    states.push_back(std::make_unique<WorkerState>(ctor_args...));
  }

  for (auto const n : n_parallel) {
    auto pool = std::vector<WorkerState*>{};
    for (auto i = 0U; i != n; ++i) {
      pool.push_back(states[i].get());
    }
    auto stats =
        std::vector<std::map<std::string, std::uint64_t>>(queries.size());
    auto const tag = out.label_ + "-" + std::to_string(n);
    out.latencies_ = run_load<WorkerState>(
        queries, tag, pool,
        [&](WorkerState& w, routing::query q, std::size_t const i) {
          auto const r = search(w, std::move(q));
          out.res_[i] = *r.journeys_;
          out.intervals_[i] = r.interval_;
          stats[i] = r.algo_stats_;
        });
    dump_stats(tag, queries, out, stats);
  }

  return out;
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
  auto paging = false;
  auto check_backward = false;
  auto check_ontrip = false;
  auto rt_dump = std::filesystem::path{};
  auto intermodal_max_duration = std::uint16_t{0U};
  auto algos = std::vector<std::string>{"range", "pong"};
  auto modes = std::vector<std::string>{"s2s", "c2c"};
  auto dirs = std::vector<std::string>{"fwd"};
  auto threads_v =
      std::vector<unsigned>{std::max(std::thread::hardware_concurrency(), 1U)};
  auto gpu_states_v = std::vector<unsigned>{2U};
#if defined(NIGIRI_CUDA)
  auto mc_limits = routing::gpu::gpu_mcraptor_limits{};
#endif

  bpo::options_description desc("Allowed options");
  desc.add_options()("help,h", "produce this help message")  //
      ("tt_path,p", bpo::value(&tt_path)->required(),
       "path to a binary file containing a serialized nigiri timetable")  //
      ("algo,a", bpo::value(&algos)->multitoken(),
       "algorithms: range | pong | mcraptor[+nt][+am][+ms] | "
       "bmrapp[+nt][+am][+ms], each optionally @cpu | @gpu (default: range "
       "pong; without a suffix on every engine of the build), McRAPTOR "
       "criteria in addition to time and transfers: nt = non-transit minutes, "
       "am = avoided modes, ms = mode switches; bmrapp is the BM-RAPTOR "
       "profile search, which must equal a mcraptor cell with the same "
       "criteria or more (its front over bmrapp's criteria) cut down by the "
       "restricted-set definition (restricted_problems()); every axis is a "
       "vector -- the run is the full cross product of algos (x engines) x "
       "modes x dirs (x threads/states within an engine) against the "
       "once-loaded timetable, one PROFILE throughput/latency line per point; "
       "every cell's legs are validated (leg_problems()) and every cell within "
       "a (mode, dir) is checked pairwise against every other for agreement "
       "on the intersection of the final search intervals, exiting non-zero "
       "on any divergence")  //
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
       "concurrent GPU pipeline counts to sweep (default: 2)")  //
#if defined(NIGIRI_CUDA)
      ("mc_et_tasks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.et_tasks_ = x; }),
       "GPU mcraptor state: et task slots per round (default: built in)")  //
      ("mc_bag_pool_blocks",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.bag_pool_blocks_ = x; }),
       "GPU mcraptor state: bag pool blocks (default: sized from the "
       "timetable)")  //
      ("mc_breadcrumbs",
       bpo::value<std::uint32_t>()->notifier(
           [&](std::uint32_t const x) { mc_limits.breadcrumbs_ = x; }),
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
      ("warmup", bpo::value(&warmup)->default_value(warmup),
       "run each state once before measuring (perf only: skip it for "
       "correctness checks)")  //
      ("rt_dump", bpo::value(&rt_dump),
       "search with a real-time timetable from motis' dump_rt/ directory "
       "(the feeds of the loaded sources); every query starts at the newest "
       "feed's time (\"now\" queries)")  //
      ("paging", bpo::value(&paging)->default_value(paging),
       "per cell (last engine only), also search from the end of each query's "
       "reported interval that decides dominance (fwd: its end, bwd: its "
       "start), extending inward: it must find the same journeys on the "
       "intersection of both intervals")  //
      ("check_backward",
       bpo::value(&check_backward)->default_value(check_backward),
       "per cell, run a backward McRAPTOR (the cell's criteria; GPU if the run "
       "has GPU cells, else CPU) from the arrival of every journey with a "
       "ride: it must find the same criteria (on-trip: one at least as good; "
       "one search per distinct arrival)")  //
      ("check_ontrip", bpo::value(&check_ontrip)->default_value(check_ontrip),
       "per on-trip cell (not bmrapp), run a range search with the cell's "
       "criteria over the start times reachable from the query time t within "
       "the travel time limit (GPU if the run has GPU cells, else CPU): as "
       "journeys from t, it must equal the cell's journeys")  //
      ("qa_path,q", bpo::value(&qa_path),
       "path to write the journey criteria to for qa");
  bpo::variables_map vm;
  bpo::store(bpo::command_line_parser(argc, argv).options(desc).run(), vm);

  // process program options - begin
  if (vm.count("help") != 0U) {
    std::cout << desc << "\n";
    return 0;
  }

  bpo::notify(vm);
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

  // ---- matrix: algos (x engines) x modes x dirs (x threads/states) ----
  for (auto const& d : dirs) {
    if (d != "fwd" && d != "bwd" && d != "fwd-opp" && d != "bwd-opp") {
      std::cerr << "invalid dir \"" << d
                << "\", expected fwd | bwd | fwd-opp | bwd-opp\n";
      return 1;
    }
  }

#if defined(NIGIRI_CUDA)
  auto const all_engines = std::vector<std::string>{"cpu", "gpu"};
#else
  auto const all_engines = std::vector<std::string>{"cpu"};
#endif
  struct algo_engines {
    std::string algo_;
    std::vector<std::string> engines_;
  };
  auto runs = std::vector<algo_engines>{};
  for (auto const& a : algos) {
    auto const at = a.find('@');
    auto const algo = a.substr(0U, at);
    if (algo != "range" && algo != "pong" &&
        !parse_mc_crits(algo, "mcraptor") && !parse_mc_crits(algo, "bmrapp")) {
      std::cerr << "invalid algo \"" << a
                << "\", expected range | pong | mcraptor[+nt][+am][+ms] | "
                   "bmrapp[+nt][+am][+ms], optionally @cpu | @gpu\n";
      return 1;
    }
    auto const engine =
        at == std::string::npos ? std::string{} : a.substr(at + 1U);
    if (!engine.empty() && utl::find(all_engines, engine) == end(all_engines)) {
      std::cerr << "invalid engine in \"" << a
                << "\", expected @cpu | @gpu (NIGIRI_CUDA builds only)\n";
      return 1;
    }
    runs.push_back({algo, engine.empty() ? all_engines
                                         : std::vector<std::string>{engine}});
  }

  if (paging && interval_size == 0) {
    std::cerr << "--paging requires --interval_size > 0\n";
    return 1;
  }

  for (auto const& m : modes) {
    auto const sc = std::string_view{"sc"};
    if (m.size() != 3U || m[1] != '2' || !sc.contains(m[0]) ||
        !sc.contains(m[2])) {
      std::cerr << "invalid mode \"" << m
                << "\", expected s2s | s2c | c2s | c2c\n";
      return 1;
    }
  }

  auto rtt = std::optional<rt_timetable>{};
  auto rt_now = std::optional<unixtime_t>{};
  if (!rt_dump.empty()) {
    auto [r, now] = load_rt_dump(tt, rt_dump);
    rtt.emplace(std::move(r));
    rt_now = now;
  }
  auto const* const rtt_ptr = rtt.has_value() ? &*rtt : nullptr;

#if defined(NIGIRI_CUDA)
  auto gpu_tt = std::optional<routing::gpu::gpu_timetable>{};
  if (utl::any_of(runs, [](algo_engines const& r) {
        return utl::find(r.engines_, "gpu") != end(r.engines_);
      })) {
    gpu_tt.emplace(tt);
    if (rtt.has_value()) {
      rtt->gpu_rtt_.ptr_ = routing::gpu::make_gpu_rtt(tt, *rtt);
    }
  }
#endif

  auto const get_mode = [](char const m) {
    return m == 's' ? location_match_mode::kEquivalent
                    : location_match_mode::kIntermodal;
  };

  // PRINT TABLE HEADER
  fmt::print("| {:<46} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} |\n",
             "config", "q/s", "avg ms", "median", "q90", "q99", "max");
  fmt::print(
      "| {0:-<46} | {0:->5}: | {0:->5}: | {0:->5}: | {0:->5}: | "
      "{0:->5}: | {0:->5}: |\n",
      "");

  // threw (q#i FAILED): the comparisons skip its empty result
  auto const n_failed = [](result_set const& c) {
    return static_cast<std::uint64_t>(
        utl::count_if(c.latencies_, [](double const ms) { return ms < 0.0; }));
  };

  auto summary = std::vector<std::string>{};
  auto total = std::uint64_t{0U};
  auto qa_cell = std::optional<result_set>{};
  auto qa_n_cpu_cells = 0U;

  // COMBINE ALL SELECTED MODES: s2s|c2c|...
  for (auto const& mode : modes) {
    auto rs = gs;
    rs.start_match_mode_ = get_mode(mode[0]);
    rs.dest_match_mode_ = get_mode(mode[2]);

    auto fwd_qs = generate_queries(n_queries, tt, rs, seed);
    if (fwd_qs.empty()) {
      std::cerr << "no queries generated for mode " << mode << "\n";
      return 1;
    }
    if (rt_now.has_value()) {
      for (auto& sdq : fwd_qs) {
        if (auto* const i =
                std::get_if<interval<unixtime_t>>(&sdq.q_.start_time_)) {
          *i = {*rt_now, *rt_now + i->size()};
        } else {
          sdq.q_.start_time_ = *rt_now;
        }
      }
    }

    // ... WITH ALL SELECTED DIRS: fwd|bwd
    for (auto const& dir_str : dirs) {
      auto const dir = dir_str.starts_with("fwd") ? direction::kForward
                                                  : direction::kBackward;
      // extend against the search direction (bmrapp's opposed path)
      auto const opposed = dir_str.ends_with("-opp");

      auto qs = fwd_qs;
      for (auto& sdq : qs) {
        if (dir == direction::kBackward) {
          sdq.q_.flip_dir();
        }
        sdq.q_.extend_interval_earlier_ =
            (dir == direction::kBackward) != opposed;
        sdq.q_.extend_interval_later_ = (dir == direction::kForward) != opposed;
        sdq.q_.keep_last_ontrip_ = true;  // for compare_results
      }

      auto cells = std::vector<result_set>{};
      for (auto const& r : runs) {
        auto const& algo = r.algo_;
        // pong is a range algorithm: on-trip (-i 0) runs search.h, as in motis
        auto const use_pong = algo == "pong" && interval_size != 0;
        auto const bmrapp_mc = parse_mc_crits(algo, "bmrapp");
        auto const parsed_mc = parse_mc_crits(algo, "mcraptor");
        auto const use_bmrap = bmrapp_mc.has_value();
        auto const is_mc = parsed_mc.has_value() || use_bmrap;
        auto const mc =
            bmrapp_mc.value_or(parsed_mc.value_or(routing::mc_crits{}));
        auto const label =
            mode + "-" + dir_str + "-" +
            (use_bmrap ? algo
                       : (is_mc ? "mcraptor" : algo) +
                             std::string{mc.non_transit_ ? "+nt" : ""} +
                             (mc.avoided_modes_ ? "+am" : "") +
                             (mc.mode_switches_ ? "+ms" : ""));

        auto const run = [&]<typename AlgoState, typename Criteria = void>(
                             decltype(qs) const& qv, std::string const& engine,
                             std::vector<unsigned> const& n_parallel,
                             auto const&... ctor_args) {
          return run_cell<worker_state<AlgoState>>(
              qv,
              result_set{.label_ = label + "-" + engine,
                         .algo_ = label,
                         .mc_criteria_ = mc,
                         .pong_ = (use_pong && qv.front().q_.is_aligned(dir)) ||
                                  use_bmrap},
              n_parallel,
              [&](worker_state<AlgoState>& w,
                  routing::query q) -> routing::routing_result {
                if constexpr (std::is_void_v<Criteria>) {
                  // Criteria = void => plain bi-criteria
                  return use_pong && q.is_aligned(dir)
                             ? routing::pong_search(tt, rtt_ptr, w.ss_, *w.rs_,
                                                    std::move(q), dir)
                             : routing::raptor_search(tt, rtt_ptr, w.ss_,
                                                      *w.rs_, std::move(q),
                                                      dir);
                } else {
                  // Criteria != void => McRAPTOR (or bmrapp)
                  if (use_bmrap) {
                    return routing::bmrap_search<Criteria>(
                        tt, rtt_ptr, w.ss_, *w.rs_, std::move(q), dir);
                  }
                  return routing::raptor_search<Criteria>(
                      tt, rtt_ptr, w.ss_, *w.rs_, std::move(q), dir);
                }
              },
              ctor_args...);
        };

        auto const run_engine = [&](std::string const& engine,
                                    decltype(qs) const& qv,
                                    std::string const& suffix) {
#if defined(NIGIRI_CUDA)
          if (engine == "gpu") {
            return is_mc
                       ? routing::with_mc_criteria(
                             mc,
                             [&](auto c) {
                               return run.template operator()<
                                   routing::gpu::gpu_raptor_state, decltype(c)>(
                                   qv, engine + suffix, gpu_states_v, *gpu_tt,
                                   mc_limits);
                             })
                       : run.template
                         operator()<routing::gpu::gpu_raptor_state>(
                             qv, engine + suffix, gpu_states_v, *gpu_tt);
          }
#endif
          return is_mc ? routing::with_mc_criteria(
                             mc,
                             [&](auto c) {
                               return run.template
                               operator()<routing::raptor_state, decltype(c)>(
                                   qv, engine + suffix, threads_v);
                             })
                       : run.template operator()<routing::raptor_state>(
                             qv, engine + suffix, threads_v);
        };

        try {
          for (auto const& engine : r.engines_) {
            auto cell = run_engine(engine, qs, "");
            if (engine == "cpu") {
              ++qa_n_cpu_cells;
              if (vm.count("qa_path")) {
                qa_cell = cell;
              }
            }

            // the drivers are shared and CPU = GPU is checked per cell: the
            // last engine (GPU if run) pages
            if (paging && engine == r.engines_.back()) {
              auto inward_qs = qs;
              for (auto i = 0U; i != qs.size(); ++i) {
                inward_qs[i].q_ = routing::inward_query(
                    qs[i].q_,
                    cell.latencies_[i] < 0.0
                        ? std::get<interval<unixtime_t>>(qs[i].q_.start_time_)
                        : cell.intervals_[i],
                    dir);
              }
              auto const inward = run_engine(engine, inward_qs, "-inward");
              auto const mismatches =
                  check_all(cell, inward, [&](std::size_t const i) {
                    return same_problems(
                        cell.res_[i], inward.res_[i], dir,
                        cell.intervals_[i].intersect(inward.intervals_[i]),
                        false, cell.label_, inward.label_);
                  }).mismatches_;
              auto const invalid =
                  validate_legs(tt, rtt_ptr, inward, inward_qs) +
                  outside_window(inward, inward_qs, dir);
              auto const failed = n_failed(inward);
              summary.push_back(fmt::format(
                  "{:<24} vs {:<24} n={:<6} mismatches={:<4} invalid={:<4} "
                  "failed={:<4} {}",
                  cell.label_, inward.label_, qs.size(), mismatches, invalid,
                  failed,
                  mismatches + invalid + failed == 0U ? "PASS" : "FAIL"));
              total += mismatches + invalid + failed;
            }

            cells.push_back(std::move(cell));
          }
        } catch (std::exception const& e) {
          // e.g. GPU state allocation OOM -- report + fail instead of dying
          std::cerr << "RUN " << label << " failed: " << e.what() << "\n";
          summary.push_back(
              fmt::format("{:<24} EXCEPTION: {}", label, e.what()));
          ++total;
        }
      }

      if (cells.size() == 1U) {
        summary.push_back(fmt::format("{:<24} n={:<6} benchmark only",
                                      cells.front().label_, qs.size()));
      }
      auto const is_mcraptor = [](result_set const& c) {
        return c.label_.find("-mcraptor") != std::string::npos;
      };
      auto const is_bmrapp = [](result_set const& c) {
        return c.label_.find("-bmrapp") != std::string::npos;
      };
      auto bwd_cache = std::vector<
          std::map<std::tuple<bool, bool, bool, routing::start_time_t,
                              duration_t, std::uint8_t>,
                   pareto_set<routing::journey>>>(qs.size());
      for (auto const& c : cells) {
        auto const invalid = validate_legs(tt, rtt_ptr, c, qs);
        summary.push_back(fmt::format("{:<24} legs: invalid={:<4} {}", c.label_,
                                      invalid,
                                      invalid == 0U ? "PASS" : "FAIL"));
        total += invalid;

        auto const outside = outside_window(c, qs, dir);
        summary.push_back(fmt::format("{:<24} window: outside={:<4} {}",
                                      c.label_, outside,
                                      outside == 0U ? "PASS" : "FAIL"));
        total += outside;

        auto const failed = n_failed(c);
        summary.push_back(fmt::format("{:<24} queries: failed={:<4} {}",
                                      c.label_, failed,
                                      failed == 0U ? "PASS" : "FAIL"));
        total += failed;

        auto const ontrip = check_ontrip && !c.pong_;
        if (check_backward || ontrip) {
          auto missing = std::atomic<std::uint64_t>{0U};
          auto ontrip_misses = std::atomic<std::uint64_t>{0U};
          auto const report = [&](std::size_t const i,
                                  routing::check_result const& x,
                                  std::atomic<std::uint64_t>& n) {
            for (auto const& p : x.problems_) {
              fmt::println("query #{} {}", i, p);
            }
            n += x.mismatches_;
          };
          routing::with_mc_criteria(c.mc_criteria_, [&]<typename Criteria>(
                                                        Criteria) {
            auto const check = [&]<typename State>(unsigned const n_threads,
                                                   auto const&... ctor_args) {
              using worker = std::optional<worker_state<State>>;
              utl::parallel_for_run_threadlocal<worker>(
                  c.res_.size(),
                  [&](worker& w, std::size_t const i) {
                    if (!w.has_value()) {
                      w.emplace(ctor_args...);
                    }
                    auto const search = [&](routing::query const& sq,
                                            direction const d) {
                      return *routing::raptor_search<Criteria>(
                                  tt, rtt_ptr, w->ss_, *w->rs_, sq, d)
                                  .journeys_;
                    };
                    if (check_backward) {
                      report(
                          i,
                          backward_problems(
                              tt, rtt_ptr, qs[i].q_, c.res_[i],
                              [&](routing::query const& bq) {
                                auto const& m = c.mc_criteria_;
                                return utl::get_or_create(
                                    bwd_cache[i],
                                    std::tuple{m.non_transit_, m.avoided_modes_,
                                               m.mode_switches_, bq.start_time_,
                                               bq.max_travel_time_,
                                               bq.max_transfers_},
                                    [&] { return search(bq, flip(dir)); });
                              },
                              c.label_),
                          missing);
                    }
                    if (ontrip) {
                      report(i,
                             ontrip_problems(
                                 tt, qs[i].q_, dir, c.res_[i],
                                 [&](routing::query const& rq) {
                                   return search(rq, dir);
                                 },
                                 c.label_),
                             ontrip_misses);
                    }
                  },
                  utl::noop_progress_update{},
                  utl::parallel_error_strategy::QUIT_EXEC, n_threads);
            };
#if defined(NIGIRI_CUDA)
            if (gpu_tt.has_value()) {
              check.template operator()<routing::gpu::gpu_raptor_state>(
                  std::ranges::max(gpu_states_v), *gpu_tt, mc_limits);
              return;
            }
#endif
            check.template operator()<routing::raptor_state>(
                std::ranges::max(threads_v));
          });
          if (check_backward) {
            summary.push_back(fmt::format("{:<24} backward: missing={:<4} {}",
                                          c.label_, missing.load(),
                                          missing == 0U ? "PASS" : "FAIL"));
            total += missing;
          }
          if (ontrip) {
            summary.push_back(fmt::format(
                "{:<24} on-trip: mismatches={:<4} {}", c.label_,
                ontrip_misses.load(), ontrip_misses == 0U ? "PASS" : "FAIL"));
            total += ontrip_misses;
          }
        }
      }
      auto const is_range = [&](result_set const& c) {
        return !is_mcraptor(c) && !is_bmrapp(c) && !c.pong_;
      };
      auto const push = [&](result_set const& x, result_set const& y,
                            routing::check_result const& d) {
        summary.push_back(fmt::format(
            "{:<24} vs {:<24} n={:<6} mismatches={:<4} {} ({} journeys "
            "compared, {} with other legs)",
            x.label_, y.label_, qs.size(), d.mismatches_,
            d.mismatches_ == 0U ? "PASS" : "FAIL", d.compared_, d.other_legs_));
        total += d.mismatches_;
      };
      for (auto a = std::size_t{0U}; a < cells.size(); ++a) {
        for (auto b = a + 1U; b < cells.size(); ++b) {
          auto const& x = cells[a];
          auto const& y = cells[b];
          if (x.algo_ == y.algo_) {
            push(x, y, compare_same(x, y, qs, dir, false));
            continue;
          }
          if (x.mc_criteria_ == routing::mc_crits{} &&
              y.mc_criteria_ == routing::mc_crits{} &&
              ((is_mcraptor(x) && is_range(y)) ||
               (is_range(x) && is_mcraptor(y)))) {
            push(x, y, compare_same(x, y, qs, dir, false));
            continue;
          }
          if (!is_bmrapp(x) && !is_bmrapp(y) &&
              ((x.pong_ && is_range(y)) || (is_range(x) && y.pong_))) {
            push(x, y, compare_same(x, y, qs, dir, true));
          }
          auto const& bm = is_bmrapp(cells[a]) ? cells[a] : cells[b];
          auto const& ref = is_bmrapp(cells[a]) ? cells[b] : cells[a];
          if (is_bmrapp(bm) && is_mcraptor(ref) &&
              bm.mc_criteria_.is_subset_of(ref.mc_criteria_)) {
            push(bm, ref, check_all(bm, ref, [&](std::size_t const i) {
                   return restricted_problems(bm.res_[i], bm.intervals_[i],
                                              ref.res_[i], ref.intervals_[i],
                                              dir, bm.mc_criteria_, bm.label_,
                                              ref.label_);
                 }));
            continue;
          }
          // two restricted sets have no subset relation (the restriction is
          // not closed under dominance): bmrapp only compares with 2-criteria
          // cells here
          if (is_bmrapp(x) || is_bmrapp(y)) {
            // bmrapp against a 2-criteria cell (plain bmrapp, too): their
            // intervals differ (mc variants count towards min_connection_count)
            auto const& bm =
                is_bmrapp(x) &&
                        (!is_bmrapp(y) || x.mc_criteria_ != routing::mc_crits{})
                    ? x
                    : y;
            auto const& other = &bm == &x ? y : x;
            if (other.mc_criteria_ == routing::mc_crits{}) {
              push(bm, other, check_all(bm, other, [&](std::size_t const i) {
                     return bmrapp_problems(
                         tt, qs[i].q_, dir, bm.res_[i], bm.intervals_[i],
                         other.res_[i], other.intervals_[i],
                         gs.min_connection_count_, bm.label_, other.label_);
                   }));
            }
            continue;
          }
          if (!x.mc_criteria_.is_subset_of(y.mc_criteria_) &&
              !y.mc_criteria_.is_subset_of(x.mc_criteria_)) {
            continue;  // criteria not nested: not comparable
          }
          auto const crits = x.mc_criteria_.is_subset_of(y.mc_criteria_)
                                 ? x.mc_criteria_
                                 : y.mc_criteria_;
          push(x, y, check_all(x, y, [&](std::size_t const i) {
                 return front_problems(tt, qs[i].q_, dir, x.res_[i], y.res_[i],
                                       crits, x.pong_ != y.pong_,
                                       gs.min_connection_count_, x.label_,
                                       y.label_);
               }));
        }
      }
    }
  }

  std::cout << "\n=== SUMMARY ===\n";
  for (auto const& s : summary) {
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
      auto const latency =
          i < qa_cell->latencies_.size() ? qa_cell->latencies_[i] : 0.0;
      bm_crit.qc_.emplace_back(
          i,
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::duration<double, std::milli>{
                  std::max(latency, 0.0)}),
          jc);
    }
    bm_crit.write(qa_path);
  }

  return total == 0U ? 0 : 1;
}
