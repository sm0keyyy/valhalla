#ifndef VALHALLA_BALDR_TILE_REGION_H_
#define VALHALLA_BALDR_TILE_REGION_H_

// CarVitals fork (speed wave 2, V-1): tile-region residency.
//
// A fuel isochrone expands over a few hundred km of the road graph. With the tile tar
// (~22 GB) mmap'd and VALHALLA_TILE_RECLAIM=dontneed dropping the mapping after every
// request, each cold call re-reads its tiles from disk (165k major faults over 3 calls).
// This module keeps a *region* of the tar resident instead:
//
//   * PlanRegion()  — pure planning. From env-supplied centers it lists the level 0/1
//                     tiles within VALHALLA_REGION_RADIUS_KM and the level 2 tiles within
//                     VALHALLA_REGION_LOCAL_RADIUS_KM, looks each up in the tar index,
//                     fills VALHALLA_REGION_MAX_BYTES in the order L0 -> L1 -> L2 (nearest
//                     first inside a level) and merges the result into page-aligned ranges.
//   * TileRegion    — process-wide pin. Built once (std::call_once) on the first
//                     tile_extract construction; a background thread mlocks the ranges
//                     through its own read-only mapping of the tar.
//   * Reclaim and prefetch helpers used by GraphReader (per-request reclaim skips the
//                     locked ranges; isochrone prefetch skips tiles that are already locked).
//
// Everything is off unless VALHALLA_REGION_MAX_BYTES, VALHALLA_REGION_RADIUS_KM and
// VALHALLA_REGION_CENTERS are all set. No tile-format change.

#include <valhalla/baldr/graphid.h>
#include <valhalla/midgard/aabb2.h>
#include <valhalla/midgard/pointll.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace valhalla {
namespace baldr {

// A byte range inside the tar mapping.
struct ByteRange {
  uint64_t offset = 0;
  uint64_t length = 0;

  uint64_t end() const {
    return offset + length;
  }
  bool operator==(const ByteRange&) const = default;
};

// Where a tile lives in the tar. offset/size are the tile data, not its 512-byte tar header.
struct TileExtent {
  uint64_t offset = 0;
  uint64_t size = 0;
};

// Tile base GraphId value (level + tileid, id = 0) -> its extent in the tar.
using TileExtentMap = std::unordered_map<uint64_t, TileExtent>;

// A listed tile and its distance (meters) to the nearest center/origin.
struct RegionTile {
  GraphId id;
  double dist_m = 0;
};

// Ceilings on the env knobs. The operator's ruling caps the pinned region at 8 GB; a larger
// VALHALLA_REGION_MAX_BYTES (or prefetch cap) is rejected, not clamped. The radius ceiling is
// half the Earth's circumference, so anything bigger is a typo.
constexpr uint64_t kMaxRegionBytes = 8000000000ull;
constexpr double kMaxRegionRadiusKm = 20100.0;

struct RegionConfig {
  std::vector<midgard::PointLL> centers; // VALHALLA_REGION_CENTERS "lat,lon;lat,lon"
  double radius_km = 0;                  // VALHALLA_REGION_RADIUS_KM: level 0 + 1 (0 = off)
  double local_radius_km = 40;           // VALHALLA_REGION_LOCAL_RADIUS_KM: level 2
  uint64_t max_bytes = 0;                // VALHALLA_REGION_MAX_BYTES (0 = off)
  bool dry_run = false;                  // VALHALLA_REGION_DRY_RUN: log the plan, pin nothing
  uint64_t page_size = 4096;             // sysconf(_SC_PAGESIZE) from FromEnv()

  bool enabled() const {
    return max_bytes > 0 && radius_km > 0 && !centers.empty();
  }

  static RegionConfig FromEnv();
  // "lat,lon;lat,lon" -> centers. Malformed or out-of-range entries are skipped; `skipped`
  // (optional) counts them. FromEnv() turns the region off when any entry was skipped.
  static std::vector<midgard::PointLL> ParseCenters(const std::string& text,
                                                    size_t* skipped = nullptr);
};

struct RegionPlan {
  // Merged, page-aligned, sorted byte ranges to pin.
  std::vector<ByteRange> ranges;
  // Per level 0..2: planned tiles and their page-aligned footprint. The footprint is the
  // figure charged against the cap, so it can exceed the merged size of the ranges.
  std::array<size_t, 3> tiles{};
  std::array<uint64_t, 3> bytes{};
  // Sum of ranges (exact, after merging). Never exceeds the cap.
  uint64_t pinned_bytes = 0;
  // Tiles that did not fit under the cap, and their footprint.
  size_t skipped_tiles = 0;
  uint64_t skipped_bytes = 0;
  // Tiles listed by geometry but absent from the tar index.
  size_t missing_tiles = 0;

  // "region plan: L0 n/bytes, L1 ..., L2 ..., pinned ..., skipped ..." (one log line).
  std::string Summary(const RegionConfig& cfg) const;
};

// A byte count from the env; accepts "8e9" and "8000000000". `def` when unset or empty. A
// malformed, negative or non-finite value, or one above kMaxRegionBytes, logs an ERROR and
// returns 0 (feature off).
uint64_t EnvByteCount(const char* name, uint64_t def = 0);

// Great-circle distance in meters from `from` to the nearest point of the tile's bbox
// (0 when `from` is inside the tile).
double DistanceToTileM(const GraphId& tile, const midgard::PointLL& from);

// Tiles of `level` whose bbox lies within radius_km of any center. Nearest first (ties by
// tile id). Each tile appears once, with its distance to the nearest center.
std::vector<RegionTile> ListTilesNear(const std::vector<midgard::PointLL>& centers,
                                      double radius_km,
                                      uint8_t level);

// Tiles of `level` whose bbox meets `bbox`. Nearest first to any origin (ties by tile id).
std::vector<RegionTile> ListTilesInBBox(const midgard::AABB2<midgard::PointLL>& bbox,
                                        uint8_t level,
                                        const std::vector<midgard::PointLL>& origins);

// Align each range outward to page boundaries, drop empty ones, sort, and coalesce ranges
// that overlap or touch.
std::vector<ByteRange> MergeRanges(std::vector<ByteRange> ranges, uint64_t page_size);

// The gaps of `merged` (sorted, non-overlapping) inside [0, total). Ranges past `total`
// are clipped. Empty `merged` yields the whole [0, total).
std::vector<ByteRange> ComplementRanges(std::span<const ByteRange> merged, uint64_t total);

// True when [offset, offset+length) lies inside one range of `merged` (sorted, merged).
bool RangesCover(std::span<const ByteRange> merged, uint64_t offset, uint64_t length);

// The parts of `r` that lie inside `merged` (sorted, non-overlapping), in order. GraphReader
// passes the gaps between locked ranges to get exactly the unlocked part of a tile's pages.
std::vector<ByteRange> IntersectRange(std::span<const ByteRange> merged, ByteRange r);

// Disjoint byte ranges that report how much of a new range they do not cover yet. The
// prefetch charges its byte budget with Uncovered(), so a page shared by two tiles, or already
// advised, is charged once.
class RangeSet {
public:
  uint64_t Uncovered(ByteRange r) const;
  void Add(ByteRange r); // merges with overlapping and touching ranges
  std::vector<ByteRange> Ranges() const;

private:
  std::map<uint64_t, uint64_t> ranges_; // start -> end
};

// Page-align [offset, offset+size) outward, clamped to the archive size rounded up to a page.
ByteRange AlignToPages(uint64_t offset, uint64_t size, uint64_t page_size, uint64_t archive_size);

// Build the plan: L0, then L1, then L2, each nearest-first, until the next tile's footprint
// would pass cfg.max_bytes. That tile and every later one are skipped. `archive_size` is the
// tar size in bytes.
RegionPlan PlanRegion(const RegionConfig& cfg, const TileExtentMap& extents, uint64_t archive_size);

// Process-wide pinned region. Created at most once per process and never destroyed: the
// background mlock thread and the static pointer both outlive every static destructor, so
// process exit cannot race the pin.
class TileRegion {
public:
  // Called from every tile_extract_t construction; only the first call does any work
  // (std::call_once). Reads the env, plans, logs the plan and, unless dry-run, starts the
  // background pin. Never throws and never blocks on I/O. `base` is the start of the tar
  // mapping and `tiles` the loaded index (tile base -> pointer into that mapping, size).
  static void Init(const std::string& tar_file,
                   const char* base,
                   uint64_t tar_size,
                   const std::unordered_map<uint64_t, std::pair<char*, size_t>>& tiles) noexcept;

  // The pinned region, or nullptr when the region is off, dry-run, or not yet initialised.
  static const TileRegion* Get();

  const std::string& tar_file() const {
    return tar_file_;
  }
  uint64_t tar_size() const {
    return tar_size_;
  }
  const std::vector<ByteRange>& ranges() const {
    return ranges_;
  }
  // Number of leading ranges() that mlock has completed (the pin runs in order).
  size_t locked_ranges() const {
    return locked_.load(std::memory_order_acquire);
  }
  // Gaps of the locked ranges inside [0, tar_size): what the per-request reclaim may drop.
  // With nothing locked yet this is the whole archive. Cached until locked_ranges() moves.
  std::shared_ptr<const std::vector<ByteRange>> ReclaimRanges() const;

private:
  TileRegion(std::string tar_file, uint64_t tar_size, RegionPlan plan);
  void Pin();

  const std::string tar_file_;
  const uint64_t tar_size_;
  const std::vector<ByteRange> ranges_;
  const uint64_t planned_bytes_;
  std::atomic<size_t> locked_{0};

  mutable std::mutex gaps_mutex_;
  mutable std::shared_ptr<const std::vector<ByteRange>> gaps_;
  mutable size_t gaps_for_ = static_cast<size_t>(-1);
};

} // namespace baldr
} // namespace valhalla

#endif // VALHALLA_BALDR_TILE_REGION_H_
