#include "baldr/tile_region.h"

#include "baldr/tilehierarchy.h"
#include "midgard/logging.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace valhalla::midgard;

namespace valhalla {
namespace baldr {

namespace {

constexpr double kEarthRadiusM = 6371008.8;
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
// Kilometers per degree of latitude, rounded down so bbox pre-filters never under-cover.
constexpr double kKmPerDegLat = 110.5;

// The first region built in this process. Never freed (see TileRegion).
std::atomic<const TileRegion*> g_region{nullptr};

double Haversine(double lat1, double lon1, double lat2, double lon2) {
  const double dlat = (lat2 - lat1) * kDegToRad;
  const double dlon = (lon2 - lon1) * kDegToRad;
  const double a = std::sin(dlat / 2) * std::sin(dlat / 2) +
                   std::cos(lat1 * kDegToRad) * std::cos(lat2 * kDegToRad) * std::sin(dlon / 2) *
                       std::sin(dlon / 2);
  return 2 * kEarthRadiusM * std::asin(std::min(1.0, std::sqrt(a)));
}

bool Truthy(const char* text) {
  if (!text) {
    return false;
  }
  const std::string v(text);
  return !(v.empty() || v == "0" || v == "false" || v == "off" || v == "no");
}

// Non-negative finite number from the env (accepts "8e9" and "8000000000"), else `def`.
double EnvNumber(const char* name, double def) {
  const char* e = std::getenv(name);
  if (!e || !*e) {
    return def;
  }
  char* end = nullptr;
  const double v = std::strtod(e, &end);
  if (end == e || !std::isfinite(v) || v < 0) {
    return def;
  }
  return v;
}

// Bounding box (degrees, clamped to the world) that covers a circle of radius_km around c.
AABB2<PointLL> CircleBBox(const PointLL& c, double radius_km) {
  const double dlat = radius_km / kKmPerDegLat + 1e-4;
  const double lat_far = std::min(89.9, std::abs(c.lat()) + dlat);
  const double dlon = std::min(180.0, radius_km / (kKmPerDegLat * std::cos(lat_far * kDegToRad)) + 1e-4);
  const double minlat = std::max(-90.0, c.lat() - dlat);
  const double maxlat = std::min(90.0, c.lat() + dlat);
  const double minlon = std::max(-180.0, c.lng() - dlon);
  const double maxlon = std::min(180.0, c.lng() + dlon);
  return AABB2<PointLL>(minlon, minlat, maxlon, maxlat);
}

std::vector<RegionTile> SortedTiles(const std::unordered_map<uint64_t, RegionTile>& tiles) {
  std::vector<RegionTile> out;
  out.reserve(tiles.size());
  for (const auto& kv : tiles) {
    out.push_back(kv.second);
  }
  std::sort(out.begin(), out.end(), [](const RegionTile& a, const RegionTile& b) {
    return a.dist_m != b.dist_m ? a.dist_m < b.dist_m : a.id.value < b.id.value;
  });
  return out;
}

uint64_t SumLength(const std::vector<ByteRange>& ranges) {
  uint64_t total = 0;
  for (const auto& r : ranges) {
    total += r.length;
  }
  return total;
}

} // namespace

// ---------------------------------------------------------------------------------------
// Config

std::vector<PointLL> RegionConfig::ParseCenters(const std::string& text) {
  std::vector<PointLL> centers;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t semi = text.find(';', pos);
    if (semi == std::string::npos) {
      semi = text.size();
    }
    const std::string item = text.substr(pos, semi - pos);
    pos = semi + 1;
    const size_t comma = item.find(',');
    if (comma == std::string::npos) {
      continue;
    }
    char* end_lat = nullptr;
    char* end_lon = nullptr;
    const std::string lat_text = item.substr(0, comma);
    const std::string lon_text = item.substr(comma + 1);
    const double lat = std::strtod(lat_text.c_str(), &end_lat);
    const double lon = std::strtod(lon_text.c_str(), &end_lon);
    if (end_lat == lat_text.c_str() || end_lon == lon_text.c_str() || !std::isfinite(lat) ||
        !std::isfinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
      continue;
    }
    centers.emplace_back(lon, lat); // PointLL is (lng, lat)
  }
  return centers;
}

RegionConfig RegionConfig::FromEnv() {
  RegionConfig cfg;
  if (const char* e = std::getenv("VALHALLA_REGION_CENTERS")) {
    cfg.centers = ParseCenters(e);
  }
  cfg.radius_km = EnvNumber("VALHALLA_REGION_RADIUS_KM", 0);
  cfg.local_radius_km = EnvNumber("VALHALLA_REGION_LOCAL_RADIUS_KM", 40);
  cfg.max_bytes = static_cast<uint64_t>(EnvNumber("VALHALLA_REGION_MAX_BYTES", 0));
  cfg.dry_run = Truthy(std::getenv("VALHALLA_REGION_DRY_RUN"));
  const long page = ::sysconf(_SC_PAGESIZE);
  cfg.page_size = page > 0 ? static_cast<uint64_t>(page) : 4096;
  return cfg;
}

uint64_t EnvByteCount(const char* name, uint64_t def) {
  return static_cast<uint64_t>(EnvNumber(name, static_cast<double>(def)));
}

// ---------------------------------------------------------------------------------------
// Geometry

double DistanceToTileM(const GraphId& tile, const PointLL& from) {
  const AABB2<PointLL> bb = TileHierarchy::GetGraphIdBoundingBox(tile);
  const double lat = from.lat();
  const double lon = from.lng();
  const double clat = std::clamp(lat, bb.miny(), bb.maxy());
  const double clon = std::clamp(lon, bb.minx(), bb.maxx());
  double best = Haversine(lat, lon, clat, clon);
  // Off the east/west edge the nearest point of that meridian sits slightly poleward of the
  // point's own latitude: tan(phi') = tan(phi) / cos(dlon). Only matters for the wide level 0
  // and 1 tiles at the rim of a 500 km circle, but it keeps the pre-filter conservative.
  if (clon != lon) {
    const double dlon = (lon - clon) * kDegToRad;
    const double c = std::cos(dlon);
    if (c > 1e-6) {
      const double phi = std::atan(std::tan(lat * kDegToRad) / c) / kDegToRad;
      const double plat = std::clamp(phi, bb.miny(), bb.maxy());
      best = std::min(best, Haversine(lat, lon, plat, clon));
    }
  }
  return best;
}

std::vector<RegionTile> ListTilesNear(const std::vector<PointLL>& centers,
                                      double radius_km,
                                      uint8_t level) {
  if (radius_km <= 0 || level >= TileHierarchy::levels().size()) {
    return {};
  }
  const double radius_m = radius_km * 1000.0;
  std::unordered_map<uint64_t, RegionTile> found;
  for (const auto& center : centers) {
    for (const auto& id : TileHierarchy::GetGraphIds(CircleBBox(center, radius_km), level)) {
      const double d = DistanceToTileM(id, center);
      if (d > radius_m) {
        continue;
      }
      auto [it, inserted] = found.try_emplace(id.value, RegionTile{id, d});
      if (!inserted && d < it->second.dist_m) {
        it->second.dist_m = d;
      }
    }
  }
  return SortedTiles(found);
}

std::vector<RegionTile> ListTilesInBBox(const AABB2<PointLL>& bbox,
                                        uint8_t level,
                                        const std::vector<PointLL>& origins) {
  if (level >= TileHierarchy::levels().size()) {
    return {};
  }
  // Tiles::TileList clips to the world, but clamp here too so a padded isotile can never
  // hand it an inverted or out-of-range box.
  const AABB2<PointLL> clipped(std::max(-180.0, bbox.minx()), std::max(-90.0, bbox.miny()),
                               std::min(180.0, bbox.maxx()), std::min(90.0, bbox.maxy()));
  if (clipped.minx() > clipped.maxx() || clipped.miny() > clipped.maxy()) {
    return {};
  }
  std::unordered_map<uint64_t, RegionTile> found;
  for (const auto& id : TileHierarchy::GetGraphIds(clipped, level)) {
    double d = 0;
    if (!origins.empty()) {
      d = DistanceToTileM(id, origins.front());
      for (size_t i = 1; i < origins.size(); ++i) {
        d = std::min(d, DistanceToTileM(id, origins[i]));
      }
    }
    found.try_emplace(id.value, RegionTile{id, d});
  }
  return SortedTiles(found);
}

// ---------------------------------------------------------------------------------------
// Ranges

std::vector<ByteRange> MergeRanges(std::vector<ByteRange> ranges, uint64_t page_size) {
  if (page_size == 0) {
    page_size = 1;
  }
  std::vector<ByteRange> aligned;
  aligned.reserve(ranges.size());
  for (const auto& r : ranges) {
    if (r.length == 0) {
      continue;
    }
    const uint64_t start = r.offset / page_size * page_size;
    const uint64_t end = (r.end() + page_size - 1) / page_size * page_size;
    aligned.push_back({start, end - start});
  }
  std::sort(aligned.begin(), aligned.end(),
            [](const ByteRange& a, const ByteRange& b) { return a.offset < b.offset; });
  std::vector<ByteRange> merged;
  merged.reserve(aligned.size());
  for (const auto& r : aligned) {
    if (!merged.empty() && r.offset <= merged.back().end()) {
      const uint64_t end = std::max(merged.back().end(), r.end());
      merged.back().length = end - merged.back().offset;
    } else {
      merged.push_back(r);
    }
  }
  return merged;
}

std::vector<ByteRange> ComplementRanges(std::span<const ByteRange> merged, uint64_t total) {
  std::vector<ByteRange> gaps;
  uint64_t cursor = 0;
  for (const auto& r : merged) {
    if (r.offset >= total) {
      break;
    }
    if (r.offset > cursor) {
      gaps.push_back({cursor, r.offset - cursor});
    }
    cursor = std::max(cursor, std::min(r.end(), total));
  }
  if (cursor < total) {
    gaps.push_back({cursor, total - cursor});
  }
  return gaps;
}

bool RangesCover(std::span<const ByteRange> merged, uint64_t offset, uint64_t length) {
  if (length == 0) {
    return true;
  }
  // First range that starts after `offset`; the candidate is the one before it.
  auto it = std::upper_bound(merged.begin(), merged.end(), offset,
                             [](uint64_t value, const ByteRange& r) { return value < r.offset; });
  if (it == merged.begin()) {
    return false;
  }
  --it;
  return it->offset <= offset && offset + length <= it->end();
}

ByteRange AlignToPages(uint64_t offset, uint64_t size, uint64_t page_size, uint64_t archive_size) {
  if (page_size == 0) {
    page_size = 1;
  }
  const uint64_t start = offset / page_size * page_size;
  const uint64_t limit = (archive_size + page_size - 1) / page_size * page_size;
  uint64_t end = (offset + size + page_size - 1) / page_size * page_size;
  end = std::min(end, limit);
  if (end < start) {
    end = start;
  }
  return {start, end - start};
}

// ---------------------------------------------------------------------------------------
// Plan

RegionPlan PlanRegion(const RegionConfig& cfg, const TileExtentMap& extents, uint64_t archive_size) {
  RegionPlan plan;
  if (!cfg.enabled()) {
    return plan;
  }
  std::vector<ByteRange> raw;
  uint64_t used = 0;
  bool full = false;
  for (uint8_t level = 0; level < 3; ++level) {
    const double radius_km = level < 2 ? cfg.radius_km : cfg.local_radius_km;
    for (const auto& tile : ListTilesNear(cfg.centers, radius_km, level)) {
      const auto it = extents.find(tile.id.value);
      if (it == extents.end()) {
        ++plan.missing_tiles;
        continue;
      }
      const ByteRange r =
          AlignToPages(it->second.offset, it->second.size, cfg.page_size, archive_size);
      if (r.length == 0) {
        continue;
      }
      // Priority order: once one tile does not fit, everything after it is skipped, so a
      // later, smaller tile never jumps ahead of a nearer one.
      if (full || used + r.length > cfg.max_bytes) {
        full = true;
        ++plan.skipped_tiles;
        plan.skipped_bytes += r.length;
        continue;
      }
      used += r.length;
      raw.push_back(r);
      ++plan.tiles[level];
      plan.bytes[level] += r.length;
    }
  }
  plan.ranges = MergeRanges(std::move(raw), cfg.page_size);
  plan.pinned_bytes = SumLength(plan.ranges);
  return plan;
}

std::string RegionPlan::Summary(const RegionConfig& cfg) const {
  return std::format("region plan: L0 {}/{}, L1 {}/{}, L2 {}/{} (tiles/bytes), pinned {} bytes in {} "
                     "ranges, skipped {} tiles ({} bytes), missing {} tiles, cap {} bytes, "
                     "centers {}, radius {} km, local radius {} km, dry_run {}",
                     tiles[0], bytes[0], tiles[1], bytes[1], tiles[2], bytes[2], pinned_bytes,
                     ranges.size(), skipped_tiles, skipped_bytes, missing_tiles, cfg.max_bytes,
                     cfg.centers.size(), cfg.radius_km, cfg.local_radius_km, cfg.dry_run ? 1 : 0);
}

// ---------------------------------------------------------------------------------------
// Process-wide pin

TileRegion::TileRegion(std::string tar_file, uint64_t tar_size, RegionPlan plan)
    : tar_file_(std::move(tar_file)), tar_size_(tar_size), ranges_(std::move(plan.ranges)),
      planned_bytes_(plan.pinned_bytes) {
}

const TileRegion* TileRegion::Get() {
  return g_region.load(std::memory_order_acquire);
}

bool TileRegion::IsLocked(uint64_t offset, uint64_t length) const {
  return RangesCover(std::span<const ByteRange>(ranges_.data(), locked_ranges()), offset, length);
}

std::shared_ptr<const std::vector<ByteRange>> TileRegion::ReclaimRanges() const {
  const size_t n = locked_ranges();
  std::lock_guard<std::mutex> lock(gaps_mutex_);
  if (!gaps_ || gaps_for_ != n) {
    gaps_ = std::make_shared<const std::vector<ByteRange>>(
        ComplementRanges(std::span<const ByteRange>(ranges_.data(), n), tar_size_));
    gaps_for_ = n;
  }
  return gaps_;
}

// Runs on the background thread. Maps the tar read-only (its own mapping, separate from the
// readers') and mlocks each planned range in order. mlock faults the pages in from disk, so
// this takes as long as reading the region once; the server answers /status meanwhile.
// The mapping is deliberately never unmapped: it must live as long as the locks, i.e. the
// process, and skipping munmap leaves nothing for exit-time destructors to race.
void TileRegion::Pin() {
  const auto started = std::chrono::steady_clock::now();
  uint64_t locked_bytes = 0;
  try {
    const int fd = ::open(tar_file_.c_str(), O_RDONLY);
    if (fd < 0) {
      LOG_ERROR(std::format("region pin failed: open {}: errno={} ({}); serving unpinned", tar_file_,
                            errno, std::strerror(errno)));
      return;
    }
    void* map = ::mmap(nullptr, tar_size_, PROT_READ, MAP_SHARED, fd, 0);
    const int map_errno = errno;
    ::close(fd);
    if (map == MAP_FAILED) {
      LOG_ERROR(std::format("region pin failed: mmap {} bytes: errno={} ({}); serving unpinned",
                            tar_size_, map_errno, std::strerror(map_errno)));
      return;
    }
    const char* base = static_cast<const char*>(map);
    size_t done = 0;
    for (const auto& r : ranges_) {
      if (::mlock(base + r.offset, r.length) != 0) {
        const int e = errno;
        LOG_ERROR(std::format("region pin failed: mlock {} bytes at offset {}: errno={} ({}); locked "
                              "{} of {} bytes, serving continues with the rest unpinned",
                              r.length, r.offset, e, std::strerror(e), locked_bytes, planned_bytes_));
        break;
      }
      locked_bytes += r.length;
      locked_.store(++done, std::memory_order_release);
    }
  } catch (const std::exception& e) {
    LOG_ERROR(std::format("region pin failed: {}; serving continues", e.what()));
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                        .count();
  LOG_INFO(std::format("region pinned: {} bytes of {} planned, {} ms", locked_bytes, planned_bytes_,
                       static_cast<uint64_t>(ms)));
}

void TileRegion::Init(const std::string& tar_file,
                      const char* base,
                      uint64_t tar_size,
                      const std::unordered_map<uint64_t, std::pair<char*, size_t>>& tiles) noexcept {
  static std::once_flag once;
  try {
    std::call_once(once, [&]() {
      const RegionConfig cfg = RegionConfig::FromEnv();
      if (!cfg.enabled()) {
        return;
      }
      TileExtentMap extents;
      extents.reserve(tiles.size());
      for (const auto& kv : tiles) {
        const char* data = kv.second.first;
        if (data < base) {
          continue;
        }
        extents.emplace(kv.first, TileExtent{static_cast<uint64_t>(data - base), kv.second.second});
      }
      RegionPlan plan = PlanRegion(cfg, extents, tar_size);
      LOG_INFO(plan.Summary(cfg));
      if (cfg.dry_run || plan.ranges.empty()) {
        return;
      }
      // Leaked on purpose: the pin thread and Get() callers use it until process exit.
      TileRegion* region = new TileRegion(tar_file, tar_size, std::move(plan));
      g_region.store(region, std::memory_order_release);
      std::thread([region]() { region->Pin(); }).detach();
    });
  } catch (const std::exception& e) {
    LOG_ERROR(std::format("region init failed: {}; serving without a pinned region", e.what()));
  } catch (...) {
    LOG_ERROR("region init failed; serving without a pinned region");
  }
}

} // namespace baldr
} // namespace valhalla
