#include "baldr/tile_region.h"
#include "baldr/tilehierarchy.h"
#include "midgard/aabb2.h"
#include "midgard/pointll.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace valhalla::baldr;
using namespace valhalla::midgard;

namespace {

constexpr uint64_t kPage = 4096;
// PointLL is (lng, lat).
const PointLL kDetroit(-83.555, 42.662);

const char* const kEnvNames[] = {"VALHALLA_REGION_CENTERS", "VALHALLA_REGION_RADIUS_KM",
                                 "VALHALLA_REGION_LOCAL_RADIUS_KM", "VALHALLA_REGION_MAX_BYTES",
                                 "VALHALLA_REGION_DRY_RUN"};

void clear_env() {
  for (const char* name : kEnvNames) {
    ::unsetenv(name);
  }
}

// Every tile the plan can see gets 8 pages of data, at its own slot with 2 pages of gap on both
// sides, so no two tiles touch and the ranges never merge. A tile therefore costs exactly
// 8 * kPage in the cap and in the pinned bytes.
constexpr uint64_t kTilePages = 8;
constexpr uint64_t kTileBytes = kTilePages * kPage;

struct Synthetic {
  RegionConfig cfg;
  TileExtentMap extents;
  std::array<std::vector<RegionTile>, 3> listed;
  uint64_t archive_size = 0;
};

Synthetic make_synthetic(double radius_km, double local_radius_km, uint64_t max_bytes) {
  Synthetic s;
  s.cfg.centers = {kDetroit};
  s.cfg.radius_km = radius_km;
  s.cfg.local_radius_km = local_radius_km;
  s.cfg.max_bytes = max_bytes;
  s.cfg.page_size = kPage;
  uint64_t slot = 0;
  for (int level = 0; level < 3; ++level) {
    const double radius = level < 2 ? radius_km : local_radius_km;
    s.listed[level] = ListTilesNear(s.cfg.centers, radius, static_cast<uint8_t>(level));
    for (const auto& t : s.listed[level]) {
      s.extents[t.id.value] = TileExtent{(slot * 12 + 2) * kPage, kTileBytes};
      ++slot;
    }
  }
  s.archive_size = (slot * 12 + 2) * kPage;
  return s;
}

TEST(TileRegion, ParseCenters) {
  const auto centers = RegionConfig::ParseCenters("42.662,-83.555;41.5,-81.7");
  ASSERT_EQ(centers.size(), 2u);
  EXPECT_DOUBLE_EQ(centers[0].lat(), 42.662);
  EXPECT_DOUBLE_EQ(centers[0].lng(), -83.555);
  EXPECT_DOUBLE_EQ(centers[1].lat(), 41.5);
  EXPECT_DOUBLE_EQ(centers[1].lng(), -81.7);

  EXPECT_TRUE(RegionConfig::ParseCenters("").empty());
  // Malformed, out-of-range and empty entries are skipped; the two good ones stay.
  EXPECT_EQ(RegionConfig::ParseCenters("42,-83;bogus;91,0;10,181;;1,2").size(), 2u);

  // Each number must be consumed entirely; whitespace around it is fine.
  size_t skipped = 0;
  const auto spaced = RegionConfig::ParseCenters(" 42.662 , -83.555 ;\t41.5,-81.7\t", &skipped);
  EXPECT_EQ(spaced.size(), 2u);
  EXPECT_EQ(skipped, 0u);
  skipped = 0;
  const auto bad = RegionConfig::ParseCenters("42.6x,-83;42,-83,5;42,-83x;42,;,-83;   ,   ;1e,2", &skipped);
  EXPECT_TRUE(bad.empty());
  EXPECT_EQ(skipped, 7u);
  ::setenv("VALHALLA_REGION_CENTERS", "42.662,-83.555x", 1);
  ::setenv("VALHALLA_REGION_RADIUS_KM", "571", 1);
  ::setenv("VALHALLA_REGION_MAX_BYTES", "8e9", 1);
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());
  clear_env();
}

TEST(TileRegion, ConfigFromEnv) {
  clear_env();
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());

  ::setenv("VALHALLA_REGION_CENTERS", "42.662,-83.555", 1);
  ::setenv("VALHALLA_REGION_RADIUS_KM", "571", 1);
  ::setenv("VALHALLA_REGION_MAX_BYTES", "8e9", 1);
  ::setenv("VALHALLA_REGION_DRY_RUN", "1", 1);
  auto cfg = RegionConfig::FromEnv();
  EXPECT_TRUE(cfg.enabled());
  EXPECT_EQ(cfg.centers.size(), 1u);
  EXPECT_DOUBLE_EQ(cfg.radius_km, 571.0);
  EXPECT_DOUBLE_EQ(cfg.local_radius_km, 40.0); // default
  EXPECT_EQ(cfg.max_bytes, uint64_t{8000000000});
  EXPECT_TRUE(cfg.dry_run);
  EXPECT_GT(cfg.page_size, uint64_t{0});

  ::setenv("VALHALLA_REGION_LOCAL_RADIUS_KM", "25", 1);
  ::setenv("VALHALLA_REGION_DRY_RUN", "0", 1);
  cfg = RegionConfig::FromEnv();
  EXPECT_DOUBLE_EQ(cfg.local_radius_km, 25.0);
  EXPECT_FALSE(cfg.dry_run);

  // Each of the three gates turns the region off on its own.
  ::setenv("VALHALLA_REGION_MAX_BYTES", "0", 1);
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());
  ::setenv("VALHALLA_REGION_MAX_BYTES", "8e9", 1);
  ::setenv("VALHALLA_REGION_RADIUS_KM", "0", 1);
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());
  ::setenv("VALHALLA_REGION_RADIUS_KM", "571", 1);
  ::unsetenv("VALHALLA_REGION_CENTERS");
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());

  EXPECT_EQ(EnvByteCount("VALHALLA_REGION_NO_SUCH_VARIABLE", 7), uint64_t{7});
  clear_env();
}

TEST(TileRegion, DistanceToTile) {
  const GraphId tile = TileHierarchy::GetGraphId(PointLL(-83.5, 42.5), 1); // [-84,-83] x [42,43]
  EXPECT_EQ(DistanceToTileM(tile, PointLL(-83.5, 42.5)), 0.0);
  // One degree of latitude straight north of the top edge: 6371008.8 m * pi / 180.
  EXPECT_NEAR(DistanceToTileM(tile, PointLL(-83.5, 44.0)), 111195.0, 100.0);
  // One degree of longitude east of the east edge, at latitude 42.5.
  EXPECT_NEAR(DistanceToTileM(tile, PointLL(-82.0, 42.5)), 81983.0, 300.0);
}

TEST(TileRegion, ListTilesNearTinyRadiusIsTheContainingTile) {
  for (int l = 0; l < 3; ++l) {
    const auto level = static_cast<uint8_t>(l);
    const auto tiles = ListTilesNear({kDetroit}, 1.0, level);
    ASSERT_EQ(tiles.size(), 1u) << "level " << l;
    EXPECT_EQ(tiles[0].id.value, TileHierarchy::GetGraphId(kDetroit, level).value);
    EXPECT_EQ(tiles[0].dist_m, 0.0);
  }
  EXPECT_TRUE(ListTilesNear({kDetroit}, 0.0, 1).empty());
  EXPECT_TRUE(ListTilesNear({kDetroit}, 10.0, 9).empty()); // no such level
  EXPECT_TRUE(ListTilesNear({}, 10.0, 1).empty());
}

TEST(TileRegion, ListTilesNearMatchesBruteForce) {
  const double radius_km = 150.0;
  const AABB2<PointLL> wide(kDetroit.lng() - 10, kDetroit.lat() - 10, kDetroit.lng() + 10,
                            kDetroit.lat() + 10);
  for (int l = 0; l < 3; ++l) {
    const auto level = static_cast<uint8_t>(l);
    const auto got = ListTilesNear({kDetroit}, radius_km, level);

    std::set<uint64_t> expected;
    for (const auto& id : TileHierarchy::GetGraphIds(wide, level)) {
      if (DistanceToTileM(id, kDetroit) <= radius_km * 1000.0) {
        expected.insert(id.value);
      }
    }
    std::set<uint64_t> have;
    double previous = 0;
    for (const auto& t : got) {
      have.insert(t.id.value);
      EXPECT_LE(t.dist_m, radius_km * 1000.0);
      EXPECT_GE(t.dist_m, previous) << "level " << l << " is not nearest-first";
      previous = t.dist_m;
    }
    EXPECT_EQ(have.size(), got.size()) << "level " << l << " lists a tile twice";
    EXPECT_EQ(have, expected) << "level " << l;
    EXPECT_FALSE(have.empty());
  }
}

TEST(TileRegion, ListTilesNearTwoCentersUnionsAndDedups) {
  const PointLL cleveland(-81.7, 41.5);
  const auto both = ListTilesNear({kDetroit, cleveland}, 60.0, 1);
  std::set<uint64_t> expected;
  for (const auto& t : ListTilesNear({kDetroit}, 60.0, 1)) {
    expected.insert(t.id.value);
  }
  for (const auto& t : ListTilesNear({cleveland}, 60.0, 1)) {
    expected.insert(t.id.value);
  }
  std::set<uint64_t> have;
  for (const auto& t : both) {
    have.insert(t.id.value);
  }
  EXPECT_EQ(have.size(), both.size());
  EXPECT_EQ(have, expected);
}

TEST(TileRegion, ListTilesInBBox) {
  // 0.1 degrees around Detroit stays inside one level 1 tile.
  const AABB2<PointLL> small(kDetroit.lng() - 0.1, kDetroit.lat() - 0.1, kDetroit.lng() + 0.1,
                             kDetroit.lat() + 0.1);
  const auto one = ListTilesInBBox(small, 1, {kDetroit});
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].id.value, TileHierarchy::GetGraphId(kDetroit, 1).value);

  // Straddling the -84 meridian: two level 1 tiles, the one holding Detroit first.
  const AABB2<PointLL> straddle(-84.1, 42.5, -83.9, 42.6);
  const auto two = ListTilesInBBox(straddle, 1, {kDetroit});
  ASSERT_EQ(two.size(), 2u);
  EXPECT_EQ(two[0].id.value, TileHierarchy::GetGraphId(kDetroit, 1).value);
  EXPECT_EQ(two[0].dist_m, 0.0);
  EXPECT_GT(two[1].dist_m, 0.0);

  // A box entirely off the map and a bad level list nothing.
  EXPECT_TRUE(ListTilesInBBox(AABB2<PointLL>(-200.0, -100.0, -190.0, -95.0), 1, {}).empty());
  EXPECT_TRUE(ListTilesInBBox(small, 9, {}).empty());
}

TEST(TileRegion, MergeRanges) {
  // Unsorted, unaligned, overlapping, touching and empty input.
  const auto merged = MergeRanges({{20480, 5},  // [20480, 24576)  touches the next one after alignment
                                   {100, 50},   // [0, 4096)
                                   {20000, 10}, // [16384, 20480)
                                   {4000, 200}, // [0, 8192)       overlaps the first
                                   {9999, 0}},  // empty, dropped
                                  kPage);
  const std::vector<ByteRange> expected = {{0, 8192}, {16384, 8192}};
  EXPECT_EQ(merged, expected);

  EXPECT_TRUE(MergeRanges({}, kPage).empty());
  // Already page aligned and touching: coalesced.
  EXPECT_EQ(MergeRanges({{0, kPage}, {kPage, kPage}}, kPage),
            (std::vector<ByteRange>{{0, 2 * kPage}}));
  // Page aligned with a gap: kept apart.
  EXPECT_EQ(MergeRanges({{0, kPage}, {2 * kPage, kPage}}, kPage),
            (std::vector<ByteRange>{{0, kPage}, {2 * kPage, kPage}}));
}

TEST(TileRegion, AlignToPages) {
  EXPECT_EQ(AlignToPages(5000, 100, kPage, 20000), (ByteRange{4096, 4096}));
  EXPECT_EQ(AlignToPages(4096, 4096, kPage, 20000), (ByteRange{4096, 4096}));
  // Clamped to the archive size rounded up to a page (20000 -> 20480).
  EXPECT_EQ(AlignToPages(19000, 5000, kPage, 20000), (ByteRange{16384, 4096}));
}

TEST(TileRegion, ComplementRanges) {
  // Two locked ranges inside a 20000 byte archive.
  const std::vector<ByteRange> locked = {{4096, 4096}, {12288, 4096}};
  const std::vector<ByteRange> gaps = {{0, 4096}, {8192, 4096}, {16384, 3616}};
  EXPECT_EQ(ComplementRanges(locked, 20000), gaps);

  // Nothing locked: the whole archive may be dropped.
  EXPECT_EQ(ComplementRanges({}, 20000), (std::vector<ByteRange>{{0, 20000}}));
  // A range at the very start and one running to the end leave only the middle.
  const std::vector<ByteRange> edges = {{0, 4096}, {16384, 4096}};
  EXPECT_EQ(ComplementRanges(edges, 20480), (std::vector<ByteRange>{{4096, 12288}}));
  // Everything locked: nothing to drop.
  EXPECT_TRUE(ComplementRanges(std::vector<ByteRange>{{0, 20480}}, 20480).empty());
  // A range past the end is clipped away, one straddling it is clipped.
  EXPECT_EQ(ComplementRanges(std::vector<ByteRange>{{4096, 4096}, {40960, 4096}}, 20000),
            (std::vector<ByteRange>{{0, 4096}, {8192, 11808}}));
  EXPECT_EQ(ComplementRanges(std::vector<ByteRange>{{16384, 8192}}, 20000),
            (std::vector<ByteRange>{{0, 16384}}));
}

TEST(TileRegion, ComplementAndRangesPartitionTheArchive) {
  const std::vector<ByteRange> locked = {{4096, 4096}, {12288, 4096}, {32768, 8192}};
  const uint64_t total = 50000;
  const auto gaps = ComplementRanges(locked, total);
  uint64_t covered = 0;
  for (const auto& r : locked) {
    covered += r.length;
  }
  for (const auto& g : gaps) {
    covered += g.length;
    // No gap touches a locked range.
    for (const auto& r : locked) {
      EXPECT_TRUE(g.end() <= r.offset || g.offset >= r.end());
    }
  }
  EXPECT_EQ(covered, total);
}

TEST(TileRegion, RangesCover) {
  const std::vector<ByteRange> ranges = {{4096, 8192}, {20480, 4096}};
  EXPECT_TRUE(RangesCover(ranges, 4096, 8192));
  EXPECT_TRUE(RangesCover(ranges, 5000, 100));
  EXPECT_TRUE(RangesCover(ranges, 20480, 4096));
  EXPECT_FALSE(RangesCover(ranges, 4095, 10));    // starts before
  EXPECT_FALSE(RangesCover(ranges, 12000, 1000)); // runs off the first range
  EXPECT_FALSE(RangesCover(ranges, 14000, 10));   // in the gap
  EXPECT_FALSE(RangesCover(ranges, 24000, 1000)); // runs off the second range
  EXPECT_FALSE(RangesCover(ranges, 100000, 10));  // past everything
  EXPECT_FALSE(RangesCover({}, 0, 10));
}

TEST(TileRegion, PlanFitsWhenTheCapIsLarge) {
  const auto s = make_synthetic(100.0, 30.0, uint64_t{1} << 40);
  const auto plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  size_t total = 0;
  for (int level = 0; level < 3; ++level) {
    ASSERT_FALSE(s.listed[level].empty()) << "level " << level;
    EXPECT_EQ(plan.tiles[level], s.listed[level].size());
    EXPECT_EQ(plan.bytes[level], s.listed[level].size() * kTileBytes);
    total += s.listed[level].size();
    for (const auto& t : s.listed[level]) {
      const auto& e = s.extents.at(t.id.value);
      EXPECT_TRUE(RangesCover(plan.ranges, e.offset, e.size));
    }
  }
  EXPECT_EQ(plan.skipped_tiles, 0u);
  EXPECT_EQ(plan.missing_tiles, 0u);
  EXPECT_EQ(plan.ranges.size(), total);
  EXPECT_EQ(plan.pinned_bytes, total * kTileBytes);
}

TEST(TileRegion, PlanCapFillsLevelsInPriorityOrder) {
  auto s = make_synthetic(100.0, 30.0, 0);
  const size_t n0 = s.listed[0].size();
  const size_t n1 = s.listed[1].size();
  const size_t n2 = s.listed[2].size();
  ASSERT_GE(n0, 1u);
  ASSERT_GE(n1, 4u);
  ASSERT_GE(n2, 1u);

  // Room for all of level 0 and the two nearest level 1 tiles: level 2 gets nothing.
  s.cfg.max_bytes = (n0 + 2) * kTileBytes;
  auto plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  EXPECT_EQ(plan.tiles[0], n0);
  EXPECT_EQ(plan.tiles[1], 2u);
  EXPECT_EQ(plan.tiles[2], 0u);
  EXPECT_EQ(plan.pinned_bytes, (n0 + 2) * kTileBytes);
  EXPECT_LE(plan.pinned_bytes, s.cfg.max_bytes);
  EXPECT_EQ(plan.skipped_tiles, (n1 - 2) + n2);
  EXPECT_EQ(plan.skipped_bytes, ((n1 - 2) + n2) * kTileBytes);
  for (const auto& t : s.listed[0]) {
    const auto& e = s.extents.at(t.id.value);
    EXPECT_TRUE(RangesCover(plan.ranges, e.offset, e.size));
  }
  for (size_t i = 0; i < n1; ++i) {
    const auto& e = s.extents.at(s.listed[1][i].id.value);
    EXPECT_EQ(RangesCover(plan.ranges, e.offset, e.size), i < 2) << "level 1 tile " << i;
  }
  for (const auto& t : s.listed[2]) {
    const auto& e = s.extents.at(t.id.value);
    EXPECT_FALSE(RangesCover(plan.ranges, e.offset, e.size));
  }

  // A cap smaller than level 0 keeps only the nearest level 0 tile and nothing below it.
  s.cfg.max_bytes = kTileBytes;
  plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  EXPECT_EQ(plan.tiles[0], 1u);
  EXPECT_EQ(plan.tiles[1], 0u);
  EXPECT_EQ(plan.tiles[2], 0u);
  EXPECT_EQ(plan.skipped_tiles, (n0 - 1) + n1 + n2);

  // Level 2 is filled by distance too, once levels 0 and 1 are in.
  s.cfg.max_bytes = (n0 + n1 + 1) * kTileBytes;
  plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  EXPECT_EQ(plan.tiles[0], n0);
  EXPECT_EQ(plan.tiles[1], n1);
  EXPECT_EQ(plan.tiles[2], 1u);
  const auto& nearest_l2 = s.extents.at(s.listed[2][0].id.value);
  EXPECT_TRUE(RangesCover(plan.ranges, nearest_l2.offset, nearest_l2.size));
}

TEST(TileRegion, PlanStopsAtTheFirstTileThatDoesNotFit) {
  auto s = make_synthetic(100.0, 30.0, 0);
  const size_t n0 = s.listed[0].size();
  ASSERT_GE(s.listed[1].size(), 5u);
  // The 4th level 1 tile is tiny. It would fit in the space left after the first 2, but a
  // nearer tile (the 3rd) did not, so priority order means it is skipped as well.
  s.extents[s.listed[1][3].id.value].size = kPage;
  s.cfg.max_bytes = (n0 + 2) * kTileBytes + 4 * kPage;
  const auto plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  EXPECT_EQ(plan.tiles[1], 2u);
  EXPECT_EQ(plan.tiles[2], 0u);
  const auto& tiny = s.extents.at(s.listed[1][3].id.value);
  EXPECT_FALSE(RangesCover(plan.ranges, tiny.offset, tiny.size));
}

TEST(TileRegion, PlanCountsTilesMissingFromTheIndex) {
  auto s = make_synthetic(100.0, 30.0, uint64_t{1} << 40);
  ASSERT_GE(s.listed[1].size(), 1u);
  s.extents.erase(s.listed[1][0].id.value);
  const auto plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  EXPECT_EQ(plan.missing_tiles, 1u);
  EXPECT_EQ(plan.tiles[1], s.listed[1].size() - 1);
  EXPECT_EQ(plan.skipped_tiles, 0u);
}

TEST(TileRegion, PlanMergesTilesThatShareAPage) {
  // Two level 1 tiles whose data sits on the same page: one range, charged per tile.
  auto s = make_synthetic(100.0, 0.0, uint64_t{1} << 40);
  ASSERT_GE(s.listed[1].size(), 2u);
  // Far past every synthetic slot, so no other tile touches these pages.
  const uint64_t shared = 100000 * kPage;
  s.extents[s.listed[1][0].id.value] = TileExtent{shared + 100, 1000};
  s.extents[s.listed[1][1].id.value] = TileExtent{shared + 2000, 1000};
  const auto plan = PlanRegion(s.cfg, s.extents, uint64_t{1} << 40);
  EXPECT_TRUE(RangesCover(plan.ranges, shared, kPage));
  EXPECT_EQ(plan.ranges.size(), s.listed[0].size() + s.listed[1].size() - 1);
  // 1 page per tile charged against the cap, but the shared page is pinned once.
  EXPECT_LT(plan.pinned_bytes, plan.bytes[0] + plan.bytes[1] + plan.bytes[2]);
}

TEST(TileRegion, PlanIsEmptyWhenOff) {
  auto s = make_synthetic(100.0, 30.0, 0);
  EXPECT_TRUE(PlanRegion(s.cfg, s.extents, s.archive_size).ranges.empty()); // max_bytes 0
  s.cfg.max_bytes = uint64_t{1} << 40;
  s.cfg.radius_km = 0;
  EXPECT_TRUE(PlanRegion(s.cfg, s.extents, s.archive_size).ranges.empty());
  s.cfg.radius_km = 100;
  s.cfg.centers.clear();
  EXPECT_TRUE(PlanRegion(s.cfg, s.extents, s.archive_size).ranges.empty());
}

TEST(TileRegion, PlanSummaryHasTheLogFields) {
  const auto s = make_synthetic(100.0, 30.0, uint64_t{1} << 40);
  const auto plan = PlanRegion(s.cfg, s.extents, s.archive_size);
  const std::string line = plan.Summary(s.cfg);
  EXPECT_EQ(line.rfind("region plan: L0 ", 0), 0u);
  for (const char* field : {", L1 ", ", L2 ", "pinned ", "skipped "}) {
    EXPECT_NE(line.find(field), std::string::npos) << field;
  }
}

TEST(TileRegion, ConfigRejectsBadValues) {
  clear_env();
  ::setenv("VALHALLA_REGION_CENTERS", "42.662,-83.555", 1);
  ::setenv("VALHALLA_REGION_RADIUS_KM", "571", 1);
  // The 8e9 ceiling is inclusive; everything above it, and every malformed number, turns
  // the region off instead of being clamped, truncated or read as zero.
  for (const char* ok : {"8e9", "8000000000", "1"}) {
    ::setenv("VALHALLA_REGION_MAX_BYTES", ok, 1);
    EXPECT_TRUE(RegionConfig::FromEnv().enabled()) << ok;
  }
  EXPECT_EQ(kMaxRegionBytes, uint64_t{8000000000});
  for (const char* bad : {"9e9", "8000000001", "1e30", "1e400", "abc", "-5", "8e9x", "nan", "inf", "8e9 "}) {
    ::setenv("VALHALLA_REGION_MAX_BYTES", bad, 1);
    const auto cfg = RegionConfig::FromEnv();
    EXPECT_FALSE(cfg.enabled()) << bad;
    EXPECT_EQ(cfg.max_bytes, uint64_t{0}) << bad;
  }

  ::setenv("VALHALLA_REGION_MAX_BYTES", "8e9", 1);
  for (const char* bad : {"abc", "-1", "20101", "5km"}) {
    ::setenv("VALHALLA_REGION_RADIUS_KM", bad, 1);
    EXPECT_FALSE(RegionConfig::FromEnv().enabled()) << "radius " << bad;
  }
  ::setenv("VALHALLA_REGION_RADIUS_KM", "571", 1);
  for (const char* bad : {"abc", "-3", "99999"}) {
    ::setenv("VALHALLA_REGION_LOCAL_RADIUS_KM", bad, 1);
    EXPECT_FALSE(RegionConfig::FromEnv().enabled()) << "local radius " << bad;
  }
  ::unsetenv("VALHALLA_REGION_LOCAL_RADIUS_KM");
  EXPECT_TRUE(RegionConfig::FromEnv().enabled());

  // One malformed center disables the region even though another one parses.
  ::setenv("VALHALLA_REGION_CENTERS", "42.662,-83.555;bogus", 1);
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());
  ::setenv("VALHALLA_REGION_CENTERS", "42.662,-83.555;95,0", 1);
  EXPECT_FALSE(RegionConfig::FromEnv().enabled());

  // The prefetch cap shares the parser and the ceiling.
  ::setenv("VALHALLA_ISO_PREFETCH_MAX_BYTES", "2e9", 1);
  EXPECT_EQ(EnvByteCount("VALHALLA_ISO_PREFETCH_MAX_BYTES", 7), uint64_t{2000000000});
  for (const char* bad : {"9e9", "abc", "-1", "2e9x"}) {
    ::setenv("VALHALLA_ISO_PREFETCH_MAX_BYTES", bad, 1);
    EXPECT_EQ(EnvByteCount("VALHALLA_ISO_PREFETCH_MAX_BYTES", 7), uint64_t{0}) << bad;
  }
  ::unsetenv("VALHALLA_ISO_PREFETCH_MAX_BYTES");
  EXPECT_EQ(EnvByteCount("VALHALLA_ISO_PREFETCH_MAX_BYTES", 7), uint64_t{7});
  clear_env();
}

TEST(TileRegion, ListTilesNearWrapsAtTheAntimeridian) {
  const PointLL east(179.9, 10.5);
  const PointLL west(-179.9, 10.5);
  const uint64_t tile_east = TileHierarchy::GetGraphId(east, 1).value; // [179, 180]
  const uint64_t tile_west = TileHierarchy::GetGraphId(west, 1).value; // [-180, -179]
  ASSERT_NE(tile_east, tile_west);

  // 0.1 degrees of longitude at latitude 10.5 across the date line.
  const double across_m = 0.1 * 111195.0 * std::cos(10.5 * 3.14159265358979323846 / 180.0);
  EXPECT_NEAR(DistanceToTileM(TileHierarchy::GetGraphId(west, 1), east), across_m, 300.0);
  EXPECT_NEAR(DistanceToTileM(TileHierarchy::GetGraphId(east, 1), west), across_m, 300.0);

  const std::vector<PointLL> centers = {east, west};
  for (const PointLL& center : centers) {
    const bool on_east = center.lng() > 0;
    for (int l = 1; l < 3; ++l) {
      const auto level = static_cast<uint8_t>(l);
      const auto got = ListTilesNear({center}, 50.0, level);
      std::set<uint64_t> have;
      for (const auto& t : got) {
        have.insert(t.id.value);
      }
      EXPECT_EQ(have.size(), got.size());
      if (l == 1) {
        EXPECT_EQ(have.count(tile_east), 1u);
        EXPECT_EQ(have.count(tile_west), 1u);
      }
      // Brute force over both sides of the line.
      const AABB2<PointLL> near_edge(on_east ? 170.0 : -180.0, 5.0, on_east ? 180.0 : -170.0, 16.0);
      const AABB2<PointLL> far_edge(on_east ? -180.0 : 170.0, 5.0, on_east ? -170.0 : 180.0, 16.0);
      std::set<uint64_t> expected;
      for (const auto& box : {near_edge, far_edge}) {
        for (const auto& id : TileHierarchy::GetGraphIds(box, level)) {
          if (DistanceToTileM(id, center) <= 50000.0) {
            expected.insert(id.value);
          }
        }
      }
      EXPECT_EQ(have, expected) << "level " << l << " center " << center.lng();
    }
  }
}

TEST(TileRegion, ListTilesInBBoxWrapsAtTheAntimeridian) {
  const uint64_t tile_east = TileHierarchy::GetGraphId(PointLL(179.5, 10.2), 1).value;
  const uint64_t tile_west = TileHierarchy::GetGraphId(PointLL(-179.5, 10.2), 1).value;
  const std::vector<AABB2<PointLL>> boxes = {AABB2<PointLL>(179.5, 10.1, 180.5, 10.4),
                                             AABB2<PointLL>(-180.5, 10.1, -179.5, 10.4)};
  for (const auto& box : boxes) {
    const auto tiles = ListTilesInBBox(box, 1, {});
    std::set<uint64_t> have;
    for (const auto& t : tiles) {
      have.insert(t.id.value);
    }
    EXPECT_EQ(tiles.size(), 2u);
    EXPECT_EQ(have, (std::set<uint64_t>{tile_east, tile_west}));
  }
  // A box as wide as the world lists each tile of its row once.
  EXPECT_EQ(ListTilesInBBox(AABB2<PointLL>(-200.0, 10.1, 200.0, 10.4), 1, {}).size(), 360u);
}

TEST(TileRegion, IntersectRange) {
  const std::vector<ByteRange> gaps = {{0, 4096}, {8192, 4096}};
  EXPECT_EQ(IntersectRange(gaps, {0, 16384}), (std::vector<ByteRange>{{0, 4096}, {8192, 4096}}));
  EXPECT_EQ(IntersectRange(gaps, {4096, 8192}), (std::vector<ByteRange>{{8192, 4096}}));
  EXPECT_EQ(IntersectRange(gaps, {2048, 4096}), (std::vector<ByteRange>{{2048, 2048}}));
  EXPECT_TRUE(IntersectRange(gaps, {4096, 4096}).empty()); // exactly the locked space
  EXPECT_TRUE(IntersectRange(gaps, {100000, 10}).empty());
  EXPECT_TRUE(IntersectRange(gaps, {0, 0}).empty());
  EXPECT_TRUE(IntersectRange({}, {0, 100}).empty());
}

TEST(TileRegion, RangeSetChargesSharedPagesOnce) {
  RangeSet s;
  EXPECT_EQ(s.Uncovered({0, 100}), 100u);
  s.Add({0, 100});
  EXPECT_EQ(s.Uncovered({0, 100}), 0u);
  EXPECT_EQ(s.Uncovered({50, 100}), 50u);
  s.Add({100, 100}); // touches: one range
  EXPECT_EQ(s.Ranges(), (std::vector<ByteRange>{{0, 200}}));
  s.Add({500, 100});
  s.Add({550, 100});
  EXPECT_EQ(s.Ranges(), (std::vector<ByteRange>{{0, 200}, {500, 150}}));
  EXPECT_EQ(s.Uncovered({150, 400}), 300u);
  s.Add({150, 400});
  EXPECT_EQ(s.Ranges(), (std::vector<ByteRange>{{0, 650}}));
  s.Add({0, 0});
  EXPECT_EQ(s.Ranges(), (std::vector<ByteRange>{{0, 650}}));
}

TEST(TileRegion, InitIsInertWithoutEnv) {
  clear_env();
  TileRegion::Init("/nonexistent.tar", nullptr, 0, {});
  EXPECT_EQ(TileRegion::Get(), nullptr);
}

} // namespace

int main(int argc, char* argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
