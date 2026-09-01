#include "thor/worker.h"
#include "tyr/serializers.h"

#include "midgard/instrument.h" // CarVitals fork: shared per-phase instrumentation

using namespace valhalla::baldr;
using namespace valhalla::midgard;

namespace valhalla {
namespace thor {

std::string thor_worker_t::isochrones(Api& request) {
  // time this whole method and save that statistic
  auto _ = measure_scope_time(request);

  auto& options = *request.mutable_options();
  adjust_locations(request);
  auto costing = parse_costing(request);

  // name of the metric (time/distance, value, color)
  std::vector<GriddedData<2>::contour_interval_t> intervals;
  for (const auto& contour : options.contours()) {
    if (contour.has_time_case()) {
      intervals.emplace_back(0, contour.time(), "time", contour.color());
    }
    if (contour.has_distance_case()) {
      intervals.emplace_back(1, contour.distance(), "distance", contour.color());
    }
    // CarVitals 0010: fuel contour rides the time dimension of the grid — the fuel
    // costing writes scaled gallons there. gallons × fuel_scale / 60 = grid minutes.
    // Validated in loki (fuel costing active, scale > 0, under the time limit).
    if (contour.has_fuel_case()) {
      const auto& co = options.costings().find(options.costing_type())->second.options();
      intervals.emplace_back(0, contour.fuel() * co.fuel_scale() / 60.0f, "fuel", contour.color());
    }
  }

  // If no generalization is requested an optimal factor is computed (based on the isotile grid size).
  if (!options.has_generalize_case()) {
    options.set_generalize(kOptimalGeneralization);
  }

  // get the raster
  bool reverse = options.reverse() || options.date_time_type() == valhalla::Options::arrive_by;
  auto expansion_type = costing == "multimodal" || costing == "transit"
                            ? ExpansionType::multimodal
                            : (reverse ? ExpansionType::reverse : ExpansionType::forward);
  std::shared_ptr<const GriddedData<2>> grid;
  {
    midgard::instr::Span _s("iso.expand"); // ConstructIsoTile + Dijkstra + cell marking
    // CarVitals fork (R2-12): plumb the worker interrupt so a runaway isochrone
    // expansion can be cancelled (mirrors route_action.cc setting it on the astar
    // algorithms). Without this the Compute loop was uncancellable.
    isochrone_gen.set_interrupt(interrupt);
    grid = isochrone_gen.Expand(expansion_type, request, *reader, mode_costing, mode);
  }

  // e.g. in case of /expansion request
  if (options.action() == Options_Action_expansion)
    return "";

  // make the final output (pbf, json or geotiff)
  std::string ret;
  {
    midgard::instr::Span _s("iso.serialize"); // GenerateContours + encode
    ret = tyr::serializeIsochrones(request, intervals, grid);
  }

  return ret;
}

} // namespace thor
} // namespace valhalla
