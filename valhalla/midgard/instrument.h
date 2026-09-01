#ifndef VALHALLA_MIDGARD_INSTRUMENT_H_
#define VALHALLA_MIDGARD_INSTRUMENT_H_

// CarVitals fork — shared, sink-agnostic instrumentation for Valhalla internal
// phases. ANY actor (isochrone, trace_attributes/meili, height/skadi, route,
// matrix…) wraps a phase with `instr::Span` and emits working-set numbers with
// `instr::counter`/`instr::gauge`. A pluggable `Sink` routes them, selected once
// from env `VALHALLA_INSTRUMENT`:
//
//   unset / off  → disabled, zero cost (no clock read formatting, no I/O)
//   log / 1      → LogSink: "[instr] <name>: <ms> ms" / "[instr] <name>=<v>" to LOG_INFO
//                  (the lightweight waterfall — read straight from container logs)
//
// OtlpSink (→ Tempo, W3C-propagated spans) and PromSink (→ Prometheus /metrics)
// are the documented #125 drop-ins: implement the Sink interface + register in
// active_sink(); NO call-site changes. The exporter hardening (async/bounded/
// drop, the collector-down gate) lives with #125, not here.

#include "midgard/logging.h"

#include <chrono>
#include <cstdlib>
#include <string>

namespace valhalla {
namespace midgard {
namespace instr {

// Backend interface. A phase time (ms) or a named scalar.
struct Sink {
  virtual ~Sink() = default;
  virtual void on_span(const char* name, double ms) = 0;
  virtual void on_metric(const char* name, double value) = 0;
};

// Default backend: emit to Valhalla's existing logger.
class LogSink : public Sink {
public:
  void on_span(const char* name, double ms) override {
    LOG_INFO("[instr] " + std::string(name) + ": " + std::to_string(ms) + " ms");
  }
  void on_metric(const char* name, double value) override {
    LOG_INFO("[instr] " + std::string(name) + "=" + std::to_string(value));
  }
};

// Resolve the active sink once. nullptr = instrumentation disabled.
inline Sink* active_sink() {
  static Sink* const sink = []() -> Sink* {
    const char* e = std::getenv("VALHALLA_INSTRUMENT");
    if (e && (std::string(e) == "log" || std::string(e) == "1")) {
      static LogSink log_sink;
      return &log_sink;
    }
    // #125: else if "otlp" → &otlp_sink; "prometheus" → &prom_sink;
    return nullptr;
  }();
  return sink;
}

inline bool enabled() {
  return active_sink() != nullptr;
}

// Emit a working-set scalar (edges settled, points sampled, tiles touched…).
inline void counter(const char* name, double value) {
  if (Sink* s = active_sink()) {
    s->on_metric(name, value);
  }
}
inline void gauge(const char* name, double value) {
  counter(name, value);
}

// RAII phase timer: times its scope, emits on_span at exit when enabled. The
// clock always runs (negligible) but nothing is formatted/emitted when disabled.
class Span {
public:
  explicit Span(const char* name) : name_(name), start_(std::chrono::steady_clock::now()) {
  }
  ~Span() {
    Sink* s = active_sink();
    if (!s) {
      return;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_)
            .count();
    s->on_span(name_, ms);
  }
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;

private:
  const char* name_;
  std::chrono::steady_clock::time_point start_;
};

} // namespace instr
} // namespace midgard
} // namespace valhalla

#endif // VALHALLA_MIDGARD_INSTRUMENT_H_
