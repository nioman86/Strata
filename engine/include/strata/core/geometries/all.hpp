#pragma once
// all.hpp - the `all` geometry (the gfx906-inkling-qwen4 fork's multi-shape build).
//
// What a shape is in this engine: `kCompiledGeometry` is the shape the kernels are compiled for, and
// `compiled_geometry_mismatch` (core/family_layout.hpp) refuses a model file whose shape differs from it.
// This header keeps that contract and widens the accepted SET: the Qwen4 gate goes on (cmake writes
// STRATA_Q4_GEOM_DEFAULTS=1 for `all`, exactly as for q4_lite, so the q4-shaped kernels compile into this
// binary next to the Flash-Next-shaped instantiations of the templated kernels), the shape a run reads
// comes from the model file (artifact/gguf_reader.hpp: geometry_from_gguf fills the file's numbers), and
// the load-time gate accepts a file whose shape equals one of the shapes named below - the same
// field-for-field comparison, run against each shape, in compiled_geometry_mismatch's multi-shape branch
// (core/family_layout.hpp, gated on STRATA_GEOMETRY_MULTI, which cmake writes for `all` only).
//
// The accepted set, in the exact values the kernels carry:
//   flash_next - the ModelGeometry struct's own values (core/geometry.hpp: the struct defaults ARE
//                Flash-Next's numbers)
//   q4_lite    - q4_lite.hpp's kCompiledGeometry, the 2048-wide Qwen4-35B-A3B class (included below)
// Anything else is refused with the same "<field> is <got>, this engine's kernels are built for <want>"
// message, extended with the shapes this build compiles.  n_expert and the top-k sizes stay run-time
// values, as they always were; n_vocab is the embedding's business.
//
// Why the shape can come from the file here: every kernel that fixes a dimension takes it from
// TMPL_GEOMETRY (the templated fused kernels) - the mechanism the q4_big / q4_mid / q4_deep builds
// already use to compile a non-default shape - and the run reads the shape from the loaded file.
//
// What this build does NOT claim: that every family runs.  A family with kernels of its own
// (Inkling-2-Mini's looped MoE lives in the strata-inkling program) is answered by that program;
// `strata --runs <file>` prints the family a file is, the shape it declares, the shape(s) this binary
// carries, and yes/no.  Without `all` the gate compares the one compiled shape exactly as before.
#include "strata/core/geometries/q4_lite.hpp"   // the q4 gate + the QWEN4_LITE shape

namespace strata::core {

/// The shapes a multi-shape build carries, in the values its kernels were compiled for:
/// flash_next is the struct's own defaults, q4_lite is kCompiledGeometry (q4_lite.hpp).
/// The load-time gate (compiled_geometry_mismatch, multi-shape branch) compares a file against EACH.
inline constexpr const ModelGeometry kShapeFlashNext{};
inline constexpr const ModelGeometry& kShapeQ4Lite = kCompiledGeometry;

}  // namespace strata::core
