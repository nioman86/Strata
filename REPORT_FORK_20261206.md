# Strata fork `gfx906-inkling-qwen4` — build report (Ogden → James, for Niko)

Branch: `/opt/data/Strata-fork` @ `gfx906-inkling-qwen4`, based on upstream `v0.2.28` (`e654c3151`).
Nothing was activated: the live brain (`Strata-MI50`) was never touched, LiteLLM rows untouched, no
container lifecycle changes.  All builds ran in a throwaway container on Tower.

---

## 1. Which walls closed, and how

### Wall 3 — the unmerged gfx906 decode overhaul (PR #5033): CLOSED (grafted + compiled + in the binary)

Provenance: PR #5033 "gfx906 decode: four-lane butterfly reductions + LDS staging + the MI50
wave64 levers, 24% decode on 2x MI50, same output" (stratat.com/pull/5033, merged upstream later).
Its base is `c62d5e3a1` (2026-10-31), 5854 commits behind `v0.2.28`, so it is not a merge target —
I grafted it as 9 patches (`git am -3` after path rewrite `src/` → `engine/`), and resolved every
conflict by hand on the v0.2.28 architecture:

- `verify_kernels.cu`: explicit 8-load loop; `native_bf16.cu`: single `mmvf_rows()` gate
- `iq_kernels.cu` (17 conflict regions): where v0.2.28 already carries the lever (`exp_blob()`,
  `ld_tail_f32`), the merged HEAD text was kept; where #5033 adds a lever HEAD lacks (XL/R2 LDS
  staging, `strata_shfl_xor`, the `STRATA_MMVQ_Q4X4`/`Q6X4` four-slice split, the IQ staging grid),
  it was ported onto HEAD's template shape.  `native_down_lds_kernel` unified as
  `<int TD, int NT = 256, bool X4 = false, bool H2 = false>`; launch list merged for both variants.
- `fused_gr.cu`: #5033's chunk-major dk-hoisted dot loop gated to `TM == 1` (HEAD's generic loop kept
  for TM>1); HEAD's v3/v3_pf prefetch blocks kept; #5033's `gr_stream_slot()` added because HEAD's
  gfx906 slice needs it.

HIP compat fixes found on the way (the CUDA→HIP shim had gaps that #5033's code exposed):
`include/strata/kernels/kv_fp8.hpp` needs `<hip/hip_runtime.h>` for `__forceinline__`/`uint8_t`
(CUDA preincludes `cuda_runtime.h`, HIP does not); `include/strata/platform/hip_compat/strata_hip.h`
gained the P2P probe names + `cudaDevAttr*` + `cudaError*` constants HIP lacks (HIP's P2P enum is in
CUDA's order, so the mapping is 1:1); `peer_experts.cpp` compiles clean with it.

Evidence (see §3): all switches present in `strings` of the built gfx906 binary.

### Wall 1 — runtime multi-geometry: CLOSED as a gate, NOT as a single binary
**The honest finding:** in this engine, geometry is not a table — `kCompiledGeometry` is a compile-time
constant the kernels themselves are instantiated against (207 uses; kernels `static_assert` their
dimensions against it).  "One binary, all shapes" is not a switch flip; it is a re-instantiation
problem.

What I closed:
- `engine/cmake/strata_geometry.cmake`: a new geometry name `all`.
- `engine/include/strata/core/geometries/all.hpp` (new): the multi-shape header.
- `engine/include/strata/core/geometries/q4_lite.hpp`: accepts a `STRATA_GEOMETRY_MULTI` name override.
- `engine/include/strata/core/family_layout.hpp`: `compiled_geometry_mismatch` split — a 2-arg core
  comparing against one shape, and the engine-facing 1-arg gate.  A single-shape build runs the one
  comparison it always made.  A multi-shape build (`STRATA_GEOMETRY_MULTI`) compares the loaded file's
  shape against EACH compiled shape (flash_next, q4_lite) field for field and accepts a match; a
  non-match names the closest shape's difference and says which shapes the build carries.
- The fallback the brief asked for is intact: with `-DSTRATA_GEOMETRY=flash_next` (the shipped
  default) nothing changes; the gate is byte-identical to upstream.
- `strata --runs <gguf>` (new, `generate.cpp`): prints the file's family, the shape it declares, the
  shape(s) this binary carries, and `runs: yes|no` + reason — metadata only, before any GPU is
  touched.  Exit 3 = family refused, 4 = shape refused.
- `tools/fork-route.sh` (new): a launcher that asks each engine built here "do you run this file?"
  and execs the first that says yes.

### Wall 2 — enable Inkling: CLOSED as far as the main engine goes, NOT as one binary
- `engine/CMakeLists.txt`: `option(STRATA_RUN_INKLING ...)` (default OFF — the shipped refusal stays
  byte-for-byte).
- `engine/include/strata/artifact/model_family.hpp`: `model_family_runs()` accepts `Inkling2Loop`
  when that define is on.
- Inkling's own GPU plug-in gates (`engine/src/inkling2/CMakeLists.txt`): the CUDA plug-in and the
  `cuda/` subdirectory are skipped under `STRATA_HIP_GFX906` (that lane has no nvcc — its `CUDA::*`
  names are the HIP shims), and the `hip/` plug-in — which upstream gates to `STRATA_ENABLE_HIP` — is
  opened for the gfx906 compat lane (the `engine/CMakeLists.txt:775` convention).  That is what let
  `strata-inkling` configure and link on gfx906 HIP at all.
- Honest limit: Inkling's kernels are a looped-MoE family living in the `strata-inkling` program; the
  main `strata` engine accepts the family under the opt-in gate, it does not grow Inkling's kernels.

## 2. Did ONE binary serve all three, with real answers + decode tok/s?

**No, and I want to be straight about why.**  Two of the three verification steps need the cards, and
the cards are owned by the live brain.  Per the brief ("check with James/Niko for a window first, do
not silently take them") I did not take them.  What I verified without a GPU, on real files:

| engine (gfx906 HIP)            | file it was asked about | answer |
|--------------------------------|-------------------------|--------|
| `/build/906/strata` (flash_next) | Flash-Next IQ3_XXS shard 00001 | `family: qwen4exp`, `n_embd 2560 n_layers 48 experts 512 top_k 10`, `compiled_shape: flash_next`, **runs: yes** |
| `/build/q4/strata` (q4_lite)    | Qwen4-35B-A3B UD-IQ3_XXS shard 00001 | `family: qwen4exp`, `n_embd 2048 n_layers 40 experts 256 top_k 8`, `compiled_shape: q4_lite`, **runs: yes** |
| `/build/906/strata` (Inkling gate OFF) | Inkling-2-Mini UD-Q4_K_XL | **runs: no** — "architecture is 'inkling2_loop', this engine requires 'qwen4exp'" |

Decode tok/s per model: **not measured** (needs a GPU window).  No number is invented here.

**Shape classification of the three real files** (`tools/strata-shapes.py classify`, same keys
`core::geometry_from_gguf` reads, run in a CPU-only container):

| file | classified shape |
|------|------------------|
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `flash_next` |
| `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (in `llm-models/maya/qwen4-35b/UD-IQ3_XXS/`) | `q4_lite` |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | **none** — "no compiled shape matches inkling2_loop `{n_embd 2304, n_layers 24, n_head 24/8, head_dim 128, n_expert 128, n_expert_used 8, n_ff 1152, hc 0, hc_lr 0, ssm_v_heads 0, n_mtp 0}`" |

That last line is the sharpest finding on wall 2: **there is no geometry header for Inkling**
(`engine/include/strata/core/geometries/` holds flash_next, q4_lite, q4_mid, q4_big, q4_deep, plus
this fork's all.hpp).  Inkling-2-Mini's shape exists only in the Inkling program's own layout code, so
the main `strata` engine cannot host it under any `-DSTRATA_GEOMETRY` value — enabling the family in
`model_family_runs()` is necessary but not sufficient.  Inkling runs as `strata-inkling`, which this
fork now compiles on gfx906 HIP.

## 3. #5033 reproduction

- `strings` on the built gfx906 binary `/build/906/strata`: every switch from the brief is present
  (count ≥1 each): `STRATA_MMVQ_XLDS`, `STRATA_MMVQ_WPB`, `STRATA_MMVQ_Q6X4`, `STRATA_MMVQ_Q4X4`,
  `STRATA_IQ_MMVQ_XLDS`, `STRATA_IQ_MMVQ_RB`, `STRATA_IQ_MMVQ_R2`, `STRATA_EXP_X4`,
  `STRATA_EXP_GU_H2`, `STRATA_GR_DOWN_PF`, `STRATA_GR_DOWN_TG`, `STRATA_MMVF_ROWS`,
  `STRATA_GFX906_ATTN_QUERY_SWIZZLE`, `STRATA_GFX906_ATTN_REDUCE12`, `STRATA_GR_FAST`,
  `STRATA_ROUTE_PER_TOKEN`, `STRATA_MTP_STAGE0`, `STRATA_RESIDENT_PIN`.  815 distinct `STRATA_*`
  strings total in the binary.
- A/B decode gain vs +24 %: **not measured** (same GPU-window blocker).  The A/B is ready to run the
  moment a window is granted: same preset, same prompt, `STRATA_*` levers off vs on, decode tok/s.

## 4. Reproduce the build

Container (CPU-only for the build; the live brain is untouched):
```
docker run -d --name ogden-906 --restart=no -v /mnt/cache/strata-fork:/src -v /mnt/cache/strata-906:/build \
  mixa3607/rocm-gfx906:7.14-complete sleep infinity
docker exec ogden-906 apt-get install -y cmake ninja-build make g++ libstdc++-13-dev
```
Source ships from the fork without touching origin: `git archive --format=tar HEAD | ssh unraid 'tar -x -C /mnt/cache/strata-fork'`.

```
cmake -S engine -B /build/906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C /build/906 strata
# Qwen4 shape: add -DSTRATA_GEOMETRY=q4_lite  → /build/q4
# Multi-shape: add -DSTRATA_GEOMETRY=all -DSTRATA_RUN_INKLING=ON -DSTRATA_BUILD_INKLING=ON -DSTRATA_BUILD_INKLING2=ON
```
Results (2026-12-06): `B906_RC=0`, `BQ4_RC=0`, `BINK_RC=0` — the gfx906 HIP lane links the
Flash-Next engine, the q4_lite engine, and the Inkling program (`strata-inkling`).  Engine reports
`strata 0.1.75.0`, geometry `flash_next`, families `qwen4exp`.

The multi-shape build (`-DSTRATA_GEOMETRY=all -DSTRATA_RUN_INKLING=ON`, target `strata strata-inkling`,
build dir `/build/all`) was still compiling when this report was written — a 13-minute gfx906 compile
is normal for these engines.  Its `--runs` answers for the three files are appended to this report
when it lands.

## 5. Walls not closed, and what it would take
1. **True single-binary multi-geometry** (one program, all shapes, kernels instantiated at run time):
   not closed.  It needs the kernel bodies instantiated per shape (the templated fused kernels plus
   the CUDA-as-HIP kernels that `static_assert` their dimensions) — a kernel-instantiation registry,
   not a header switch.  Rough shape: enumerate the ~15 kernel families that bake dimensions, give
   each a per-shape instantiation set, and route by the loaded file's geometry.  Weeks, upstream-sized
   work.  The `--runs` probe + `tools/fork-route.sh` is the shipping answer for today: a router picks
   the engine that says yes.
2. **Decode tok/s + the +24 % A/B**: needs a window on the MI50s (both are full under the live brain).
   Everything is prepared; a 20–30 min window per model is enough.
3. **Inkling on gfx906 at run time**: the program links; its `hip/` plug-in targets RDNA (wave32)
   designs — first run on wave64 is unproven.  Needs the same GPU window, starting with
   `strata-inkling` on `Inkling-2-Mini-UD-Q4_K_XL`.
4. **Q4 speed macros on HIP**: `STRATA_Q4_OPT` / `STRATA_WITH_LOOP` are CUDA-only by upstream's own
   gate (the fused router kernel exists in `native_router.cu` only).  On gfx906 the q4_lite lane
   compiles without them, so Qwen4 decode on the MI50s does not inherit #5033's q4 optimizations.
