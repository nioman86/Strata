# 2026-12-06 — gfx906 multi-shape lane (Qwen4-35B-A3B first, Flash-Next + #5033, Inkling probe)

Lane branch: `gfx906-inkling-qwen4`.  Engine built from this tree on Tower (Unraid) inside a
gfx906 ROCm container.  The live brain (Strata-MI50, Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS) was
not touched: no container of the lane was given a card, no LiteLLM row changed, no activation.
Every number below is printed by the command shown under it; nothing here is estimated.

## 1. Build container (reproducible)

Recipe in the repo: `tools/gfx906_build_container.sh` (lane commit below).  Image
`mixa3607/rocm-gfx906:7.14-complete` (docs/AMD_HIP.md's gfx906 image) plus a toolchain the
image does not ship: Ubuntu noble's apt cmake is 3.22 and the engine needs 3.24.

```
docker run -d --name ogden-q4-build --restart=no \
  --device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /mnt/user/appdata/hermes-agent/Strata-fork:/src:ro \
  -v /mnt/cache/ogden-build:/build -v /mnt/disk4/llm-models:/models:ro \
  mixa3607/rocm-gfx906:7.14-complete sleep infinity
docker exec ogden-q4-build bash -lc 'apt-get update -qq && apt-get install -y -qq \
  build-essential ninja-build python3-pip git ca-certificates'
docker exec ogden-q4-build bash -lc 'pip3 install --break-system-packages -q "cmake==3.31.*"'
docker exec ogden-q4-build bash -lc 'cmake --version | head -1; ninja --version; git config --global --add safe.directory /src'
```

Measured: `cmake version 3.31.10`, `ninja 1.11.1`, `Clang 23.0.0`, `librocblas.so` present,
gfx906 rocBLAS library entry = 1.  `/src` is mounted read-only on purpose: a HIP compile must
never dirty the shared tree.

## 2. The two engine builds (both green)

Qwen4 shape (`q4_lite`), the primary deliverable:

```
cmake -S engine -B /build/q4 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C /build/q4 strata -j12
```

Flash-Next shape (the live brain's shape), secondary, same flags with
`-DSTRATA_GEOMETRY=flash_next` → `/build/fn`:

```
[174/174] Linking HIP executable strata
-rwxrwxrwx 1 root root 31090496 Dec  6 14:46 /build/q4/strata
-rwxrwxrwx 1 root root 30963144 Dec  6 14:53 /build/fn/strata
strata 0.1.75.0     (both)
```

The generated shape header confirms the geometry actually compiled in:

```
$ cat /build/q4/strata_geometry/strata/core/geometry_selected.hpp
#include "/src/engine/include/strata/core/geometries/q4_lite.hpp"
```

## 3. Wall 1 — geometry is compiled in, and Qwen4 passes it

The shape is a compile-time constant: `kCompiledGeometry` is read in **44 files, 89 uses**
(`grep -r kCompiledGeometry engine/src engine/include`), 14 files `static_assert` on it, and a
model file is refused at load by `core::compiled_geometry_mismatch`
(`engine/include/strata/core/family_layout.hpp:112`, called from
`engine/src/program/generate.cpp:5907` → prints "… this engine's kernels are built for …" and
`return 1`).  One binary cannot serve two shapes today: the kernels' tile widths, block counts
and shared-memory sizes come from the geometry struct.

The Qwen4-35B-A3B shape is real, not a sketch.  Parsed from the Unsloth file's own header
(`general.architecture = qwen4exp`, 911 tensors, IQ3_XXS):

| field | file | `geometries/q4_lite.hpp` |
|---|---|---|
| n_embd | 2048 | 2048 |
| blocks | 41 (40 trunk + blk.40 MTP) | 40 + `n_mtp_layers = 1` |
| heads | 16 : 2, head_dim 256 | 16 : 2, 256 |
| experts | 256, top-8, ff 512, shared 512 | 256, 8, 512 |
| hyper-connection | count 4, low_rank 256 | 4, 256 |
| GDN | state 128, group 16, conv 4, time_step_rank 32 | 128, 16, 4, 32 |
| indexer | 4 heads × 128, top_k 2048, compress_ratio 4 | 4 × 128, idx_block 4 |
| rope | dimension_count 64 | n_rot = 64 |

Acceptance run (throwaway lane, no card touched) — the gate passed and the engine walked into
the load path, which stopped on the pack layout, not on the shape:

```
strata generate: memory guard: limit 187.4 GiB (source: meminfo) … available 72.3 GiB
strata generate: native_experts.txt: layer 0 blob is 1868800 B but its formats make 1196032
```

That line is the Flash-Next pack (512 experts, ff 640) refusing Qwen4's layer (256 experts,
ff 512): the file was accepted as a shape, then its experts were compared with the wrong pack.
A Qwen4-shape pack is built by the tool that makes them:

```
python3 tools/iq_pack.py --gguf …/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf --out /build/q4/pack
```

The CPU arm of the lane was closed by the host's CPU, not by the engine:

```
strata: this CPU cannot run the expert kernel: missing AVX512-VNNI AVX512-VBMI.
```

Tower's CPU has AVX2 only; the canonical Q2_0 pack's CPU expert kernel needs AVX-512, and the
i-quant path needs a pack carrying `native_experts.txt` for this shape.

## 4. Wall 2 — Inkling 2 Mini on gfx906: found the exact wall

`model_family_runs()` accepts `Qwen4Exp` only; every other family, `Inkling2Loop` included, is
refused as `model_family_not_supported` (`include/strata/artifact/model_family.hpp:86-87`).
Inkling is a separate engine (`strata-inkling`), and its HIP backend does not compile for
gfx906.  Configure with `-DSTRATA_HIP_GFX906=ON -DSTRATA_BUILD_INKLING2=ON` succeeds (the
gate fix), the build fails on the first Inkling HIP kernel:

```
/src/engine/src/inkling2/hip/ink_hip_common.hip.h:145:12: error:
'__builtin_amdgcn_fdot2' needs target feature dot10-insts
9 warnings and 1 error generated when compiling for gfx1250.
```

`dot10-insts` is RDNA3+/gfx1250 territory; MI50 (gfx906) has no dot-product instruction, and
the Inkling HIP sources target RDNA arch lists, not gfx906.  What it would take: Inkling decode
kernels written for gfx906 (MFMA/dot-free forms) plus the family gate opened, in the
`strata-inkling` engine — not a switch.

## 5. Wall 3 — the #5033 gfx906 decode overhaul is IN this lane

Provenance, measured with git (the 8 upstream PR commits are NOT ancestors of the lane HEAD;
the 9 v0.2.28 ports ARE):

```
$ git merge-base --is-ancestor 63a105f71 HEAD   → not an ancestor   (upstream PR commit)
$ git merge-base --is-ancestor 36fb9b4fa HEAD   → ancestor          (v0.2.28 port)
HEAD 8c1fb5ef5 = merge of f32de22e0 (hip_compat + Inkling gate) + b331307d1 (port 63a105f71)
```

The graft lands 65 switch mentions in the source, and both built binaries carry them
(`strings`, count per binary — 1 each in q4 and fn):

```
STRATA_MMVQ_XLDS  STRATA_IQ_MMVQ_XLDS  STRATA_IQ_MMVQ_R2  STRATA_GR_DOWN_PF
STRATA_GR_DOWN_TG STRATA_MMVF_ROWS     STRATA_MMVQ_Q4X4   STRATA_MMVQ_Q6X4
STRATA_EXP_GU_H2  STRATA_IQ_STAGE_GRID_MMVQ  STRATA_HIP_SWIGLU_FUSED
```

One graft conflict had to be fixed to compile (`36fb9b4fa`'s XL/R2 body names the activation
parameter `xg`, the v0.2.28 body kept `x`, and the local staging alias shadowed it): the
parameter is renamed to `xg`, perf code untouched.  Before it:

```
FAILED: CMakeFiles/strata_kernels.dir/src/kernels/cuda/iq_kernels.cu.o
iq_kernels.cu:2117:41: error: use of undeclared identifier 'xg'
iq_kernels.cu:2121:36: error: redefinition of 'x'
```

The measured gain in the grafted doc is a ladder on the 2×MI50 32 GB lane
(`bench/results/2026-10-30-mi50-32gb-decode`, states e0 → f27, 192 greedy tokens, `--layer-split 24
--spec 3 --kv int8 --pipeline-windows 2 --trim-stage-weights --resident-experts --spec-min-p 0.5`,
10,240 context): long10k 51.5 → **82.3 tok/s (+60 %)**, code 90.1 → 115.0, prose 52.0 → 74.7,
each step bit-identical.  The brief's target is +24 % decode for the #5033 set; the A/B to
reproduce it on THIS binary is not run — it needs the cards, and the cards belong to the live
brain (section 7).

## 6. Multi-shape serving, the way it works today

`tools/strata-shapes.py` (lane commit `0cf7b4d17`) reads a model's GGUF shape keys — the same
keys `core::geometry_from_gguf` reads — names the geometry, and starts the server with the
engine built for that shape (plus the in-file MTP drafter, the PLE table and the vision tower
found beside the model).  Classified on the real files:

```
Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf → q4_lite    (exact: 2048 / 40+1 / 16:2 / 512 / hc_lr 256 / v_heads 32)
Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf → flash_next (exact: 2560 / 48 / 24:2 / 640 / hc_lr 320 / v_heads 48)
Inkling-2-Mini-UD-Q4_K_XL.gguf → refused: head_dim 128 (the main geometry asserts head_dim == 256)
```

So: one install, one binary per shape, chosen by the file's own metadata.  One binary for all
three shapes needs the kernels instantiated per shape and dispatched on the loaded geometry —
the design is sketched in `tools/strata-shapes.py`'s docstring; it is a kernel-instantiation
project across the 44 shape-coupled files, not a configure flag.

## 7. What is NOT done (honest)

- **No decode tok/s for Qwen4.** Both MI50 cards are held by the live brain
  (16.07 GiB and 16.55 GiB of 17.16 GiB used per card, `rocm-smi`).  A Qwen4 run needs its
  window; the guardrail says ask first, so the window was asked for, not taken.  The
  measurement plan is ready: serve `/build/q4/strata` with the Qwen4 pack, one short
  completion, read decode tok/s; then A/B the #5033 switch set against the same binary with
  the switches off.
- **No Flash-Next A/B number** for the same reason (same cards).
- **Qwen4's serving chain is built (CPU side), measured step by step.** The published file is
  llama.cpp's merged-tensor layout, so the trunk view comes first, then the pack:

  ```
  $ python3 tools/qwen4_split_gguf.py --gguf …-00001-of-00002.gguf --out /build/q4/trunk40.gguf
  wrote /build/q4/trunk40.gguf: 1021 tensors, trunk 40 (+1 MTP left out), 320 splits   (16.7 GB)
  $ python3 tools/iq_pack.py --gguf /build/q4/trunk40.gguf --out /build/q4/pack --compat-bf16
  index.txt: 901 tensors, 252 served natively, 0 in extra.bin, arena 0.75 GiB
  conversions.json: 382 tensors converted to the engine's form (80 exact, 302 rounded; max |err| 0.0155)
  compat-bf16: 302 tensors, 0.65 GiB; expert and PLE table bytes unchanged
  ```

  (without `--compat-bf16` the tool refuses: `blk.0.ssm_alpha.weight is Q8_0, but the engine
  requires BF16`; the native IQ pack path also needs `--spec T`, T ≥ 2 — measured:
  `it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`).
  On the HIP build the dense projections go to the card, and the cards are full with the live
  brain: `native dense upload blk.14.attn_gate.weight: out of memory`.
- **The Tower CPU's limit is named, not guessed:** `CPU expert kernels: AVX-2` — the AVX-512
  Q2_0 pack's CPU kernel needs AVX512-VNNI/VBMI; the IQ pack (it carries `native_experts.txt`)
  runs on AVX2.  A CPU-only engine build is not a path: configure with
  `-DSTRATA_CUDA=OFF -DSTRATA_HIP=OFF` writes the tree (CMAKE_RC=0) but has no `strata`
  target (`ninja: error: unknown target 'strata'`; the targets there are the engine libraries
  and llama.cpp's ggml-cpu) — `add_executable(strata …)` lives in the GPU-guarded region of
  `engine/CMakeLists.txt`.  Qwen4 decode measurement therefore needs a card window.
- **Inkling 2 Mini: not runnable on gfx906** (section 4).
- **One binary serving all three: not built** (section 3/6).
