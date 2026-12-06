#!/usr/bin/env python3
"""strata-shapes: serve several model shapes from one install.

Why this exists.  Strata compiles ONE shape per engine build: cmake writes
strata/core/geometry_selected.hpp from -DSTRATA_GEOMETRY=<name>, the kernels read
`kCompiledGeometry` as a constexpr (44 files, 89 uses), and a model file whose shape
differs is refused at load by core::compiled_geometry_mismatch (the first field that
differs, "… is X, this engine's kernels are built for Y").  The shape is a compile-time
constant in the hot kernels, so serving two shapes from one binary means instantiating
those kernels once per shape and dispatching on the loaded file - not a load-time flag.

Until that lands, the honest multi-shape path is one engine binary per shape, picked by
the file's own metadata.  This tool is the picker: it reads a model's GGUF shape keys
(the same keys core::geometry_from_gguf reads), classifies the shape against the
geometry headers in engine/include/strata/core/geometries/, and starts the server with
the engine binary built for that shape.  One command serves Flash-Next, Qwen4-35B-A3B
and any other shape the install carries a build for; a shape with no build is reported
with the exact cmake line that would build it, never run with the wrong kernels.

Geometry table below mirrors the headers:
  flash_next  (engine/include/strata/core/geometry.hpp defaults)
  q4_lite     geometries/q4_lite.hpp   - Qwen4-35B-A3B, in-file MTP at blk.40
  q4_mid      geometries/q4_mid.hpp
  q4_big      geometries/q4_big.hpp
  q4_deep     geometries/q4_deep.hpp

Usage:
  tools/strata-shapes.py classify MODEL.gguf
  tools/strata-shapes.py serve   MODEL.gguf --engines DIR [--port N] [--run]
  tools/strata-shapes.py plan    --engines DIR            # which builds the install has / needs
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys

# GGUF value types (gguf v3)
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 0, 1, 2, 3, 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

_SCALAR = {T_UINT8: 1, T_INT8: 1, T_UINT16: 2, T_INT16: 2, T_UINT32: 4, T_INT32: 4,
           T_FLOAT32: 4, T_UINT64: 8, T_INT64: 8, T_FLOAT64: 8}
_FMT = {T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h", T_UINT32: "<I",
        T_INT32: "<i", T_FLOAT32: "<f", T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d"}


def _read_string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _read_value(f, vtype):
    if vtype in _SCALAR:
        return struct.unpack(_FMT[vtype], f.read(_SCALAR[vtype]))[0]
    if vtype == T_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == T_STRING:
        return _read_string(f)
    if vtype == T_ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        return [_read_value(f, etype) for _ in range(count)]
    raise ValueError("GGUF type %d" % vtype)


def read_gguf_metadata(path, max_kv=4096):
    """The header metadata of a GGUF (no tensors) - the shape keys live here."""
    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("%s is not a GGUF" % path)
        (ver,) = struct.unpack("<I", f.read(4))
        (n_tensors,) = struct.unpack("<Q", f.read(8))
        (n_kv,) = struct.unpack("<Q", f.read(8))
        for _ in range(min(n_kv, max_kv)):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            out[key] = _read_value(f, vtype)
    out["_version"] = ver
    out["_tensors"] = n_tensors
    out["_kv"] = n_kv
    return out


def _first_int(v):
    return v[0] if isinstance(v, list) and v else v


# The shapes the engine can be compiled for, as their geometry headers state them.
# (n_embd, n_layers, n_head, n_head_kv, head_dim, n_ff, hc, hc_lr, ssm_v_heads, n_expert, n_expert_used, n_mtp)
SHAPES = {
    "flash_next": dict(n_embd=2560, n_layers=48, n_head=24, n_head_kv=2, head_dim=256, n_ff=640,
                       hc=4, hc_lr=320, ssm_v_heads=48, n_expert=512, n_expert_used=10, n_mtp=0),
    "q4_lite":    dict(n_embd=2048, n_layers=40, n_head=16, n_head_kv=2, head_dim=256, n_ff=512,
                       hc=4, hc_lr=256, ssm_v_heads=32, n_expert=256, n_expert_used=8, n_mtp=1),
    "q4_mid":     dict(n_embd=3072, n_layers=48, n_head=32, n_head_kv=2, head_dim=256, n_ff=1024,
                       hc=4, hc_lr=384, ssm_v_heads=64, n_expert=256, n_expert_used=8, n_mtp=0),
    "q4_big":     dict(n_embd=4096, n_layers=60, n_head=32, n_head_kv=2, head_dim=256, n_ff=1024,
                       hc=4, hc_lr=512, ssm_v_heads=64, n_expert=512, n_expert_used=10, n_mtp=0),
    "q4_deep":    dict(n_embd=2560, n_layers=64, n_head=24, n_head_kv=2, head_dim=256, n_ff=640,
                       hc=4, hc_lr=320, ssm_v_heads=48, n_expert=512, n_expert_used=10, n_mtp=0),
}

# The keys geometry_from_gguf reads, per arch prefix ("<arch>." = model_family_arch(family)).
SHAPE_KEYS = {
    "n_embd": "embedding_length",
    "n_layers": "block_count",            # minus the in-file MTP block, see below
    "n_head": "attention.head_count",
    "n_head_kv": "attention.head_count_kv",
    "head_dim": "attention.key_length",
    "n_ff": "expert_feed_forward_length",
    "hc": "hyper_connection.count",
    "hc_lr": "hyper_connection.low_rank",
    "ssm_v_heads": "ssm.time_step_rank",
    "n_expert": "expert_count",
    "n_expert_used": "expert_used_count",
    "n_mtp": "nextn_predict_layers",
}


def classify(meta):
    """(geometry name, detail) for a GGUF header, or (None, why-not)."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        return None, "no general.architecture key"
    p = arch + "."
    want = {}
    for field, key in SHAPE_KEYS.items():
        v = meta.get(p + key)
        if v is None:
            continue
        want[field] = _first_int(v)
    # a plain attention model has no hyper-connection / indexer keys: those stay 0
    want.setdefault("hc", 0)
    want.setdefault("hc_lr", 0)
    want.setdefault("n_mtp", 0)
    want.setdefault("ssm_v_heads", 0)
    if "n_layers" in want and want.get("n_mtp"):
        want["n_layers"] = want["n_layers"] - want["n_mtp"]   # trunk layers, as the engine counts them
    best, scored = None, -1
    for name, shape in SHAPES.items():
        # compare only the fields the file states; a pruned variant ships fewer experts, which the
        # engine treats as a run-time size, so n_expert/n_expert_used are soft
        hard = [k for k in ("n_embd", "n_layers", "n_head", "n_head_kv", "head_dim", "n_ff",
                            "hc_lr", "ssm_v_heads", "n_mtp") if k in want]
        if not hard:
            continue
        hits = sum(1 for k in hard if want[k] == shape[k])
        if hits == len(hard) and len(hard) > scored:
            best, scored = name, len(hard)
    if best is None:
        return None, ("no compiled shape matches %s %s" % (arch, {k: want[k] for k in sorted(want)}))
    soft = [k for k in ("n_expert", "n_expert_used")
            if k in want and want[k] != SHAPES[best][k]]
    detail = {"arch": arch, "geometry": best,
              "measured": {k: want[k] for k in sorted(want)},
              "pruned_vs_header": soft}
    return best, detail


def engine_binary(engines_dir, geometry):
    """The install's engine for one shape: DIR/strata-GEOMETRY, then DIR/GEOMETRY/strata, then DIR/strata."""
    cands = [os.path.join(engines_dir, "strata-" + geometry),
             os.path.join(engines_dir, geometry, "strata"),
             os.path.join(engines_dir, "strata")]
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def build_line(geometry, arch="gfx906"):
    return ("cmake -S engine -B build-%s -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=%s "
            "-DSTRATA_GEOMETRY=%s -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF "
            "-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ "
            "&& ninja -C build-%s strata" % (arch, arch, geometry, arch))


def sidecar(path, *names):
    d = os.path.dirname(path)
    for n in names:
        p = os.path.join(d, n)
        if os.path.isfile(p):
            return p
    return None


def serve_command(args, geometry, binary, meta):
    cmd = [sys.executable, os.path.join(args.repo, "terminal", "serve", "server.py"),
           "--engine-bin", binary, "--model-dir", os.path.dirname(args.model),
           "--host", args.host, "--port", str(args.port),
           "--engine-arg=--native", args.model]
    if args.max_context:
        cmd.append("--engine-arg=--max-context")
        cmd.append(str(args.max_context))
    drafter = args.drafter or sidecar(args.model, "MTP-Q8_0.gguf", "mtp.gguf",
                                      "Swift-Qwen4-35B-A3B-MTP-Q8_0.gguf")
    if drafter:
        cmd.append("--engine-arg=--mtp-path")
        cmd.append(drafter)
    ple = args.ple or sidecar(args.model, "Swift-Qwen4-35B-A3B-PLE-Q8_0.gguf", "ple.gguf")
    if ple:
        cmd.append("--engine-arg=--ple-path")
        cmd.append(ple)
    vision = args.vision or sidecar(args.model, "mmproj-BF16.gguf", "mmproj-F16.gguf")
    if vision and not args.no_vision:
        cmd.append("--engine-arg=--vision-path")
        cmd.append(vision)
    return cmd


def main():
    ap = argparse.ArgumentParser(prog="strata-shapes.py",
                                 description="serve several model shapes from one install")
    ap.add_argument("mode", choices=["classify", "serve", "plan"])
    ap.add_argument("model", nargs="?", help="the model's GGUF (shard 1 of a split)")
    ap.add_argument("--engines", default=os.environ.get("STRATA_ENGINES", "/models/engines"),
                    help="install dir carrying one engine per shape (strata-<geometry>)")
    ap.add_argument("--repo", default=os.environ.get("STRATA_REPO", "/src/terminal"),
                    help="path of the repository's terminal/ (server.py lives in terminal/serve/)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-context", type=int, default=0)
    ap.add_argument("--drafter", default=None, help="in-file MTP drafter (default: the MTP next to the model)")
    ap.add_argument("--ple", default=None, help="the PLE/engram table (default: next to the model)")
    ap.add_argument("--vision", default=None)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--run", action="store_true", help="start the server (default: print the command)")
    args = ap.parse_args()

    if args.mode == "plan":
        rows = []
        for g in SHAPES:
            rows.append({"geometry": g, "engine": engine_binary(args.engines, g),
                         "build": build_line(g)})
        print(json.dumps(rows, indent=2))
        return 0

    if not args.model:
        ap.error("%s needs MODEL.gguf" % args.mode)
    meta = read_gguf_metadata(args.model)
    geometry, detail = classify(meta)
    if args.mode == "classify":
        print(json.dumps({"model": args.model, "geometry": geometry, "detail": detail}, indent=2, default=str))
        return 0 if geometry else 1

    if geometry is None:
        sys.stderr.write("strata-shapes: %s\n" % detail)
        return 1
    binary = engine_binary(args.engines, geometry)
    if binary is None:
        sys.stderr.write(
            "strata-shapes: no engine for shape %s in %s. A model runs only on a build compiled for its\n"
            "shape (the kernels read kCompiledGeometry at compile time); build one with:\n\n  %s\n"
            % (geometry, args.engines, build_line(geometry)))
        return 2
    cmd = serve_command(args, geometry, binary, meta)
    print("# shape %s -> %s" % (geometry, binary))
    print(" ".join(cmd))
    if not args.run:
        return 0
    os.execvpe(cmd[0], cmd, os.environ)


if __name__ == "__main__":
    main()
