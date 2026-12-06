#!/bin/sh
# tools/fork-route.sh - the fork's front door (gfx906-inkling-qwen4).
#
# One command, three model families.  A Strata engine is compiled for ONE model geometry
# (cmake/strata_geometry.cmake) and refuses a model file of another shape at load, so the fork
# builds one engine per shape (flash_next, q4_lite, plus the Inkling program strata-inkling) and
# this router picks the engine that says it runs the file: every candidate is asked with
# `strata --runs <gguf>` (answered before any GPU is touched) and the first "yes" wins.
#
#   tools/fork-route.sh <engine-dir>... --probe <gguf> -- <engine args...>
#   tools/fork-route.sh /build/906 /build/q4 --probe /models/q4.gguf -- --model Q4 --serve --port 8080
#
# The chosen engine is exec'd with the caller's arguments verbatim, so the router adds no layer
# between the caller and the engine: a serve config, a bench run, a curl of /v1/models all work
# exactly as they do against the engine.  Exit 4: no candidate runs this file (each refusal prints).
set -u

usage() { echo "usage: fork-route.sh <engine-dir>... --probe <gguf> -- <engine args...>"; exit 2; }

ENGINES=""
while [ $# -gt 0 ] && [ "$1" != "--probe" ]; do
    [ -d "$1" ] || usage
    ENGINES="$ENGINES $1"
    shift
done
[ $# -ge 3 ] || usage                       # --probe <gguf> -- ...
shift
PROBE="$1"
shift
[ "${1:-}" = "--" ] || usage
shift
[ -f "$PROBE" ] || { echo "fork-route: no model file: $PROBE" >&2; exit 2; }

CANDIDATES=""
for d in $ENGINES; do
    for name in strata strata-q4-lite strata-inkling; do
        p="$d/$name"
        [ -x "$p" ] && CANDIDATES="$CANDIDATES $p"
    done
done
[ -n "$CANDIDATES" ] || { echo "fork-route: no engine binary in:$ENGINES" >&2; exit 2; }

for p in $CANDIDATES; do
    out="$("$p" --runs "$PROBE" 2>&1)"
    rc=$?
    if [ $rc -eq 0 ]; then
        echo "fork-route: $p runs $PROBE" >&2
        exec "$p" "$@"                      # the router steps out of the way
    fi
    echo "fork-route: $p -> $(printf '%s' "$out" | tr '\n' ' ')" >&2
done
echo "fork-route: no engine here runs $PROBE (build one for its shape: -DSTRATA_GEOMETRY=<shape>)" >&2
exit 4
