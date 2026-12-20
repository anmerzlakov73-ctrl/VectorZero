#!/usr/bin/env bash
# Builds the terrain measurement harness and runs it. Regenerates the wWinMain.cpp
# excerpts first so the test code is always the tree's own.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p harness
# Append* helpers and the whole --terrain-lod-test suite, verbatim, cut from
# wWinMain.cpp by stable markers (line numbers drift with edits).
awk 'index($0, "void AppendText(wchar_t* buffer, VZ::u32 capacity") { f = 1 }
     f { print }
     f && index($0, "void AppendFixed1Signed") { g = 1 }
     g && /^    \}$/ { exit }' \
    Source/06_GameRuntime/wWinMain.cpp > harness/helpers.inc
awk 'index($0, "// --terrain-lod-test: the clipmap, proven without a device") { f = 1 }
     index($0, "// The window title is the telemetry channel") { exit }
     f { print }' \
    Source/06_GameRuntime/wWinMain.cpp > harness/test.inc
test -s harness/helpers.inc
test -s harness/test.inc
grep -q "RunTerrainLodTest" harness/test.inc

# -ffp-contract=off: MSVC compiles /fp:precise with no FMA fusion, and the erosion's
# feedback loops would amplify any rounding difference into different channels - the
# harness has to measure the same field CI bakes.
g++ -std=c++20 -O2 -msse4.1 -mavx2 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas \
    -I Source -I harness/stubs \
    harness/main.cpp \
    harness/link_stubs.cpp \
    Source/03_Renderer/TerrainPass.cpp \
    -o harness/terrain_lod_test

g++ -std=c++20 -O2 -msse4.1 -mavx2 -ffp-contract=off -Wall -Wextra \
    -I Source harness/bake_heightmap.cpp -o harness/bake_heightmap

./harness/bake_heightmap
./harness/terrain_lod_test
