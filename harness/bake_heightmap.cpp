// Local re-bake of Assets/Cooked/Terrain/world.heightmap.bin's generator path, for
// measurement only: the real file is written by 05_AssetCooker on Windows/CI (same
// pipeline, same header - see CookWorldHeightmap). Prints the runtime's `heightmap:`
// summary line plus the calibration stats the design targets are checked against:
// per-island peaks, the slope histogram over land, and the range.

#include <cstdio>
#include <cstring>

#include "01_Core/Math/HeightField.h"

namespace
{
    using namespace VZ::HeightField;

    // Highest ground within `radius` metres of an island's centre: the number the
    // 15-50 m / 250-380 m design bands are read against. The peak's world position
    // comes back too - the coastline warp moves every summit, and a window without a
    // location cannot say whose summit it found.
    f32 PeakNear(const f32* heights, u32 self, f32 centreX, f32 centreZ, f32 radius,
                 f32* outX, f32* outZ)
    {
        f32 peak = -1000.0f;
        *outX = centreX;
        *outZ = centreZ;
        const i32 centreColumn = static_cast<i32>(((centreX + kHalfMetres) / kTexelMetres));
        const i32 centreRow = static_cast<i32>(((centreZ + kHalfMetres) / kTexelMetres));
        const i32 reach = static_cast<i32>(radius / kTexelMetres);
        for (i32 row = centreRow - reach; row <= centreRow + reach; ++row)
        {
            if ((row < 0) || (row >= static_cast<i32>(kSide))) continue;
            for (i32 column = centreColumn - reach; column <= centreColumn + reach; ++column)
            {
                if ((column < 0) || (column >= static_cast<i32>(kSide))) continue;
                const f32 dx = (static_cast<f32>(column) * kTexelMetres) - kHalfMetres -
                               centreX + (kTexelMetres * 0.5f);
                const f32 dz = (static_cast<f32>(row) * kTexelMetres) - kHalfMetres -
                               centreZ + (kTexelMetres * 0.5f);
                if (((dx * dx) + (dz * dz)) > (radius * radius)) continue;
                // Voronoi guard: the radius + 450 m window of a small islet reaches
                // into the big massif next door and would report *its* summit as the
                // islet's peak. A texel belongs to the island whose centre it is
                // closest to; anything else is a neighbour's ground.
                bool ownGround = true;
                for (u32 other = 0u; other < kIslandCount; ++other)
                {
                    if (other == self) continue;
                    const f32 otherDx = (static_cast<f32>(column) * kTexelMetres) -
                                        kHalfMetres - kIslands[other].X +
                                        (kTexelMetres * 0.5f);
                    const f32 otherDz = (static_cast<f32>(row) * kTexelMetres) -
                                        kHalfMetres - kIslands[other].Z +
                                        (kTexelMetres * 0.5f);
                    if (((otherDx * otherDx) + (otherDz * otherDz)) <
                        ((dx * dx) + (dz * dz)))
                    {
                        ownGround = false;
                        break;
                    }
                }
                if (!ownGround) continue;
                const f32 value = heights[(static_cast<u32>(row) * kSide) +
                                          static_cast<u32>(column)];
                if (value > peak)
                {
                    peak = value;
                    *outX = (static_cast<f32>(column) * kTexelMetres) - kHalfMetres +
                            (kTexelMetres * 0.5f);
                    *outZ = (static_cast<f32>(row) * kTexelMetres) - kHalfMetres +
                            (kTexelMetres * 0.5f);
                }
            }
        }
        return peak;
    }
}

int main(int argc, char** argv)
{
    using namespace VZ::HeightField;

    static f32 heights[kSide * kSide];

    FillArchipelago(heights);

    f32 minMetres = heights[0];
    f32 maxMetres = heights[0];
    for (u32 texel = 1; texel < (kSide * kSide); ++texel)
    {
        if (heights[texel] < minMetres) minMetres = heights[texel];
        if (heights[texel] > maxMetres) maxMetres = heights[texel];
    }

    BlobHeader header{};
    header.Magic = kMagic;
    header.Version = kVersion;
    header.Side = kSide;
    header.Format = kFormatR32Float;
    header.MinMetres = minMetres;
    header.MaxMetres = maxMetres;

    const char* path = (argc > 1) ? argv[1] : "harness/world.heightmap.bin";
    FILE* file = std::fopen(path, "wb");
    if (file == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    std::fwrite(&header, 1, sizeof(header), file);
    std::fwrite(heights, 1, kPayloadBytes, file);
    std::fclose(file);

    std::printf("heightmap: %ux%u R32_FLOAT, 2 m texels over 4096 m, from the archipelago, "
                "range %lld .. %lld cm, %llu bytes\n",
                kSide, kSide, static_cast<long long>(minMetres * 100.0f),
                static_cast<long long>(maxMetres * 100.0f),
                static_cast<unsigned long long>(kBlobBytes));

    // Per-island peaks (design: islets and small islands 15..50 m, the wide islands
    // 250..380 m, nothing in between past 250). The window is the island's radius plus
    // 150 m: the coastline warp displaces a summit by that much, while a wider window
    // (the first attempt used +450) reaches across the water into the neighbour's
    // massif and reports *its* flank as this island's peak - the Voronoi guard below
    // then only catches the cases where the centre distance happens to disagree.
    // Base vs eroded at the centre texel shows what the water took.
    for (u32 island = 0u; island < kIslandCount; ++island)
    {
        const Island& shape = kIslands[island];
        f32 peakX = 0.0f;
        f32 peakZ = 0.0f;
        const f32 peak = PeakNear(heights, island, shape.X, shape.Z,
                                  shape.Radius + 150.0f, &peakX, &peakZ);
        const i32 column = static_cast<i32>((shape.X + kHalfMetres) / kTexelMetres);
        const i32 row = static_cast<i32>((shape.Z + kHalfMetres) / kTexelMetres);
        const u32 index = (static_cast<u32>(row) * kSide) + static_cast<u32>(column);
        const f32 base = ArchipelagoMetres(shape.X, shape.Z);
        std::printf("peak: island %u at (%.0f, %.0f) r %.0f -> %.1f m at (%.0f, %.0f) "
                    "(centre base %.1f, after erosion %.1f)\n",
                    island, static_cast<double>(shape.X), static_cast<double>(shape.Z),
                    static_cast<double>(shape.Radius), static_cast<double>(peak),
                    static_cast<double>(peakX), static_cast<double>(peakZ),
                    static_cast<double>(base), static_cast<double>(heights[index]));
    }

    // The macro-mask, recomputed here the way FillArchipelago computes it (the bake
    // measures the same pipeline, it does not get a second one): land blur, two box
    // passes of the same radius. Printed at the island centres so the gate can be
    // calibrated against numbers instead of estimates.
    {
        static f32 macroA[kSide * kSide];
        static f32 macroB[kSide * kSide];
        for (u32 index = 0u; index < (kSide * kSide); ++index)
        {
            macroA[index] = (heights[index] > 0.0f) ? 1.0f : 0.0f;
        }
        BoxBlurPass(macroA, macroB, 220u);
        BoxBlurPass(macroA, macroB, 220u);
        for (u32 island = 0u; island < kIslandCount; ++island)
        {
            const Island& shape = kIslands[island];
            const i32 column = static_cast<i32>((shape.X + kHalfMetres) / kTexelMetres);
            const i32 row = static_cast<i32>((shape.Z + kHalfMetres) / kTexelMetres);
            const u32 index = (static_cast<u32>(row) * kSide) + static_cast<u32>(column);
            std::printf("macro: island %u -> %.3f\n", island,
                        static_cast<double>(macroA[index]));
        }
    }

    // The thermal pass's own contract: on land, no four-neighbour drop may exceed the
    // 1.8 m talus. The histogram below reads a two-texel central difference, which can
    // show a step steeper than any single step it straddles; this is the number the
    // angle-of-repose pass actually enforces.
    f32 worstStep = 0.0f;
    u32 worstIndex = 0u;
    for (u32 row = 1u; row + 1u < kSide; ++row)
    {
        for (u32 column = 1u; column + 1u < kSide; ++column)
        {
            const u32 index = (row * kSide) + column;
            if (!(heights[index] > 0.0f)) continue;
            const u32 neighbours[4] = { index - 1u, index + 1u,
                                        index - kSide, index + kSide };
            for (u32 n = 0u; n < 4u; ++n)
            {
                const f32 drop = heights[index] - heights[neighbours[n]];
                if (drop > worstStep)
                {
                    worstStep = drop;
                    worstIndex = index;
                }
            }
        }
    }
    std::printf("talus: worst four-neighbour step on land %.3f m at (%.0f, %.0f) "
                "height %.1f m\n",
                static_cast<double>(worstStep),
                static_cast<double>((static_cast<f32>(worstIndex % kSide) * kTexelMetres) -
                                    kHalfMetres),
                static_cast<double>((static_cast<f32>(worstIndex / kSide) * kTexelMetres) -
                                    kHalfMetres),
                static_cast<double>(heights[worstIndex]));
    std::printf("talus: scree forwards in the pipeline run: %u\n",
                ErodeThermalEvents());
    // Violating pairs left in the finished field: no adjacent pair may stand
    // more than the talus (1.81 m, talus plus rounding slack) above its lowest
    // neighbour, over land.
    {
        u32 pairs = 0u;
        f32 worst = 0.0f;
        for (u32 row = 1u; row + 1u < kSide; ++row)
        {
            for (u32 column = 1u; column + 1u < kSide; ++column)
            {
                const u32 index = (row * kSide) + column;
                if (!(heights[index] > 0.0f)) continue;
                const f32 here = heights[index];
                const f32 drops[4] = { here - heights[index - 1u],
                                      here - heights[index + 1u],
                                      here - heights[index - kSide],
                                      here - heights[index + kSide] };
                for (u32 n = 0u; n < 4u; ++n)
                {
                    if (drops[n] > worst) worst = drops[n];
                    if (drops[n] > 1.81f) ++pairs;
                }
            }
        }
        std::printf("talus: violating pairs %u, worst %.3f m\n",
                    pairs, static_cast<double>(worst));
    }

    // Slope histogram over land (degrees from horizontal, central differences one
    // texel out; design: thermal erosion holds everything at or below ~42, and no
    // vertical needles).
    u32 land = 0u;
    u32 over30 = 0u;
    u32 over42 = 0u;
    u32 over55 = 0u;
    f32 worst = 0.0f;
    for (u32 row = 1u; row + 1u < kSide; ++row)
    {
        for (u32 column = 1u; column + 1u < kSide; ++column)
        {
            const u32 index = (row * kSide) + column;
            if (!(heights[index] > 0.0f)) continue;
            ++land;
            const f32 gradX = (heights[index + 1u] - heights[index - 1u]) * 0.5f;
            const f32 gradZ = (heights[index + kSide] - heights[index - kSide]) * 0.5f;
            const f32 slope = std::atan(std::sqrt((gradX * gradX) + (gradZ * gradZ)) /
                                        kTexelMetres) * (180.0f / 3.14159265f);
            if (slope > 30.0f) ++over30;
            if (slope > 42.0f) ++over42;
            if (slope > 55.0f) ++over55;
            if (slope > worst) worst = slope;
        }
    }
    const f32 landPct = 100.0f / static_cast<f32>(land);
    const f32 fieldPct = 100.0f / static_cast<f32>(kSide * kSide);
    std::printf("slopes: land %.1f%% of the field; >30 deg %.1f%%, >42 deg %.1f%%, "
                ">55 deg %.1f%%, steepest %.1f deg\n",
                static_cast<double>(land * fieldPct), static_cast<double>(over30 * landPct),
                static_cast<double>(over42 * landPct), static_cast<double>(over55 * landPct),
                static_cast<double>(worst));

    // Ground at the launch camera: the runtime prints it and the level maps hang off
    // the altitude bias it feeds, so the bake measures it the way SampleHeight does.
    f32 atZero = 0.0f;
    {
        // Bilinear sample at world (0, -360) the way TerrainPass::SampleHeight does it:
        // texel coordinate, floor, frac.
        const f32 tx = TexelCoordinate(0.0f);
        const f32 tz = TexelCoordinate(-360.0f);
        const u32 cx = ClampTexel(tx);
        const u32 cz = ClampTexel(tz);
        const u32 cx1 = (cx + 1u < kSide) ? (cx + 1u) : cx;
        const u32 cz1 = (cz + 1u < kSide) ? (cz + 1u) : cz;
        const f32 fx = tx - static_cast<f32>(cx);
        const f32 fz = tz - static_cast<f32>(cz);
        const f32 h00 = heights[(cz * kSide) + cx];
        const f32 h10 = heights[(cz * kSide) + cx1];
        const f32 h01 = heights[(cz1 * kSide) + cx];
        const f32 h11 = heights[(cz1 * kSide) + cx1];
        atZero = (h00 + ((h10 - h00) * fx)) + (((h01 + ((h11 - h01) * fx)) -
                                                (h00 + ((h10 - h00) * fx))) * fz);
    }
    std::printf("spawn: ground at (0.0, -360.0) = %.3f m (eye 6.3, bias %.3f)\n",
                static_cast<double>(atZero), static_cast<double>(6.3f - atZero));
    return 0;
}
