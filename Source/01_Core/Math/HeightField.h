#pragma once

#include <cmath>
#include <cstdint>

//
// HeightField.h - the world height field, shared by the asset cooker and the runtime.
//
// The ground is a *texture*, not a formula: one 2048 x 2048 R32_FLOAT height map covering
// the 4 096 m the clipmap draws, baked to Assets/Cooked/Terrain/world.heightmap.bin by
// 05_AssetCooker and sampled by Terrain.vs.hlsl with a linear CLAMP sampler. This header
// is the one place that says what that file is:
//
//   * the grid (side, extent, texel size) - so the cooker and the vertex shader cannot
//     disagree about where texel (i, j) sits in the world;
//   * the blob header (magic, version, side, format, range) - so a stale or truncated
//     file is rejected with a reason instead of sampled as garbage;
//   * the archipelago - the deterministic tropical world generated when the user has not
//     dropped a heightmap into Assets/Terrain: a few 1-2 km islands with terraced plains,
//     ridged volcanic centres, shallow lagoons and deep straits between them.
//
// Orientation, and it is the whole contract between the three readers (cooker, CPU
// SampleHeight, vertex shader):
//
//   texel (column i, row j) is centred at
//       x = -kHalfMetres + (i + 0.5) * kTexelMetres
//       z = -kHalfMetres + (j + 0.5) * kTexelMetres
//
// i.e. row 0 is the low-Z edge, x grows along a row, exactly the order the bytes are
// written in and exactly the order a D3D12 texture upload reads them (CopyTextureRegion
// copies the buffer's rows into the texture's rows, top first, and the shader's
// uv.y = (z + kHalf) / kMetres puts z = -kHalf at v = 0).
//
// ArchipelagoMetres() *is* a world generator, and deliberately so: 4 km of islands in the
// style of Panau (Just Cause 2) - 1-2 km macro islands, islets, terraced plains at
// 10-60 m, ridged volcanic peaks at 300-500 m shaped by a strong domain warp, lagoons
// at -3..0 m and straits at -35 m.
// It is one function of (x, z) with no state, so the cooker bakes it, the runtime falls
// back to it when the cooked blob is missing, and a test can evaluate it without either.
// A user heightmap replaces it wholesale; when one is present the generator does not run.
//

namespace VZ
{
    namespace HeightField
    {
        using u32 = std::uint32_t;
        using u64 = std::uint64_t;
        using f32 = float;

        using i32 = std::int32_t;

        // ---- the grid ---------------------------------------------------------
        // 2048 x 2048 texels of 2 m over 4 096 m: 16 MiB of R32_FLOAT, which is the
        // largest field that is still one texture and one buffer. 2 m per texel rather
        // than 0.5: the clipmap's finest cell is 2 m, so a texel of 0.5 m would be four
        // samples per cell that only the vertex shader would ever read.
        constexpr u32 kSide = 2048u;                                    // texels per side
        constexpr f32 kMetres = 4096.0f;                                // the whole ground
        constexpr f32 kHalfMetres = kMetres * 0.5f;                     // -2048 .. +2048
        constexpr f32 kTexelMetres = kMetres / static_cast<f32>(kSide); // 2 m

        // ---- the cooked blob --------------------------------------------------
        constexpr u32 kMagic = 0x31485A56u;             // 'VZH1', little endian
        constexpr u32 kVersion = 1u;
        constexpr u32 kFormatR32Float = 0u;             // the only format there is
        constexpr u32 kHeaderBytes = 32u;
        constexpr u32 kTexelBytes = 4u;                 // R32_FLOAT
        constexpr u64 kPayloadBytes =
            static_cast<u64>(kSide) * static_cast<u64>(kSide) * static_cast<u64>(kTexelBytes);
        constexpr u64 kBlobBytes = static_cast<u64>(kHeaderBytes) + kPayloadBytes;

        // 32 bytes and no padding: the payload starts on a 4-byte boundary, so the
        // runtime can read the header into this struct and then read the texels straight
        // after it without a second seek.
        struct BlobHeader
        {
            u32 Magic;
            u32 Version;
            u32 Side;               // must be kSide
            u32 Format;             // kFormatR32Float
            f32 MinMetres;          // lowest sample, for the launch trace
            f32 MaxMetres;          // highest sample, likewise
            u32 Reserved0;          // zero
            u32 Reserved1;          // zero
        };

        static_assert(sizeof(BlobHeader) == kHeaderBytes,
                      "the cooked height map header must be exactly 32 bytes: the payload "
                      "is read immediately after it");

        // ---- noise -------------------------------------------------------------
        //
        // Value noise on an integer lattice, three things to recommend it: it is a pure
        // function of (x, z) and a seed, it allocates nothing, and it is the same in the
        // cooker and the runtime because it is this one inline header. No tables, no
        // permutation arrays, no state - a world that depends on a fixed table is a world
        // that changes when the table is edited.
        inline u32 HashMix(u32 value) noexcept
        {
            value ^= value >> 16u;
            value *= 0x7FEB352Du;
            value ^= value >> 15u;
            value *= 0x846CA68Bu;
            value ^= value >> 16u;
            return value;
        }

        // A lattice corner's value in [-1, 1]. The top 24 bits are used because f32 has
        // 24 bits of mantissa: the conversion is exact, so the same integer produces the
        // same float in every build.
        inline f32 HashSigned(i32 x, i32 z, u32 seed) noexcept
        {
            const u32 bits = HashMix((static_cast<u32>(x) * 0x9E3779B1u) ^
                                     (static_cast<u32>(z) * 0x85EBCA77u) ^ seed) & 0x00FFFFFFu;
            return (static_cast<f32>(bits) / 8388607.5f) - 1.0f;
        }

        // Quintic ease, the one Perlin uses: zero first *and* second derivative at the
        // lattice, so the interpolation has no visible crease along the cell edges.
        inline f32 Quintic(f32 t) noexcept
        {
            return t * t * t * (t * ((t * 6.0f) - 15.0f) + 10.0f);
        }

        inline f32 ValueNoise(f32 x, f32 z, u32 seed) noexcept
        {
            const f32 floorX = std::floor(x);
            const f32 floorZ = std::floor(z);
            const i32 ix = static_cast<i32>(floorX);
            const i32 iz = static_cast<i32>(floorZ);
            const f32 tx = Quintic(x - floorX);
            const f32 tz = Quintic(z - floorZ);

            const f32 v00 = HashSigned(ix, iz, seed);
            const f32 v10 = HashSigned(ix + 1, iz, seed);
            const f32 v01 = HashSigned(ix, iz + 1, seed);
            const f32 v11 = HashSigned(ix + 1, iz + 1, seed);

            const f32 low = v00 + ((v10 - v00) * tx);
            const f32 high = v01 + ((v11 - v01) * tx);
            return low + ((high - low) * tz);
        }

        // Fractional Brownian motion: octaves of value noise, each half the amplitude and
        // 2.03 times the frequency. The 2.03 and not 2.0 is on purpose - an exact power of
        // two puts every octave's lattice on the same lines, and the ridges start to look
        // like a grid. Returns [-1, 1].
        inline f32 Fbm(f32 x, f32 z, u32 octaves, u32 seed) noexcept
        {
            f32 total = 0.0f;
            f32 amplitude = 0.5f;
            f32 norm = 0.0f;
            for (u32 octave = 0u; octave < octaves; ++octave)
            {
                total += amplitude * ValueNoise(x, z, seed + (octave * 7919u));
                norm += amplitude;
                amplitude *= 0.5f;
                x *= 2.03f;
                z *= 2.03f;
            }
            return total / norm;
        }

        // Ridged multifractal: 1 - |noise| squared, summed, with each octave weighted by
        // the crest below it. That weighting is the difference between "hills" and "a
        // ridge": the fine octaves only contribute where a coarse one already peaked, so
        // detail collects along the lines instead of spreading over the slopes.
        // Returns [0, 1].
        inline f32 RidgedFbm(f32 x, f32 z, u32 octaves, u32 seed) noexcept
        {
            f32 total = 0.0f;
            f32 amplitude = 0.5f;
            f32 norm = 0.0f;
            f32 weight = 1.0f;
            for (u32 octave = 0u; octave < octaves; ++octave)
            {
                f32 crest = 1.0f - std::fabs(ValueNoise(x, z, seed + (octave * 104729u)));
                crest *= crest;
                total += amplitude * crest * weight;
                norm += amplitude;
                weight = (crest * 1.6f < 1.0f) ? (crest * 1.6f) : 1.0f;
                x *= 2.07f;
                z *= 2.07f;
                amplitude *= 0.5f;
            }
            return total / norm;
        }

        inline f32 SmoothStepMetres(f32 low, f32 high, f32 value) noexcept
        {
            f32 t = (value - low) / (high - low);
            if (!(t > 0.0f)) return 0.0f;       // NaN and below
            if (t >= 1.0f) return 1.0f;
            return t * t * (3.0f - (2.0f * t));
        }

        // One ramp of the height profile: from h0 at mask m0 to h1 at mask m1, smooth at
        // both ends so the sea floor, the beach and the hills meet without a crease.
        inline f32 Band(f32 mask, f32 m0, f32 m1, f32 h0, f32 h1) noexcept
        {
            return h0 + ((h1 - h0) * SmoothStepMetres(m0, m1, mask));
        }

        // ---- the archipelago ---------------------------------------------------
        //
        // The world the request asks for, as arithmetic: Panau's shape, not its art. Every
        // number below is a design decision, and they were chosen together:
        //
        //   * the islands are 1-2 km across (radius 300-780 m) and there are ten of them,
        //     four big ones and six islets, so a 4 km field has open water between groups
        //     and a strait between neighbours that reaches -35 m;
        //   * the coastline is the zero set of a *warped* radial field: two domain warps
        //     (300 m of fbm at a 700 m wavelength) move every point before it is measured
        //     against an island, and a third warp (34% of the radius at 240 m) makes the
        //     radius itself ragged. Without them the islands are circles;
        //   * the height is a profile of one scalar, the island mask, so every coast is
        //     the same coast: deep water, a shelf, a lagoon at -3..0 m, the beach at 0..3,
        //     coastal plain, hills. The profile is smooth at every junction;
        //   * the terraces are a quantisation of the 15..60 m band into 14 m steps,
        //     blended in by 0.6..0.95 of each step: soft plateaus for bases, towns and
        //     airfields, not the hard banding of a quantiser. The band stops at 60 m -
        //     above it a stair reads as an artificial pyramid on a mountain flank, and
        //     that range belongs to the ridged field instead;
        //   * the volcanic centres are ridged multifractal noise scaled by how far inland
        //     the point is (mask > 0.42) or how high it already stands (above ~55 m),
        //     190 m of it on top of the 330 m profile top, measured through a strong
        //     domain warp (+/-150 m at a 500 m wavelength in both axes) so the crests
        //     meander and spurs branch off the spine - without the warp the ridged
        //     noise sits on a radially symmetric bump and the peaks come out as cones;
        //     together they land the summits in the 300-500 m the request asks for;
        //   * the field's rim is forced to deep water (1.35 of mask below 1700..2060 m), so
        //     the clipmap never runs out of ground at an interesting place - the horizon is
        //     ocean in every direction.
        //
        // x and z are world metres in [-2048, +2048]; the result is metres, -36 .. ~495.
        struct Island
        {
            f32 X;
            f32 Z;
            f32 Radius;      // metres, before the coastline warp
            f32 Crest;       // scales this island's mask contribution: higher = taller
            u32 Seed;
        };

        inline constexpr Island kIslands[] = {
            {    0.0f,   430.0f, 780.0f, 1.00f,  101u },   // the main island, around the origin
            { 1250.0f,  -900.0f, 700.0f, 1.15f,  202u },   // the big volcanic one, south-east
            {-1320.0f,  -640.0f, 520.0f, 0.90f,  303u },   // west
            { -700.0f,  1520.0f, 400.0f, 0.80f,  404u },   // north-west
            { 1500.0f,  1230.0f, 380.0f, 0.78f,  505u },   // north-east
            {  180.0f, -1560.0f, 300.0f, 0.72f,  606u },   // south
            {-1750.0f,   900.0f, 240.0f, 0.66f,  707u },   // far west
            {  980.0f,   180.0f, 170.0f, 0.60f,  808u },   // an islet inside the bay
            { -420.0f,  -900.0f, 150.0f, 0.58f,  909u },   // an islet in the strait
            {-1000.0f,   260.0f, 130.0f, 0.55f, 1010u },   // an islet off the main coast
        };

        inline constexpr u32 kIslandCount = sizeof(kIslands) / sizeof(kIslands[0]);

        inline f32 ArchipelagoMetres(f32 x, f32 z) noexcept
        {
            // The domain warp: every point is moved before it is measured, which is what
            // turns "distance to a point" into a coastline with bays and peninsulas.
            const f32 warpedX = x + (300.0f * Fbm(x * (1.0f / 700.0f), z * (1.0f / 700.0f), 4u, 9001u));
            const f32 warpedZ = z + (300.0f * Fbm((x + 311.0f) * (1.0f / 700.0f),
                                                  (z - 173.0f) * (1.0f / 700.0f), 4u, 9002u));

            // The island mask: -1 is open ocean, 0 the shoreline, +1 a summit. The islands
            // are combined with max, not a sum, so overlapping islands keep their own coast
            // instead of growing a third one between them.
            f32 mask = -1.0f;
            for (u32 island = 0u; island < kIslandCount; ++island)
            {
                const Island& shape = kIslands[island];
                const f32 dx = warpedX - shape.X;
                const f32 dz = warpedZ - shape.Z;
                const f32 distance = std::sqrt((dx * dx) + (dz * dz));

                // The ragged radius: +-34% at a 240 m wavelength, so a 700 m island has
                // 200 m of coastline variation rather than a circle.
                const f32 ragged = 1.0f + (0.34f * Fbm(x * (1.0f / 240.0f), z * (1.0f / 240.0f),
                                                       4u, shape.Seed));
                const f32 candidate = (1.0f - (distance / (shape.Radius * ragged))) * shape.Crest;
                if (candidate > mask) mask = candidate;
            }

            // The rim: deep water beyond 1700 m, fully deep by 2060 m, so the last 350 m of
            // the field is ocean the clipmap can clip against without cutting an island.
            const f32 borderX = (x < 0.0f) ? -x : x;
            const f32 borderZ = (z < 0.0f) ? -z : z;
            const f32 border = (borderX > borderZ) ? borderX : borderZ;
            mask -= 1.35f * SmoothStepMetres(1700.0f, 2060.0f, border);

            // The profile of that one scalar. Cell for cell this is the shape of a Panau
            // coast: a flat deep floor, a shelf, the lagoon, the beach, the plain, the
            // hills, and the volcanic top the ridged noise below pushes to 450 m.
            f32 height;
            if (mask < -0.55f)
            {
                height = Band(mask, -1.20f, -0.55f, -36.0f, -35.0f);
            }
            else if (mask < -0.20f)
            {
                height = Band(mask, -0.55f, -0.20f, -35.0f, -4.0f);
            }
            else if (mask < -0.04f)
            {
                height = Band(mask, -0.20f, -0.04f, -4.0f, -1.2f);
            }
            else if (mask < 0.05f)
            {
                height = Band(mask, -0.04f, 0.05f, -1.2f, 2.5f);
            }
            else if (mask < 0.30f)
            {
                height = Band(mask, 0.05f, 0.30f, 2.5f, 16.0f);
            }
            else if (mask < 0.70f)
            {
                height = Band(mask, 0.30f, 0.70f, 16.0f, 120.0f);
            }
            else
            {
                height = Band(mask, 0.70f, 1.10f, 120.0f, 330.0f);
            }

            // The volcanic centres: nothing outside the middle of an island, so the ridges
            // start where the island is already high and read as its spine and its caldera.
            // Above ~55 m the gate opens even where the island mask has not - that whole
            // range is ridged country now, not terraced. The field is measured through a
            // strong domain warp: the sample point moves up to ~150 m at a 500 m wavelength
            // in both axes, so crests meander, spurs branch off the spine, and the smooth
            // envelope underneath stops reading as a cone - unwarped, the ridged noise sits
            // on a radially symmetric bump and the mountains come out as pyramids.
            const f32 interior = SmoothStepMetres(0.42f, 0.95f, mask);
            const f32 highGround = SmoothStepMetres(55.0f, 90.0f, height);
            const f32 ridgeGate = (interior > highGround) ? interior : highGround;
            if (ridgeGate > 0.0f)
            {
                const f32 ridgeX = x + (150.0f * Fbm(x * (1.0f / 500.0f),
                                                      z * (1.0f / 500.0f), 4u, 9201u));
                const f32 ridgeZ = z + (150.0f * Fbm((x + 613.0f) * (1.0f / 500.0f),
                                                      (z - 244.0f) * (1.0f / 500.0f), 4u, 9202u));
                height += 190.0f * RidgedFbm(ridgeX * (1.0f / 360.0f),
                                             ridgeZ * (1.0f / 360.0f), 7u, 31u) * ridgeGate;
            }

            // Small relief on the land only: on the sea floor it would show as a moire in
            // the shallow water, and the seabed is not what this world is about.
            const f32 land = SmoothStepMetres(-2.0f, 6.0f, height);
            if (land > 0.0f)
            {
                height += 1.7f * Fbm(x * (1.0f / 64.0f), z * (1.0f / 64.0f), 3u, 77u) * land;
            }

            // The terraces: the 15..60 m band quantised to 14 m steps, with 0.6..0.95 of
            // each step left as a slope and the rest flat. This is the "soft terracing"
            // a plateau world needs - the plateau is level, the climb to it is not a cliff.
            // The band ends at 60 m and fades over the last 14 of it: below sits the
            // plains a town can be built on, above belongs to the ridged field, where a
            // stair on a flank reads as an artificial pyramid rather than as ground.
            constexpr f32 kTerraceLow = 15.0f;
            constexpr f32 kTerraceHigh = 60.0f;
            constexpr f32 kTerraceStep = 14.0f;
            const f32 steps = (height - kTerraceLow) / kTerraceStep;
            const f32 whole = std::floor(steps);
            const f32 stepped = kTerraceLow +
                                ((whole + SmoothStepMetres(0.60f, 0.95f, steps - whole)) * kTerraceStep);
            const f32 blend = SmoothStepMetres(kTerraceLow - 4.0f, kTerraceLow + 8.0f, height) *
                              (1.0f - SmoothStepMetres(kTerraceHigh - 14.0f, kTerraceHigh, height));
            height += (stepped - height) * blend;

            return height;
        }

        // ---- orientation helpers ---------------------------------------------
        //
        // World metres -> continuous texel coordinate (0 at the low edge, kSide at the
        // high one), the same mapping uv * kSide - 0.5 the GPU performs. Kept here so the
        // CPU and the shader derive it from one statement of the grid.
        inline f32 TexelCoordinate(f32 metres) noexcept
        {
            return ((metres + kHalfMetres) / kTexelMetres) - 0.5f;
        }

        inline u32 ClampTexel(f32 coordinate) noexcept
        {
            if (!(coordinate > 0.0f)) return 0u;            // NaN and negatives
            const f32 maximum = static_cast<f32>(kSide - 1u);
            if (coordinate >= maximum) return kSide - 1u;
            return static_cast<u32>(coordinate);
        }
    }
}
