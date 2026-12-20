#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

// The generator runs under /fp:precise semantics even though the engine compiles the
// rest of itself with /fp:fast (Directory.Build.props). The bake is a feedback system:
// 131 072 droplets whose path decisions branch on float comparisons, then a thermal
// pass routing scree along an envelope built from those heights - an FMA fusion or a
// reassociation anywhere in it changes the rounding, the droplets take different
// channels, and the two CI configurations bake two different worlds (measured: with
// fusion the field peaks at 26613 cm, without it at 26529 cm, and every field pin -
// landmarks, frustum probes, the spawn ground under the camera - would then have to
// mean two different numbers). Precise regions keep Release, Debug and the g++ harness
// (-ffp-contract=off) on the same bits. The engine's hot paths keep their fast math.
#ifdef _MSC_VER
#pragma float_control(precise, on)
#endif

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
//     dropped a heightmap into Assets/Terrain: a few 1-2 km islands whose mountain height
//     follows the width of the land under them, carved afterwards by simulated water and
//     slumped to the angle of repose - no terraces, no cones, no vertical needles.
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
// FillArchipelago() *is* the world generator, and deliberately so: 4 km of islands in the
// style of Panau (Just Cause 2) - lagoons at -3..0 m, straits at -35 m, beaches, 15-50 m
// hills on the small islands, and 250-380 m mountain massifs that only form where the
// land is wide enough to carry them (a smoothed macro-mask of the shoreline, so height
// follows area and width), their ridges branched by domain warping and then carved by
// 131 072 simulated water droplets and a thermal pass at the 42 degree angle of repose.
// It is deterministic and allocation-free, so the cooker bakes it, the runtime falls back
// to it when the cooked blob is missing, and a test can evaluate it without either - all
// three running the same two passes over the same grid. ArchipelagoMetres() remains the
// pure per-texel *base* shape those passes start from. A user heightmap replaces the
// whole thing wholesale; when one is present the generator does not run.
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
        // The base shape, as arithmetic: Panau's coast, not its art. Every number below
        // is a design decision, and they were chosen together:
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
        //     coastal plain, hills. The profile is smooth at every junction and stops at
        //     85 m - the base gives every island its gentle 15-50 m shoulders, and
        //     *nothing* here is quantised: no terraces, no shelves, no stairs. Height
        //     above the shoulders belongs to the macro-masked ridged field below;
        //   * the field's rim is forced to deep water (1.35 of mask below 1700..2060 m), so
        //     the clipmap never runs out of ground at an interesting place - the horizon is
        //     ocean in every direction.
        //
        // What the per-texel function cannot do is decide how *wide* the land is - that
        // needs a neighbourhood - and it cannot erode, which is a process over the whole
        // field. FillArchipelago() below runs both: the macro-mask (a wide blur of the
        // shoreline) that gates the 250-380 m massifs to the middle of the big islands,
        // then the water and the slumping that carve them.
        //
        // x and z are world metres in [-2048, +2048]; the base result is metres, -36 .. 85.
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
            // coast: a flat deep floor, a shelf, the lagoon, the beach, the plain, and
            // gentle hills that stop at 85 m - the small islands' whole story is the
            // 16..50 m band, and the massifs above are the macro-masked field's job.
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
                height = Band(mask, 0.30f, 0.70f, 16.0f, 50.0f);
            }
            else
            {
                height = Band(mask, 0.70f, 1.10f, 50.0f, 85.0f);
            }

            // Small relief on the land only: on the sea floor it would show as a moire in
            // the shallow water, and the seabed is not what this world is about. This is
            // the only roughness the base adds - the slopes stay continuous and organic,
            // with no quantisation anywhere.
            const f32 land = SmoothStepMetres(-2.0f, 6.0f, height);
            if (land > 0.0f)
            {
                height += 1.7f * Fbm(x * (1.0f / 64.0f), z * (1.0f / 64.0f), 3u, 77u) * land;
            }

            return height;
        }

        // ---- the finished field ------------------------------------------------
        //
        // FillArchipelago is the generator the three readers share: it runs the base
        // profile onto the grid, adds the mountain massifs through the macro-mask, then
        // erodes. Deterministic and allocation-free - the only workspace is one static
        // scratch buffer, reused by the blur and by the thermal pass (they never overlap).
        // Single-threaded by contract: the cooker, the runtime fallback and the test each
        // fill one field once.

        inline f32* ErosionScratch() noexcept
        {
            // Two field-sized halves: the macro blur ping-pongs between them, and the
            // thermal pass reuses the first as its delta accumulator once the blur is
            // done. 32 MiB of BSS, touched only during a fill.
            static f32 scratch[kSide * kSide * 2u];
            return scratch;
        }

        // One separable box-blur pass over a field-sized buffer pair: source -> target
        // horizontally, then back vertically. The running sum is exact for the integer
        // part of the window and deterministic in float - the same statement in the same
        // order in every build - which is what a gate on the result needs.
        inline void BoxBlurPass(f32* source, f32* target, u32 radius) noexcept
        {
            const i32 side = static_cast<i32>(kSide);
            const i32 span = static_cast<i32>(radius) * 2 + 1;

            for (i32 row = 0; row < side; ++row)
            {
                const u32 rowBase = static_cast<u32>(row) * kSide;
                f32 sum = 0.0f;
                for (i32 i = 0; i <= static_cast<i32>(radius); ++i)
                {
                    const i32 clamp = (i < 0) ? 0 : ((i >= side) ? (side - 1) : i);
                    sum += source[rowBase + static_cast<u32>(clamp)];
                }
                for (i32 column = 0; column < side; ++column)
                {
                    target[rowBase + static_cast<u32>(column)] = sum / static_cast<f32>(span);
                    const i32 add = column + static_cast<i32>(radius) + 1;
                    const i32 sub = column - static_cast<i32>(radius);
                    const i32 addClamped = (add >= side) ? (side - 1) : add;
                    const i32 subClamped = (sub < 0) ? 0 : sub;
                    sum += source[rowBase + static_cast<u32>(addClamped)];
                    sum -= source[rowBase + static_cast<u32>(subClamped)];
                }
            }

            for (i32 column = 0; column < side; ++column)
            {
                f32 sum = 0.0f;
                for (i32 i = 0; i <= static_cast<i32>(radius); ++i)
                {
                    const i32 clamp = (i < 0) ? 0 : ((i >= side) ? (side - 1) : i);
                    sum += target[static_cast<u32>(clamp) * kSide + static_cast<u32>(column)];
                }
                for (i32 row = 0; row < side; ++row)
                {
                    source[row * kSide + static_cast<u32>(column)] = sum / static_cast<f32>(span);
                    const i32 add = row + static_cast<i32>(radius) + 1;
                    const i32 sub = row - static_cast<i32>(radius);
                    const i32 addClamped = (add >= side) ? (side - 1) : add;
                    const i32 subClamped = (sub < 0) ? 0 : sub;
                    sum += target[static_cast<u32>(addClamped) * kSide + static_cast<u32>(column)];
                    sum -= target[static_cast<u32>(subClamped) * kSide + static_cast<u32>(column)];
                }
            }
        }

        // A deterministic xorshift stream: the erosion has to produce the same channels
        // in the cooker, in the runtime fallback and in the test, on every compiler.
        inline u32 ErosionRandom(u32& state) noexcept
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        }

        inline f32 SampleBilinear(const f32* heights, f32 x, f32 z) noexcept
        {
            const i32 side = static_cast<i32>(kSide);
            const i32 cx = static_cast<i32>(std::floor(x));
            const i32 cz = static_cast<i32>(std::floor(z));
            const i32 cx0 = (cx < 0) ? 0 : ((cx >= side - 1) ? (side - 2) : cx);
            const i32 cz0 = (cz < 0) ? 0 : ((cz >= side - 1) ? (side - 2) : cz);
            const f32 fx = x - static_cast<f32>(cx0);
            const f32 fz = z - static_cast<f32>(cz0);
            const u32 row0 = static_cast<u32>(cz0) * kSide;
            const u32 row1 = row0 + kSide;
            const f32 h00 = heights[row0 + static_cast<u32>(cx0)];
            const f32 h10 = heights[row0 + static_cast<u32>(cx0 + 1)];
            const f32 h01 = heights[row1 + static_cast<u32>(cx0)];
            const f32 h11 = heights[row1 + static_cast<u32>(cx0 + 1)];
            return (h00 + ((h10 - h00) * fx)) + (((h01 + ((h11 - h01) * fx)) -
                                                  (h00 + ((h10 - h00) * fx))) * fz);
        }

        // ---- hydraulic erosion -------------------------------------------------
        //
        // Particle droplets, the Sebastian Lague shape of it: each drop walks downhill
        // with inertia, carries sediment proportional to how fast it falls, deposits
        // where it slows or climbs, and cuts the ground where its capacity is not full.
        // Starts are rejected until 131 072 of them stand on land above 2 m - above the
        // beach, so the shoreline and the lagoon stay exactly as the profile drew them -
        // and the whole run is driven by one xorshift stream, so the channels are part
        // of the world's identity, not of the day it was baked.
        inline void ErodeHydraulic(f32* heights) noexcept
        {
            constexpr u32 kDroplets = 131072u;      // the requested 120 000+, rounded up
            constexpr u32 kMaxAttempts = kDroplets * 16u;
            constexpr u32 kSteps = 48u;
            constexpr f32 kInertia = 0.05f;
            constexpr f32 kCapacity = 3.5f;
            constexpr f32 kMinSlope = 0.01f;
            constexpr f32 kDepositRate = 0.30f;
            constexpr f32 kErodeRate = 0.30f;
            constexpr f32 kEvaporation = 0.02f;
            constexpr f32 kGravity = 4.0f;
            constexpr f32 kStartLand = 2.0f;
            constexpr f32 kDry = 0.05f;
            constexpr f32 kUnit = 1.0f / 4294967296.0f;
            constexpr i32 kBrushRadius = 2;

            // 5x5 gaussian brush, sigma 1.25 texels, normalised to a sum of one: the
            // cut is spread so a droplet opens a shallow dish with soft walls instead
            // of a one-texel slot no bilinear filter can represent.
            constexpr f32 kBrush[25] = {
                0.0085f, 0.0223f, 0.0307f, 0.0223f, 0.0085f,   // dz = +-2
                0.0223f, 0.0583f, 0.0802f, 0.0583f, 0.0223f,   // dz = +-1
                0.0307f, 0.0802f, 0.1105f, 0.0802f, 0.0307f,   // dz =  0
                0.0223f, 0.0583f, 0.0802f, 0.0583f, 0.0223f,
                0.0085f, 0.0223f, 0.0307f, 0.0223f, 0.0085f,
            };

            u32 state = 0x9E3779B9u;
            u32 started = 0u;
            u32 attempts = 0u;
            while ((started < kDroplets) && (attempts < kMaxAttempts))
            {
                ++attempts;
                const f32 rx = static_cast<f32>(ErosionRandom(state)) * kUnit;
                const f32 rz = static_cast<f32>(ErosionRandom(state)) * kUnit;
                f32 px = 2.0f + (rx * static_cast<f32>(kSide - 4u));
                f32 pz = 2.0f + (rz * static_cast<f32>(kSide - 4u));
                if (SampleBilinear(heights, px, pz) <= kStartLand) continue;
                ++started;

                f32 dirX = 0.0f;
                f32 dirZ = 0.0f;
                f32 speed = 1.0f;
                f32 water = 1.0f;
                f32 sediment = 0.0f;

                for (u32 step = 0u; step < kSteps; ++step)
                {
                    const i32 side = static_cast<i32>(kSide);
                    const i32 cx = static_cast<i32>(std::floor(px));
                    const i32 cz = static_cast<i32>(std::floor(pz));
                    if ((cx < 1) || (cz < 1) || (cx >= side - 2) || (cz >= side - 2)) break;

                    const f32 fx = px - static_cast<f32>(cx);
                    const f32 fz = pz - static_cast<f32>(cz);
                    const u32 row0 = static_cast<u32>(cz) * kSide;
                    const u32 row1 = row0 + kSide;
                    const f32 h00 = heights[row0 + static_cast<u32>(cx)];
                    const f32 h10 = heights[row0 + static_cast<u32>(cx + 1)];
                    const f32 h01 = heights[row1 + static_cast<u32>(cx)];
                    const f32 h11 = heights[row1 + static_cast<u32>(cx + 1)];
                    const f32 here = (h00 + ((h10 - h00) * fx)) +
                                     (((h01 + ((h11 - h01) * fx)) - (h00 + ((h10 - h00) * fx))) * fz);
                    const f32 gradX = ((h10 - h00) * (1.0f - fz)) + ((h11 - h01) * fz);
                    const f32 gradZ = ((h01 - h00) * (1.0f - fx)) + ((h11 - h10) * fx);

                    dirX = (dirX * kInertia) - (gradX * (1.0f - kInertia));
                    dirZ = (dirZ * kInertia) - (gradZ * (1.0f - kInertia));
                    const f32 length = std::sqrt((dirX * dirX) + (dirZ * dirZ));
                    if (!(length > 1.0e-6f)) break;
                    dirX /= length;
                    dirZ /= length;

                    const f32 nextX = px + dirX;
                    const f32 nextZ = pz + dirZ;
                    const f32 there = SampleBilinear(heights, nextX, nextZ);
                    const f32 dh = there - here;      // > 0 climbing, < 0 falling

                    const f32 capacity = ((-dh > kMinSlope) ? -dh : kMinSlope) *
                                         speed * water * kCapacity;

                    if (dh > 0.0f)
                    {
                        // Climbing: the drop fills the step in front of it first.
                        const f32 fill = (sediment < dh) ? sediment : dh;
                        sediment -= fill;
                        const u32 add0 = static_cast<u32>(cz) * kSide + static_cast<u32>(cx);
                        heights[add0] += fill * ((1.0f - fx) * (1.0f - fz));
                        heights[add0 + 1u] += fill * (fx * (1.0f - fz));
                        heights[add0 + kSide] += fill * ((1.0f - fx) * fz);
                        heights[add0 + kSide + 1u] += fill * (fx * fz);
                    }

                    if (sediment > capacity)
                    {
                        const f32 drop = (sediment - capacity) * kDepositRate;
                        sediment -= drop;
                        const u32 add0 = static_cast<u32>(cz) * kSide + static_cast<u32>(cx);
                        heights[add0] += drop * ((1.0f - fx) * (1.0f - fz));
                        heights[add0 + 1u] += drop * (fx * (1.0f - fz));
                        heights[add0 + kSide] += drop * ((1.0f - fx) * fz);
                        heights[add0 + kSide + 1u] += drop * (fx * fz);
                    }
                    else if (dh < 0.0f)
                    {
                        // Falling with room in the bucket: cut, but never more than
                        // this step's own descent - a droplet cannot dig a well in
                        // one bounce.
                        f32 cut = (capacity - sediment) * kErodeRate;
                        const f32 maxCut = -dh;
                        if (cut > maxCut) cut = maxCut;
                        if (cut > 0.0f)
                        {
                            f32 taken = 0.0f;
                            for (i32 dz = -kBrushRadius; dz <= kBrushRadius; ++dz)
                            {
                                for (i32 dx = -kBrushRadius; dx <= kBrushRadius; ++dx)
                                {
                                    const i32 nx = cx + dx;
                                    const i32 nz = cz + dz;
                                    if ((nx < 0) || (nz < 0) ||
                                        (nx >= side) || (nz >= side)) continue;
                                    const f32 weight =
                                        kBrush[(dz + kBrushRadius) * 5 + (dx + kBrushRadius)];
                                    const u32 index =
                                        static_cast<u32>(nz) * kSide + static_cast<u32>(nx);
                                    const f32 bite = cut * weight;
                                    if (heights[index] > -40.0f)
                                    {
                                        heights[index] -= bite;
                                        taken += bite;
                                    }
                                }
                            }
                            sediment += taken;
                        }
                    }

                    px = nextX;
                    pz = nextZ;
                    const f32 fall = -dh;
                    speed = std::sqrt(((speed * speed) + (fall * kGravity)) > 0.0f
                                          ? ((speed * speed) + (fall * kGravity))
                                          : 0.0f);
                    water -= water * kEvaporation;
                    if (water < kDry) break;
                }
            }
        }

        // ---- thermal erosion ---------------------------------------------------
        //
        // The angle of repose: wherever the ground stands steeper than ~42 degrees
        // (tan 42 * 2 m = 1.8 m of drop per texel), the excess must end up as
        // scree at the foot of the face rather than on it.
        //
        // Two steps, both one pass over the field:
        //
        // 1. The talus envelope - h* = min over cells p of (h[p] + 1.8 * grid
        //    distance to p), the highest field that never stands more than the
        //    repose angle above a lower neighbour. That minimum-of-offsets form is
        //    exactly what one forward and one backward chamfer sweep compute on a
        //    grid, so the envelope is exact and feasible *by construction*: after
        //    step 1 no pair can be over the angle, whatever the input was.
        // 2. The excess (h - h*) is walked downhill across the envelope in
        //    descending order of envelope height. Each cell keeps as much as its
        //    own slack allows - min(neighbour envelope) + 1.8 - its own envelope,
        //    which is 0 on a face and positive at a foot or in a basin - and
        //    forwards the rest to its lowest neighbour, whose turn comes later
        //    because the order is descending. What a cell keeps is therefore
        //    scree that rests at the repose angle against everything below it,
        //    and the surplus runs on to the sea. The kept amount is bounded by
        //    the slack, so h* + kept is still within the angle of every
        //    neighbour - the result stays feasible without a second projection.
        //
        // Earlier attempts shed cell to cell in scan order instead. Those either
        // never converged (a fractional shed drains a face at O(1/length) per
        // pass) or oscillated (a full shed flips the cliff - the receiver ends
        // above the cell that filled it and the two hand the pile back and
        // forth). The envelope plus a single ordered deposit has neither
        // failure mode: there is no iteration to diverge from.

        // How many cells forwarded scree in the last run - a measurement channel
        // for the bake, and nothing the pipeline depends on.
        inline u32& ErodeThermalEvents() noexcept
        {
            static u32 events = 0u;
            return events;
        }

        inline void ErodeThermal(f32* heights) noexcept
        {
            constexpr f32 kTalusPerTexel = 1.80f; // tan(42 deg) * 2 m texel
            static u32 order[kSide * kSide];
            static f32 scree[kSide * kSide];      // the routed excess
            f32* const envelope = ErosionScratch();
            ErodeThermalEvents() = 0u;

            // 1. The talus envelope: one forward and one backward sweep of
            //    env[c] = min(env[c], env[neighbour] + talus) is the exact
            //    min-over-offsets transform on a grid; two rounds guard the
            //    corner wrap-around.
            for (u32 index = 0u; index < (kSide * kSide); ++index)
            {
                envelope[index] = heights[index];
                scree[index] = 0.0f;
            }
            for (u32 sweep = 0u; sweep < 2u; ++sweep)
            {
                for (u32 row = 0u; row < kSide; ++row)
                {
                    for (u32 column = 0u; column < kSide; ++column)
                    {
                        const u32 index = (row * kSide) + column;
                        f32 best = envelope[index];
                        if ((column > 0u) && (envelope[index - 1u] + kTalusPerTexel < best))
                            best = envelope[index - 1u] + kTalusPerTexel;
                        if ((row > 0u) && (envelope[index - kSide] + kTalusPerTexel < best))
                            best = envelope[index - kSide] + kTalusPerTexel;
                        envelope[index] = best;
                    }
                }
                for (u32 row = kSide; row-- > 0u;)
                {
                    for (u32 column = kSide; column-- > 0u;)
                    {
                        const u32 index = (row * kSide) + column;
                        f32 best = envelope[index];
                        if ((column + 1u < kSide) && (envelope[index + 1u] + kTalusPerTexel < best))
                            best = envelope[index + 1u] + kTalusPerTexel;
                        if ((row + 1u < kSide) && (envelope[index + kSide] + kTalusPerTexel < best))
                            best = envelope[index + kSide] + kTalusPerTexel;
                        envelope[index] = best;
                    }
                }
            }

            // 2a. Sort by envelope, descending, with the index as a tie-break:
            //     an exact float comparison, so a cell whose envelope is strictly
            //     lower always comes strictly later. Quantised buckets cannot
            //     promise that - two cells 0.01 m apart share a bucket, the
            //     downhill target lands in scan order *before* the sender, and
            //     every pile forwarded into it after its turn is never routed
            //     again (that is how a 40 km spike grew in the first attempt).
            for (u32 index = 0u; index < (kSide * kSide); ++index) order[index] = index;
            std::sort(order, order + (kSide * kSide),
                      [envelope](u32 a, u32 b)
                      {
                          const f32 heightA = envelope[a];
                          const f32 heightB = envelope[b];
                          if (heightA != heightB) return heightA > heightB;
                          return a < b;
                      });

            // 2b. Route the excess downhill across the envelope, highest first.
            for (u32 position = 0u; position < (kSide * kSide); ++position)
            {
                const u32 index = order[position];
                const u32 row = index / kSide;
                const u32 column = index % kSide;

                // Own excess plus whatever the cells uphill already forwarded
                // here - they are all processed earlier, because the order is
                // descending and their target (this cell) has a lower envelope.
                f32 carry = (heights[index] - envelope[index]) + scree[index];
                if (!(carry > 0.0f)) continue;

                // The downhill target, restricted to neighbours that are still
                // *unprocessed* in this pass: strictly lower envelope always is,
                // and an equal-envelope neighbour is only later when its index is
                // greater (the tie-break the sort used). Material that has no
                // such target - a basin floor with every outlet already passed -
                // keeps what its slack allows and drops the rest: the surplus
                // would need a spill-point search across saddles, and it lands
                // invisibly in basins and gullies that are already full.
                u32 lowest = index;
                f32 lowestEnvelope = 0.0f;
                bool haveTarget = false;
                const u32 neighbours[4] = {
                    (column > 0u) ? (index - 1u) : index,
                    (column + 1u < kSide) ? (index + 1u) : index,
                    (row > 0u) ? (index - kSide) : index,
                    (row + 1u < kSide) ? (index + kSide) : index
                };
                for (u32 n = 0u; n < 4u; ++n)
                {
                    const u32 neighbour = neighbours[n];
                    if (neighbour == index) continue;
                    const f32 neighbourEnvelope = envelope[neighbour];
                    const bool later = (neighbourEnvelope < envelope[index]) ||
                                       ((neighbourEnvelope == envelope[index]) &&
                                        (neighbour > index));
                    if (!later) continue;
                    if (!haveTarget || (neighbourEnvelope < lowestEnvelope) ||
                        ((neighbourEnvelope == lowestEnvelope) && (neighbour < lowest)))
                    {
                        haveTarget = true;
                        lowest = neighbour;
                        lowestEnvelope = neighbourEnvelope;
                    }
                }

                if (!haveTarget)
                {
                    const f32 floorSlack = kTalusPerTexel;  // one texel of scree fits
                    scree[index] = (carry < floorSlack) ? carry : floorSlack;
                    continue;
                }
                const f32 slack = (lowestEnvelope + kTalusPerTexel) - envelope[index];
                const f32 keep = (carry < slack) ? carry : slack;
                carry -= keep;
                scree[index] = keep;          // bounded by the slack: feasible
                if (carry > 0.0f)
                {
                    scree[lowest] += carry;   // downhill: that cell's turn is later
                    ++ErodeThermalEvents();
                }
            }

            // 3. The field is the envelope with the scree that stayed on it.
            for (u32 index = 0u; index < (kSide * kSide); ++index)
            {
                heights[index] = envelope[index] + scree[index];
            }
        }

        // The whole pipeline, in the grid the header documents (row 0 at z = -2048,
        // x fastest). Order matters: the macro-mask reads the *base* shoreline, the
        // massifs stand on it, the water carves what stands, and the slumping finishes.
        inline void FillArchipelago(f32* heights) noexcept
        {
            // 1. the base profile, one evaluation per texel.
            for (u32 row = 0u; row < kSide; ++row)
            {
                const f32 z = -kHalfMetres + ((static_cast<f32>(row) + 0.5f) * kTexelMetres);
                for (u32 column = 0u; column < kSide; ++column)
                {
                    const f32 x = -kHalfMetres +
                                  ((static_cast<f32>(column) + 0.5f) * kTexelMetres);
                    heights[(row * kSide) + column] = ArchipelagoMetres(x, z);
                }
            }

            // 2. the macro-mask: how much land surrounds this point, from a wide blur of
            //    the shoreline (1 = the middle of a big island, ~0.1 = an islet). Two
            //    box passes of 440 m read as a ~360 m gaussian - wide enough that only
            //    a 1.4-2.5 km landmass saturates it, which is what makes the height of
            //    the mountains follow the width of the ground under them.
            f32* const macroA = ErosionScratch();
            f32* const macroB = macroA + (kSide * kSide);
            for (u32 index = 0u; index < (kSide * kSide); ++index)
            {
                macroA[index] = (heights[index] > 0.0f) ? 1.0f : 0.0f;
            }
            constexpr u32 kMacroRadius = 220u;       // 440 m of shoreline to either side
            BoxBlurPass(macroA, macroB, kMacroRadius);
            BoxBlurPass(macroA, macroB, kMacroRadius);

            // 3. the massifs: ridged multifractal through a strong two-scale domain
            //    warp, gated by the macro-mask. The warp (180 m at 600 m plus 45 m at
            //    140 m, sample point only) is what makes crests meander and spurs
            //    branch - unwarped, the ridged noise sits on a symmetric bump and the
            //    mountain comes out as a cone. The gate is the macro-mask measured at
            //    the island centres (0.86 on the main island, 0.74 on the volcanic one,
            //    0.62 and below everywhere smaller), so the transition from "hills" to
            //    "massif" sits exactly between the 1 km islands and the 1.4 km ones,
            //    and it is multiplied by the ground's own height so the blur's halo
            //    over a strait can never raise a seamount in a lagoon. 330 m of ridge
            //    over the 85 m shoulder puts the wide islands' summits in the middle
            //    of the 250-380 m band; the small islands keep their 15-50 m hills.
            for (u32 row = 0u; row < kSide; ++row)
            {
                const f32 z = -kHalfMetres + ((static_cast<f32>(row) + 0.5f) * kTexelMetres);
                for (u32 column = 0u; column < kSide; ++column)
                {
                    const u32 index = (row * kSide) + column;
                    const f32 shoreline = SmoothStepMetres(-2.0f, 4.0f, heights[index]);
                    const f32 gain = SmoothStepMetres(0.63f, 0.74f, macroA[index]) * shoreline;
                    if (!(gain > 0.0f)) continue;

                    const f32 x = -kHalfMetres +
                                  ((static_cast<f32>(column) + 0.5f) * kTexelMetres);
                    const f32 warpX = x +
                                      (180.0f * Fbm(x * (1.0f / 600.0f), z * (1.0f / 600.0f),
                                                    4u, 9201u)) +
                                      (45.0f * Fbm(x * (1.0f / 140.0f), z * (1.0f / 140.0f),
                                                   3u, 9211u));
                    const f32 warpZ = z +
                                      (180.0f * Fbm((x + 613.0f) * (1.0f / 600.0f),
                                                    (z - 244.0f) * (1.0f / 600.0f),
                                                    4u, 9202u)) +
                                      (45.0f * Fbm((x - 407.0f) * (1.0f / 140.0f),
                                                   (z + 851.0f) * (1.0f / 140.0f),
                                                   3u, 9212u));
                    const f32 ridge = RidgedFbm(warpX * (1.0f / 700.0f),
                                                warpZ * (1.0f / 700.0f), 8u, 31u);
                    heights[index] += 330.0f * ridge * gain;
                }
            }

            // 4. water, then gravity.
            ErodeHydraulic(heights);
            ErodeThermal(heights);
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

// End of the precise region: everything this header declared keeps /fp:precise
// semantics, the rest of the including translation unit returns to the project's
// /fp:fast model it had before the include.
#ifdef _MSC_VER
#pragma float_control(precise, off)
#endif
