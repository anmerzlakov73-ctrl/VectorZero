#pragma once

#include <cmath>
#include <cstdint>

//
// HeightField.h - the world height field, shared by the asset cooker and the runtime.
//
// The ground is a *texture*, not a formula: one 512 x 512 R32_FLOAT height map covering
// the 256 m the clipmap draws, baked to Assets/Cooked/Terrain/world.heightmap.bin by
// 05_AssetCooker and sampled by Terrain.vs.hlsl with a linear CLAMP sampler. This header
// is the one place that says what that file is:
//
//   * the grid (side, extent, texel size) - so the cooker and the vertex shader cannot
//     disagree about where texel (i, j) sits in the world;
//   * the blob header (magic, version, side, format, range) - so a stale or truncated
//     file is rejected with a reason instead of sampled as garbage;
//   * the base field - the gentle analytic relief the terrain has always had, baked when
//     the user has not dropped a heightmap into Assets/Terrain.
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
// The base field is deliberately *not* a world generator: 5 m hills ~114 m apart and a
// 1.2 m diagonal ripple, the field the terrain has been drawn with since the first
// clipmap. It exists so the pipeline has data to sample on a fresh checkout, not so the
// ground has a shape worth looking at. A user heightmap replaces it; nothing here
// creates islands, coastlines or noise octaves.
//

namespace VZ
{
    namespace HeightField
    {
        using u32 = std::uint32_t;
        using u64 = std::uint64_t;
        using f32 = float;

        // ---- the grid ---------------------------------------------------------
        constexpr u32 kSide = 512u;                                     // texels per side
        constexpr f32 kMetres = 256.0f;                                 // the whole ground
        constexpr f32 kHalfMetres = kMetres * 0.5f;                     // -128 .. +128
        constexpr f32 kTexelMetres = kMetres / static_cast<f32>(kSide); // 0.5 m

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

        // ---- the base field ---------------------------------------------------
        //
        // Term for term the analytic height the clipmap used to compute in the vertex
        // shader. Two long-wavelength sines and a diagonal ripple: ~5.6 m of relief over
        // a 256 m field, with wavelengths of 114 and 146 m so the 0.5 m texel samples a
        // shape instead of a moire pattern.
        inline f32 BaseMetres(f32 x, f32 z) noexcept
        {
            return (5.0f * std::sin(x * 0.055f) * std::cos(z * 0.043f)) +
                   (1.2f * std::sin((x + z) * 0.11f));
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
