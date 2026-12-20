#pragma once

#include <cstdint>
#include <cstddef>       // std::size_t

// TextureCompressor.h - the terrain texture pipeline inside 05_AssetCooker:
// decode a user's image file, build the mip chain, encode BC1 (albedo, mips in
// linear light) or BC5 (normal maps, mips in plain code space), and pack the
// result into Assets/Cooked/Terrain/terrain_albedo.vtex or terrain_normals.vtex.
//
// Decoding is the one third-party file in this tree: stb_image.h v2.34 (public
// domain), included by TextureCompressor.cpp and linked nowhere else - this
// cooker is its only consumer, so the rule the runtime cares about still
// holds: nothing it cannot audit ever reaches the GPU. What it buys is format
// coverage instead of a hand-maintained allow-list - PNG, JPEG, BMP, TGA (raw
// *and* RLE), GIF, PSD, PNM, HDR, 16-bit - while a bad file stays an
// unambiguous error: stb's own reason, never a guess. Layer mapping is by
// FILE NAME (sand, grass, dirt, rock, and *_normal for the BC5 array), so a
// wider decoder never guesses at content either. Everything the GPU must agree
// with us on is still written from scratch, in the published spec's words:
//
//   BC1   one 8-byte block per 4 x 4 texels, two 565 endpoints in four-color
//         mode (color0 > color1 is forced - color0 <= color1 would switch the
//         block to three-color + transparent and punch holes in the texture);
//   BC5   two BC4 halves (3-bit indices, a 48-bit field, eight interpolation levels), red then
//         green: the normal-map format, cooked now so the runtime never has to
//         grow a second encoder ("for the future" in the task's words).
//
// Mip generation averages in *linear* light: every texel goes sRGB -> linear,
// the 2 x 2 box is taken there, and the result is encoded back to sRGB before it
// is BC1-encoded. Averaging in gamma space darkens every mip, which is exactly
// the "texture goes muddy as it recedes" artifact this pipeline exists to avoid.
//
// Memory: the cooker is a one-shot build tool (its heap is its own business),
// but the code still allocates the way the rest of this tree does - HeapAlloc
// for every long-lived byte (stb_image's decode buffer is malloc'd inside its
// own file and handed straight back), explicit frees, no exceptions, no STL
// containers - so a failure is a return code with a message, never an unwind.
//
// All entry points are noexcept and return false/0 with `error` filled on
// failure. `error` points at a static string: safe to print, never freed.

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    namespace TextureCook
    {
        // A decoded image: tightly packed RGBA8, row 0 at the TOP (stb_image
        // normalizes every file origin on the way in, so everything downstream
        // shares one orientation). Owned by the caller of Decode*: free with FreeImage.
        struct Image
        {
            u8* Rgba = nullptr;
            u32 Width = 0;
            u32 Height = 0;
        };

        // One mip level of one layer, RGBA8, ready to encode.
        struct MipLevel
        {
            u8* Rgba = nullptr;
            u32 Width = 0;
            u32 Height = 0;
        };

        // The four layers of terrain_albedo.vtex, in the array's order.
        constexpr u32 kLayerSand = 0u;
        constexpr u32 kLayerGrass = 1u;
        constexpr u32 kLayerDirt = 2u;
        constexpr u32 kLayerRock = 3u;

        // ---- decoding --------------------------------------------------------

        // Sniffs the file and decodes it to RGBA8 with row 0 at the TOP -
        // stb_image normalizes every origin (bottom-up BMP, bottom-left TGA)
        // to top-first, which the self-test asserts for both. Any format stb
        // reads is accepted (PNG, JPEG, BMP, TGA raw and RLE, ...); an
        // unrecognized or malformed file returns false with `error` carrying
        // stb's own description of what was wrong.
        bool DecodeTexture(const u8* data, u64 size, Image& out, const char*& error) noexcept;

        void FreeImage(Image& image) noexcept;

        // ---- mip chains ------------------------------------------------------

        // Fills `levels` (capacity `maxLevels`) with the halved copies of `base`,
        // stopping when the smallest dimension reaches 4 - the whole chain a BC1 or
        // BC5 texture can hold without a partial block. `averageInSrgb` selects the
        // colour rule (sRGB -> linear -> box -> sRGB, see the header) for albedo
        // layers; normal-map layers pass false and get the plain box average, whose
        // RG components are directions, not light - the shader rebuilds z from them
        // anyway, so an average that stays in range is the whole requirement.
        // Returns the level count written (>= 1 on success, 0 on allocation
        // failure). levels[0] is the base image itself (no copy).
        u32 BuildMipChain(const Image& base, MipLevel* levels, u32 maxLevels,
                          bool averageInSrgb, const char*& error) noexcept;

        void FreeMipChain(MipLevel* levels, u32 count) noexcept;

        // ---- block codecs (one 4 x 4 block each) ------------------------------

        // 16 texels RGBA -> the 8-byte BC1 block.
        void EncodeBc1Block(const u8* rgba16, u8 out[8]) noexcept;

        // 16 texels RG (two bytes each, red first) -> the 16-byte BC5 block:
        // a BC4 block for red, then one for green.
        void EncodeBc5Block(const u8* rg16, u8 out[16]) noexcept;

        // ---- assembly --------------------------------------------------------

        // Encodes every layer's chain into a vtex file. `layerMask` marks which
        // layers came from real files (the rest must already be neutral fill),
        // `hasCustomTextures` is written verbatim, `format` picks the codec -
        // VTex::kFormatBc1Srgb (RGBA -> 8-byte blocks) or VTex::kFormatBc5Unorm
        // (each texel's RG -> a 16-byte block: two BC4 halves, the tangent normal's
        // xy). `out` receives the file; returns its byte count, or 0 with `error`
        // set.
        u64 BuildVTex(const MipLevel* const* layers, u32 layerCount, u32 layerMask,
                      u32 hasCustomTextures, u32 format, u8* out, u64 capacity,
                      const char*& error) noexcept;

        // ---- the self-test ---------------------------------------------------

        // In-memory unit tests: synthetic BMP/TGA buffers through DecodeTexture (and
        // therefore through stb_image and the sniff path), a reference BC1/BC5
        // decoder against the encoders, the sRGB mip rule, the stub's exact bytes. Returns the number of failed checks (0 = pass);
        // prints one line per failure and a summary to stdout.
        u32 RunSelfTest() noexcept;
    }
}
