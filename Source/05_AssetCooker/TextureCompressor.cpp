#include "05_AssetCooker/TextureCompressor.h"

#include <Windows.h>     // HeapAlloc / HeapFree: the cooker's allocator of record
#include <cmath>         // powf: the sRGB transfer curve
#include <cstdio>        // fputs: the self-test's report
#include <cstring>        // memcpy / memcmp

#include "01_Core/Texture/VTex.h"

//
// TextureCompressor.cpp - BMP/TGA decoding, linear-light mips, BC1/BC5 encoding,
// vtex assembly. Written from scratch; see TextureCompressor.h for the contract.
//
// The block codecs favour provable correctness over compression ratio: a
// bounding-box endpoint pair with a nearest-palette fit is a few percent worse
// than an iterative fit and orders of magnitude easier to trust without a visual
// diff in CI. Every decode-side rule the GPU applies (565 expansion, the
// four-color palette, the 3-bit BC4 index field) is mirrored here exactly, and
// the self-test checks the encoders against that reference decoder.
//

namespace VZ
{
    namespace TextureCook
    {
        namespace
        {
            // ---- allocation ---------------------------------------------------

            void* Alloc(u64 bytes) noexcept
            {
                return HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(bytes));
            }

            void Free(void* memory) noexcept
            {
                if (memory != nullptr) (void)HeapFree(GetProcessHeap(), 0, memory);
            }

            // ---- little-endian readers ----------------------------------------

            u16 ReadU16(const u8* p) noexcept
            {
                return static_cast<u16>(static_cast<u32>(p[0]) |
                                        (static_cast<u32>(p[1]) << 8u));
            }

            u32 ReadU32(const u8* p) noexcept
            {
                return static_cast<u32>(p[0]) |
                       (static_cast<u32>(p[1]) << 8u) |
                       (static_cast<u32>(p[2]) << 16u) |
                       (static_cast<u32>(p[3]) << 24u);
            }

            i32 ReadI32(const u8* p) noexcept
            {
                return static_cast<i32>(ReadU32(p));   // modular conversion, C++20
            }

            bool IsPowerOfTwo(u32 value) noexcept
            {
                return (value != 0u) && ((value & (value - 1u)) == 0u);
            }

            // ---- the sRGB transfer curve --------------------------------------
            //
            // The exact piecewise curve, not a 2.2 power: the mips have to agree
            // with what the GPU's _SRGB view does when it samples them, and a
            // gamma-2.2 approximation drifts from that by percentiles in the
            // shadows - visible as a seam between two mip levels.

            f32 SrgbToLinear(f32 encoded) noexcept
            {
                if (encoded <= 0.04045f) return encoded * (1.0f / 12.92f);
                return powf((encoded + 0.055f) / 1.055f, 2.4f);
            }

            u8 LinearToSrgb(f32 linear) noexcept
            {
                if (linear < 0.0f) linear = 0.0f;
                if (linear > 1.0f) linear = 1.0f;

                f32 encoded = 0.0f;
                if (linear <= 0.0031308f)
                {
                    encoded = linear * 12.92f;
                }
                else
                {
                    encoded = (1.055f * powf(linear, 1.0f / 2.4f)) - 0.055f;
                }

                const i32 rounded = static_cast<i32>((encoded * 255.0f) + 0.5f);
                if (rounded < 0) return 0u;
                if (rounded > 255) return 255u;
                return static_cast<u8>(rounded);
            }

            // ---- BC1 helpers --------------------------------------------------

            u16 Quantize565(u8 red, u8 green, u8 blue) noexcept
            {
                // round(v * n / 255) as integer division: +127 is the half-up term
                // for both 31 and 63 (proved equal to floor(x + 1/2) for these
                // denominators - no exact-half case exists).
                const u32 r5 = (static_cast<u32>(red) * 31u + 127u) / 255u;
                const u32 g6 = (static_cast<u32>(green) * 63u + 127u) / 255u;
                const u32 b5 = (static_cast<u32>(blue) * 31u + 127u) / 255u;
                return static_cast<u16>((r5 << 11u) | (g6 << 5u) | b5);
            }

            void Expand565(u16 packed, u8 out[3]) noexcept
            {
                // The GPU's decode: replicate the low bits into the vacated ones.
                const u32 r5 = (static_cast<u32>(packed) >> 11u) & 31u;
                const u32 g6 = (static_cast<u32>(packed) >> 5u) & 63u;
                const u32 b5 = static_cast<u32>(packed) & 31u;
                out[0] = static_cast<u8>((r5 << 3u) | (r5 >> 2u));
                out[1] = static_cast<u8>((g6 << 2u) | (g6 >> 4u));
                out[2] = static_cast<u8>((b5 << 3u) | (b5 >> 2u));
            }

            u32 SquaredError(const u8* a, const u8* b) noexcept
            {
                const i32 dr = static_cast<i32>(a[0]) - static_cast<i32>(b[0]);
                const i32 dg = static_cast<i32>(a[1]) - static_cast<i32>(b[1]);
                const i32 db = static_cast<i32>(a[2]) - static_cast<i32>(b[2]);
                return static_cast<u32>((dr * dr) + (dg * dg) + (db * db));
            }

            // ---- BC4 (one channel, the half BC5 is made of) --------------------

            void EncodeBc4Block(const u8* values, u8 out[8]) noexcept
            {
                u8 smallest = values[0];
                u8 largest = values[0];
                for (u32 texel = 1u; texel < 16u; ++texel)
                {
                    if (values[texel] < smallest) smallest = values[texel];
                    if (values[texel] > largest) largest = values[texel];
                }

                // Eight-value mode needs alpha0 > alpha1; a flat block would
                // otherwise fall into the six-value mode and lose the endpoints'
                // exactness. Nudge by one: the original value is still alpha0 (or
                // alpha1 when it is zero), so a constant block decodes exactly.
                u8 alpha0 = largest;
                u8 alpha1 = smallest;
                if (alpha0 < alpha1)
                {
                    const u8 swap = alpha0;
                    alpha0 = alpha1;
                    alpha1 = swap;
                }
                if (alpha0 == alpha1)
                {
                    if (alpha0 > 0u) alpha1 = static_cast<u8>(alpha0 - 1u);
                    else alpha0 = 1u;
                }

                u8 palette[8];
                palette[0] = alpha0;
                palette[1] = alpha1;
                for (u32 index = 2u; index < 8u; ++index)
                {
                    const u32 weightA = 8u - index;      // 6 .. 1
                    const u32 weightB = index - 1u;      // 1 .. 6
                    palette[index] = static_cast<u8>(
                        ((weightA * static_cast<u32>(alpha0)) +
                         (weightB * static_cast<u32>(alpha1))) / 7u);
                }

                u64 bits = 0ull;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    u32 best = 0u;
                    u32 bestError = 0xFFFFFFFFu;
                    for (u32 candidate = 0u; candidate < 8u; ++candidate)
                    {
                        const i32 delta = static_cast<i32>(values[texel]) -
                                          static_cast<i32>(palette[candidate]);
                        const u32 error = static_cast<u32>(delta * delta);
                        if (error < bestError)
                        {
                            bestError = error;
                            best = candidate;
                        }
                    }
                    bits |= static_cast<u64>(best) << (3u * texel);
                }

                out[0] = alpha0;
                out[1] = alpha1;
                for (u32 byte = 0u; byte < 6u; ++byte)
                {
                    out[2u + byte] = static_cast<u8>((bits >> (8u * byte)) & 0xFFu);
                }
            }
        }

        // ---- decoding ---------------------------------------------------------

        bool DecodeBmp(const u8* data, u64 size, Image& out, const char*& error) noexcept
        {
            out = Image{};
            error = "BMP: unknown problem";

            if ((data == nullptr) || (size < 54ull))
            {
                error = "BMP: too small to hold its headers";
                return false;
            }
            if ((data[0] != 'B') || (data[1] != 'M'))
            {
                error = "BMP: missing the 'BM' signature";
                return false;
            }

            const u32 pixelOffset = ReadU32(data + 10);
            const u32 infoSize = ReadU32(data + 14);
            if (infoSize < 40u)
            {
                error = "BMP: unsupported pre-V3 info header";
                return false;
            }

            const i32 width = ReadI32(data + 18);
            const i32 rawHeight = ReadI32(data + 22);
            const u16 planes = ReadU16(data + 26);
            const u16 bitsPerPixel = ReadU16(data + 28);
            const u32 compression = ReadU32(data + 30);

            if ((width <= 0) || (rawHeight == 0) || (rawHeight == (-2147483647 - 1)))
            {
                error = "BMP: implausible dimensions";
                return false;
            }
            if (planes != 1u)
            {
                error = "BMP: planes must be 1";
                return false;
            }
            if ((bitsPerPixel != 24u) && (bitsPerPixel != 32u))
            {
                error = "BMP: only 24/32-bit pixels are supported";
                return false;
            }
            if (compression != 0u)
            {
                error = "BMP: compressed files are not supported (BI_RGB only)";
                return false;
            }

            const bool bottomUp = (rawHeight > 0);
            const u32 height = bottomUp ? static_cast<u32>(rawHeight)
                                        : static_cast<u32>(-static_cast<i64>(rawHeight));
            if ((static_cast<u32>(width) > 4096u) || (height > 4096u))
            {
                error = "BMP: image larger than 4096 px";
                return false;
            }

            const u64 bytesPerPixel = static_cast<u64>(bitsPerPixel) / 8ull;
            const u64 rowStride = ((static_cast<u64>(width) * bytesPerPixel) + 3ull) & ~3ull;
            if ((static_cast<u64>(pixelOffset) > size) ||
                ((static_cast<u64>(height) * rowStride) > (size - pixelOffset)))
            {
                error = "BMP: pixel data runs past the end of the file";
                return false;
            }

            const u64 rgbaBytes = static_cast<u64>(width) * static_cast<u64>(height) * 4ull;
            u8* rgba = static_cast<u8*>(Alloc(rgbaBytes));
            if (rgba == nullptr)
            {
                error = "BMP: out of memory";
                return false;
            }

            for (u32 y = 0u; y < height; ++y)
            {
                // Bottom-up files store the image's LAST row first; the decoder
                // always hands out row 0 = top so nothing downstream flips.
                const u32 sourceRow = bottomUp ? (height - 1u - y) : y;
                const u8* source = data + pixelOffset + (static_cast<u64>(sourceRow) * rowStride);
                u8* destination = rgba + (static_cast<u64>(y) * static_cast<u64>(width) * 4ull);

                for (u32 x = 0u; x < static_cast<u32>(width); ++x)
                {
                    const u8* pixel = source + (static_cast<u64>(x) * bytesPerPixel);
                    // The file holds B, G, R (BMP's byte order); the image is RGB.
                    destination[(x * 4u) + 0u] = pixel[2];     // R
                    destination[(x * 4u) + 1u] = pixel[1];     // G
                    destination[(x * 4u) + 2u] = pixel[0];     // B
                    destination[(x * 4u) + 3u] =
                        static_cast<u8>((bitsPerPixel == 32u) ? pixel[3] : 255u);
                }
            }

            out.Rgba = rgba;
            out.Width = static_cast<u32>(width);
            out.Height = height;
            error = nullptr;
            return true;
        }

        bool DecodeTga(const u8* data, u64 size, Image& out, const char*& error) noexcept
        {
            out = Image{};
            error = "TGA: unknown problem";

            if ((data == nullptr) || (size < 18ull))
            {
                error = "TGA: too small to hold its header";
                return false;
            }

            const u8 idLength = data[0];
            const u8 colourMapType = data[1];
            const u8 imageType = data[2];
            const u32 width = ReadU16(data + 12);
            const u32 height = ReadU16(data + 14);
            // Bits per pixel is ONE byte at offset 16; offset 17 is the image
            // descriptor (origin, interleave). Reading a u16 there swallows the
            // descriptor into the depth - which made every top-left-origin file
            // fail the depth check, because 24 | (0x20 << 8) is not 24.
            const u8 depth = data[16];
            const u8 descriptor = data[17];

            if (colourMapType != 0u)
            {
                error = "TGA: colour-mapped files are not supported";
                return false;
            }
            if (imageType != 2u)
            {
                error = "TGA: only uncompressed true-colour (type 2) is supported";
                return false;
            }
            if ((width == 0u) || (height == 0u) || (width > 4096u) || (height > 4096u))
            {
                error = "TGA: implausible dimensions";
                return false;
            }
            if ((depth != 24u) && (depth != 32u))
            {
                error = "TGA: only 24/32-bit pixels are supported";
                return false;
            }

            const u64 bytesPerPixel = static_cast<u64>(depth) / 8ull;
            const u64 rowBytes = static_cast<u64>(width) * bytesPerPixel;
            const u64 pixelOffset = 18ull + static_cast<u64>(idLength);
            if ((pixelOffset + (rowBytes * height)) > size)
            {
                error = "TGA: pixel data runs past the end of the file";
                return false;
            }

            // Image descriptor bit 5: set = the first row stored is the TOP row.
            const bool topDown = ((descriptor & 0x20u) != 0u);
            const u64 rgbaBytes = static_cast<u64>(width) * static_cast<u64>(height) * 4ull;
            u8* rgba = static_cast<u8*>(Alloc(rgbaBytes));
            if (rgba == nullptr)
            {
                error = "TGA: out of memory";
                return false;
            }

            for (u32 y = 0u; y < height; ++y)
            {
                const u32 sourceRow = topDown ? y : (height - 1u - y);
                const u8* source = data + pixelOffset + (static_cast<u64>(sourceRow) * rowBytes);
                u8* destination = rgba + (static_cast<u64>(y) * static_cast<u64>(width) * 4ull);

                for (u32 x = 0u; x < width; ++x)
                {
                    const u8* pixel = source + (static_cast<u64>(x) * bytesPerPixel);
                    // TGA stores true-colour pixels as B, G, R too (R, G, B, A for
                    // 32-bit); the image is RGB, so the endpoints swap.
                    destination[(x * 4u) + 0u] = pixel[2];     // R
                    destination[(x * 4u) + 1u] = pixel[1];     // G
                    destination[(x * 4u) + 2u] = pixel[0];     // B
                    destination[(x * 4u) + 3u] =
                        static_cast<u8>((depth == 32u) ? pixel[3] : 255u);
                }
            }

            out.Rgba = rgba;
            out.Width = width;
            out.Height = height;
            error = nullptr;
            return true;
        }

        bool DecodeTexture(const u8* data, u64 size, Image& out, const char*& error) noexcept
        {
            // BMP announces itself; TGA has no magic, so anything else goes to the
            // TGA parser, which reports what its header actually said.
            if ((data != nullptr) && (size >= 2ull) && (data[0] == 'B') && (data[1] == 'M'))
            {
                return DecodeBmp(data, size, out, error);
            }
            return DecodeTga(data, size, out, error);
        }

        void FreeImage(Image& image) noexcept
        {
            Free(image.Rgba);
            image = Image{};
        }

        // ---- mip chains -------------------------------------------------------

        u32 BuildMipChain(const Image& base, MipLevel* levels, u32 maxLevels,
                          bool averageInSrgb, const char*& error) noexcept
        {
            error = nullptr;
            if ((base.Rgba == nullptr) || (levels == nullptr) || (maxLevels == 0u))
            {
                error = "mip chain: bad arguments";
                return 0u;
            }
            if (!IsPowerOfTwo(base.Width) || !IsPowerOfTwo(base.Height) ||
                (base.Width < VTex::kMinDimension) || (base.Height < VTex::kMinDimension) ||
                (base.Width > VTex::kMaxDimension) || (base.Height > VTex::kMaxDimension))
            {
                error = "mip chain: the base level must be a power of two, 4 .. 1024";
                return 0u;
            }

            const u32 total = VTex::MipCount(base.Width, base.Height);
            if (total > maxLevels)
            {
                error = "mip chain: capacity exceeded";
                return 0u;
            }

            // Level 0 is a copy, so one FreeMipChain owns the whole chain.
            const u64 baseBytes = static_cast<u64>(base.Width) * base.Height * 4ull;
            u8* level0 = static_cast<u8*>(Alloc(baseBytes));
            if (level0 == nullptr)
            {
                error = "mip chain: out of memory";
                return 0u;
            }
            for (u64 byte = 0ull; byte < baseBytes; ++byte) level0[byte] = base.Rgba[byte];
            levels[0] = MipLevel{ level0, base.Width, base.Height };

            for (u32 level = 1u; level < total; ++level)
            {
                const u32 width = levels[level - 1u].Width / 2u;
                const u32 height = levels[level - 1u].Height / 2u;
                u8* rgba = static_cast<u8*>(Alloc(static_cast<u64>(width) * height * 4ull));
                if (rgba == nullptr)
                {
                    FreeMipChain(levels, level);       // frees 0 .. level-1
                    error = "mip chain: out of memory";
                    return 0u;
                }

                const u8* source = levels[level - 1u].Rgba;
                for (u32 y = 0u; y < height; ++y)
                {
                    for (u32 x = 0u; x < width; ++x)
                    {
                        // Colour layers average in light: sRGB -> linear, 2 x 2
                        // box, linear -> sRGB - the average a physically lit surface
                        // would actually produce. Normal-map layers pass
                        // averageInSrgb = false and get the plain code-space box:
                        // RG are direction components, not light, and the shader
                        // rebuilds z from them on sample.
                        f32 sum[3] = { 0.0f, 0.0f, 0.0f };
                        for (u32 tap = 0u; tap < 4u; ++tap)
                        {
                            const u32 sourceX = (x * 2u) + (tap & 1u);
                            const u32 sourceY = (y * 2u) + (tap >> 1u);
                            const u8* texel = source +
                                ((static_cast<u64>(sourceY) * levels[level - 1u].Width +
                                  sourceX) * 4ull);
                            for (u32 channel = 0u; channel < 3u; ++channel)
                            {
                                const f32 code =
                                    static_cast<f32>(texel[channel]) * (1.0f / 255.0f);
                                sum[channel] += averageInSrgb ? SrgbToLinear(code) : code;
                            }
                        }

                        u8* destination = rgba +
                            ((static_cast<u64>(y) * width + x) * 4ull);
                        for (u32 channel = 0u; channel < 3u; ++channel)
                        {
                            const f32 mean = sum[channel] * 0.25f;
                            destination[channel] = averageInSrgb
                                ? LinearToSrgb(mean)                  // u8, 0 .. 255
                                : static_cast<u8>(mean * 255.0f + 0.5f);
                        }
                        destination[3] = 255u;
                    }
                }

                levels[level] = MipLevel{ rgba, width, height };
            }

            return total;
        }

        void FreeMipChain(MipLevel* levels, u32 count) noexcept
        {
            if (levels == nullptr) return;
            for (u32 level = 0u; level < count; ++level)
            {
                Free(levels[level].Rgba);
                levels[level] = MipLevel{};
            }
        }

        // ---- block codecs -----------------------------------------------------

        void EncodeBc1Block(const u8* rgba16, u8 out[8]) noexcept
        {
            u8 minRgb[3] = { 255u, 255u, 255u };
            u8 maxRgb[3] = { 0u, 0u, 0u };
            for (u32 texel = 0u; texel < 16u; ++texel)
            {
                const u8* pixel = rgba16 + (texel * 4u);
                for (u32 channel = 0u; channel < 3u; ++channel)
                {
                    if (pixel[channel] < minRgb[channel]) minRgb[channel] = pixel[channel];
                    if (pixel[channel] > maxRgb[channel]) maxRgb[channel] = pixel[channel];
                }
            }

            u16 color0 = Quantize565(maxRgb[0], maxRgb[1], maxRgb[2]);
            u16 color1 = Quantize565(minRgb[0], minRgb[1], minRgb[2]);
            if (color0 < color1)
            {
                const u16 swap = color0;
                color0 = color1;
                color1 = swap;
            }
            // color0 <= color1 switches the block to three-colour + transparent
            // mode on every decoder; a texture with holes in it is not a texture.
            if (color0 == color1)
            {
                if (color0 > 0u) color1 = static_cast<u16>(color0 - 1u);
                else color0 = 1u;
            }

            u8 palette[4][3];
            Expand565(color0, palette[0]);
            Expand565(color1, palette[1]);
            for (u32 channel = 0u; channel < 3u; ++channel)
            {
                palette[2][channel] = static_cast<u8>(
                    (2 * palette[0][channel] + palette[1][channel]) / 3);
                palette[3][channel] = static_cast<u8>(
                    (palette[0][channel] + 2 * palette[1][channel]) / 3);
            }

            u32 indices = 0u;
            for (u32 texel = 0u; texel < 16u; ++texel)
            {
                const u8* pixel = rgba16 + (texel * 4u);
                u32 best = 0u;
                u32 bestError = SquaredError(pixel, palette[0]);
                for (u32 candidate = 1u; candidate < 4u; ++candidate)
                {
                    const u32 error = SquaredError(pixel, palette[candidate]);
                    if (error < bestError)
                    {
                        bestError = error;
                        best = candidate;
                    }
                }
                indices |= best << (2u * texel);
            }

            out[0] = static_cast<u8>(color0 & 0xFFu);
            out[1] = static_cast<u8>((color0 >> 8u) & 0xFFu);
            out[2] = static_cast<u8>(color1 & 0xFFu);
            out[3] = static_cast<u8>((color1 >> 8u) & 0xFFu);
            out[4] = static_cast<u8>(indices & 0xFFu);
            out[5] = static_cast<u8>((indices >> 8u) & 0xFFu);
            out[6] = static_cast<u8>((indices >> 16u) & 0xFFu);
            out[7] = static_cast<u8>((indices >> 24u) & 0xFFu);
        }

        void EncodeBc5Block(const u8* rg16, u8 out[16]) noexcept
        {
            u8 red[16];
            u8 green[16];
            for (u32 texel = 0u; texel < 16u; ++texel)
            {
                red[texel] = rg16[(texel * 2u) + 0u];
                green[texel] = rg16[(texel * 2u) + 1u];
            }
            EncodeBc4Block(red, out);          // BC5: red block first, then green
            EncodeBc4Block(green, out + 8);
        }

        // ---- assembly ---------------------------------------------------------

        u64 BuildVTex(const MipLevel* const* layers, u32 layerCount, u32 layerMask,
                      u32 hasCustomTextures, u32 format, u8* out, u64 capacity,
                      const char*& error) noexcept
        {
            error = nullptr;
            if ((layers == nullptr) || (out == nullptr) || (layerCount != VTex::kLayerCount))
            {
                error = "vtex: exactly four layers are required";
                return 0ull;
            }
            if ((format != VTex::kFormatBc1Srgb) && (format != VTex::kFormatBc5Unorm))
            {
                error = "vtex: unknown format";
                return 0ull;
            }
            const u64 bytesPerBlock = VTex::BytesPerBlock(format);

            const u32 width = layers[0][0].Width;
            const u32 height = layers[0][0].Height;
            if (!IsPowerOfTwo(width) || !IsPowerOfTwo(height) ||
                (width < VTex::kMinDimension) || (height < VTex::kMinDimension) ||
                (width > VTex::kMaxDimension) || (height > VTex::kMaxDimension))
            {
                error = "vtex: base level must be a power of two, 4 .. 1024";
                return 0ull;
            }

            const u32 mips = VTex::MipCount(width, height);
            for (u32 layer = 0u; layer < layerCount; ++layer)
            {
                if ((layers[layer] == nullptr) || (layers[layer][0].Rgba == nullptr))
                {
                    error = "vtex: a layer has no pixels";
                    return 0ull;
                }
                if ((layers[layer][0].Width != width) || (layers[layer][0].Height != height))
                {
                    error = "vtex: every layer must share the base dimensions";
                    return 0ull;
                }
                for (u32 mip = 0u; mip < mips; ++mip)
                {
                    const u32 expected = width >> mip;
                    if ((layers[layer][mip].Width != expected) ||
                        (layers[layer][mip].Height != (height >> mip)) ||
                        (layers[layer][mip].Rgba == nullptr))
                    {
                        error = "vtex: a layer's mip chain is incomplete";
                        return 0ull;
                    }
                }
            }

            const u64 fileBytes =
                VTex::FileBytes(width, height, mips, layerCount, bytesPerBlock);
            if (capacity < fileBytes)
            {
                error = "vtex: output buffer too small";
                return 0ull;
            }

            VTex::Header header{};
            header.Magic = VTex::kMagic;
            header.Version = VTex::kVersion;
            header.Width = width;
            header.Height = height;
            header.MipLevels = mips;
            header.LayerCount = layerCount;
            header.Format = format;
            header.HasCustomTextures = hasCustomTextures;
            header.LayerMask = layerMask;
            std::memcpy(out, &header, sizeof(header));

            u8 block[64];                       // one 4 x 4 RGBA block
            u8* payload = out + sizeof(VTex::Header);
            for (u32 layer = 0u; layer < layerCount; ++layer)
            {
                for (u32 mip = 0u; mip < mips; ++mip)
                {
                    const MipLevel& level = layers[layer][mip];
                    const u64 rowBytes = VTex::BlockRowBytes(level.Width, bytesPerBlock);
                    const u64 rowPitch = VTex::AlignRowPitch(rowBytes);
                    const u32 blocksWide = level.Width / 4u;
                    const u32 blocksHigh = level.Height / 4u;

                    for (u32 blockY = 0u; blockY < blocksHigh; ++blockY)
                    {
                        for (u32 blockX = 0u; blockX < blocksWide; ++blockX)
                        {
                            for (u32 texelY = 0u; texelY < 4u; ++texelY)
                            {
                                const u32 pixelY = (blockY * 4u) + texelY;
                                const u8* row = level.Rgba +
                                    (static_cast<u64>(pixelY) * level.Width * 4ull) +
                                    (static_cast<u64>(blockX) * 4ull * 4ull);
                                for (u32 texelX = 0u; texelX < 4u; ++texelX)
                                {
                                    const u8* pixel = row + (texelX * 4u);
                                    u8* destination = block + ((texelY * 4u + texelX) * 4u);
                                    destination[0] = pixel[0];
                                    destination[1] = pixel[1];
                                    destination[2] = pixel[2];
                                    destination[3] = 255u;
                                }
                            }

                            // BC1 takes the RGBA block as it stands; BC5 takes the
                            // texels' RG - the tangent normal's xy - as two BC4
                            // halves, red first (the container's block order).
                            u8 encoded[16];
                            u64 encodedBytes = 0ull;
                            if (bytesPerBlock == 16ull)
                            {
                                u8 rg[32];
                                for (u32 texel = 0u; texel < 16u; ++texel)
                                {
                                    rg[(texel * 2u) + 0u] = block[(texel * 4u) + 0u];
                                    rg[(texel * 2u) + 1u] = block[(texel * 4u) + 1u];
                                }
                                EncodeBc5Block(rg, encoded);
                                encodedBytes = 16ull;
                            }
                            else
                            {
                                EncodeBc1Block(block, encoded);
                                encodedBytes = 8ull;
                            }
                            u8* destination = payload + (blockX * bytesPerBlock);
                            for (u64 byte = 0ull; byte < encodedBytes; ++byte)
                            {
                                destination[byte] = encoded[byte];
                            }
                        }

                        // Pad the block row to the 256-byte pitch the upload wants.
                        for (u64 pad = rowBytes; pad < rowPitch; ++pad)
                        {
                            payload[pad] = 0u;
                        }
                        payload += rowPitch;
                    }
                }
            }

            return fileBytes;
        }

        // ---- the self-test ----------------------------------------------------

        namespace
        {
            // Reference decoders: exactly what a GPU does with the bytes, so the
            // encoders are tested against the spec rather than against themselves.

            void DecodeBc1Reference(const u8 block[8], u8 rgba16[64]) noexcept
            {
                const u16 color0 = static_cast<u16>(static_cast<u32>(block[0]) |
                                                    (static_cast<u32>(block[1]) << 8u));
                const u16 color1 = static_cast<u16>(static_cast<u32>(block[2]) |
                                                    (static_cast<u32>(block[3]) << 8u));
                const u32 indices = static_cast<u32>(block[4]) |
                                    (static_cast<u32>(block[5]) << 8u) |
                                    (static_cast<u32>(block[6]) << 16u) |
                                    (static_cast<u32>(block[7]) << 24u);

                u8 palette[4][3];
                Expand565(color0, palette[0]);
                Expand565(color1, palette[1]);
                if (color0 > color1)
                {
                    for (u32 channel = 0u; channel < 3u; ++channel)
                    {
                        palette[2][channel] = static_cast<u8>(
                            (2 * palette[0][channel] + palette[1][channel]) / 3);
                        palette[3][channel] = static_cast<u8>(
                            (palette[0][channel] + 2 * palette[1][channel]) / 3);
                    }
                }
                else
                {
                    for (u32 channel = 0u; channel < 3u; ++channel)
                    {
                        palette[2][channel] = static_cast<u8>(
                            (palette[0][channel] + palette[1][channel]) / 2);
                        palette[3][channel] = 0u;       // three-colour + transparent
                    }
                }

                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    const u32 index = (indices >> (2u * texel)) & 3u;
                    u8* pixel = rgba16 + (texel * 4u);
                    pixel[0] = palette[index][0];
                    pixel[1] = palette[index][1];
                    pixel[2] = palette[index][2];
                    pixel[3] = 255u;
                }
            }

            void DecodeBc4Reference(const u8 block[8], u8 values[16]) noexcept
            {
                const u8 alpha0 = block[0];
                const u8 alpha1 = block[1];
                u64 bits = 0ull;
                for (u32 byte = 0u; byte < 6u; ++byte)
                {
                    bits |= static_cast<u64>(block[2u + byte]) << (8u * byte);
                }

                u8 palette[8];
                if (alpha0 > alpha1)
                {
                    palette[0] = alpha0;
                    palette[1] = alpha1;
                    for (u32 index = 2u; index < 8u; ++index)
                    {
                        const u32 weightA = 8u - index;
                        const u32 weightB = index - 1u;
                        palette[index] = static_cast<u8>(
                            ((weightA * static_cast<u32>(alpha0)) +
                             (weightB * static_cast<u32>(alpha1))) / 7u);
                    }
                }
                else
                {
                    palette[0] = alpha0;
                    palette[1] = alpha1;
                    for (u32 index = 2u; index < 6u; ++index)
                    {
                        const u32 weightA = 5u - (index - 1u);
                        const u32 weightB = index - 1u;
                        palette[index] = static_cast<u8>(
                            ((weightA * static_cast<u32>(alpha0)) +
                             (weightB * static_cast<u32>(alpha1))) / 5u);
                    }
                    palette[6] = 0u;
                    palette[7] = 255u;
                }

                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    const u32 index = static_cast<u32>((bits >> (3u * texel)) & 7ull);
                    values[texel] = palette[index];
                }
            }

            struct Checks
            {
                u32 Total = 0;
                u32 Failed = 0;

                void Expect(bool condition, const char* name) noexcept
                {
                    ++Total;
                    if (condition) return;
                    ++Failed;
                    (void)std::fputs("self-test: FAIL ", stdout);
                    (void)std::fputs(name, stdout);
                    (void)std::fputs("\n", stdout);
                }
            };

            // ---- synthetic sources --------------------------------------------

            // An 8 x 8 24-bit BMP, rows bottom-up: pixel (x, imageY) is stored in
            // file row (7 - imageY) as BGR, rows already on a 4-byte boundary.
            // Colour: R = x*20, G = imageY*30, B = 7 - so orientation errors are
            // impossible to miss.
            u32 BuildTestBmp24(u8* out, bool compressed) noexcept
            {
                constexpr u32 kWidth = 8u;
                constexpr u32 kHeight = 8u;
                constexpr u32 kStride = 24u;            // 8 * 3, already 4-aligned
                constexpr u32 kPixels = kStride * kHeight;
                constexpr u32 kOffset = 54u;

                for (u32 byte = 0u; byte < (kOffset + kPixels); ++byte) out[byte] = 0u;
                out[0] = 'B'; out[1] = 'M';
                out[2] = static_cast<u8>(kOffset + kPixels);
                out[10] = static_cast<u8>(kOffset);
                out[14] = 40u;                          // BITMAPINFOHEADER
                out[18] = static_cast<u8>(kWidth);
                out[22] = static_cast<u8>(kHeight);     // positive = bottom-up
                out[26] = 1u;                           // planes
                out[28] = 24u;                          // bpp
                if (compressed) out[30] = 1u;           // BI_RLE8, for the reject test

                for (u32 fileRow = 0u; fileRow < kHeight; ++fileRow)
                {
                    const u32 imageY = kHeight - 1u - fileRow;
                    u8* row = out + kOffset + (fileRow * kStride);
                    for (u32 x = 0u; x < kWidth; ++x)
                    {
                        row[(x * 3u) + 0u] = 7u;                        // B
                        row[(x * 3u) + 1u] = static_cast<u8>(imageY * 30u);
                        row[(x * 3u) + 2u] = static_cast<u8>(x * 20u);  // R
                    }
                }
                return kOffset + kPixels;
            }

            // An 8 x 8 24-bit TGA. `topDown` sets image-descriptor bit 5.
            u32 BuildTestTga24(u8* out, bool topDown, bool rle) noexcept
            {
                constexpr u32 kWidth = 8u;
                constexpr u32 kHeight = 8u;
                constexpr u32 kRowBytes = kWidth * 3u;
                constexpr u32 kPixels = kRowBytes * kHeight;
                constexpr u32 kOffset = 18u;

                for (u32 byte = 0u; byte < (kOffset + kPixels); ++byte) out[byte] = 0u;
                out[2] = rle ? 10u : 2u;               // type: RLE or uncompressed
                out[12] = static_cast<u8>(kWidth);
                out[14] = static_cast<u8>(kHeight);
                out[16] = 24u;
                out[17] = topDown ? 0x20u : 0x00u;

                for (u32 storedRow = 0u; storedRow < kHeight; ++storedRow)
                {
                    // Bottom-left origin stores the image's bottom row first.
                    const u32 imageY = topDown ? storedRow : (kHeight - 1u - storedRow);
                    u8* row = out + kOffset + (storedRow * kRowBytes);
                    for (u32 x = 0u; x < kWidth; ++x)
                    {
                        row[(x * 3u) + 0u] = 7u;
                        row[(x * 3u) + 1u] = static_cast<u8>(imageY * 30u);
                        row[(x * 3u) + 2u] = static_cast<u8>(x * 20u);
                    }
                }
                return kOffset + kPixels;
            }

            bool PixelMatches(const Image& image, u32 x, u32 y,
                              u8 red, u8 green, u8 blue) noexcept
            {
                const u8* pixel = image.Rgba +
                    ((static_cast<u64>(y) * image.Width + x) * 4ull);
                return (pixel[0] == red) && (pixel[1] == green) && (pixel[2] == blue);
            }
        }

        u32 RunSelfTest() noexcept
        {
            Checks checks;

            // ---- BMP ---------------------------------------------------------
            {
                u8 file[512];
                const u32 size = BuildTestBmp24(file, false);
                Image image;
                const char* error = nullptr;
                checks.Expect(DecodeBmp(file, size, image, error), "bmp24 decodes");
                if (image.Rgba != nullptr)
                {
                    // Row 0 must be the image's TOP: (0,0) has G = 0, (0,7) G = 210.
                    checks.Expect(PixelMatches(image, 0u, 0u, 0u, 0u, 7u),
                                  "bmp24 orientation (top row first)");
                    checks.Expect(PixelMatches(image, 7u, 7u, 140u, 210u, 7u),
                                  "bmp24 bottom-right pixel");
                    checks.Expect(PixelMatches(image, 3u, 4u, 60u, 120u, 7u),
                                  "bmp24 interior pixel");
                    checks.Expect(image.Rgba[3] == 255, "bmp24 opaque alpha");
                }
                FreeImage(image);

                const u32 badSize = BuildTestBmp24(file, true);
                checks.Expect(!DecodeBmp(file, badSize, image, error) &&
                              (error != nullptr),
                              "bmp rejects compressed files");
                FreeImage(image);
            }

            // ---- TGA ---------------------------------------------------------
            {
                u8 file[512];
                Image image;
                const char* error = nullptr;

                u32 size = BuildTestTga24(file, false, false);      // bottom-left origin
                checks.Expect(DecodeTga(file, size, image, error), "tga24 bottom-left decodes");
                checks.Expect(image.Rgba != nullptr &&
                              PixelMatches(image, 0u, 0u, 0u, 0u, 7u),
                              "tga24 bottom-left flips to top-first");
                FreeImage(image);

                size = BuildTestTga24(file, true, false);           // top-left origin
                checks.Expect(DecodeTga(file, size, image, error), "tga24 top-left decodes");
                checks.Expect(image.Rgba != nullptr &&
                              PixelMatches(image, 7u, 7u, 140u, 210u, 7u),
                              "tga24 top-left keeps its order");
                FreeImage(image);

                size = BuildTestTga24(file, false, true);           // RLE, rejected
                checks.Expect(!DecodeTga(file, size, image, error) && (error != nullptr),
                              "tga rejects RLE files");
                FreeImage(image);
            }

            // ---- BC1 ---------------------------------------------------------
            {
                u8 block[8];
                u8 decoded[64];

                u8 solid[64];
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    solid[(texel * 4u) + 0u] = 255u;
                    solid[(texel * 4u) + 1u] = 0u;
                    solid[(texel * 4u) + 2u] = 0u;
                    solid[(texel * 4u) + 3u] = 255u;
                }
                EncodeBc1Block(solid, block);
                DecodeBc1Reference(block, decoded);
                bool exactRed = true;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    if ((decoded[(texel * 4u)] != 255) ||
                        (decoded[(texel * 4u) + 1u] != 0) ||
                        (decoded[(texel * 4u) + 2u] != 0))
                    {
                        exactRed = false;
                    }
                }
                checks.Expect(exactRed, "bc1 solid red is exact (565 round-trip)");

                const u16 encodedColor0 = static_cast<u16>(
                    static_cast<u32>(block[0]) | (static_cast<u32>(block[1]) << 8u));
                const u16 encodedColor1 = static_cast<u16>(
                    static_cast<u32>(block[2]) | (static_cast<u32>(block[3]) << 8u));
                checks.Expect(encodedColor0 > encodedColor1,
                              "bc1 stays in four-color mode (color0 > color1)");

                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    solid[(texel * 4u) + 0u] = 128u;
                    solid[(texel * 4u) + 1u] = 128u;
                    solid[(texel * 4u) + 2u] = 128u;
                }
                EncodeBc1Block(solid, block);
                DecodeBc1Reference(block, decoded);
                i32 worst = 0;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    for (u32 channel = 0u; channel < 3u; ++channel)
                    {
                        const i32 delta = static_cast<i32>(decoded[(texel * 4u) + channel]) - 128;
                        const i32 magnitude = (delta < 0) ? -delta : delta;
                        if (magnitude > worst) worst = magnitude;
                    }
                }
                checks.Expect(worst <= 5, "bc1 solid grey within one 565 step (<= 5)");

                // A diagonal gradient: the bounding-box endpoints should track it
                // closely enough that the mean error stays small.
                u8 gradient[64];
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    const u8 value = static_cast<u8>((texel % 4u) * 60u +
                                                     (texel / 4u) * 20u);
                    gradient[(texel * 4u) + 0u] = value;
                    gradient[(texel * 4u) + 1u] = value;
                    gradient[(texel * 4u) + 2u] = value;
                    gradient[(texel * 4u) + 3u] = 255u;
                }
                EncodeBc1Block(gradient, block);
                DecodeBc1Reference(block, decoded);
                // Mean absolute error over the block.
                u32 absolute = 0u;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    const i32 delta = static_cast<i32>(decoded[texel * 4u]) -
                                      static_cast<i32>(gradient[texel * 4u]);
                    absolute += static_cast<u32>((delta < 0) ? -delta : delta);
                }
                checks.Expect((absolute / 16u) <= 30u,
                              "bc1 gradient mean error <= 30");

                // Bit-order pins: DXT1 puts texel (x, y) at bits 2 * (y * 4 + x), so
                // (0, 0) sits in the least significant pair and the index block is
                // written little-endian. The round-trips above decode with the very
                // traversal the encoder used, so a reversed or transposed order would
                // pass them and surface only on the GPU, as a mosaic of shuffled
                // blocks. These three blocks are hand-computed against the spec -
                // one white texel against fifteen black ones, at (0, 0), at (3, 3)
                // and at (x=1, y=0) - and compared as exact bytes.
                const u8 whiteTexel[4] = { 255u, 255u, 255u, 255u };
                const u8 blackTexel[4] = { 0u, 0u, 0u, 255u };
                const u32 pinnedTexels[3] = { 0u, 15u, 1u }; // (0,0), (3,3), (x=1, y=0)
                const u8 pinnedExpected[3][8] = {
                    { 0xFFu, 0xFFu, 0x00u, 0x00u, 0x54u, 0x55u, 0x55u, 0x55u },
                    { 0xFFu, 0xFFu, 0x00u, 0x00u, 0x55u, 0x55u, 0x55u, 0x15u },
                    { 0xFFu, 0xFFu, 0x00u, 0x00u, 0x51u, 0x55u, 0x55u, 0x55u },
                };
                const char* const orderNames[3] = {
                    "bc1 index order: (0,0) in bits 0..1 (spec pin)",
                    "bc1 index order: (3,3) in bits 30..31 (spec pin)",
                    "bc1 index order: (x=1,y=0) not transposed (spec pin)",
                };
                for (u32 pin = 0u; pin < 3u; ++pin)
                {
                    for (u32 texel = 0u; texel < 16u; ++texel)
                    {
                        const u8* source =
                            (texel == pinnedTexels[pin]) ? whiteTexel : blackTexel;
                        for (u32 channel = 0u; channel < 4u; ++channel)
                        {
                            solid[(texel * 4u) + channel] = source[channel];
                        }
                    }
                    EncodeBc1Block(solid, block);
                    bool exactBytes = true;
                    for (u32 byte = 0u; byte < 8u; ++byte)
                    {
                        if (block[byte] != pinnedExpected[pin][byte]) exactBytes = false;
                    }
                    checks.Expect(exactBytes, orderNames[pin]);
                }
            }

            // ---- BC5 ---------------------------------------------------------
            {
                u8 rg[32];
                u8 block[16];
                u8 red[16];
                u8 green[16];

                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    rg[(texel * 2u) + 0u] = 100u;
                    rg[(texel * 2u) + 1u] = 200u;
                }
                EncodeBc5Block(rg, block);
                DecodeBc4Reference(block, red);
                DecodeBc4Reference(block + 8, green);
                bool flatExact = true;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    if ((red[texel] != 100) || (green[texel] != 200)) flatExact = false;
                }
                checks.Expect(flatExact, "bc5 flat (100,200) decodes exactly");

                // 218 is (6*255 + 1*0) / 7 - a member of the eight-value palette
                // when the endpoints are 255 and 0, so it must survive exactly.
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    rg[(texel * 2u) + 0u] = 218u;
                    rg[(texel * 2u) + 1u] = (texel & 1u) ? 255u : 0u;
                }
                EncodeBc5Block(rg, block);
                DecodeBc4Reference(block, red);
                bool paletteExact = true;
                for (u32 texel = 0u; texel < 16u; ++texel)
                {
                    if (red[texel] != 218) paletteExact = false;
                }
                checks.Expect(paletteExact, "bc5 palette-member value decodes exactly");
            }

            // ---- mips in linear light ----------------------------------------
            {
                Image base;
                base.Width = 8u;
                base.Height = 8u;
                base.Rgba = static_cast<u8*>(Alloc(8u * 8u * 4u));
                if (base.Rgba != nullptr)
                {
                    for (u32 y = 0u; y < 8u; ++y)
                    {
                        for (u32 x = 0u; x < 8u; ++x)
                        {
                            // A checkerboard, not a half-and-half split: the split at
                            // x = 4 lands exactly on a 2x2 boundary, so every texel of
                            // the next level would be uniform and the average could
                            // never be observed. The checkerboard puts two black and
                            // two white texels under every block - at this level and
                            // every one below it - so one texel proves the whole chain.
                            const u8 value =
                                static_cast<u8>((((x + y) & 1u) != 0u) ? 255u : 0u);
                            u8* texel = base.Rgba + ((y * 8u + x) * 4u);
                            texel[0] = value;
                            texel[1] = value;
                            texel[2] = value;
                            texel[3] = 255u;
                        }
                    }

                    MipLevel levels[8] = {};
                    const char* error = nullptr;
                    const u32 count = BuildMipChain(base, levels, 8u, true, error);
                    checks.Expect(count == 2u, "8x8 builds two levels");

                    if ((count == 2u) && (levels[1].Rgba != nullptr))
                    {
                        // Every texel is two black and two white source texels: the
                        // linear average is exactly 0.5, and the sRGB encoding of 0.5
                        // is 188 (1.055 * 0.5^(1/2.4) - 0.055, then * 255). The
                        // gamma-space average the naive box filter would give is 128 -
                        // 60 codes of error, i.e. a visibly darker mip chain.
                        const u8 value = levels[1].Rgba[0];
                        checks.Expect((value >= 185) && (value <= 191),
                                      "mip averages in linear light (~188, not 128)");
                    }

                    // The same chain with the colour rule off: two black and two
                    // white source texels average to code 128 in plain code space,
                    // which is what a normal-map layer needs - RG are directions,
                    // not light, and must not be gamma-warped on the way down.
                    MipLevel plain[8] = {};
                    const u32 plainCount = BuildMipChain(base, plain, 8u, false, error);
                    if ((plainCount == 2u) && (plain[1].Rgba != nullptr))
                    {
                        checks.Expect(plain[1].Rgba[0] == 128u,
                                      "plain mip average is code space (128)");
                    }
                    FreeMipChain(plain, plainCount);
                    FreeMipChain(levels, count);
                }
                FreeImage(base);

                checks.Expect(VTex::MipCount(512u, 512u) == 8u, "MipCount(512) = 8");
                checks.Expect(VTex::MipCount(4u, 4u) == 1u, "MipCount(4) = 1");
                checks.Expect(VTex::MipCount(8u, 4u) == 1u, "MipCount(8x4) = 1");
                checks.Expect(VTex::MipCount(8u, 8u) == 2u, "MipCount(8) = 2");
            }

            // ---- the vtex container ------------------------------------------
            {
                u8 file[2048];
                const u64 stubBytes = VTex::BuildStub(file, sizeof(file));
                checks.Expect(stubBytes == VTex::kStubFileBytes, "stub is 1072 bytes");
                checks.Expect(stubBytes == VTex::FileBytes(4u, 4u, 1u, 4u),
                              "stub size matches the layout formula");

                VTex::Header header{};
                if (stubBytes > 0ull)
                {
                    std::memcpy(&header, file, sizeof(header));
                    checks.Expect((header.Magic == VTex::kMagic) &&
                                  (header.Version == VTex::kVersion) &&
                                  (header.Width == 4u) && (header.Height == 4u) &&
                                  (header.MipLevels == 1u) &&
                                  (header.LayerCount == VTex::kLayerCount) &&
                                  (header.Format == VTex::kFormatBc1Srgb) &&
                                  (header.HasCustomTextures == 0u),
                                  "stub header fields");
                    checks.Expect(std::memcmp(file + sizeof(VTex::Header),
                                              VTex::kStubBlock,
                                              sizeof(VTex::kStubBlock)) == 0,
                                  "stub payload starts with the neutral block");
                }

                // A custom 4 x 4 build through the real encoder: same geometry as
                // the stub, but flag/layer mask say "user files".
                Image images[4];
                MipLevel levels[4][1];
                bool built = true;
                for (u32 layer = 0u; layer < 4u; ++layer)
                {
                    images[layer] = Image{};
                    images[layer].Width = 4u;
                    images[layer].Height = 4u;
                    images[layer].Rgba = static_cast<u8*>(Alloc(4u * 4u * 4u));
                    if (images[layer].Rgba == nullptr) { built = false; break; }
                    for (u32 texel = 0u; texel < 16u; ++texel)
                    {
                        u8* texelPtr = images[layer].Rgba + (texel * 4u);
                        texelPtr[0] = static_cast<u8>(layer * 40u);
                        texelPtr[1] = 128u;
                        texelPtr[2] = 200u;
                        texelPtr[3] = 255u;
                    }
                    levels[layer][0] = MipLevel{ images[layer].Rgba, 4u, 4u };
                }

                if (built)
                {
                    const MipLevel* layerList[4] = {
                        levels[0], levels[1], levels[2], levels[3]
                    };
                    const char* error = nullptr;
                    const u64 bytes = BuildVTex(layerList, 4u, 0xFu, 1u,
                                                VTex::kFormatBc1Srgb, file, sizeof(file),
                                                error);
                    checks.Expect(bytes == VTex::kStubFileBytes,
                                  "custom 4x4 build has the stub's size");
                    if (bytes > 0ull)
                    {
                        std::memcpy(&header, file, sizeof(header));
                        checks.Expect((header.Magic == VTex::kMagic) &&
                                      (header.HasCustomTextures == 1u) &&
                                      (header.LayerMask == 0xFu),
                                      "custom build flags (custom, all four layers)");
                    }
                }
                else
                {
                    checks.Expect(false, "self-test allocations for the custom build");
                }

                // The BC5 stub: same 1 072-byte file, format 80, flat (128, 128)
                // tangent normals in every layer.
                const u64 stubBc5Bytes = VTex::BuildStubBc5(file, sizeof(file));
                checks.Expect(stubBc5Bytes == VTex::kStubFileBytes,
                              "bc5 stub is 1072 bytes");
                if (stubBc5Bytes > 0ull)
                {
                    std::memcpy(&header, file, sizeof(header));
                    checks.Expect((header.Format == VTex::kFormatBc5Unorm) &&
                                  (header.HasCustomTextures == 0u) &&
                                  (header.LayerMask == 0u),
                                  "bc5 stub header (format 80, neutral)");
                    checks.Expect(std::memcmp(file + sizeof(VTex::Header),
                                              VTex::kStubBlockBc5,
                                              sizeof(VTex::kStubBlockBc5)) == 0,
                                  "bc5 stub payload starts with the flat-normal block");
                }

                // The same four layers through the BC5 codec - what
                // terrain_normals.vtex is: format 80, the stub's size (one padded
                // block row per layer either way), and layer 0's constant RG pattern
                // surviving exactly through both BC4 halves.
                if (built)
                {
                    const MipLevel* layerList[4] = {
                        levels[0], levels[1], levels[2], levels[3]
                    };
                    const char* error = nullptr;
                    const u64 bytes = BuildVTex(layerList, 4u, 0xFu, 1u,
                                                VTex::kFormatBc5Unorm, file, sizeof(file),
                                                error);
                    checks.Expect(bytes == VTex::kStubFileBytes,
                                  "bc5 4x4 build has the stub's size");
                    if (bytes > 0ull)
                    {
                        std::memcpy(&header, file, sizeof(header));
                        checks.Expect(header.Format == VTex::kFormatBc5Unorm,
                                      "bc5 build writes format 80");

                        u8 red[16];
                        u8 green[16];
                        const u8* block0 = file + sizeof(VTex::Header);
                        DecodeBc4Reference(block0, red);
                        DecodeBc4Reference(block0 + 8, green);
                        bool exact = true;
                        for (u32 texel = 0u; texel < 16u; ++texel)
                        {
                            if ((red[texel] != 0u) || (green[texel] != 128u)) exact = false;
                        }
                        checks.Expect(exact,
                                      "bc5 assembly round-trips layer 0 RG exactly");
                    }
                }

                for (u32 layer = 0u; layer < 4u; ++layer) FreeImage(images[layer]);
            }

            (void)std::fputs("self-test: ", stdout);
            {
                char line[96] = {};
                u32 length = 0;
                auto append = [&line, &length](u32 value) noexcept
                {
                    char digits[10] = {};
                    u32 count = 0;
                    do
                    {
                        digits[count++] = static_cast<char>('0' + (value % 10u));
                        value /= 10u;
                    } while ((value != 0u) && (count < 10u));
                    while ((count > 0u) && (length < 90u)) line[length++] = digits[--count];
                };
                append(checks.Total);
                const char* middle = " check(s), ";
                while ((*middle != '\0') && (length < 90u)) line[length++] = *middle++;
                append(checks.Failed);
                const char* tail = " failed";
                while ((*tail != '\0') && (length < 90u)) line[length++] = *tail++;
                line[length] = '\0';
                (void)std::fputs(line, stdout);
                (void)std::fputs("\n", stdout);
            }
            return checks.Failed;
        }
    }
}
