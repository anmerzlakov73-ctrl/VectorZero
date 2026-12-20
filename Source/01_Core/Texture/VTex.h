#pragma once

#include <cstdint>
#include <cstring>

// VTex.h - the cooked terrain texture containers: terrain_albedo.vtex (four BC1
// layers) and terrain_normals.vtex (four BC5 layers), each one Texture2DArray,
// written by 05_AssetCooker (Source/05_AssetCooker/TextureCompressor.cpp) and read
// by TerrainPass::CreateAlbedoTexture / CreateNormalsTexture. The Format word says
// which of the two a file is; everything else about the layout is shared.
//
// The format lives in a shared header the same way the height map's does
// (01_Core/Math/HeightField.h): the cooker lays the file out, the runtime validates
// and unpacks it, and neither side can drift without a compile-time or a CI size
// check noticing. Nothing here allocates, includes Windows or knows about D3D12 - it
// is arithmetic over bytes, which is also what makes it usable from the cooker.
//
// Layout (all little-endian, all u32):
//
//   0   Magic             'V','V','T','X' (0x58545656)
//   4   Version           1
//   8   Width             base mip, power of two, 4 .. 1024
//   12  Height            the same rule; the chain halves both until min == 4
//   16  MipLevels         MipCount(Width, Height), >= 1
//   20  LayerCount        always 4: sand, grass, dirt, rock (in that order)
//   24  Format            always 72 = DXGI_FORMAT_BC1_UNORM_SRGB
//   28  HasCustomTextures 0 = the neutral stub (shader keeps its procedural grade),
//                         1 = at least one layer came from a user's file
//   32  LayerMask         bit i set = layer i was decoded from a real file; unset
//                         layers hold the neutral fill. Subset of HasCustomTextures.
//   36  Reserved0..2      zero
//   48  payload           subresources in D3D12 order (layer-major, mips within a
//                         layer: index = layer * MipLevels + mip), each a BC1 block
//                         grid whose row pitch is aligned to 256 bytes and whose
//                         rows are packed back to back - the exact bytes a
//                         CopyTextureRegion from a placed footprint wants, so the
//                         runtime copies blocks and never decodes anything.
//
// A stub file is Header + 4 subresources x 256 bytes = 1 072 bytes - the same
// figure for BC1 and BC5: one block row padded to the 256-byte pitch either way.

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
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

    namespace VTex
    {
        constexpr u32 kMagic = 0x58545656u;        // 'VVTX' as it sits in the file
        constexpr u32 kVersion = 1u;
        constexpr u32 kFormatBc1Srgb = 72u;        // DXGI_FORMAT_BC1_UNORM_SRGB
        constexpr u32 kFormatBc5Unorm = 80u;       // DXGI_FORMAT_BC5_UNORM (normals)
        constexpr u32 kLayerCount = 4u;            // sand, grass, dirt, rock
        constexpr u32 kMinDimension = 4u;          // the chain stops at 4 x 4
        constexpr u32 kMaxDimension = 1024u;
        constexpr u64 kRowPitchAlignment = 256ull; // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
        constexpr u64 kStubFileBytes = 1072ull;    // 48 + 4 x 256, asserted in CI

        struct Header
        {
            u32 Magic;
            u32 Version;
            u32 Width;
            u32 Height;
            u32 MipLevels;
            u32 LayerCount;
            u32 Format;
            u32 HasCustomTextures;
            u32 LayerMask;
            u32 Reserved0;
            u32 Reserved1;
            u32 Reserved2;
        };

        static_assert(sizeof(Header) == 48u, "the vtex header is twelve u32 words");

        constexpr u64 AlignRowPitch(u64 bytes) noexcept
        {
            return (bytes + (kRowPitchAlignment - 1ull)) & ~(kRowPitchAlignment - 1ull);
        }

        constexpr u32 MipDimension(u32 base, u32 level) noexcept
        {
            return (base >> level);
        }

        // Levels down to a 4 x 4 block: 512 -> 8 levels (512, 256, ..., 4), 4 -> 1.
        // Every level of a power-of-two base stays a power of two >= 4, so every mip
        // is a whole number of BC1 blocks - no partial blocks anywhere in the chain.
        constexpr u32 MipCount(u32 width, u32 height) noexcept
        {
            u32 levels = 1u;
            u32 smallest = (width < height) ? width : height;
            while (smallest > kMinDimension)
            {
                smallest >>= 1;
                ++levels;
            }
            return levels;
        }

        // Bytes one block of the given format holds: BC1 = 8, BC5 = 16.
        constexpr u64 BytesPerBlock(u32 format) noexcept
        {
            return (format == kFormatBc5Unorm) ? 16ull : 8ull;
        }

        // One block row: width/4 blocks of `bytesPerBlock` bytes each.
        constexpr u64 BlockRowBytes(u32 mipWidth, u64 bytesPerBlock) noexcept
        {
            return static_cast<u64>(mipWidth / 4u) * bytesPerBlock;
        }

        // One BC1 block row: width/4 blocks of 8 bytes.
        constexpr u64 Bc1RowBytes(u32 mipWidth) noexcept
        {
            return BlockRowBytes(mipWidth, 8ull);
        }

        // One BC5 block row: width/4 blocks of 16 bytes (two BC4 halves).
        constexpr u64 Bc5RowBytes(u32 mipWidth) noexcept
        {
            return BlockRowBytes(mipWidth, 16ull);
        }

        // Bytes one subresource occupies in the file: its block rows at the aligned
        // pitch, packed tightly (row pitch is a multiple of 256, so the next
        // subresource also starts 256-aligned). The block-size overload serves BC5;
        // the two-argument form is the BC1 every existing caller means.
        constexpr u64 SubresourceBytes(u32 mipWidth, u32 mipHeight,
                                      u64 bytesPerBlock) noexcept
        {
            return AlignRowPitch(BlockRowBytes(mipWidth, bytesPerBlock)) *
                   static_cast<u64>(mipHeight / 4u);
        }

        constexpr u64 SubresourceBytes(u32 mipWidth, u32 mipHeight) noexcept
        {
            return SubresourceBytes(mipWidth, mipHeight, 8ull);
        }

        constexpr u64 PayloadBytes(u32 width, u32 height, u32 mips, u32 layers,
                                   u64 bytesPerBlock) noexcept
        {
            u64 perLayer = 0ull;
            u32 mipWidth = width;
            u32 mipHeight = height;
            for (u32 mip = 0u; mip < mips; ++mip)
            {
                perLayer += SubresourceBytes(mipWidth, mipHeight, bytesPerBlock);
                mipWidth >>= 1;
                mipHeight >>= 1;
            }
            return perLayer * static_cast<u64>(layers);
        }

        constexpr u64 PayloadBytes(u32 width, u32 height, u32 mips, u32 layers) noexcept
        {
            return PayloadBytes(width, height, mips, layers, 8ull);
        }

        constexpr u64 FileBytes(u32 width, u32 height, u32 mips, u32 layers,
                                u64 bytesPerBlock) noexcept
        {
            return static_cast<u64>(sizeof(Header)) +
                   PayloadBytes(width, height, mips, layers, bytesPerBlock);
        }

        constexpr u64 FileBytes(u32 width, u32 height, u32 mips, u32 layers) noexcept
        {
            return FileBytes(width, height, mips, layers, 8ull);
        }

        // Byte offset of one subresource in the payload, in the same order the runtime
        // walks them: index = layer * mips + mip (D3D12CalcSubresource).
        constexpr u64 SubresourceOffset(u32 subresource, u32 width, u32 height,
                                        u32 mips, u64 bytesPerBlock) noexcept
        {
            const u32 layer = subresource / mips;
            const u32 mip = subresource % mips;

            u64 layerBytes = 0ull;
            u32 mipWidth = width;
            u32 mipHeight = height;
            for (u32 level = 0u; level < mips; ++level)
            {
                layerBytes += SubresourceBytes(mipWidth, mipHeight, bytesPerBlock);
                mipWidth >>= 1;
                mipHeight >>= 1;
            }

            u64 offset = 0ull;
            mipWidth = width;
            mipHeight = height;
            for (u32 level = 0u; level < mip; ++level)
            {
                offset += SubresourceBytes(mipWidth, mipHeight, bytesPerBlock);
                mipWidth >>= 1;
                mipHeight >>= 1;
            }
            return (static_cast<u64>(layer) * layerBytes) + offset;
        }

        constexpr u64 SubresourceOffset(u32 subresource, u32 width, u32 height,
                                        u32 mips) noexcept
        {
            return SubresourceOffset(subresource, width, height, mips, 8ull);
        }

        // The neutral stub every path can build byte-for-byte identically: 4 x 4,
        // one mip, four layers of a valid BC1 block. color0 = 0x8410 is
        // (16, 32, 16) in 565, i.e. the grey (132, 132, 132) after expansion, and
        // color1 = color0 - 1 keeps the block in four-color mode (color0 > color1);
        // every index is 0, so all sixteen texels decode to color0. It is never
        // sampled when HasCustomTextures is 0 - it exists so the descriptor, the
        // upload and the root table are real in both configurations.
        inline constexpr u8 kStubBlock[8] = {
            0x10, 0x84,       // color0 = 0x8410
            0x0F, 0x84,       // color1 = 0x840F
            0x00, 0x00, 0x00, 0x00
        };

        // Writes the full stub file. Returns the byte count, or 0 when capacity is
        // short. `out` need not be aligned: the header travels through memcpy like
        // every other structured write in this tree.
        inline u64 BuildStub(u8* out, u64 capacity) noexcept
        {
            const u64 bytes = FileBytes(kMinDimension, kMinDimension, 1u, kLayerCount);
            if ((out == nullptr) || (capacity < bytes)) return 0ull;

            Header header{};
            header.Magic = kMagic;
            header.Version = kVersion;
            header.Width = kMinDimension;
            header.Height = kMinDimension;
            header.MipLevels = 1u;
            header.LayerCount = kLayerCount;
            header.Format = kFormatBc1Srgb;
            header.HasCustomTextures = 0u;
            header.LayerMask = 0u;
            std::memcpy(out, &header, sizeof(header));

            // One block row per subresource, padded to the 256-byte pitch.
            const u64 rowPitch = AlignRowPitch(Bc1RowBytes(kMinDimension));
            u8* const payload = out + sizeof(Header);
            for (u32 layer = 0u; layer < kLayerCount; ++layer)
            {
                u8* const subresource = payload + (static_cast<u64>(layer) * rowPitch);
                std::memcpy(subresource, kStubBlock, sizeof(kStubBlock));
                for (u64 pad = sizeof(kStubBlock); pad < rowPitch; ++pad)
                {
                    subresource[pad] = 0u;
                }
            }
            return bytes;
        }

        // The neutral BC5 stub: two BC4 halves of a flat (128, 128) tangent normal.
        // Each half is alpha0 = 128, alpha1 = 127 (the encoder's nudge for a constant
        // block) with every index 0, so all sixteen texels decode to exactly 128 -
        // xy = (0, 0) after rg * 2 - 1, z = 1: a surface that points straight up in
        // tangent space and perturbs nothing. Never sampled when HasCustomTextures is
        // 0; it exists so the descriptor, the upload and the root table are real.
        inline constexpr u8 kStubBlockBc5[16] = {
            0x80, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,   // red BC4 half
            0x80, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00    // green BC4 half
        };

        // Writes the full BC5 stub file. Same contract as BuildStub.
        inline u64 BuildStubBc5(u8* out, u64 capacity) noexcept
        {
            const u64 bytes = FileBytes(kMinDimension, kMinDimension, 1u, kLayerCount, 16ull);
            if ((out == nullptr) || (capacity < bytes)) return 0ull;

            Header header{};
            header.Magic = kMagic;
            header.Version = kVersion;
            header.Width = kMinDimension;
            header.Height = kMinDimension;
            header.MipLevels = 1u;
            header.LayerCount = kLayerCount;
            header.Format = kFormatBc5Unorm;
            header.HasCustomTextures = 0u;
            header.LayerMask = 0u;
            std::memcpy(out, &header, sizeof(header));

            const u64 rowPitch = AlignRowPitch(Bc5RowBytes(kMinDimension));
            u8* const payload = out + sizeof(Header);
            for (u32 layer = 0u; layer < kLayerCount; ++layer)
            {
                u8* const subresource = payload + (static_cast<u64>(layer) * rowPitch);
                std::memcpy(subresource, kStubBlockBc5, sizeof(kStubBlockBc5));
                for (u64 pad = sizeof(kStubBlockBc5); pad < rowPitch; ++pad)
                {
                    subresource[pad] = 0u;
                }
            }
            return bytes;
        }
    }
}
