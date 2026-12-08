#include "02_RHI/DxilInfo.h"

//
// DxilInfo.cpp - a container reader, deliberately paranoid.
//
// The layout below is DXC's own (include/dxc/DxilContainer/DxilContainer.h):
//
//   struct DxilContainerHeader            // 32 bytes
//   {
//       uint32  HeaderFourCC;             // 'DXBC'
//       uint8   Hash[16];                 // MD5 of the container
//       uint16  VersionMajor, VersionMinor;
//       uint32  ContainerSizeInBytes;
//       uint32  PartCount;
//       // followed by: uint32 PartOffset[PartCount]
//   };
//
//   struct DxilPartHeader                 // at each PartOffset
//   {
//       uint32 PartFourCC;                // 'DXIL', 'ISG1', 'PSV0', ...
//       uint32 PartSize;
//       // followed by PartSize bytes of part data
//   };
//
//   the 'DXIL' part data is a DxilProgramHeader:
//       uint32 ProgramVersion;            // (kind << 16) | (major << 4) | minor
//       uint32 SizeInUint32;
//       uint32 DxilMagic;                 // 'DXIL', 0x4C495844
//       uint32 DxilVersion;               // 0x00010006 == DXIL 1.6
//       uint32 BitcodeOffset;
//       uint32 BitcodeSize;
//
// Note that the part table holds *offsets*, not {fourCC, offset, size} records -
// guessing that wrong is exactly why this file exists in its current shape.
//
// Every read is bounds-checked and every loop is capped, because the input may be
// a half-written file, a leftover from an older cook, or nothing at all, and the
// one thing a diagnostic path must never do is crash.
//

namespace VZ
{
    namespace
    {
        constexpr u32 kContainerHeaderBytes = 32u;
        constexpr u32 kPartHeaderBytes = 8u;        // {fourCC, size}
        constexpr u32 kProgramHeaderBytes = 24u;    // ProgramVersion + SizeInUint32 + DxilBitcodeHeader
        constexpr u32 kOffsetForPartCount = 28u;
        constexpr u32 kMaxParts = 64u;              // sanity cap; real blobs use < 10
        constexpr u32 kShaderKindShift = 16u;
        constexpr u32 kMajorShift = 4u;

        // Little-endian reads of "DXBC" / "DXIL" as DXIL_FOURCC() builds them.
        constexpr u32 kContainerFourCC = 'D' | 'X' << 8 | 'B' << 16 | 'C' << 24;
        constexpr u32 kDxilFourCC = 'D' | 'X' << 8 | 'I' << 16 | 'L' << 24;
        constexpr u32 kDxilMagicValue = 0x4C495844u;

        u32 ReadU32(const u8* data, u64 offset) noexcept
        {
            return static_cast<u32>(data[offset]) |
                   (static_cast<u32>(data[offset + 1u]) << 8u) |
                   (static_cast<u32>(data[offset + 2u]) << 16u) |
                   (static_cast<u32>(data[offset + 3u]) << 24u);
        }

        u64 Fnv1a64(const u8* data, u64 sizeBytes) noexcept
        {
            u64 hash = 1469598103934665603ull;      // offset basis
            for (u64 index = 0; index < sizeBytes; ++index)
            {
                hash ^= static_cast<u64>(data[index]);
                hash *= 1099511628211ull;           // FNV prime
            }
            return hash;
        }

        void WriteText(char* out, u32 capacity, const char* text) noexcept
        {
            if ((out == nullptr) || (capacity == 0u)) return;
            u32 index = 0;
            if (text != nullptr)
            {
                for (; (text[index] != '\0') && (index < (capacity - 1u)); ++index) out[index] = text[index];
            }
            out[index] = '\0';
        }

        void AppendText(char* out, u32 capacity, u32& length, const char* text) noexcept
        {
            if ((out == nullptr) || (capacity == 0u) || (text == nullptr)) return;
            for (u32 index = 0; (text[index] != '\0') && (length < (capacity - 1u)); ++index)
            {
                out[length] = text[index];
                ++length;
            }
            out[length] = '\0';
        }

        void AppendU32(char* out, u32 capacity, u32& length, u32 value) noexcept
        {
            char digits[11] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 10u));

            while (count > 0u)
            {
                --count;
                const char one[2] = { digits[count], '\0' };
                AppendText(out, capacity, length, one);
            }
        }
    }

    const char* DxilShaderKindName(u32 kind) noexcept
    {
        switch (kind)
        {
            case 0u:  return "pixel";
            case 1u:  return "vertex";
            case 2u:  return "geometry";
            case 3u:  return "hull";
            case 4u:  return "domain";
            case 5u:  return "compute";
            case 6u:  return "library";
            case 13u: return "mesh";
            case 14u: return "amplification";
            default:  return "unknown";
        }
    }

    const char* WriteDxilProfile(const DxilBlobInfo& info, char* out, u32 capacity) noexcept
    {
        const char* prefix = "??";
        switch (info.ShaderKind)
        {
            case 0u:  prefix = "ps"; break;
            case 1u:  prefix = "vs"; break;
            case 2u:  prefix = "gs"; break;
            case 3u:  prefix = "hs"; break;
            case 4u:  prefix = "ds"; break;
            case 5u:  prefix = "cs"; break;
            case 13u: prefix = "ms"; break;
            case 14u: prefix = "as"; break;
            default:  break;
        }

        WriteText(out, capacity, prefix);

        u32 length = 0;
        while ((length < capacity) && (out[length] != '\0')) ++length;

        AppendText(out, capacity, length, "_");
        AppendU32(out, capacity, length, info.Major);
        AppendText(out, capacity, length, "_");
        AppendU32(out, capacity, length, info.Minor);
        return out;
    }

    DxilBlobInfo DescribeDxilBlob(const void* data, u64 sizeBytes) noexcept
    {
        DxilBlobInfo info;

        if ((data == nullptr) || (sizeBytes == 0u))
        {
            info.Problem = "no bytecode (empty blob)";
            return info;
        }

        info.SizeBytes = sizeBytes;
        info.Hash = Fnv1a64(static_cast<const u8*>(data), sizeBytes);

        if (sizeBytes < kContainerHeaderBytes)
        {
            info.Problem = "smaller than a DXIL container header";
            return info;
        }

        const u8* bytes = static_cast<const u8*>(data);
        if (ReadU32(bytes, 0u) != kContainerFourCC)
        {
            info.Problem = "not a DXBC container (wrong fourCC)";
            return info;
        }

        const u32 partCount = ReadU32(bytes, kOffsetForPartCount);
        if ((partCount == 0u) || (partCount > kMaxParts))
        {
            info.Problem = "container part count is out of range";
            return info;
        }

        // Part offset table: uint32 per part, directly after the 32-byte header.
        for (u32 part = 0; part < partCount; ++part)
        {
            const u64 offsetSlot = static_cast<u64>(kContainerHeaderBytes) + (static_cast<u64>(part) * 4u);
            if ((offsetSlot + 4u) > sizeBytes)
            {
                info.Problem = "container part table is truncated";
                return info;
            }

            const u64 partOffset = ReadU32(bytes, offsetSlot);
            if ((partOffset + kPartHeaderBytes) > sizeBytes)
            {
                info.Problem = "container part offset is out of range";
                return info;
            }

            const u32 partFourCC = ReadU32(bytes, partOffset);
            const u32 partSize = ReadU32(bytes, partOffset + 4u);
            if ((partOffset + static_cast<u64>(kPartHeaderBytes) + partSize) > sizeBytes) continue;
            if (partFourCC != kDxilFourCC) continue;

            const u64 program = partOffset + kPartHeaderBytes;
            if ((partSize < kProgramHeaderBytes) ||
                ((program + static_cast<u64>(kProgramHeaderBytes)) > sizeBytes))
            {
                info.Problem = "DXIL part is smaller than its program header";
                return info;
            }

            info.ProgramVersion = ReadU32(bytes, program);
            info.ShaderKind = (info.ProgramVersion >> kShaderKindShift) & 0xFFFFu;
            info.Major = (info.ProgramVersion >> kMajorShift) & 0x0Fu;
            info.Minor = info.ProgramVersion & 0x0Fu;

            // DxilBitcodeHeader follows the two program-header fields.
            const u32 bitcodeMagic = ReadU32(bytes, program + 8u);
            const u32 dxilVersion = ReadU32(bytes, program + 12u);
            info.BitcodeSize = ReadU32(bytes, program + 20u);
            info.DxilVersionMajor = (dxilVersion >> 16u) & 0xFFFFu;
            info.DxilVersionMinor = dxilVersion & 0xFFFFu;

            if (bitcodeMagic != kDxilMagicValue)
            {
                info.Problem = "DXIL part has no bitcode header (wrong magic)";
                return info;
            }

            if ((info.Major == 0u) || (info.Major > 6u) || (info.ShaderKind > 14u))
            {
                info.Problem = "program version does not decode to a shader model";
                return info;
            }

            info.Valid = true;
            return info;
        }

        info.Problem = "container has no DXIL part";
        return info;
    }
}
