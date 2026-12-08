#pragma once

#include <cstdint>
#include <cstddef>

//
// DxilInfo.h - read back what a cooked DXIL blob actually is.
//
// A DXIL blob is not opaque: it is a 'DXBC' container with a part table, and the
// DXIL part starts with the program header whose ProgramVersion field names the
// shader model the blob was compiled for. That number is the difference between
// two very different support calls:
//
//   "the device refused the blob"                  -> driver/OS problem, or
//   "the blob is cs_6_6 and the device is cs_6_5"  -> we cooked for the wrong target.
//
// Both numbers matter: a blob's shader model says what it needs, its DXIL version
// says what the runtime's validator has to understand (6.6 shaders are DXIL 1.6).
//
// CreateComputePipelineState returns E_INVALIDARG for both, so without this the
// only thing a failed launch can say is "refused". Nothing here touches D3D12 or
// Windows: it is a bounds-checked reader over bytes, which is also what makes it
// testable and safe on a truncated or stale file.
//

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

    // DXIL::ShaderKind, as stored in the program version field.
    enum class DxilShaderKind : u32
    {
        Pixel = 0,
        Vertex = 1,
        Geometry = 2,
        Hull = 3,
        Domain = 4,
        Compute = 5,
        Library = 6,
        RayGeneration = 7,
        Intersection = 8,
        AnyHit = 9,
        ClosestHit = 10,
        Miss = 11,
        Callable = 12,
        Mesh = 13,
        Amplification = 14,
        Invalid = 0xFFFFu
    };

    struct DxilBlobInfo
    {
        bool  Valid = false;            // parsed all the way to a program version
        u32   ShaderKind = 0xFFFFu;     // DxilShaderKind
        u32   Major = 0;                // shader model major, e.g. 6
        u32   Minor = 0;                // shader model minor, e.g. 6 for cs_6_6
        u32   ProgramVersion = 0;       // raw field, for the trace
        u32   DxilVersionMajor = 0;     // DXIL container/bitcode version, e.g. 1.6
        u32   DxilVersionMinor = 0;     // (a 6.6 shader carries DXIL 1.6)
        u32   BitcodeSize = 0;          // bytes of DXIL bitcode in the blob
        u64   Hash = 0;                 // FNV-1a 64 of the whole file: identity only
        u64   SizeBytes = 0;
        const char* Problem = nullptr;  // why Valid is false
    };

    // Parses the container header, so a stale/partial/mismatched blob is reported
    // as exactly that instead of as a driver refusal.
    DxilBlobInfo DescribeDxilBlob(const void* data, u64 sizeBytes) noexcept;

    // "compute", "vertex", ... for error text.
    const char* DxilShaderKindName(u32 kind) noexcept;

    // "cs_6_0" style profile name, written into `out` (always terminated when
    // capacity > 0). Returns `out`.
    const char* WriteDxilProfile(const DxilBlobInfo& info, char* out, u32 capacity) noexcept;

    // 0x0600 style packed value for comparisons ("device supports 0x0605").
    constexpr u32 DxilShaderModelValue(u32 major, u32 minor) noexcept
    {
        return ((major & 0x0Fu) << 8) | (minor & 0x0Fu);
    }
}
