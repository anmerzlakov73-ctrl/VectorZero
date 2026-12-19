#pragma once

#include <cstddef>

#include "01_Core/Math/Math.h"
#include "01_Core/Math/Vector.h"

//
// GpuScene.h - ten thousand objects spread over ten by ten kilometres.
//
// This is the CPU side of the GPU-driven renderer: nothing here is uploaded to
// the GPU at load time and nothing here decides visibility. Each frame the scene
// hands the renderer a camera-relative array of GpuObject, and the culling
// compute shader (Assets/Shaders/Cull.hlsl) decides what is drawn.
//
// Why the rebasing happens here and not on the GPU: the world positions are kept
// in double precision. A vertex ten kilometres from the origin has a float
// spacing of about a millimetre, so anything that subtracts two big floats loses
// the small difference - which is exactly what vertex jitter is. The subtraction
// therefore happens in double, and the GPU only ever sees the small result.
//
// Layout of GpuObject is shared with the shaders; see Mesh.hlsl / Cull.hlsl and
// the static_assert below. 16 bytes: one float4 load in the shader, four objects
// per 64-byte cache line.
//
// Why 16 and not 32: the object array is the *only* thing the frame copies into
// the upload ring (32 768 records), and the vertex shaders read it again for every
// vertex they pull. The centre has to stay f32 - it is camera-relative, so it is
// the small remainder of a double subtraction and narrowing it further would
// reintroduce exactly the jitter this design removes. Everything else is packed:
//
//   * scale: UNORM16 over [0, kMaxScaleMeters]. The world's largest half-extent is
//     ~32 m, so a millimetre of resolution per step and a range twice what the
//     scene needs. (f16 would have been the obvious choice and is *worse* here:
//     at 32 m its step is 31 mm.)
//   * colour: RGB565. The palette is six flat colours; five bits of red and blue
//     and six of green are well past what a flat-shaded cube can show.
//   * radius: gone. It is exactly sqrt(3) * scale, so the shaders derive it - and
//     they derive it a hair large, because the radius only ever rejects.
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

    // One object as the GPU sees it. Mirrored by GpuObject in the shaders.
    struct alignas(16) GpuObject
    {
        // The packer and the shader's decoder must agree on this range; the shader
        // spells it kObjectScaleRange and the two are pinned by the trace line
        // which reports the largest scale the world actually produced.
        static constexpr f32 kMaxScaleMeters = 64.0f;

        f32 Center[3];      // camera-relative position, metres (f32 by design)
        u32 Packed;         // [31:16] scale, UNORM16 over [0, kMaxScaleMeters] | [15:0] RGB565

        static constexpr u32 EncodeScale(f32 scale) noexcept
        {
            const f32 clamped = (scale < 0.0f) ? 0.0f : ((scale > kMaxScaleMeters) ? kMaxScaleMeters : scale);
            const f32 scaled = (clamped / kMaxScaleMeters) * 65535.0f;
            const u32 code = static_cast<u32>(scaled + 0.5f);
            return (code > 65535u) ? 65535u : code;
        }

        static constexpr f32 DecodeScale(u32 code) noexcept
        {
            return static_cast<f32>(code) * (kMaxScaleMeters / 65535.0f);
        }

        static constexpr u32 EncodeChannel(f32 value, u32 levels) noexcept
        {
            const f32 clamped = (value < 0.0f) ? 0.0f : ((value > 1.0f) ? 1.0f : value);
            const u32 code = static_cast<u32>((clamped * static_cast<f32>(levels)) + 0.5f);
            return (code > levels) ? levels : code;
        }

        static constexpr u32 EncodeColor(f32 r, f32 g, f32 b) noexcept
        {
            return (EncodeChannel(r, 31u) << 11u) | (EncodeChannel(g, 63u) << 5u) | EncodeChannel(b, 31u);
        }

        static constexpr u32 Pack(f32 scale, f32 r, f32 g, f32 b) noexcept
        {
            return (EncodeScale(scale) << 16u) | EncodeColor(r, g, b);
        }

        // RGB565 -> 0..1 per channel, the same decoding the shader does.
        struct Rgb
        {
            f32 R;
            f32 G;
            f32 B;
        };

        Rgb UnpackedColor() const noexcept
        {
            const u32 packed = Packed & 0xFFFFu;
            return Rgb{ static_cast<f32>((packed >> 11u) & 31u) * (1.0f / 31.0f),
                        static_cast<f32>((packed >> 5u) & 63u) * (1.0f / 63.0f),
                        static_cast<f32>(packed & 31u) * (1.0f / 31.0f) };
        }

        f32 Scale() const noexcept { return DecodeScale(Packed >> 16u); }

        // Half the space diagonal of the scaled box, plus the 1.15 margin every
        // mirror of this formula shares - never smaller than the radius the culler
        // uses, so the sphere test cannot disagree in the unsafe direction.
        f32 Radius() const noexcept { return Scale() * 1.9918584f; }
    };

    // alignas(64) on the class, not only on the table below: the 160 KiB table is
    // meant to sit on cache-line boundaries, and a class alignment that is inherited
    // from a nested member array is exactly the kind of thing a compiler is free to
    // compute differently (MSVC reported a smaller alignment for the enclosing
    // DemoRenderer, which broke a static_assert in wWinMain). Saying it here makes
    // alignof(GpuScene) - and therefore alignof(SceneRenderer) and
    // alignof(DemoRenderer) - 64 on every compiler, by declaration.
    class alignas(64) GpuScene
    {
    public:
        // Ten thousand instances, as required by the draw budget: this is the
        // count the culling pass processes in one dispatch and the number the
        // telemetry line reports.
        static constexpr u32 kObjectCount = 10000;

        // Half extent of the populated square: +-5 km => 10 km x 10 km.
        static constexpr f64 kHalfExtentMeters = 5000.0;

        // Objects are laid out on a jittered grid so the scene has depth instead of
        // a single visible layer, and so the frustum test cannot be "everything is
        // visible" for any camera orientation.
        static constexpr u32 kGridSize = 100;                    // 100 x 100 = 10 000
        static constexpr f64 kGridStepMeters = (2.0 * kHalfExtentMeters) / static_cast<f64>(kGridSize);

        GpuScene() noexcept = default;
        ~GpuScene() noexcept = default;

        GpuScene(const GpuScene&) = delete;
        GpuScene& operator=(const GpuScene&) = delete;

        // Fills the world positions. Deterministic for a given seed (a scrambled
        // 32-bit LCG: no <random>, no allocation, identical on every machine).
        void Generate(u32 seed = 0x5EED1234u) noexcept;

        u32 Count() const noexcept { return kObjectCount; }

        // Absolute world position of an object, in metres, double precision.
        Vec3d WorldCenter(u32 index) const noexcept
        {
            const ObjectCenter& center = m_Centers[index];
            return Vec3d(static_cast<f64>(center.X) * 0.001,
                         static_cast<f64>(center.Y) * 0.001,
                         static_cast<f64>(center.Z) * 0.001);
        }

        // Largest bounding radius in the scene: the culler uses it nowhere, but the
        // renderer reports it, and the test below pins the buffer size.
        f32 MaxRadius() const noexcept { return m_MaxRadius; }

        // Writes kObjectCount camera-relative GpuObject records into `out`.
        //
        // The subtraction is done in double (`cameraWorld` is Vec3d), and only the
        // small result is narrowed to float - this is what keeps a vertex ten
        // kilometres away as precise as one next to the player.
        //
        // Returns the number of records written (0 when `out` is null or smaller
        // than the scene).
        u32 WriteRelativeObjects(const Vec3d& cameraWorld, GpuObject* out, u32 capacity) const noexcept;

        static constexpr u64 RelativeBufferBytes() noexcept
        {
            return static_cast<u64>(kObjectCount) * static_cast<u64>(sizeof(GpuObject));
        }

    private:
        // One record per object: the world position in whole millimetres, i.e.
        // exact integers with no storage rounding at all (a float would quantise a
        // ten-kilometre coordinate to about a millimetre, which is the error we are
        // trying to be rid of). 10000 * 16 bytes = 160 KiB, one 64-byte aligned
        // block handed out linearly, which is why the struct is padded to 16.
        struct alignas(16) ObjectCenter
        {
            i32 X = 0;      // millimetres, signed
            i32 Y = 0;
            i32 Z = 0;
            i32 Pad = 0;
        };

        alignas(64) ObjectCenter m_Centers[kObjectCount] = {};
        f32 m_MaxRadius = 0.0f;
    };

    static_assert(sizeof(GpuObject) == 16, "GpuObject must stay 16 bytes: the shaders read it as one float4");
    static_assert(alignof(GpuObject) == 16, "GpuObject must stay 16-byte aligned for the 128-bit load");
    static_assert(offsetof(GpuObject, Packed) == 12, "the packed word must be the float4's .w");
}
