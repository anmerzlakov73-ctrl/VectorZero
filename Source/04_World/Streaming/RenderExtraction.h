#pragma once

#include <cstddef>

#include "01_Core/Math/Vector.h"
#include "04_World/ECS/WorldStorage.h"

//
// RenderExtraction.h - the world -> renderer handoff, and the only place where a
// 64-bit world position becomes a float.
//
// The store keeps positions in f64 metres precisely so that this subtraction can
// happen in f64:
//
//     relative = (f32)(posX[i] - camera.x)
//
// A camera 40 km from the origin cannot lose the millimetres of a nearby building
// that way, because the large-magnitude part is cancelled exactly before the small
// remainder is narrowed. Narrowing first and subtracting on the GPU would produce
// vertices that jitter by centimetres as the camera moves - the classic open-world
// artifact that camera-relative rendering exists to avoid.
//
// The output records are plain dots of 32 bytes: position, bounding radius, colour,
// scale. That layout is shared with the renderer's GpuObject (see the static_assert
// block in 06_GameRuntime/wWinMain.cpp, which pins the two together), so the frame
// loop hands the array over with no repacking.
//
// Parallelism: the six dense rows are independent per index, so the range splits
// trivially across JobSystem workers. Each worker writes a disjoint slice of `out`,
// which means no atomics, no ordering, no ticket - the only synchronisation is the
// JobCounter the caller waits on.
//

namespace VZ
{
    // One camera-relative instance, exactly the size and shape the GPU reads: one
    // float4. The centre stays f32 - narrowing it *after* the double subtraction is
    // the whole point of camera-relative rendering - and everything else is packed
    // into the fourth component:
    //
    //   * scale: UNORM16 over [0, kMaxScaleMeters] (a millimetre a step over twice
    //     the range the world uses);
    //   * colour: RGB565, rounded from the entity's 0xRRGGBB;
    //   * radius: not stored at all. It is sqrt(3) * scale, and the shaders derive
    //     it a hair large because a radius only ever culls.
    struct alignas(16) WorldRenderInstance
    {
        static constexpr f32 kMaxScaleMeters = 64.0f;   // mirrored by GpuScene::GpuObject

        f32 Center[3] = {};     // camera-relative position, metres
        u32 Packed = 0u;        // [31:16] scale, UNORM16 | [15:0] colour, RGB565

        static constexpr u32 EncodeScale(f32 scale) noexcept
        {
            const f32 clamped = (scale < 0.0f) ? 0.0f : ((scale > kMaxScaleMeters) ? kMaxScaleMeters : scale);
            const u32 code = static_cast<u32>(((clamped / kMaxScaleMeters) * 65535.0f) + 0.5f);
            return (code > 65535u) ? 65535u : code;
        }

        static constexpr f32 DecodeScale(u32 code) noexcept
        {
            return static_cast<f32>(code) * (kMaxScaleMeters / 65535.0f);
        }

        // 0xRRGGBB -> RGB565, rounded (not truncated) so the six palette colours come
        // back within a step of where they started.
        static constexpr u32 EncodeColor(u32 rrggbb) noexcept
        {
            const u32 r = ((rrggbb >> 16u) & 0xFFu);
            const u32 g = ((rrggbb >> 8u) & 0xFFu);
            const u32 b = (rrggbb & 0xFFu);
            return (((r * 31u) + 127u) / 255u) << 11u |
                   ((((g * 63u) + 127u) / 255u) << 5u) |
                   (((b * 31u) + 127u) / 255u);
        }

        static constexpr u32 Pack(f32 scale, u32 rrggbb) noexcept
        {
            return (EncodeScale(scale) << 16u) | EncodeColor(rrggbb);
        }

        // RGB565 -> 0..1 per channel. 31 and 63 are the field maxima, so the ends of
        // the range are exact (0 -> 0.0, 31 -> 1.0).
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
        // Half-diagonal x 1.15 - the same constant the shaders derive, bit for bit.
        f32 Radius() const noexcept { return Scale() * 1.9918584f; }
    };

    static_assert(sizeof(WorldRenderInstance) == 16,
                  "the renderer reads instances as one float4; 16 bytes is the contract");
    static_assert(alignof(WorldRenderInstance) == 16,
                  "16-byte alignment keeps the record inside one 128-bit load");
    static_assert(offsetof(WorldRenderInstance, Packed) == 12,
                  "the packed word must be the float4's .w");

    class RenderExtraction
    {
    public:
        // Below this many entities the job submission costs more than the work.
        static constexpr u32 kParallelThreshold = 1024;

        // Hard ceiling on worker slices: more slices than cores only adds counter
        // traffic, and the runtime's thread count is reported at startup.
        static constexpr u32 kMaxBatches = 16;

        // Writes one record per live entity, in dense order, camera-relative.
        // Returns the number written (0 when `out` is null or `capacity` is too
        // small - the caller must size it for WorldStorage::kMaxEntities).
        //
        // Uses the job system when it is initialized and there is enough work;
        // otherwise it runs the same loop on the calling thread, so a test (or a
        // shutdown path) never depends on the pool existing.
        static u32 Extract(const WorldStorage& world,
                           const Vec3d& cameraWorld,
                           WorldRenderInstance* out,
                           u32 capacity) noexcept;

        // Extracts [begin, end) on the calling thread. Public because it is also the
        // body of the parallel job; it touches no globals.
        static void ExtractRange(const WorldStorage& world,
                                 const Vec3d& cameraWorld,
                                 WorldRenderInstance* out,
                                 u32 begin,
                                 u32 end) noexcept;

        // Bounding radius of a cube with half-extent `scale`: half the space
        // diagonal, times the 1.15 margin the screen-edge sphere test leans on.
        // The radius is no longer stored in the record, but the shaders derive it
        // with this same formula and the same constant, so a sphere test here and
        // a sphere test on the GPU still cannot disagree in the unsafe direction.
        static f32 RadiusFor(f32 scale) noexcept { return scale * 1.9918584f; }
    };
}
