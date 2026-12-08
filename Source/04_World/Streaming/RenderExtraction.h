#pragma once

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
    // One camera-relative instance, exactly the size the GPU reads (two float4s).
    struct alignas(16) WorldRenderInstance
    {
        f32 Center[3] = {};     // camera-relative position, metres
        f32 Radius = 0.0f;      // bounding sphere radius of the scaled cube
        f32 Color[3] = {};      // 0..1 RGB from the packed 0xRRGGBB
        f32 Scale = 0.0f;       // half-extent of the unit cube
    };

    static_assert(sizeof(WorldRenderInstance) == 32,
                  "the renderer reads instances as two float4s; 32 bytes is the contract");
    static_assert(alignof(WorldRenderInstance) == 16,
                  "16-byte alignment keeps the record inside one 128-bit load pair");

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

        // Bounding radius of a cube with half-extent `scale` (half-diagonal), the
        // same formula the culling pass is fed, so a sphere test here and a sphere
        // test on the GPU cannot disagree.
        static f32 RadiusFor(f32 scale) noexcept { return scale * 1.7320508f; }
    };
}
