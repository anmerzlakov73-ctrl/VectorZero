#include "04_World/Streaming/RenderExtraction.h"

#include "01_Core/Threading/JobSystem.h"
#include "01_Core/Threading/Atomics.h"

#if defined(_MSC_VER)
#include <intrin.h>         // _mm_pause(): the PAUSE instruction of the backpressure spin
#endif

//
// RenderExtraction.cpp - strip-mined camera-relative extraction.
//
// The serial and parallel paths run the *same* function over different ranges
// (ExtractRange), so there is exactly one implementation of the arithmetic and no
// chance of the test suite validating a code path the runtime never uses.
//

namespace VZ
{
    namespace
    {
        inline f32 ChannelOf(u32 packed, u32 shift) noexcept
        {
            return static_cast<f32>((packed >> shift) & 0xFFu) * (1.0f / 255.0f);
        }

        // Backpressure spin. _mm_pause() (the PAUSE instruction) is the intrinsic;
        // YieldProcessor() is only a macro in <winnt.h> that wraps it, and this file
        // deliberately does not include <Windows.h> (04_World stays platform-free).
        // Elsewhere the compiler fence is enough to keep the retry loop from being
        // folded away, which is all a non-Windows analyser host needs.
        inline void YieldOnce() noexcept
        {
#if defined(_MSC_VER)
            _mm_pause();
#else
            CompilerFence();
#endif
        }

        // One worker slice. Trivially copyable and lives on the caller's stack,
        // which is fine because Extract() waits for every job before returning.
        struct ExtractJob
        {
            const WorldStorage* World = nullptr;
            Vec3d Camera = Vec3d(0.0, 0.0, 0.0);
            WorldRenderInstance* Out = nullptr;
            u32 Begin = 0;
            u32 End = 0;

            static void Run(void* data) noexcept
            {
                const ExtractJob* job = static_cast<const ExtractJob*>(data);
                RenderExtraction::ExtractRange(*job->World, job->Camera, job->Out, job->Begin, job->End);
            }
        };
    }

    void RenderExtraction::ExtractRange(const WorldStorage& world,
                                        const Vec3d& cameraWorld,
                                        WorldRenderInstance* out,
                                        u32 begin,
                                        u32 end) noexcept
    {
        if (out == nullptr) return;
        if (end > world.Count()) end = world.Count();

        for (u32 index = begin; index < end; ++index)
        {
            // The whole point of the module: subtract in double, narrow the result.
            WorldRenderInstance& instance = out[index];
            instance.Center[0] = static_cast<f32>(world.PosX(index) - cameraWorld.x);
            instance.Center[1] = static_cast<f32>(world.PosY(index) - cameraWorld.y);
            instance.Center[2] = static_cast<f32>(world.PosZ(index) - cameraWorld.z);

            const f32 scale = world.Scale(index);
            instance.Scale = scale;
            instance.Radius = RadiusFor(scale);

            const u32 packed = world.Color(index);
            instance.Color[0] = ChannelOf(packed, 16u);
            instance.Color[1] = ChannelOf(packed, 8u);
            instance.Color[2] = ChannelOf(packed, 0u);
        }
    }

    u32 RenderExtraction::Extract(const WorldStorage& world,
                                  const Vec3d& cameraWorld,
                                  WorldRenderInstance* out,
                                  u32 capacity) noexcept
    {
        const u32 count = world.Count();
        if ((out == nullptr) || (capacity < count) || (count == 0u)) return 0u;

        const bool parallel = JobSystem::IsInitialized() && (count >= kParallelThreshold);
        if (!parallel)
        {
            ExtractRange(world, cameraWorld, out, 0u, count);
            return count;
        }

        // One slice per worker, capped: a slice per 64 entities would replace cache
        // work with counter traffic.
        u32 batches = JobSystem::ThreadCount();
        if (batches == 0u) batches = 1u;
        if (batches > kMaxBatches) batches = kMaxBatches;
        if (batches > count) batches = count;

        // Fixed storage for the job descriptors: no allocation in the frame loop.
        ExtractJob jobs[kMaxBatches] = {};
        JobCounter counter;
        counter.Add(static_cast<i32>(batches));

        const u32 stride = count / batches;
        const u32 tail = count - (stride * batches);      // first `tail` slices get one extra

        for (u32 batch = 0; batch < batches; ++batch)
        {
            // Contiguous, gap-free and overlap-free by construction: the extra
            // elements are handed to the first `tail` slices, so the slices cover
            // [0, count) exactly once.
            const u32 extra = (batch < tail) ? 1u : 0u;
            const u32 begin = (batch * stride) + ((batch < tail) ? batch : tail);
            const u32 end = begin + stride + extra;

            ExtractJob& job = jobs[batch];
            job.World = &world;
            job.Camera = cameraWorld;
            job.Out = out;
            job.Begin = begin;
            job.End = end;

            Job descriptor;
            descriptor.Function = &ExtractJob::Run;
            descriptor.Data = &job;
            descriptor.Counter = &counter;

            // The queue is bounded; retrying is the documented backpressure path.
            // Dropping a submission would leave the counter waiting forever.
            while (!JobSystem::Submit(descriptor))
            {
                YieldOnce();
            }
        }

        counter.Wait();
        return count;
    }
}
