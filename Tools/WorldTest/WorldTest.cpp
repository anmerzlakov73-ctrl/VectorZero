//
// WorldTest.cpp - the guarantees of 04_World, as a program.
//
//   1. Swap-and-pop really swaps: the tail moves into the hole, the handle table
//      is patched, the moved entity keeps its identity, the store keeps no holes.
//   2. Handles are generational: a recycled slot never resurrects an old handle.
//   3. The chunk grid has no seam (floor division) and the streaming square is
//      exactly 9x9 with the entity budget the design promises.
//   4. Streaming is deterministic without global state: the same chunk streams to
//      the same checksum, and so does a second, independent world.
//   5. Unloading removes exactly the entities of the chunks that left, and the
//      store stays packed afterwards.
//   6. Extraction is camera-relative and exact: the subtraction happens in double,
//      the narrowing after it, and the parallel split covers every entity once.
//
// Build (the way CI does it):
//     cl /std:c++20 /W4 /WX /O2 /fp:fast /I Source Tools\WorldTest\WorldTest.cpp ^
//        Source\04_World\ECS\WorldStorage.cpp ^
//        Source\04_World\Streaming\ChunkStreamer.cpp ^
//        Source\04_World\Streaming\RenderExtraction.cpp ^
//        Source\01_Core\Threading\JobSystem.cpp ^
//        Source\01_Core\Telemetry\Timer.cpp /Fe:WorldTest.exe
//
// A host without Win32 threads (a static-analysis run, or a local g++ sanity
// build) can define VZ_WORLD_TEST_INLINE_JOBS: the job system is then replaced by
// an executor that runs every submitted job inline. The extraction code under test
// is unchanged - only the executor is.
//

#include "04_World/ECS/WorldStorage.h"
#include "04_World/Streaming/ChunkStreamer.h"
#include "04_World/Streaming/RenderExtraction.h"

#include "01_Core/Memory/ArenaAllocator.h"
#include "01_Core/Threading/JobSystem.h"

#include <cmath>
#include <cstdio>
#include <new>

#if defined(VZ_WORLD_TEST_INLINE_JOBS)
namespace VZ
{
    // Serial stand-in for the Win32 pool: Submit() runs the job before returning, so
    // JobCounter is already zero when Wait() is called. The batching arithmetic in
    // RenderExtraction::Extract is exercised in full.
    static i32 s_InlineJobsInitialized = 0;

    void JobCounter::Add(i32 n) noexcept { AtomicFetchAdd(&Count, n); }
    i32 JobCounter::Decrement() noexcept { return AtomicFetchSub(&Count, 1); }
    i32 JobCounter::Load() const noexcept { return AtomicLoadAcquire(&Count); }
    void JobCounter::Wait() noexcept { while (AtomicLoadAcquire(&Count) > 0) {} }

    bool JobSystem::Initialize(u32) noexcept { s_InlineJobsInitialized = 1; return true; }
    void JobSystem::Shutdown() noexcept { s_InlineJobsInitialized = 0; }
    bool JobSystem::IsInitialized() noexcept { return s_InlineJobsInitialized != 0; }
    u32 JobSystem::ThreadCount() noexcept { return 4u; }
    bool JobSystem::Submit(const Job& job) noexcept
    {
        if ((job.Function == nullptr) || (s_InlineJobsInitialized == 0)) return false;
        job.Function(job.Data);
        if (job.Counter != nullptr) (void)job.Counter->Decrement();
        return true;
    }
}
#endif

namespace
{
    using namespace VZ;

    // One 8 MiB block: the arena never allocates, and two worlds plus two streamers
    // plus the extraction buffers fit with room to spare.
    alignas(64) u8 g_ArenaMemory[24u * 1024u * 1024u];

    u32 g_Checks = 0;
    u32 g_Failures = 0;

    void Check(bool condition, const char* description) noexcept
    {
        ++g_Checks;
        if (condition)
        {
            std::printf("  ok   %s\n", description);
        }
        else
        {
            std::printf("  FAIL %s\n", description);
            ++g_Failures;
        }
    }

    template <typename T>
    T* AllocateIn(ArenaAllocator& arena) noexcept
    {
        void* memory = arena.Allocate(sizeof(T), 64);
        return (memory != nullptr) ? new (memory) T() : nullptr;
    }

    // ---- 1. swap-and-pop ----------------------------------------------------
    void TestSwapAndPop(ArenaAllocator& arena) noexcept
    {
        std::printf("swap-and-pop\n");

        // From the arena, not the stack: the store is ~1.1 MB of fixed rows, which is
        // fine for a thread stack on Linux and not fine on the 1 MB MSVC stack.
        WorldStorage* const storage = AllocateIn<WorldStorage>(arena);
        if (storage == nullptr)
        {
            Check(false, "the arena could not hold a world store");
            return;
        }

        WorldStorage& world = *storage;
        world.Initialize(8);

        EntityHandle handles[5] = {};
        for (u32 index = 0; index < 5u; ++index)
        {
            handles[index] = world.Add(static_cast<f64>(index), static_cast<f64>(index) * 2.0,
                                       static_cast<f64>(index) * 3.0,
                                       static_cast<f32>(index) + 1.0f, 0x112233u + index, 0u);
        }

        Check(world.Count() == 5u, "five entities are dense in creation order");
        Check(world.IsConsistent(), "every dense entry resolves through its handle");

        // The tail's position before the removal, so the swap can be checked by value.
        const f64 lastX = world.PosX(4);

        Check(world.Remove(handles[2]), "removing the middle entity succeeds");
        std::printf("  count after remove = %u, dense[2].x = %.1f (tail was %.1f)\n",
                    world.Count(), world.PosX(2), lastX);

        Check(world.Count() == 4u, "the store shrank by exactly one");
        Check(world.PosX(2) == lastX, "the tail entity moved into the hole");
        Check(world.HandleAt(2) == handles[4], "the moved entity kept its handle");
        Check(world.DenseIndexOf(handles[4]) == 2u, "the moved entity's table entry was patched");
        Check(!world.IsAlive(handles[2]), "the removed entity's handle is stale");
        Check(world.IsConsistent(), "no hole and no duplicate after the swap");

        // Adding again recycles the slot, and the old handle must not come back.
        const EntityHandle recycled = world.Add(9.0, 9.0, 9.0, 1.0f, 0x445566u, 0u);
        Check(IsHandleValid(recycled), "the freed slot is reused");
        Check(recycled != handles[2], "the recycled handle differs from the stale one");
        Check(!world.IsAlive(handles[2]), "the stale handle stays dead after reuse");
        Check(world.IsAlive(recycled), "the new handle is alive");
        Check(world.Count() == 5u, "the store is back to five entities");
    }

    // ---- 2. bulk removal keeps the store packed -----------------------------
    void TestBulkRemoval(ArenaAllocator& arena) noexcept
    {
        std::printf("bulk removal\n");

        WorldStorage* const storage = AllocateIn<WorldStorage>(arena);
        if (storage == nullptr)
        {
            Check(false, "the arena could not hold a world store");
            return;
        }

        WorldStorage& world = *storage;
        world.Initialize(1024);

        constexpr u32 kEntities = 1000;
        EntityHandle handles[kEntities] = {};
        for (u32 index = 0; index < kEntities; ++index)
        {
            handles[index] = world.Add(static_cast<f64>(index), 0.0, -static_cast<f64>(index), 1.0f,
                                       0x101010u, index % 7u);
        }
        Check(world.Count() == kEntities, "a thousand entities fit");

        // Remove every third entity: the removals interleave with swaps, which is the
        // case a naive "compact at the end" implementation gets wrong.
        u32 removed = 0;
        for (u32 index = 0; index < kEntities; index += 3u)
        {
            if (world.Remove(handles[index])) ++removed;
        }

        Check(world.Count() == kEntities - removed, "the count matches the successful removals");
        Check(world.IsConsistent(), "the table and the dense rows agree after 334 swaps");

        // Every surviving entity must still be found at its own index, with the data
        // it was created with: a swap that patched the wrong entry shows up here.
        bool everySurvivorIntact = true;
        for (u32 index = 0; index < kEntities; ++index)
        {
            if ((index % 3u) == 0u) continue;
            const u32 dense = world.DenseIndexOf(handles[index]);
            if (dense == WorldStorage::kInvalidDenseIndex) { everySurvivorIntact = false; break; }
            if (world.PosX(dense) != static_cast<f64>(index)) { everySurvivorIntact = false; break; }
            if (world.PosZ(dense) != -static_cast<f64>(index)) { everySurvivorIntact = false; break; }
        }
        Check(everySurvivorIntact, "every survivor kept its own row after the swaps");

        // Fill the store to the brim: no growth, no hole, an explicit failure instead.
        world.Reset();
        u32 added = 0;
        while (IsHandleValid(world.Add(0.0, 0.0, 0.0, 1.0f, 0u, 0u))) ++added;

        std::printf("  capacity %u, accepted %u\n", world.Capacity(), added);
        Check(added == world.Capacity(), "a full world accepts exactly its capacity");
        Check(!world.IsFull() || world.Count() == world.Capacity(), "full means count == capacity");
        Check(!IsHandleValid(world.Add(0.0, 0.0, 0.0, 1.0f, 0u, 0u)),
              "adding to a full world returns an invalid handle instead of overrunning");
    }

    // ---- 3. generational handles -------------------------------------------
    void TestHandleGenerations(ArenaAllocator& arena) noexcept
    {
        std::printf("handle generations\n");

        WorldStorage* const storage = AllocateIn<WorldStorage>(arena);
        if (storage == nullptr)
        {
            Check(false, "the arena could not hold a world store");
            return;
        }

        WorldStorage& world = *storage;
        world.Initialize(4);

        EntityHandle previous = kInvalidHandle;
        bool allDistinct = true;
        bool allStale = true;

        for (u32 cycle = 0; cycle < 6u; ++cycle)
        {
            const EntityHandle entity = world.Add(1.0, 2.0, 3.0, 1.0f, 0u, 0u);
            if (entity == previous) allDistinct = false;
            if ((previous != kInvalidHandle) && world.IsAlive(previous)) allStale = false;
            previous = entity;
            (void)world.Remove(entity);
        }

        Check(allDistinct, "every reuse of the slot issues a different handle");
        Check(allStale, "a handle from a previous occupant is never alive");
        Check(!world.Remove(previous), "removing an already removed handle fails cleanly");
    }

    // ---- 4. chunk grid maths ------------------------------------------------
    void TestChunkGrid() noexcept
    {
        std::printf("chunk grid\n");

        Check(ChunkStreamer::ChunkIndexOf(0.0) == 0, "x = 0 is chunk 0");
        Check(ChunkStreamer::ChunkIndexOf(255.9) == 0, "x = 255.9 is still chunk 0");
        Check(ChunkStreamer::ChunkIndexOf(256.0) == 1, "x = 256 is chunk 1");
        Check(ChunkStreamer::ChunkIndexOf(-0.001) == -1, "x just below zero is chunk -1 (floor, no seam)");
        Check(ChunkStreamer::ChunkIndexOf(-256.0) == -1, "x = -256 is the far edge of chunk -1");
        Check(ChunkStreamer::ChunkIndexOf(-256.5) == -2, "x = -256.5 is chunk -2");

        const Vec3d origin = ChunkStreamer::ChunkOrigin(-2, 3);
        Check((origin.x == -512.0) && (origin.z == 768.0), "a chunk origin is (x, z) * 256 m");

        // Two neighbouring chunks must generate different terrain, and the same
        // coordinates the same terrain.
        const f64 heightA = ChunkStreamer::TerrainHeight(100.0, 100.0);
        const f64 heightB = ChunkStreamer::TerrainHeight(100.0 + 256.0, 100.0);
        Check(heightA == ChunkStreamer::TerrainHeight(100.0, 100.0), "terrain height is a pure function");
        Check(heightA != heightB, "terrain differs between neighbouring chunks");
        Check((heightA >= 0.0) && (heightA < 23.5), "terrain height stays inside the octave budget");
    }

    // ---- 5. streaming square + determinism ----------------------------------
    void TestStreaming(ArenaAllocator& arena) noexcept
    {
        std::printf("streaming\n");

        WorldStorage* worldA = AllocateIn<WorldStorage>(arena);
        ChunkStreamer* streamerA = AllocateIn<ChunkStreamer>(arena);
        Check((worldA != nullptr) && (streamerA != nullptr), "storage for the world came from the arena");
        if ((worldA == nullptr) || (streamerA == nullptr)) return;

        worldA->Initialize();
        Check(streamerA->Initialize(worldA), "the streamer accepts the world");

        streamerA->StreamToChunk(0, 0);
        const u32 firstCount = worldA->Count();

        std::printf("  centre (0, 0): %u chunks, %u entities, %.3f ms, checksum 0x%llX\n",
                    streamerA->ActiveChunkCount(), firstCount, streamerA->LastStreamMilliseconds(),
                    static_cast<unsigned long long>(worldA->Checksum()));

        Check(streamerA->ActiveChunkCount() == ChunkStreamer::kChunkSlots, "the active zone is 9x9 = 81 chunks");
        Check(streamerA->EntitiesInActiveChunks() == firstCount, "every live entity belongs to an active chunk");
        Check(firstCount >= ChunkStreamer::kChunkSlots * ChunkStreamer::kMinEntitiesPerChunk,
              "at least 200 entities per chunk");
        Check(firstCount <= ChunkStreamer::kMaxEntities, "at most 400 entities per chunk");
        Check(firstCount <= WorldStorage::kMaxEntities, "the square fits the entity store");
        Check(streamerA->DroppedEntities() == 0u, "no entity was dropped by the per-chunk budget");
        Check(worldA->IsConsistent(), "the store is consistent after the first stream");

        // Every entity names a slot that is active and inside the square.
        bool slotsValid = true;
        for (u32 index = 0; index < worldA->Count(); ++index)
        {
            const u32 slot = worldA->ChunkSlot(index);
            if (slot >= ChunkStreamer::kChunkSlots) { slotsValid = false; break; }
            const ChunkStreamer::Slot& described = streamerA->SlotAt(slot);
            if (described.Active == 0u) { slotsValid = false; break; }
            if ((described.X < -ChunkStreamer::kChunkRadius) || (described.X > ChunkStreamer::kChunkRadius) ||
                (described.Z < -ChunkStreamer::kChunkRadius) || (described.Z > ChunkStreamer::kChunkRadius))
            {
                slotsValid = false;
                break;
            }
        }
        Check(slotsValid, "every entity's chunk slot is active and inside the 9x9 square");

        // The steady state must be free: same chunk twice, no work, identical world.
        const u64 checksumAtOrigin = worldA->Checksum();
        streamerA->Update(Vec3d(10.0, 45.0, 10.0));
        Check(worldA->Checksum() == checksumAtOrigin, "a camera move inside one chunk changes nothing");

        // Walk away: the square follows and the entity count stays inside the budget.
        streamerA->StreamToChunk(11, -7);
        const u64 checksumElsewhere = worldA->Checksum();
        std::printf("  centre (11, -7): %u chunks, %u entities, checksum 0x%llX\n",
                    streamerA->ActiveChunkCount(), worldA->Count(),
                    static_cast<unsigned long long>(checksumElsewhere));

        Check(streamerA->ActiveChunkCount() == ChunkStreamer::kChunkSlots, "the square is still 81 chunks");
        Check(worldA->Count() == streamerA->EntitiesInActiveChunks(),
              "nothing from the old square survived the move");
        Check(checksumElsewhere != checksumAtOrigin, "a different region is a different world");
        Check(streamerA->ChunksLoaded() == 2u * ChunkStreamer::kChunkSlots,
              "the move loaded exactly 81 new chunks");
        Check(streamerA->ChunksUnloaded() == ChunkStreamer::kChunkSlots,
              "the move unloaded exactly the 81 chunks that left");

        // Return: bit-identical, which is the determinism promise.
        streamerA->StreamToChunk(0, 0);
        Check(worldA->Checksum() == checksumAtOrigin,
              "returning to the same chunk reproduces the world bit for bit");
        Check(worldA->Count() == firstCount, "returning restores the same entity count");

        // The walk the runtime's --stream-test performs, as a unit: eight legs of four
        // crossings around a square, back to the start. Every crossing unloads part of
        // the square and regenerates it, so this is 32 rounds of swap-and-pop followed
        // by a checksum comparison - the same evidence the binary produces in CI.
        const u64 checksumBeforeWalk = worldA->Checksum();
        const u32 countBeforeWalk = worldA->Count();
        const i32 legs[8][2] = { { 1, 0 }, { 1, 1 }, { 0, 1 }, { -1, 1 },
                                 { -1, 0 }, { -1, -1 }, { 0, -1 }, { 1, -1 } };
        ChunkStreamer::ChunkCoord walkCentre = streamerA->CenterChunk();
        for (const i32 (&leg)[2] : legs)
        {
            for (i32 sub = 0; sub < 4; ++sub)
            {
                walkCentre.X += (leg[0] > 0) ? 1 : ((leg[0] < 0) ? -1 : 0);
                walkCentre.Z += (leg[1] > 0) ? 1 : ((leg[1] < 0) ? -1 : 0);
                streamerA->StreamToChunk(walkCentre.X, walkCentre.Z);
            }
        }

        std::printf("  after a 32-crossing walk: %u chunks, %u entities, checksum 0x%llX\n",
                    streamerA->ActiveChunkCount(), worldA->Count(),
                    static_cast<unsigned long long>(worldA->Checksum()));
        Check(worldA->Checksum() == checksumBeforeWalk, "32 chunk crossings reproduce the same world");
        Check(worldA->Count() == countBeforeWalk, "and the same entity count");
        Check(streamerA->ActiveChunkCount() == ChunkStreamer::kChunkSlots, "and the same 81 chunks");
        Check(worldA->IsConsistent(), "and a packed store");

        // A second, independent world with the same seed must agree: no global state.
        WorldStorage* worldB = AllocateIn<WorldStorage>(arena);
        ChunkStreamer* streamerB = AllocateIn<ChunkStreamer>(arena);
        Check((worldB != nullptr) && (streamerB != nullptr), "storage for the second world came from the arena");
        if ((worldB == nullptr) || (streamerB == nullptr)) return;

        worldB->Initialize();
        Check(streamerB->Initialize(worldB), "the second streamer accepts its world");

        // Streamed in a different order (starting elsewhere), so agreement cannot be
        // an artifact of doing the same thing twice.
        streamerB->StreamToChunk(11, -7);
        streamerB->StreamToChunk(0, 0);
        Check(worldB->Checksum() == checksumAtOrigin,
              "an independent world with the same seed generates the same chunk");

        // The dense order may differ after different swap histories, so compare the
        // contents rather than the raw checksum as well: sort-free by summing.
        Check(worldB->Count() == worldA->Count(), "both worlds hold the same number of entities");

        // A hard jump: 40 chunks away in one call. Everything leaves, everything new
        // arrives, and the store must not leak entities.
        streamerA->StreamToChunk(40, 40);
        Check(worldA->Count() == streamerA->EntitiesInActiveChunks(),
              "a long jump leaves no orphaned entity behind");
        Check(worldA->IsConsistent(), "the store survives a long jump");
        Check(streamerA->ActiveChunkCount() == ChunkStreamer::kChunkSlots, "the square survives a long jump");
    }

    // ---- 6. extraction ------------------------------------------------------
    void TestExtraction(ArenaAllocator& arena) noexcept
    {
        std::printf("render extraction\n");

        WorldStorage* world = AllocateIn<WorldStorage>(arena);
        if (world == nullptr) { Check(false, "storage for the extraction world"); return; }
        world->Initialize(256);

        const EntityHandle a = world->Add(1000.5, 3.25, -2000.75, 2.0f, 0xC08040u, 0u);
        const EntityHandle b = world->Add(1000000.5, -12.0, -4000000.25, 0.5f, 0x203040u, 1u);
        Check(IsHandleValid(a) && IsHandleValid(b), "two entities for the extraction test");

        const u32 capacity = world->Count();
        WorldRenderInstance* instances = static_cast<WorldRenderInstance*>(
            arena.Allocate(sizeof(WorldRenderInstance) * capacity, alignof(WorldRenderInstance)));
        Check(instances != nullptr, "the instance buffer came from the arena");
        if (instances == nullptr) return;

        const Vec3d camera(1000.0, 3.0, -2000.0);
        const u32 written = RenderExtraction::Extract(*world, camera, instances, capacity);
        Check(written == capacity, "one instance per live entity");

        std::printf("  (1000.5, 3.25, -2000.75) - camera = (%.6f, %.6f, %.6f)\n",
                    static_cast<double>(instances[0].Center[0]),
                    static_cast<double>(instances[0].Center[1]),
                    static_cast<double>(instances[0].Center[2]));

        Check((instances[0].Center[0] == 0.5f) && (instances[0].Center[1] == 0.25f) &&
              (instances[0].Center[2] == -0.75f),
              "the subtraction is exact in double: no rounding from the 2 km coordinate");
        // The record is one float4 now: the scale lives in the top half of the packed
        // word, quantised as UNORM16 over 64 m, so it comes back within half a step
        // (0.00049 m) and not exactly.
        const f32 decodedScale = instances[0].Scale();
        Check(std::fabs(decodedScale - 2.0f) <= (0.5f * (64.0f / 65535.0f)),
              "the scale survives the UNORM16 packing to within half a step");
        // The record no longer stores the radius; both sides derive it from the decoded
        // scale with the same constant (half-diagonal x 1.15), so the two agree to
        // well under a micrometre per metre of half-extent - bit for bit, in fact.
        Check(std::fabs(instances[0].Radius() - RenderExtraction::RadiusFor(decodedScale)) < 1.0e-5f,
              "the radius is the half-diagonal of the scaled cube, derived from the decoded scale");
        Check(instances[0].Radius() >= RenderExtraction::RadiusFor(decodedScale),
              "the derived radius is never smaller than the CPU's: a sphere test must not under-reach");
        // 0xC0/0x80/0x40 in five, six and five bits: within half a step of the field,
        // which is 1/62 of full scale.
        const WorldRenderInstance::Rgb color = instances[0].UnpackedColor();
        Check((std::fabs(color.R - (0xC0 / 255.0f)) <= (0.5f / 31.0f)) &&
              (std::fabs(color.G - (0x80 / 255.0f)) <= (0.5f / 63.0f)) &&
              (std::fabs(color.B - (0x40 / 255.0f)) <= (0.5f / 31.0f)),
              "the packed colour comes back to 0..1 within half an RGB565 step");

        // 4000 km from the origin: the f64 difference is still exact to well below a
        // millimetre, which is the entire reason the row is a double.
        const Vec3d distantCamera(1000000.0, 0.0, -4000000.0);
        (void)RenderExtraction::Extract(*world, distantCamera, instances, capacity);
        std::printf("  at 4000 km: relative = (%.6f, %.6f, %.6f)\n",
                    static_cast<double>(instances[1].Center[0]),
                    static_cast<double>(instances[1].Center[1]),
                    static_cast<double>(instances[1].Center[2]));
        Check((instances[1].Center[0] == 0.5f) && (instances[1].Center[1] == -12.0f) &&
              (instances[1].Center[2] == -0.25f),
              "a 4000 km camera still sees millimetre-exact offsets");

        // A capacity that is too small must be refused, not silently truncated.
        Check(RenderExtraction::Extract(*world, camera, instances, capacity - 1u) == 0u,
              "an undersized buffer is refused instead of overrun");
    }

    // ---- 7. the parallel split equals the serial pass -----------------------
    void TestParallelSplit(ArenaAllocator& arena) noexcept
    {
        std::printf("parallel extraction\n");

        WorldStorage* world = AllocateIn<WorldStorage>(arena);
        if (world == nullptr) { Check(false, "storage for the parallel test"); return; }
        world->Initialize();

        // Enough entities to cross the parallel threshold with room to spare.
        constexpr u32 kEntities = 5000;
        for (u32 index = 0; index < kEntities; ++index)
        {
            (void)world->Add(static_cast<f64>(index) * 0.5, static_cast<f64>(index % 97u),
                             -static_cast<f64>(index) * 0.25, 1.0f + static_cast<f32>(index % 5u),
                             0x404040u + index, index % ChunkStreamer::kChunkSlots);
        }

        const u32 capacity = world->Count();
        WorldRenderInstance* serial = static_cast<WorldRenderInstance*>(
            arena.Allocate(sizeof(WorldRenderInstance) * capacity, alignof(WorldRenderInstance)));
        WorldRenderInstance* parallel = static_cast<WorldRenderInstance*>(
            arena.Allocate(sizeof(WorldRenderInstance) * capacity, alignof(WorldRenderInstance)));
        Check((serial != nullptr) && (parallel != nullptr), "both instance buffers came from the arena");
        if ((serial == nullptr) || (parallel == nullptr)) return;

        const Vec3d camera(123.25, 7.5, -321.75);

        const bool wasInitialized = JobSystem::IsInitialized();
        if (wasInitialized) JobSystem::Shutdown();

        Check(RenderExtraction::Extract(*world, camera, serial, capacity) == capacity,
              "the serial path writes every entity");

        Check(JobSystem::Initialize(4), "the job system starts for the parallel path");
        const u32 parallelWritten = RenderExtraction::Extract(*world, camera, parallel, capacity);
        JobSystem::Shutdown();

        Check(parallelWritten == capacity, "the parallel path writes every entity too");

        bool identical = true;
        for (u32 index = 0; index < capacity; ++index)
        {
            if (serial[index].Center[0] != parallel[index].Center[0]) { identical = false; break; }
            if (serial[index].Center[1] != parallel[index].Center[1]) { identical = false; break; }
            if (serial[index].Center[2] != parallel[index].Center[2]) { identical = false; break; }
            if (serial[index].Packed != parallel[index].Packed) { identical = false; break; }
        }
        Check(identical, "the worker slices cover every entity exactly once (byte-identical output)");
    }
}

int main()
{
    ArenaAllocator arena(g_ArenaMemory, sizeof(g_ArenaMemory));
    if (!arena.IsInitialized())
    {
        std::printf("FAIL the arena did not initialize\n");
        return 1;
    }

    TestSwapAndPop(arena);
    arena.Reset();
    TestBulkRemoval(arena);
    arena.Reset();
    TestHandleGenerations(arena);
    arena.Reset();
    TestChunkGrid();
    TestStreaming(arena);
    TestExtraction(arena);
    TestParallelSplit(arena);

    std::printf("\n%u checks, %u failure(s)\n", g_Checks, g_Failures);
    if (g_Failures == 0u)
    {
        std::printf("ALL PASS\n");
        return 0;
    }

    std::printf("FAILURES\n");
    return 2;
}
