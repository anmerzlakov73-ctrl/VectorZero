#pragma once

#include "01_Core/Math/Vector.h"
#include "01_Core/Telemetry/Timer.h"
#include "04_World/ECS/WorldStorage.h"

//
// ChunkStreamer.h - the seamless world: a square of chunks that follows the camera.
//
// The world is unbounded and has no level file. A chunk is identified by two i32
// coordinates (chunkX, chunkZ) on a 256 m grid, and its contents are a pure
// function of (world seed, chunkX, chunkZ). Nothing is persisted, nothing is
// remembered, and no RNG state is shared between chunks - so flying a thousand
// kilometres away and coming back yields the *same* chunk, entity for entity, down
// to the last bit. That is what makes "streaming" a memory operation instead of a
// save-game.
//
// Every frame the streamer is told where the camera is:
//
//   * same chunk as last frame -> two integer comparisons and return (the steady
//     state, and it is free);
//   * a new chunk -> every active chunk outside the 9x9 square around the new
//     centre is unloaded (its entities are removed from WorldStorage by handle,
//     which is O(entities in that chunk)), and every chunk that entered the square
//     is generated (200-400 entities, all through a hash).
//
// Nothing allocates: the slot table, the per-chunk handle lists and the entity rows
// are fixed-size (arena-owned), so a boundary crossing costs a few thousand hashes
// and appends - tens of microseconds - not a hitch.
//
// The 9x9 square at 256 m per chunk is 2 304 m across, i.e. up to 32 400 entities
// live at once, which is the number the renderer's frame buffer is sized for.
// The corners of a wide view reach diagonally far past the old 7x7 square: at
// 91.5 degrees horizontal the corner ray leaves a 7x7 square at about 1.25 km,
// and beyond that the screen's corners were looking at unloaded ground - the
// frustum itself is tested exactly, but objects only exist where chunks are.
//

namespace VZ
{
    class alignas(64) ChunkStreamer
    {
    public:
        // ---- world geometry --------------------------------------------------
        static constexpr f64 kChunkSizeMeters = 256.0;

        // Radius 4 gives the 9x9 square the corners of a wide view need: the
        // frustum reaches about 1.6 km along its diagonal at 91.5 degrees
        // horizontal, and a 7x7 square stops filling it at about 1.25 km - the
        // screen's corners were looking at unloaded ground. The price is the
        // live entity ceiling, which is what the two budgets this pairs with
        // (WorldStorage::kMaxEntities, SceneRenderer::kMaxFrameObjects) were
        // raised to carry: 81 * 400 worst case, still a fixed-size arena.
        static constexpr i32 kChunkRadius = 4;
        static constexpr i32 kChunksPerSide = (2 * kChunkRadius) + 1;
        static constexpr u32 kChunkSlots = static_cast<u32>(kChunksPerSide * kChunksPerSide);

        // Entity budget per chunk. The count is hashed into [min, max], so chunks
        // differ in density but the worst case is known at compile time:
        // 81 * 400 = 32 400 <= WorldStorage::kMaxEntities.
        static constexpr u32 kMinEntitiesPerChunk = 200;
        static constexpr u32 kMaxEntitiesPerChunk = 400;
        static constexpr u32 kMaxEntities = kChunkSlots * kMaxEntitiesPerChunk;

        static_assert(kMaxEntities <= WorldStorage::kMaxEntities,
                      "the streaming square must fit the entity store");
        static_assert(kChunkSlots == 81u, "9x9 active chunks");

        // One position in the chunk grid.
        struct ChunkCoord
        {
            i32 X = 0;
            i32 Z = 0;
        };

        // Per-slot bookkeeping. `Generation` counts how often the slot was reused, so
        // a stale handle list can never be mistaken for the current occupant.
        struct Slot
        {
            i32 X = 0;
            i32 Z = 0;
            u32 Generation = 0;
            u32 EntityCount = 0;
            u32 Active = 0;
        };

        ChunkStreamer() noexcept = default;
        ~ChunkStreamer() noexcept = default;

        ChunkStreamer(const ChunkStreamer&) = delete;
        ChunkStreamer& operator=(const ChunkStreamer&) = delete;

        // `world` is borrowed and must outlive the streamer. The seed selects the
        // world: two streamers with the same seed generate identical terrain.
        bool Initialize(WorldStorage* world, u64 worldSeed = 0x5EED1234ABCDEF01ull) noexcept;

        // Streams the square around the chunk that contains `cameraWorld`. Cheap
        // (two integer comparisons) while the camera stays inside one chunk.
        void Update(const Vec3d& cameraWorld) noexcept;

        // Forgets the centred chunk, so the next Update() re-sources the 9x9 square
        // around whatever position it is given - even when that position lands in the
        // chunk the streamer believes it is already centred on. The unfreeze path needs
        // this: while the culling camera is frozen the square is pinned to the anchor,
        // and the frame the freeze is released has to reload around the live camera at
        // once, not at the next boundary crossing the camera happens to make.
        void InvalidateAnchor() noexcept { m_HasStreamed = false; }

        // Streams the square around an explicit chunk. Used by Update(), and by the
        // streaming test, which walks the grid without a camera.
        void StreamToChunk(i32 chunkX, i32 chunkZ) noexcept;

        // ---- state after Update() --------------------------------------------
        ChunkCoord CenterChunk() const noexcept { return ChunkCoord{ m_CenterX, m_CenterZ }; }
        u32 ActiveChunkCount() const noexcept { return m_ActiveChunks; }
        u32 EntitiesInActiveChunks() const noexcept { return m_EntitiesInChunks; }

        // Lifetime counters: how many chunks were generated and dropped. A world that
        // never unloads shows up here as a load count that only grows.
        u64 ChunksLoaded() const noexcept { return m_ChunksLoaded; }
        u64 ChunksUnloaded() const noexcept { return m_ChunksUnloaded; }

        // Wall-clock cost of the last StreamToChunk() that actually did work. This is
        // the "no hitch" claim as a number instead of an adjective.
        f64 LastStreamMilliseconds() const noexcept { return m_LastStreamMs; }

        // Slots that could not take another entity because kMaxEntitiesPerChunk was
        // exceeded. Must stay 0; reported so a bad budget is visible, not silent.
        u32 DroppedEntities() const noexcept { return m_DroppedEntities; }

        // ---- introspection for the tests -------------------------------------
        const Slot& SlotAt(u32 slotIndex) const noexcept { return m_Slots[slotIndex]; }
        const EntityHandle* ChunkHandles(u32 slotIndex) const noexcept { return m_ChunkHandles[slotIndex]; }

        // ---- grid maths (shared with the tests) ------------------------------
        // Floor division: chunk -1 covers [-256, 0), so the grid has no seam at the
        // origin (a truncating divide would put both -1 and 0 in the same chunk).
        static i32 ChunkIndexOf(f64 meters) noexcept;
        static Vec3d ChunkOrigin(i32 chunkX, i32 chunkZ) noexcept;

        // Deterministic terrain height in metres. Pure function of (x, z): value
        // noise on two hashed lattices, no tables, no state.
        static f64 TerrainHeight(f64 x, f64 z) noexcept;

    private:
        u32 LoadChunk(u32 slotIndex, i32 chunkX, i32 chunkZ) noexcept;
        void UnloadChunk(u32 slotIndex) noexcept;
        u32 FindActiveSlot(i32 chunkX, i32 chunkZ) const noexcept;
        u32 AcquireFreeSlot() noexcept;

        u64 ChunkSeed(i32 chunkX, i32 chunkZ) const noexcept;

        WorldStorage* m_World = nullptr;
        u64 m_WorldSeed = 0;

        i32 m_CenterX = 0;
        i32 m_CenterZ = 0;
        bool m_HasStreamed = false;

        u32 m_ActiveChunks = 0;
        u32 m_EntitiesInChunks = 0;
        u64 m_ChunksLoaded = 0;
        u64 m_ChunksUnloaded = 0;
        u32 m_DroppedEntities = 0;
        f64 m_LastStreamMs = 0.0;

        Slot m_Slots[kChunkSlots] = {};

        // chunk slot -> handles of the entities it owns, so unloading walks exactly
        // that chunk instead of scanning the whole store. 81 x 400 x 8 B = 259 KiB,
        // which is why this object lives in the arena rather than on the stack.
        VZ_AVX2_ALIGN EntityHandle m_ChunkHandles[kChunkSlots][kMaxEntitiesPerChunk] = {};
    };

    static_assert(sizeof(ChunkStreamer) < (1u << 20), "the handle table must stay a single slab");
}
