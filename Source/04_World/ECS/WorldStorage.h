#pragma once

#include "01_Core/Containers/HandleArray.h"
#include "01_Core/Memory/ArenaAllocator.h"
#include <type_traits>

//
// WorldStorage.h - the entity store of 04_World: Structure of Arrays + a
// generational handle table, with O(1) insert and O(1) swap-and-pop removal.
//
// Layout. Nothing here is an "entity object". A live entity is one index `i` in
// six parallel dense rows:
//
//      i:   0        1        2        3      ...  Count()-1
//      posX [f64]   ...      ...      ...           ...        world metres, double
//      posY [f64]
//      posZ [f64]
//      scale[f32]                                            half-extent of the cube
//      color[u32]                                            0x00RRGGBB
//      chunk[u32]                                            owning chunk slot
//
// and no holes: removal moves the *last* entity into the hole, so every row stays
// packed to [0, Count()) and an iteration is a linear read with no branch. That
// packing is what makes the strip-mining in RenderExtraction worth doing at all -
// a row of doubles is 8 values per cache line and 4 per AVX2 register.
//
// Identity. Entities are addressed by a 64-bit generational handle (the same
// encoding 01_Core/Containers/HandleArray.h uses: slot index in the low 32 bits,
// generation in the high 32). The handle table m_Slots[] maps handle -> dense
// index; removal bumps the slot generation, so a stale handle can never address
// the entity that later reuses its slot.
//
// Precision. World positions are f64 metres, not floats and not millimetres. The
// point of the open world is that the camera may fly tens of kilometres from the
// origin; at 40 km an f32 has a spacing of about 4 mm, which is exactly the vertex
// jitter camera-relative rendering exists to remove. Keeping the row in f64 means
// the subtraction in RenderExtraction is exact to the last bit before the small
// result is narrowed.
//
// Alignment. Every dense row is declared VZ_AVX2_ALIGN (32 bytes, eight f64 per
// line pair) on the type itself, not requested from a caller: the arena hands the
// whole object out at alignof(WorldStorage) == 64, so the rows cannot drift to a
// smaller alignment later without the declaration changing with them.
//

namespace VZ
{
    // AVX2 operands are 32 bytes wide. Declaring it on each row means an alignment
    // regression is a compile-time error rather than a silently slower load.
#ifndef VZ_AVX2_ALIGN
#define VZ_AVX2_ALIGN alignas(32)
#endif

    // The world's entity identity is the engine's generational handle: no second
    // encoding, so 04_World and 01_Core cannot disagree about what a handle means.
    using EntityHandle = Handle;

    class alignas(64) WorldStorage
    {
    public:
        // Ceiling for one world: 81 chunks x 400 entities is 32 400, and the
        // renderer's frame buffer is sized for the same number - so the store
        // holds 32 768, a power of two with headroom over the worst case.
        static constexpr u32 kMaxEntities = 32768;

        // Returned instead of a dense index when a handle is stale.
        static constexpr u32 kInvalidDenseIndex = 0xFFFFFFFFu;

        // Per-slot bookkeeping. Generation 0 is reserved, and while a slot is free
        // DenseIndex holds the next free slot (the classic sparse-set trick), so a
        // free list costs no extra memory.
        struct Slot
        {
            u32 Generation = 0;
            u32 DenseIndex = kInvalidDenseIndex;
        };

        WorldStorage() noexcept = default;
        ~WorldStorage() noexcept = default;

        WorldStorage(const WorldStorage&) = delete;
        WorldStorage& operator=(const WorldStorage&) = delete;

        // Clears every row and the handle table. `capacity` only lowers the usable
        // ceiling (the rows themselves are fixed size); it exists so a test can run
        // a tiny world and trip the "full" path on purpose.
        void Initialize(u32 capacity = kMaxEntities) noexcept;

        // Same as Initialize with the current capacity: every handle in flight goes
        // stale, because the generations are reset.
        void Reset() noexcept;

        // ---- mutation (both O(1)) --------------------------------------------
        //
        // Returns kInvalidHandle when the world is full. The new entity lands at the
        // end of the dense rows, which is the cheapest possible place for the
        // extraction pass to find it in.
        EntityHandle Add(f64 posX, f64 posY, f64 posZ, f32 scale, u32 color, u32 chunkSlot) noexcept;

        // Swap-and-pop: the last dense entity is copied into the hole left by the
        // removed one, and the handle table is updated so that entity keeps its
        // identity after the move. Size never grows a hole, so no compaction pass
        // will ever be needed. Returns false for a stale handle.
        bool Remove(EntityHandle entity) noexcept;

        // ---- queries ---------------------------------------------------------
        bool IsAlive(EntityHandle entity) const noexcept;
        u32 DenseIndexOf(EntityHandle entity) const noexcept;      // kInvalidDenseIndex when stale
        EntityHandle HandleAt(u32 denseIndex) const noexcept;      // dense -> handle
        u32 Count() const noexcept { return m_Count; }
        u32 Capacity() const noexcept { return m_Capacity; }
        bool IsFull() const noexcept { return m_Count >= m_Capacity; }

        // Only the components an entity actually owns: a world does not have to
        // store a scale it never uses, and a test can compare a single row.
        void Position(u32 denseIndex, f64& x, f64& y, f64& z) const noexcept
        {
            x = m_PosX[denseIndex];
            y = m_PosY[denseIndex];
            z = m_PosZ[denseIndex];
        }
        f64 PosX(u32 denseIndex) const noexcept { return m_PosX[denseIndex]; }
        f64 PosY(u32 denseIndex) const noexcept { return m_PosY[denseIndex]; }
        f64 PosZ(u32 denseIndex) const noexcept { return m_PosZ[denseIndex]; }
        f32 Scale(u32 denseIndex) const noexcept { return m_Scale[denseIndex]; }
        u32 Color(u32 denseIndex) const noexcept { return m_Color[denseIndex]; }
        u32 ChunkSlot(u32 denseIndex) const noexcept { return m_ChunkSlot[denseIndex]; }

        // ---- statistics ------------------------------------------------------
        u64 EntitiesAdded() const noexcept { return m_Added; }
        u64 EntitiesRemoved() const noexcept { return m_Removed; }

        // Content hash over every dense row, independent of the dense order (see the
        // .cpp): two worlds that hold the same entities hash identically even when
        // they were filled along different paths. This is how the streaming test proves
        // "the same chunk looks exactly the same when you come back".
        u64 Checksum() const noexcept;

        // Debug helper: true when the dense rows and the handle table agree with each
        // other (every handle resolves to its own index, no duplicates). O(Count())
        // and never called from the frame loop.
        bool IsConsistent() const noexcept;

    private:
        // Validates a handle: slot used, generation matches. Returns
        // kInvalidDenseIndex for anything stale.
        u32 DenseIndexOfSlot(Handle entity) const noexcept;

        u32 m_Capacity = 0;
        u32 m_Count = 0;
        u32 m_HighWater = 0;                            // slots handed out at least once
        u32 m_FreeHead = kInvalidSlot;                  // recycled-slot list

        u64 m_Added = 0;
        u64 m_Removed = 0;

        // ---- dense payload rows, packed to [0, m_Count) ----------------------
        VZ_AVX2_ALIGN f64 m_PosX[kMaxEntities] = {};
        VZ_AVX2_ALIGN f64 m_PosY[kMaxEntities] = {};
        VZ_AVX2_ALIGN f64 m_PosZ[kMaxEntities] = {};
        VZ_AVX2_ALIGN f32 m_Scale[kMaxEntities] = {};
        VZ_AVX2_ALIGN u32 m_Color[kMaxEntities] = {};
        VZ_AVX2_ALIGN u32 m_ChunkSlot[kMaxEntities] = {};

        // dense -> handle, so a swap knows whose table entry to patch.
        VZ_AVX2_ALIGN EntityHandle m_DenseHandles[kMaxEntities] = {};

        // handle -> dense index (and the free list while a slot is unused).
        VZ_AVX2_ALIGN Slot m_Slots[kMaxEntities] = {};
    };

    static_assert(std::is_trivially_copyable_v<WorldStorage::Slot>,
                  "the slot table is raw storage: no constructor may be needed");
    static_assert(alignof(WorldStorage) >= 64u,
                  "the handle table and every dense row must start on a cache line");
    // Cover VZ_AVX2_ALIGN (32) from the declaration above: a 16-byte row would pass
    // a rougher check and then split every AVX2 load.
    static_assert(alignof(WorldStorage) >= 32u, "VZ_AVX2_ALIGN demands at least 32 bytes");
}
