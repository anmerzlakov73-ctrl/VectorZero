#include "04_World/ECS/WorldStorage.h"

#include <cstring>

//
// WorldStorage.cpp - swap-and-pop entity store.
//
// Both operations in this file are O(1) *and* branch-light, which is the whole
// design goal: the streaming layer creates and destroys entities while the player
// is flying, so a removal must never walk a list or compact an array.
//
// What swap-and-pop costs instead: an entity's dense index is not stable. Nothing
// outside this class may cache one across a mutation - that is what the handle is
// for. Every mutation patches the moved entity's table entry, so the invariant
// "handle -> the dense index that currently holds me" is true after every call.
//

namespace VZ
{
    namespace
    {
        // FNV-1a 64-bit constant. The hash below is only used to compare two worlds,
        // never to address memory, so it does not need to be a cryptographic mix.
        constexpr u64 kFnvOffsetBasis = 1469598103934665603ull;
        constexpr u64 kFnvPrime = 1099511628211ull;

        inline u64 MixU64(u64 hash, u64 value) noexcept
        {
            hash ^= value;
            hash *= kFnvPrime;
            return hash;
        }

        // splitmix64 finalizer: used to spread a per-entity hash before it is summed,
        // so two different entities cannot cancel each other out.
        inline u64 Scramble(u64 value) noexcept
        {
            value += 0x9E3779B97F4A7C15ull;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
            return value ^ (value >> 31);
        }

        inline u64 BitsOf(f64 value) noexcept
        {
            u64 bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        inline u64 BitsOf(f32 value) noexcept
        {
            u32 bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return static_cast<u64>(bits);
        }
    }

    void WorldStorage::Initialize(u32 capacity) noexcept
    {
        if (capacity == 0u) capacity = 1u;
        if (capacity > kMaxEntities) capacity = kMaxEntities;

        m_Capacity = capacity;
        Reset();
    }

    void WorldStorage::Reset() noexcept
    {
        m_Count = 0;
        m_HighWater = 0;
        m_FreeHead = kInvalidSlot;
        m_Added = 0;
        m_Removed = 0;

        // The generations are zeroed, so every handle issued before this call goes
        // stale on its own - a reset needs no list of live entities to walk.
        for (u32 slot = 0; slot < m_Capacity; ++slot)
        {
            m_Slots[slot].Generation = 0;
            m_Slots[slot].DenseIndex = kInvalidDenseIndex;
        }
    }

    EntityHandle WorldStorage::Add(f64 posX, f64 posY, f64 posZ, f32 scale, u32 color, u32 chunkSlot) noexcept
    {
        if (m_Count >= m_Capacity) return kInvalidHandle;

        u32 slot = 0;
        if (m_FreeHead != kInvalidSlot)
        {
            // Recycled slot: Remove() already bumped its generation.
            slot = m_FreeHead;
            m_FreeHead = m_Slots[slot].DenseIndex;
        }
        else
        {
            if (m_HighWater >= m_Capacity) return kInvalidHandle;
            slot = m_HighWater;
            ++m_HighWater;
            m_Slots[slot].Generation = 1;       // 0 is reserved for "never issued"
        }

        // Appending at the end is the whole trick: no row is ever touched twice, and
        // the new entity is at the tail the extraction pass is about to reach.
        const u32 denseIndex = m_Count;
        m_PosX[denseIndex] = posX;
        m_PosY[denseIndex] = posY;
        m_PosZ[denseIndex] = posZ;
        m_Scale[denseIndex] = scale;
        m_Color[denseIndex] = color;
        m_ChunkSlot[denseIndex] = chunkSlot;

        const EntityHandle entity = MakeHandle(slot, m_Slots[slot].Generation);
        m_DenseHandles[denseIndex] = entity;
        m_Slots[slot].DenseIndex = denseIndex;

        ++m_Count;
        ++m_Added;
        return entity;
    }

    bool WorldStorage::Remove(EntityHandle entity) noexcept
    {
        const u32 denseIndex = DenseIndexOfSlot(entity);
        if (denseIndex == kInvalidDenseIndex) return false;

        const u32 slot = HandleIndex(entity);
        const u32 last = m_Count - 1u;

        if (denseIndex != last)
        {
            // Move the tail into the hole. The moved entity's identity (the handle)
            // did not change, only the index it lives at, so one table write is the
            // whole fix-up.
            m_PosX[denseIndex] = m_PosX[last];
            m_PosY[denseIndex] = m_PosY[last];
            m_PosZ[denseIndex] = m_PosZ[last];
            m_Scale[denseIndex] = m_Scale[last];
            m_Color[denseIndex] = m_Color[last];
            m_ChunkSlot[denseIndex] = m_ChunkSlot[last];

            const EntityHandle moved = m_DenseHandles[last];
            m_DenseHandles[denseIndex] = moved;
            m_Slots[HandleIndex(moved)].DenseIndex = denseIndex;
        }

        --m_Count;
        ++m_Removed;

        // Bumping the generation invalidates every handle to this slot in one write.
        u32 generation = m_Slots[slot].Generation + 1u;
        if (generation == 0u) generation = 1u;      // wrap: 0 is never a valid generation
        m_Slots[slot].Generation = generation;

        m_Slots[slot].DenseIndex = m_FreeHead;      // slot is free: field becomes the link
        m_FreeHead = slot;
        return true;
    }

    u32 WorldStorage::DenseIndexOfSlot(Handle entity) const noexcept
    {
        if ((entity == kInvalidHandle) || (m_Capacity == 0u)) return kInvalidDenseIndex;

        const u32 slot = HandleIndex(entity);
        if (slot >= m_HighWater) return kInvalidDenseIndex;
        if (m_Slots[slot].Generation != HandleGeneration(entity)) return kInvalidDenseIndex;
        return m_Slots[slot].DenseIndex;
    }

    bool WorldStorage::IsAlive(EntityHandle entity) const noexcept
    {
        return DenseIndexOfSlot(entity) != kInvalidDenseIndex;
    }

    u32 WorldStorage::DenseIndexOf(EntityHandle entity) const noexcept
    {
        return DenseIndexOfSlot(entity);
    }

    EntityHandle WorldStorage::HandleAt(u32 denseIndex) const noexcept
    {
        return (denseIndex < m_Count) ? m_DenseHandles[denseIndex] : kInvalidHandle;
    }

    u64 WorldStorage::Checksum() const noexcept
    {
        // Order-independent on purpose. The dense order is a function of the insert and
        // remove history - which chunk happened to be generated first, which slot
        // happened to be free - not of what a chunk *contains*. Two worlds holding the
        // same entities must agree even when they arrived there along different paths,
        // so the per-entity hashes are summed instead of chained.
        //
        // Each per-entity hash is scrambled first, so one entity's contribution cannot
        // cancel another's through the addition.
        u64 sum = 0;
        for (u32 index = 0; index < m_Count; ++index)
        {
            u64 hash = kFnvOffsetBasis;
            hash = MixU64(hash, BitsOf(m_PosX[index]));
            hash = MixU64(hash, BitsOf(m_PosY[index]));
            hash = MixU64(hash, BitsOf(m_PosZ[index]));
            hash = MixU64(hash, BitsOf(m_Scale[index]));
            hash = MixU64(hash, static_cast<u64>(m_Color[index]));
            // The owning chunk *slot* is deliberately not part of the hash: the slot is
            // a free-list position, so the same chunk gets a different slot index when
            // it is re-entered through a different sequence of unloads. What identifies
            // where an entity is, is its position, and that is already in the hash.
            sum += Scramble(hash);
        }

        // The count is folded back in: an empty world and a world whose contents cancel
        // must not be able to share a checksum.
        return Scramble(sum ^ (static_cast<u64>(m_Count) * 0xD6E8FEB86659FD93ull));
    }

    bool WorldStorage::IsConsistent() const noexcept
    {
        for (u32 index = 0; index < m_Count; ++index)
        {
            const EntityHandle entity = m_DenseHandles[index];
            if (DenseIndexOfSlot(entity) != index) return false;    // stale or misplaced
        }
        return true;
    }
}
