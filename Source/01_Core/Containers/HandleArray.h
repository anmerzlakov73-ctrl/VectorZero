#pragma once

#include "01_Core/Memory/ArenaAllocator.h"
#include <cstdint>
#include <cstddef>
#include <type_traits>

//
// HandleArray.h - object pool addressed by 64-bit generational handles, with
// dense payload storage.
//
// Layout (sparse-set style, no STL, no new/delete - memory comes from an arena):
//
//   slots[capacity]        per-index bookkeeping: generation + dense index
//                          (doubles as the free-list link while a slot is free)
//   dense[count]           payloads, packed with no holes -> cache-friendly
//                          iteration over [Data(), Data() + Count())
//   denseHandles[count]    the handle of each dense element (dense -> handle)
//
// A handle packs the slot index in the low 32 bits and the slot generation in
// the high 32 bits:
//
//     63            32 31             0
//    +----------------+----------------+
//    |   generation   |   index + 1    |
//    +----------------+----------------+
//
// The index is stored biased by +1 so that a zero-initialised handle is invalid
// and can be used as "null" without extra state. Removing an object bumps its
// slot generation, therefore every previously issued handle to that slot turns
// stale on its own: a dangling handle can never alias a recycled object (the
// classic ABA problem). One slot may be recycled up to 2^32 - 1 times before a
// generation wraps, and slot 0's generation starts at 1.
//
// Usage:
//     HandleArray<Foo> pool;
//     pool.Initialize(&arena, 4096);          // fixed capacity
//     Handle h = pool.Add(foo);
//     Foo* p = pool.Get(h);                   // nullptr when h is stale
//     pool.Remove(h);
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

    // ---- Generational handle encoding ----
    using Handle = u64;

    constexpr Handle kInvalidHandle = 0;
    constexpr u32    kInvalidSlot = 0xFFFFFFFFu;

    // Packs (slot index, generation). The index is biased by +1 so that
    // kInvalidHandle cannot collide with a real handle.
    constexpr Handle MakeHandle(u32 index, u32 generation) noexcept
    {
        return (static_cast<Handle>(generation) << 32) | static_cast<Handle>(index + 1u);
    }

    constexpr u32 HandleIndex(Handle handle) noexcept
    {
        return static_cast<u32>(handle & 0xFFFFFFFFull) - 1u;
    }

    constexpr u32 HandleGeneration(Handle handle) noexcept
    {
        return static_cast<u32>(handle >> 32);
    }

    constexpr bool IsHandleValid(Handle handle) noexcept
    {
        return handle != kInvalidHandle;
    }

    template <typename T>
    class HandleArray
    {
    public:
        // Payloads are stored in raw arena memory, so no constructor is ever run
        // on them: T must be trivially copyable (and trivially destructible).
        static_assert(std::is_trivially_copyable_v<T>,
                      "HandleArray stores payloads in raw arena memory; T must be trivially copyable");

        HandleArray() noexcept = default;

        // Memory is arena-owned: the destructor has nothing to release.
        ~HandleArray() noexcept = default;

        HandleArray(const HandleArray&) = delete;
        HandleArray& operator=(const HandleArray&) = delete;

        // Capacity is fixed up front (arena allocation cannot be shrunk/reused);
        // returns false when the arena cannot serve the three backing arrays.
        bool Initialize(ArenaAllocator* arena, u32 capacity) noexcept
        {
            m_Arena = arena;
            m_Capacity = 0;
            m_Count = 0;
            m_HighWater = 0;
            m_FreeHead = kInvalidSlot;
            m_Slots = nullptr;
            m_Dense = nullptr;
            m_DenseHandles = nullptr;

            if ((arena == nullptr) || (capacity == 0)) return false;

            m_Slots = arena->AllocateArray<Slot>(capacity);
            m_Dense = arena->AllocateArray<T>(capacity);
            m_DenseHandles = arena->AllocateArray<Handle>(capacity);
            if ((m_Slots == nullptr) || (m_Dense == nullptr) || (m_DenseHandles == nullptr))
            {
                // Leave the arena state to its owner; just stay uninitialised.
                m_Slots = nullptr;
                m_Dense = nullptr;
                m_DenseHandles = nullptr;
                return false;
            }

            for (u32 i = 0; i < capacity; ++i)
            {
                m_Slots[i].Generation = 0;          // 0 is reserved: Add() starts at 1
                m_Slots[i].DenseIndex = kInvalidSlot;
            }

            m_Capacity = capacity;
            return true;
        }

        // Invalidates every outstanding handle (generations are reset to 0).
        void Reset() noexcept
        {
            if (m_Slots != nullptr)
            {
                for (u32 i = 0; i < m_Capacity; ++i)
                {
                    m_Slots[i].Generation = 0;
                    m_Slots[i].DenseIndex = kInvalidSlot;
                }
            }
            m_Count = 0;
            m_HighWater = 0;
            m_FreeHead = kInvalidSlot;
        }

        // Returns the new handle, or kInvalidHandle when the pool is full.
        Handle Add(const T& value) noexcept
        {
            if ((m_Slots == nullptr) || (m_Count >= m_Capacity)) return kInvalidHandle;

            u32 slot;
            if (m_FreeHead != kInvalidSlot)
            {
                // Recycle a freed slot; Remove() has already bumped its generation.
                slot = m_FreeHead;
                m_FreeHead = m_Slots[slot].DenseIndex;
            }
            else
            {
                if (m_HighWater >= m_Capacity) return kInvalidHandle;
                slot = m_HighWater;
                ++m_HighWater;
                m_Slots[slot].Generation = 1;       // first generation for a virgin slot
            }

            const u32 denseIndex = m_Count;
            m_Dense[denseIndex] = value;

            const Handle handle = MakeHandle(slot, m_Slots[slot].Generation);
            m_DenseHandles[denseIndex] = handle;
            m_Slots[slot].DenseIndex = denseIndex;
            ++m_Count;
            return handle;
        }

        // Swap-removes the object so dense storage stays packed; the slot goes on
        // the free list with a bumped generation. Returns false for stale handles.
        bool Remove(Handle handle) noexcept
        {
            const u32 slot = SlotOf(handle);
            if (slot == kInvalidSlot) return false;

            const u32 denseIndex = m_Slots[slot].DenseIndex;
            const u32 last = m_Count - 1u;
            if (denseIndex != last)
            {
                m_Dense[denseIndex] = m_Dense[last];
                const Handle moved = m_DenseHandles[last];
                m_DenseHandles[denseIndex] = moved;
                m_Slots[HandleIndex(moved)].DenseIndex = denseIndex;
            }
            --m_Count;

            u32 generation = m_Slots[slot].Generation + 1u;
            if (generation == 0) generation = 1;    // generation 0 is reserved
            m_Slots[slot].Generation = generation;

            m_Slots[slot].DenseIndex = m_FreeHead;  // slot is free: reuse the field as next
            m_FreeHead = slot;
            return true;
        }

        T* Get(Handle handle) noexcept
        {
            const u32 slot = SlotOf(handle);
            if (slot == kInvalidSlot) return nullptr;
            return &m_Dense[m_Slots[slot].DenseIndex];
        }

        const T* Get(Handle handle) const noexcept
        {
            const u32 slot = SlotOf(handle);
            if (slot == kInvalidSlot) return nullptr;
            return &m_Dense[m_Slots[slot].DenseIndex];
        }

        bool Contains(Handle handle) const noexcept
        {
            return SlotOf(handle) != kInvalidSlot;
        }

        // ---- Dense access: [Data(), Data() + Count()) holds every live object ----
        T* Data() noexcept { return m_Dense; }
        const T* Data() const noexcept { return m_Dense; }

        // Handle of the dense element at `denseIndex` (dense -> handle mapping).
        Handle HandleAt(u32 denseIndex) const noexcept
        {
            return (denseIndex < m_Count) ? m_DenseHandles[denseIndex] : kInvalidHandle;
        }

        u32  Count() const noexcept { return m_Count; }
        u32  Capacity() const noexcept { return m_Capacity; }
        bool IsInitialized() const noexcept { return m_Slots != nullptr; }

        // Arena that owns the backing arrays (nullptr until Initialize()).
        ArenaAllocator* Arena() const noexcept { return m_Arena; }

    private:
        struct Slot
        {
            u32 Generation;
            u32 DenseIndex;
        };

        // Validates the handle: index in range, slot already used, generation
        // matches. Any stale handle (removed or never issued) fails one of them.
        u32 SlotOf(Handle handle) const noexcept
        {
            if ((handle == kInvalidHandle) || (m_Slots == nullptr)) return kInvalidSlot;

            const u32 slot = HandleIndex(handle);
            if (slot >= m_HighWater) return kInvalidSlot;
            if (m_Slots[slot].Generation != HandleGeneration(handle)) return kInvalidSlot;
            return slot;
        }

        ArenaAllocator* m_Arena = nullptr;      // owns the memory (never freed here)
        Slot*   m_Slots = nullptr;              // [m_Capacity]
        T*      m_Dense = nullptr;              // [m_Capacity], packed to [0, m_Count)
        Handle* m_DenseHandles = nullptr;       // [m_Capacity], dense -> handle
        u32     m_Capacity = 0;
        u32     m_Count = 0;                    // live objects == dense length
        u32     m_HighWater = 0;                // slots handed out at least once
        u32     m_FreeHead = kInvalidSlot;      // head of the recycled-slot list
    };
}
