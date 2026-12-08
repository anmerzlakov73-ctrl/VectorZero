#pragma once

#include "01_Core/Memory/ArenaAllocator.h"
#include <cstdint>
#include <cstddef>
#include <type_traits>

//
// FlatHashMap.h - open-addressing hash table with linear probing, backed by an
// ArenaAllocator. No STL, no exceptions, no new/delete.
//
// Design notes:
//   * A single flat array of slots; each slot carries an explicit 3-state tag
//     (kEmpty / kUsed / kTombstone), so lookups stop at the first kEmpty slot
//     while tombstones keep probe sequences intact after a Remove().
//   * Capacity is always a power of two: `hash & (capacity - 1)` replaces the
//     modulo, and growth doubles the table.
//   * The table grows (and reclaims tombstone-only space) at 3/4 occupancy.
//     Rehashing allocates a fresh block from the arena and abandons the old one
//     - arena memory is reclaimed in bulk by ArenaAllocator::Reset(), which is
//     the intended trade-off for a zero-fragmentation allocator. Size the arena
//     with growth in mind, or pass the expected capacity to Initialize().
//   * K and V must be trivially copyable: slots live in raw arena memory, so no
//     constructor/destructor is ever run. K must also provide operator==.
//   * Unsuitable for keys whose object representation is unstable (padding,
//     non-trivially-copyable members) with the default Fnv1aHash.
//
// Usage:
//     FlatHashMap<u32, Foo> map;
//     map.Initialize(&arena, 256);
//     map.Insert(key, foo);
//     if (Foo* p = map.Find(key)) { ... }
//     map.Remove(key);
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

    // Final avalanche step: FNV-1a alone leaves the low bits weakly mixed, and
    // we index the table with exactly those low bits.
    inline u32 HashMix32(u32 h) noexcept
    {
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        return h;
    }

    // Byte-wise FNV-1a over the key's object representation, then a final mix.
    // Works for every trivially copyable key (integers, floats, small PODs).
    template <typename K>
    struct Fnv1aHash
    {
        static_assert(std::is_trivially_copyable_v<K>,
                      "Fnv1aHash hashes the raw bytes of the key; K must be trivially copyable");

        u32 operator()(const K& key) const noexcept
        {
            const u8* bytes = reinterpret_cast<const u8*>(&key);
            u32 h = 2166136261u;                    // FNV offset basis (32-bit)
            for (usize i = 0; i < sizeof(K); ++i)
            {
                h ^= static_cast<u32>(bytes[i]);
                h *= 16777619u;                     // FNV prime (32-bit)
            }
            return HashMix32(h);
        }
    };

    template <typename K, typename V, typename Hasher = Fnv1aHash<K>>
    class FlatHashMap
    {
    public:
        static constexpr u32 kMinCapacity = 16;     // must stay a power of two
        static constexpr u32 kLoadNumerator = 3;    // grow above 3/4 occupancy
        static constexpr u32 kLoadDenominator = 4;

        static_assert(std::is_trivially_copyable_v<K>,
                      "FlatHashMap stores keys in raw arena memory; K must be trivially copyable");
        static_assert(std::is_trivially_copyable_v<V>,
                      "FlatHashMap stores values in raw arena memory; V must be trivially copyable");

        FlatHashMap() noexcept = default;
        ~FlatHashMap() noexcept = default;          // arena-owned memory: nothing to free

        FlatHashMap(const FlatHashMap&) = delete;
        FlatHashMap& operator=(const FlatHashMap&) = delete;

        // `initialCapacity` is rounded up to a power of two (min kMinCapacity).
        bool Initialize(ArenaAllocator* arena, u32 initialCapacity = kMinCapacity) noexcept
        {
            m_Arena = arena;
            m_Slots = nullptr;
            m_Capacity = 0;
            m_Count = 0;
            m_Tombstones = 0;

            if (arena == nullptr) return false;

            const u32 capacity = CapacityFor(initialCapacity);
            if (capacity == 0) return false;
            return AllocateTable(capacity);
        }

        // Inserts a new entry or overwrites the value of an existing one.
        // Returns false only when the arena cannot serve a required rehash.
        bool Insert(const K& key, const V& value) noexcept
        {
            if ((m_Arena == nullptr) || (m_Slots == nullptr)) return false;

            if (((m_Count + 1u) * kLoadDenominator) > (m_Capacity * kLoadNumerator))
            {
                // Live entries alone would exceed the load factor: rebuild larger.
                if (m_Capacity > (0xFFFFFFFFu / 2u)) return false;      // capacity overflow
                if (!Rehash(m_Capacity * 2u)) return false;
            }
            else if (((m_Count + m_Tombstones + 1u) * kLoadDenominator) > (m_Capacity * kLoadNumerator))
            {
                // Only tombstones are in the way: rebuild at the same size.
                if (!Rehash(m_Capacity)) return false;
            }

            const u32 mask = m_Capacity - 1u;
            u32 index = m_Hasher(key) & mask;
            u32 insertAt = kInvalidIndex;           // first tombstone seen while probing

            for (u32 probe = 0; probe < m_Capacity; ++probe)
            {
                Slot& probed = m_Slots[index];
                if (probed.State == kUsed)
                {
                    if (probed.Key == key)
                    {
                        probed.Value = value;       // overwrite in place
                        return true;
                    }
                }
                else if (probed.State == kTombstone)
                {
                    if (insertAt == kInvalidIndex) insertAt = index;
                }
                else                                    // kEmpty terminates the probe chain
                {
                    if (insertAt == kInvalidIndex) insertAt = index;
                    break;
                }
                index = (index + 1u) & mask;
            }

            if (insertAt == kInvalidIndex) return false;        // table full: cannot happen below 3/4

            Slot& slot = m_Slots[insertAt];
            if (slot.State == kTombstone)
            {
                if (m_Tombstones > 0) --m_Tombstones;
            }

            slot.Key = key;
            slot.Value = value;
            slot.State = kUsed;
            ++m_Count;
            return true;
        }

        V* Find(const K& key) noexcept
        {
            const u32 index = FindIndex(key);
            return (index == kInvalidIndex) ? nullptr : &m_Slots[index].Value;
        }

        const V* Find(const K& key) const noexcept
        {
            const u32 index = FindIndex(key);
            return (index == kInvalidIndex) ? nullptr : &m_Slots[index].Value;
        }

        bool Contains(const K& key) const noexcept
        {
            return FindIndex(key) != kInvalidIndex;
        }

        // Leaves a tombstone so probe chains stay valid. Returns false if absent.
        bool Remove(const K& key) noexcept
        {
            const u32 index = FindIndex(key);
            if (index == kInvalidIndex) return false;

            m_Slots[index].State = kTombstone;
            --m_Count;
            ++m_Tombstones;
            return true;
        }

        // Drops every entry but keeps the arena block (no reallocation).
        void Clear() noexcept
        {
            if (m_Slots == nullptr) return;
            for (u32 i = 0; i < m_Capacity; ++i) m_Slots[i].State = kEmpty;
            m_Count = 0;
            m_Tombstones = 0;
        }

        u32 Count() const noexcept { return m_Count; }
        u32 Capacity() const noexcept { return m_Capacity; }
        u32 Tombstones() const noexcept { return m_Tombstones; }
        bool IsInitialized() const noexcept { return m_Slots != nullptr; }

        f32 LoadFactor() const noexcept
        {
            if (m_Capacity == 0) return 0.0f;
            return static_cast<f32>(m_Count) / static_cast<f32>(m_Capacity);
        }

        // Visits every live entry: fn(const K& key, V& value)
        template <typename Fn>
        void ForEach(Fn fn) noexcept
        {
            if (m_Slots == nullptr) return;
            for (u32 i = 0; i < m_Capacity; ++i)
            {
                Slot& slot = m_Slots[i];
                if (slot.State == kUsed) fn(slot.Key, slot.Value);
            }
        }

        // Visits every live entry: fn(const K& key, const V& value)
        template <typename Fn>
        void ForEach(Fn fn) const noexcept
        {
            if (m_Slots == nullptr) return;
            for (u32 i = 0; i < m_Capacity; ++i)
            {
                const Slot& slot = m_Slots[i];
                if (slot.State == kUsed) fn(slot.Key, slot.Value);
            }
        }

    private:
        static constexpr u32 kEmpty = 0;
        static constexpr u32 kUsed = 1;
        static constexpr u32 kTombstone = 2;
        static constexpr u32 kInvalidIndex = 0xFFFFFFFFu;

        struct Slot
        {
            K    Key;
            V    Value;
            u32  State;
        };

        // Rounds up to a power of two; 0 on overflow.
        static constexpr u32 CapacityFor(u32 requested) noexcept
        {
            u32 capacity = kMinCapacity;
            while (capacity < requested)
            {
                if (capacity > (0xFFFFFFFFu / 2u)) return 0;
                capacity *= 2u;
            }
            return capacity;
        }

        bool AllocateTable(u32 capacity) noexcept
        {
            Slot* slots = m_Arena->AllocateArray<Slot>(capacity);
            if (slots == nullptr) return false;

            for (u32 i = 0; i < capacity; ++i) slots[i].State = kEmpty;

            m_Slots = slots;
            m_Capacity = capacity;
            return true;
        }

        // Collects live entries into a freshly allocated table.
        bool Rehash(u32 newCapacity) noexcept
        {
            if (newCapacity < kMinCapacity) newCapacity = kMinCapacity;

            Slot* oldSlots = m_Slots;
            const u32 oldCapacity = m_Capacity;

            if (!AllocateTable(newCapacity)) return false;   // old table stays intact

            m_Count = 0;
            m_Tombstones = 0;

            for (u32 i = 0; i < oldCapacity; ++i)
            {
                const Slot& slot = oldSlots[i];
                if (slot.State != kUsed) continue;
                if (!Insert(slot.Key, slot.Value)) return false;
            }
            return true;
        }

        u32 FindIndex(const K& key) const noexcept
        {
            if ((m_Slots == nullptr) || (m_Capacity == 0)) return kInvalidIndex;

            const u32 mask = m_Capacity - 1u;
            u32 index = m_Hasher(key) & mask;
            for (u32 probe = 0; probe < m_Capacity; ++probe)
            {
                const Slot& slot = m_Slots[index];
                if (slot.State == kEmpty) return kInvalidIndex;
                if ((slot.State == kUsed) && (slot.Key == key)) return index;
                index = (index + 1u) & mask;
            }
            return kInvalidIndex;
        }

        ArenaAllocator* m_Arena = nullptr;
        Slot*   m_Slots = nullptr;
        u32     m_Capacity = 0;
        u32     m_Count = 0;            // live entries
        u32     m_Tombstones = 0;       // removed entries still occupying slots
        Hasher  m_Hasher{};
    };
}
