#pragma once

#include <cstdint>
#include <cstddef>

//
// ArenaAllocator.h - monotonic (bump-pointer) linear allocator.
//
// The engine forbids runtime new/delete and heavy STL containers, so every
// container in 01_Core takes its memory from an arena. The arena itself never
// allocates: it is handed a buffer owned by the caller (a static block, a frame
// scratch pool, or a VirtualAlloc reservation made by the Memory module) and
// hands out aligned slices of it with a single pointer increment.
//
// Properties:
//   * O(1) allocation, no free list, no fragmentation bookkeeping;
//   * no individual deallocation - Reset()/Restore() reclaim in bulk;
//   * alignment must be a power of two;
//   * the arena does not own the buffer: it never calls new/delete and never
//     touches memory outside [base, base + capacity).
//
// Typical use:
//     alignas(64) static u8 g_Buffer[256 * 1024];
//     ArenaAllocator arena(g_Buffer, sizeof(g_Buffer));
//     HandleArray<Foo> pool;
//     pool.Initialize(&arena, 1024);
//     ...
//     arena.Reset();               // everything at once
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration, see Math.h/Atomics.h,
    // so this header is self-contained and free of module cross-dependencies).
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

    class ArenaAllocator
    {
    public:
        // 16 bytes keeps every scalar / SIMD-4 type aligned by default.
        static constexpr usize kDefaultAlignment = 16;

        ArenaAllocator() noexcept = default;

        ArenaAllocator(void* buffer, usize sizeBytes) noexcept
        {
            Initialize(buffer, sizeBytes);
        }

        ArenaAllocator(const ArenaAllocator&) = delete;
        ArenaAllocator& operator=(const ArenaAllocator&) = delete;

        // The buffer must outlive the arena; the arena never frees it.
        bool Initialize(void* buffer, usize sizeBytes) noexcept
        {
            m_Base = static_cast<u8*>(buffer);
            m_Capacity = (buffer != nullptr) ? sizeBytes : 0;
            m_Offset = 0;
            return (m_Base != nullptr) && (m_Capacity > 0);
        }

        // Returns nullptr when the arena is exhausted or the request overflows.
        // `alignment` must be a power of two (0 selects the default).
        void* Allocate(usize sizeBytes, usize alignment = kDefaultAlignment) noexcept
        {
            if ((m_Base == nullptr) || (sizeBytes == 0)) return nullptr;

            const usize align = (alignment == 0) ? usize(1) : alignment;
            const uptr base = reinterpret_cast<uptr>(m_Base);
            const uptr cursor = base + static_cast<uptr>(m_Offset);

            const uptr aligned = AlignUp(cursor, static_cast<uptr>(align));
            if (aligned < cursor) return nullptr;                       // address wrap

            const uptr end = aligned + static_cast<uptr>(sizeBytes);
            if (end < aligned) return nullptr;                          // size wrap
            if ((end - base) > static_cast<uptr>(m_Capacity)) return nullptr;   // exhausted

            m_Offset = static_cast<usize>(end - base);
            return reinterpret_cast<void*>(aligned);
        }

        // Allocates a raw, uninitialised array of T (constructors are NOT run).
        template <typename T>
        T* AllocateArray(usize count) noexcept
        {
            if (count == 0) return nullptr;
            if (count > ((~static_cast<usize>(0)) / sizeof(T))) return nullptr;   // count * sizeof(T) overflow
            void* memory = Allocate(count * sizeof(T), alignof(T));
            return static_cast<T*>(memory);
        }

        // Bulk reclaim: every allocation becomes invalid.
        void Reset() noexcept { m_Offset = 0; }

        // Scoped reclaim: Mark() the cursor, then Restore() it later.
        usize Mark() const noexcept { return m_Offset; }
        void  Restore(usize mark) noexcept { m_Offset = (mark <= m_Offset) ? mark : m_Offset; }

        usize Used() const noexcept { return m_Offset; }
        usize Capacity() const noexcept { return m_Capacity; }
        usize Remaining() const noexcept { return m_Capacity - m_Offset; }
        bool  IsInitialized() const noexcept { return m_Base != nullptr; }

        // True when `pointer` was handed out by this arena.
        bool Owns(const void* pointer) const noexcept
        {
            if ((m_Base == nullptr) || (pointer == nullptr)) return false;
            const uptr base = reinterpret_cast<uptr>(m_Base);
            const uptr p = reinterpret_cast<uptr>(pointer);
            return (p >= base) && (p < (base + static_cast<uptr>(m_Capacity)));
        }

    private:
        using uptr = std::uintptr_t;

        // Power-of-two alignment only.
        static constexpr uptr AlignUp(uptr value, uptr alignment) noexcept
        {
            return (value + (alignment - uptr(1))) & ~(alignment - uptr(1));
        }

        u8*   m_Base = nullptr;
        usize m_Capacity = 0;
        usize m_Offset = 0;
    };
}
