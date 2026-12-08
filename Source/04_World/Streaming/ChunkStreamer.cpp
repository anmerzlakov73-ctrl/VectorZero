#include "04_World/Streaming/ChunkStreamer.h"

#include <cmath>

//
// ChunkStreamer.cpp - procedural, deterministic, allocation-free chunk streaming.
//
// Determinism is the whole contract, so every random-looking number in this file
// comes from one place: Mix64() applied to a value derived from (world seed,
// chunkX, chunkZ, entity index). No rand(), no global state, no per-frame seed, no
// order dependence. Two runs - or two visits to the same chunk - therefore produce
// bit-identical entities, which is what lets the streaming test compare checksums
// instead of eyeballing a screenshot.
//

namespace VZ
{
    namespace
    {
        // Golden-ratio increment, the splitmix64 constant.
        constexpr u64 kGolden = 0x9E3779B97F4A7C15ull;

        // splitmix64 finalizer: a bijection, so distinct inputs never collide and
        // neighbouring chunk coordinates produce completely unrelated worlds.
        inline u64 Mix64(u64 value) noexcept
        {
            value += kGolden;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
            return value ^ (value >> 31);
        }

        inline u64 Hash2D(i64 x, i64 z, u64 seed) noexcept
        {
            return Mix64(seed ^ (static_cast<u64>(x) * 0xD6E8FEB86659FD93ull) ^
                                (static_cast<u64>(z) * 0xA0761D6478BD642Full));
        }

        // Uniform in [0, 1) from the top 53 bits: every value is exactly
        // representable as a double, so the noise has no lattice bias.
        inline f64 Unit(u64 bits) noexcept
        {
            return static_cast<f64>(bits >> 11) * (1.0 / 9007199254740992.0);
        }

        inline f64 SmoothStep(f64 t) noexcept
        {
            return t * t * (3.0 - (2.0 * t));
        }

        // Value noise on a hashed lattice, interpolated with a smoothstep so the
        // terrain has no visible grid creases.
        inline f64 Octave(f64 x, f64 z, f64 wavelength, f64 amplitude, u64 seed) noexcept
        {
            const f64 scaledX = x / wavelength;
            const f64 scaledZ = z / wavelength;

            const f64 floorX = std::floor(scaledX);
            const f64 floorZ = std::floor(scaledZ);
            const i64 cellX = static_cast<i64>(floorX);
            const i64 cellZ = static_cast<i64>(floorZ);

            const f64 tx = SmoothStep(scaledX - floorX);
            const f64 tz = SmoothStep(scaledZ - floorZ);

            const f64 v00 = Unit(Hash2D(cellX, cellZ, seed));
            const f64 v10 = Unit(Hash2D(cellX + 1, cellZ, seed));
            const f64 v01 = Unit(Hash2D(cellX, cellZ + 1, seed));
            const f64 v11 = Unit(Hash2D(cellX + 1, cellZ + 1, seed));

            const f64 near = v00 + ((v10 - v00) * tx);
            const f64 far = v01 + ((v11 - v01) * tx);
            return (near + ((far - near) * tz)) * amplitude;
        }

        // ---- palette ---------------------------------------------------------
        // A handful of flat colours, chosen so the three entity kinds are readable
        // at a glance from the air: warm stone for settlements, cold steel for the
        // towers that stick out of the haze, green for the low relief markers.
        constexpr u32 kColorWall = 0x8E7F6Cu;
        constexpr u32 kColorTower = 0x9FB8C8u;
        constexpr u32 kColorMarker = 0x6FA05Au;
        constexpr u32 kBuildingPalette[] = { 0xC8B48Au, 0xB89C74u, 0xD2C39Eu, 0xA98F6Bu, 0xC0A87Fu };
        constexpr u32 kBuildingColorCount = static_cast<u32>(sizeof(kBuildingPalette) / sizeof(kBuildingPalette[0]));

        // 3x3 settlement lattice inside a chunk: buildings land in clusters instead
        // of being scattered by pure noise, which is what makes a chunk read as a
        // place rather than as static.
        constexpr f64 kClusterCellMeters = ChunkStreamer::kChunkSizeMeters / 3.0;
        constexpr f64 kClusterSpreadMeters = 26.0;
    }

    bool ChunkStreamer::Initialize(WorldStorage* world, u64 worldSeed) noexcept
    {
        m_World = world;
        m_WorldSeed = worldSeed;
        m_CenterX = 0;
        m_CenterZ = 0;
        m_HasStreamed = false;
        m_ActiveChunks = 0;
        m_EntitiesInChunks = 0;
        m_ChunksLoaded = 0;
        m_ChunksUnloaded = 0;
        m_DroppedEntities = 0;
        m_LastStreamMs = 0.0;

        for (u32 slotIndex = 0; slotIndex < kChunkSlots; ++slotIndex)
        {
            m_Slots[slotIndex] = Slot{};
        }

        return (world != nullptr) && world->IsConsistent();
    }

    i32 ChunkStreamer::ChunkIndexOf(f64 meters) noexcept
    {
        // Floor, not truncation: chunk -1 must own [-256, 0) or the grid has a seam
        // at the origin where two neighbouring cameras land in the same chunk.
        const f64 scaled = std::floor(meters / kChunkSizeMeters);

        // Two million chunks is 500 000 km; anything beyond that is a bug in the
        // camera, and saturating keeps the i32 conversion from wrapping around and
        // teleporting the streaming square.
        constexpr f64 kLimit = 2000000.0;
        if (scaled >= kLimit) return static_cast<i32>(kLimit);
        if (scaled <= -kLimit) return -static_cast<i32>(kLimit);
        return static_cast<i32>(scaled);
    }

    Vec3d ChunkStreamer::ChunkOrigin(i32 chunkX, i32 chunkZ) noexcept
    {
        return Vec3d(static_cast<f64>(chunkX) * kChunkSizeMeters, 0.0,
                     static_cast<f64>(chunkZ) * kChunkSizeMeters);
    }

    f64 ChunkStreamer::TerrainHeight(f64 x, f64 z) noexcept
    {
        // Two octaves: 1 km hills at 18 m, 256 m detail at 5 m. The camera flies at
        // 45 m, so the ground stays below the eye and the first frame is a landscape
        // rather than a wall of geometry.
        constexpr u64 kTerrainSeed = 0x51ED270B2C4F5AA1ull;
        return Octave(x, z, 1024.0, 18.0, kTerrainSeed) +
               Octave(x + 517.0, z - 211.0, 256.0, 5.0, kTerrainSeed ^ kGolden);
    }

    u64 ChunkStreamer::ChunkSeed(i32 chunkX, i32 chunkZ) const noexcept
    {
        return Mix64(m_WorldSeed ^ (static_cast<u64>(static_cast<u32>(chunkX)) << 32) ^
                     static_cast<u64>(static_cast<u32>(chunkZ)) ^ kGolden);
    }

    u32 ChunkStreamer::FindActiveSlot(i32 chunkX, i32 chunkZ) const noexcept
    {
        for (u32 slotIndex = 0; slotIndex < kChunkSlots; ++slotIndex)
        {
            const Slot& slot = m_Slots[slotIndex];
            if ((slot.Active != 0u) && (slot.X == chunkX) && (slot.Z == chunkZ)) return slotIndex;
        }
        return kInvalidSlot;
    }

    u32 ChunkStreamer::AcquireFreeSlot() noexcept
    {
        for (u32 slotIndex = 0; slotIndex < kChunkSlots; ++slotIndex)
        {
            if (m_Slots[slotIndex].Active == 0u) return slotIndex;
        }
        return kInvalidSlot;
    }

    u32 ChunkStreamer::LoadChunk(u32 slotIndex, i32 chunkX, i32 chunkZ) noexcept
    {
        Slot& slot = m_Slots[slotIndex];
        slot.X = chunkX;
        slot.Z = chunkZ;
        slot.EntityCount = 0;
        slot.Active = 1;
        ++slot.Generation;

        const u64 chunkSeed = ChunkSeed(chunkX, chunkZ);
        const u64 countRoll = Mix64(chunkSeed ^ 0xC0FFEEull);
        const u32 count = kMinEntitiesPerChunk + static_cast<u32>(
            countRoll % static_cast<u64>(kMaxEntitiesPerChunk - kMinEntitiesPerChunk + 1u));

        const f64 originX = static_cast<f64>(chunkX) * kChunkSizeMeters;
        const f64 originZ = static_cast<f64>(chunkZ) * kChunkSizeMeters;

        EntityHandle* const handles = m_ChunkHandles[slotIndex];
        u32 written = 0;

        for (u32 index = 0; index < count; ++index)
        {
            // Three independent draws per entity, all derived from the chunk seed
            // and the entity index - never from the previous entity's state.
            const u64 h0 = Mix64(chunkSeed + (static_cast<u64>(index) * kGolden));
            const u64 h1 = Mix64(h0 ^ 0xA5A5A5A5A5A5A5A5ull);
            const u64 h2 = Mix64(h1 + kGolden);

            const u32 roll = static_cast<u32>(h0 % 100u);

            f64 x = originX;
            f64 z = originZ;
            f32 scale = 1.0f;
            u32 color = kBuildingPalette[0];

            if (roll < 4u)
            {
                // Wall segment: a slab wide enough that a row of them closes a chunk
                // edge. Occlusion culling needs something to hide behind, and a
                // scattered field of 10 m buildings never hides anything from a
                // camera above them; these do, and the settlements behind them are
                // what the phase-1/phase-2 split is measured on.
                //
                // 44-64 m tall keeps the wall *below* the demo camera (110 m): a
                // camera that flies inside a slab sees one flat face and the frame
                // stops being a landscape - which is exactly what the smoke image
                // check reported before the height was capped.
                //
                // Eight slots per row with a 48-80 m half-extent overlap, so the row
                // reads as a wall and not as a row of separate blocks. Both the slot
                // and the row come straight from the hash: no state, no ordering.
                // Named wallSlot, not slot: this function already has a `Slot& slot`,
                // and shadowing it is a /W4 warning in a module that builds with /WX.
                const u32 wallSlot = static_cast<u32>((h1 >> 24) % 8u);
                const u32 wallRow = static_cast<u32>((h1 >> 16) % 2u);
                const f64 step = kChunkSizeMeters / 8.0;

                x = originX + ((static_cast<f64>(wallSlot) + 0.5) * step);
                z = originZ + (kChunkSizeMeters * ((wallRow == 0u) ? 0.35 : 0.65));
                scale = 22.0f + static_cast<f32>(Unit(h2) * 10.0);          // 44-64 m wide
                color = kColorWall;
            }
            else if (roll < 10u)
            {
                // Tower: rare, tall, and deliberately not part of a settlement, so it
                // stands alone on the skyline of a chunk the player is flying towards.
                x = originX + (Unit(h1) * kChunkSizeMeters);
                z = originZ + (Unit(h2) * kChunkSizeMeters);
                scale = 9.0f + static_cast<f32>(Unit(h1 ^ h2) * 7.0);       // 18-32 m tall
                color = kColorTower;
            }
            else if (roll < 20u)
            {
                // Relief marker: low and bright, scattered freely. The terrain is
                // otherwise untextured, so these are what the eye reads the ground
                // slope by.
                x = originX + (Unit(h1) * kChunkSizeMeters);
                z = originZ + (Unit(h2) * kChunkSizeMeters);
                scale = 0.6f + static_cast<f32>(Unit(h1 ^ h2) * 1.2);
                color = kColorMarker;
            }
            else
            {
                // Building: inside one of the nine settlement clusters.
                const u32 cluster = static_cast<u32>((h1 >> 8) % 9u);
                const f64 clusterX = originX + ((static_cast<f64>(cluster % 3u) + 0.5) * kClusterCellMeters);
                const f64 clusterZ = originZ + ((static_cast<f64>(cluster / 3u) + 0.5) * kClusterCellMeters);

                x = clusterX + ((Unit(h2) * 2.0 - 1.0) * kClusterSpreadMeters);
                z = clusterZ + ((Unit(h2 >> 32) * 2.0 - 1.0) * kClusterSpreadMeters);
                scale = 2.0f + static_cast<f32>(Unit(h1 ^ h2) * 3.5);       // 4-11 m tall
                color = kBuildingPalette[(h0 >> 40) % kBuildingColorCount];
            }

            // Cubes are centred on the entity, so a half-extent `scale` above the
            // terrain puts the bottom face exactly on the ground.
            const f64 y = TerrainHeight(x, z) + static_cast<f64>(scale);

            const EntityHandle entity = m_World->Add(x, y, z, scale, color, slotIndex);
            if (entity == kInvalidHandle)
            {
                // Impossible while kMaxEntitiesPerChunk <= WorldStorage::kMaxEntities,
                // but a silent truncation here would be a mystery later.
                ++m_DroppedEntities;
                break;
            }
            handles[written] = entity;
            ++written;
        }

        slot.EntityCount = written;
        m_EntitiesInChunks += written;
        ++m_ActiveChunks;
        ++m_ChunksLoaded;
        return written;
    }

    void ChunkStreamer::UnloadChunk(u32 slotIndex) noexcept
    {
        Slot& slot = m_Slots[slotIndex];
        if (slot.Active == 0u) return;

        // Exactly this chunk's entities, by handle: each Remove() is a swap-and-pop,
        // so the store stays packed and no scan of the whole world is needed.
        for (u32 index = 0; index < slot.EntityCount; ++index)
        {
            (void)m_World->Remove(m_ChunkHandles[slotIndex][index]);
        }

        m_EntitiesInChunks -= slot.EntityCount;
        slot.EntityCount = 0;
        slot.Active = 0;

        if (m_ActiveChunks > 0u) --m_ActiveChunks;
        ++m_ChunksUnloaded;
    }

    void ChunkStreamer::StreamToChunk(i32 chunkX, i32 chunkZ) noexcept
    {
        if (m_World == nullptr) return;

        Timer timer;
        timer.Start();

        // 1. Unload first, so the loads below always find a free slot even when the
        //    camera steps diagonally (7 out, 7 in).
        for (u32 slotIndex = 0; slotIndex < kChunkSlots; ++slotIndex)
        {
            const Slot& slot = m_Slots[slotIndex];
            if (slot.Active == 0u) continue;

            const i64 dx = static_cast<i64>(slot.X) - static_cast<i64>(chunkX);
            const i64 dz = static_cast<i64>(slot.Z) - static_cast<i64>(chunkZ);
            if ((dx > kChunkRadius) || (dx < -kChunkRadius) || (dz > kChunkRadius) || (dz < -kChunkRadius))
            {
                UnloadChunk(slotIndex);
            }
        }

        // 2. Generate the chunks that entered the square.
        for (i32 dz = -kChunkRadius; dz <= kChunkRadius; ++dz)
        {
            for (i32 dx = -kChunkRadius; dx <= kChunkRadius; ++dx)
            {
                const i32 x = chunkX + dx;
                const i32 z = chunkZ + dz;
                if (FindActiveSlot(x, z) != kInvalidSlot) continue;

                const u32 slotIndex = AcquireFreeSlot();
                if (slotIndex == kInvalidSlot) break;       // cannot happen: loaded <= 49
                (void)LoadChunk(slotIndex, x, z);
            }
        }

        m_CenterX = chunkX;
        m_CenterZ = chunkZ;
        m_HasStreamed = true;
        m_LastStreamMs = timer.ElapsedMilliseconds();
    }

    void ChunkStreamer::Update(const Vec3d& cameraWorld) noexcept
    {
        const i32 chunkX = ChunkIndexOf(cameraWorld.x);
        const i32 chunkZ = ChunkIndexOf(cameraWorld.z);

        // The steady state: no streaming work at all while the camera is inside one
        // chunk. This is why a 900 m/s flight across a plateau is free.
        if (m_HasStreamed && (chunkX == m_CenterX) && (chunkZ == m_CenterZ)) return;

        StreamToChunk(chunkX, chunkZ);
    }
}
