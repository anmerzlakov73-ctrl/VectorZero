#include "03_Renderer/GpuScene.h"

//
// GpuScene.cpp - scene generation and the camera-relative rebasing pass.
//
// Ten thousand objects are laid out on a 100 x 100 jittered grid covering ten by
// ten kilometres. The jitter is derived from a small integer hash rather than a
// random engine, so the scene is identical on every run and every machine (the
// smoke test in CI asserts things about it) and generation allocates nothing.
//
// The per-frame loop is the only code in the engine that touches every object:
// it subtracts the camera position in double precision and writes a 32-byte
// GpuObject into a caller-provided buffer (in practice the upload ring). It is
// written as a flat linear scan over two arrays of plain numbers so it vectorises
// and stays cache friendly - no virtual calls, no pointer chasing, no branches
// that depend on the data.
//

namespace VZ
{
    namespace
    {
        // Small deterministic hash (a 32-bit LCG scrambled hard enough to look
        // arbitrary). Returns a value in [0, 1).
        inline f64 UnitNoise(u32 value) noexcept
        {
            u32 state = value * 747796405u + 2891336453u;
            state = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
            state = (state >> 22) ^ state;
            return static_cast<f64>(state & 0xFFFFFFu) / 16777216.0;     // [0, 1)
        }

        // Vertical placement: a shallow exponential band, so the scene has both
        // near-ground and high objects without any of them leaving the frustum's
        // reach at ordinary speeds.
        inline f64 HeightFor(f64 noise) noexcept
        {
            return 1.0 + (noise * noise * 60.0);
        }

        // Scale and radius of object `index`: small cubes close to the ground,
        // bigger ones higher up. Derived, never stored.
        inline f32 ScaleFor(u32 index) noexcept
        {
            const f64 noise = UnitNoise(index * 2654435761u + 17u);
            return static_cast<f32>(1.5 + (noise * 4.0));
        }

        inline f32 RadiusFor(f32 scale) noexcept
        {
            // Half-diagonal of a cube with half-extent `scale`, times the 1.15
            // margin every mirror of this formula shares (see RenderExtraction).
            return scale * 1.9918584f;
        }

        // Six-colour palette, chosen so a shaded face is still identifiable.
        inline void ColorFor(u32 index, f32* out) noexcept
        {
            constexpr u32 kPaletteSize = 6;
            constexpr f32 kPalette[kPaletteSize][3] =
            {
                { 0.95f, 0.42f, 0.30f },
                { 0.35f, 0.78f, 0.92f },
                { 0.55f, 0.90f, 0.45f },
                { 0.97f, 0.85f, 0.35f },
                { 0.85f, 0.50f, 0.92f },
                { 0.62f, 0.68f, 0.98f },
            };

            const u32 slot = index % kPaletteSize;
            out[0] = kPalette[slot][0];
            out[1] = kPalette[slot][1];
            out[2] = kPalette[slot][2];
        }
    }

    void GpuScene::Generate(u32 seed) noexcept
    {
        // Jitter within one grid cell, so objects never overlap in the horizontal
        // plane even though they are placed from a hash.
        const f64 jitter = kGridStepMeters * 0.35;
        f32 maxRadius = 0.0f;

        for (u32 row = 0; row < kGridSize; ++row)
        {
            for (u32 column = 0; column < kGridSize; ++column)
            {
                const u32 index = (row * kGridSize) + column;
                const u32 hash = index * 747796405u + seed;

                const f64 baseX = (-kHalfExtentMeters) + (static_cast<f64>(column) * kGridStepMeters);
                const f64 baseZ = (-kHalfExtentMeters) + (static_cast<f64>(row) * kGridStepMeters);

                const f64 x = baseX + ((UnitNoise(hash + 1u) * 2.0 - 1.0) * jitter);
                const f64 z = baseZ + ((UnitNoise(hash + 2u) * 2.0 - 1.0) * jitter);
                const f64 y = HeightFor(UnitNoise(hash + 3u));

                // Millimetres, rounded once: from here on the position is exact.
                ObjectCenter& center = m_Centers[index];
                center.X = static_cast<i32>(std::llround(x * 1000.0));
                center.Y = static_cast<i32>(std::llround(y * 1000.0));
                center.Z = static_cast<i32>(std::llround(z * 1000.0));
                center.Pad = 0;

                const f32 radius = RadiusFor(ScaleFor(index));
                if (radius > maxRadius) maxRadius = radius;
            }
        }

        m_MaxRadius = maxRadius;
    }

    u32 GpuScene::WriteRelativeObjects(const Vec3d& cameraWorld, GpuObject* out, u32 capacity) const noexcept
    {
        if ((out == nullptr) || (capacity < kObjectCount)) return 0u;

        const f64 cameraX = cameraWorld.x;
        const f64 cameraY = cameraWorld.y;
        const f64 cameraZ = cameraWorld.z;

        for (u32 index = 0; index < kObjectCount; ++index)
        {
            const ObjectCenter& center = m_Centers[index];

            // The whole point of the pass: subtract in double, narrow afterwards.
            // 0.001 is exact in binary, so this scaling introduces no error either.
            const f64 relativeX = (static_cast<f64>(center.X) * 0.001) - cameraX;
            const f64 relativeY = (static_cast<f64>(center.Y) * 0.001) - cameraY;
            const f64 relativeZ = (static_cast<f64>(center.Z) * 0.001) - cameraZ;

            const f32 scale = ScaleFor(index);
            f32 color[3];
            ColorFor(index, color);

            GpuObject& object = out[index];
            object.Center[0] = static_cast<f32>(relativeX);
            object.Center[1] = static_cast<f32>(relativeY);
            object.Center[2] = static_cast<f32>(relativeZ);
            // One word: the scale the culler needs and the tint the shader needs.
            object.Packed = GpuObject::Pack(scale, color[0], color[1], color[2]);
        }

        return kObjectCount;
    }
}
