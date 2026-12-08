#pragma once

#include <cstdint>
#include "01_Core/Math/Math.h"
#include "01_Core/Math/Vector.h"

//
// WorldPos.h - 64-bit world coordinates for seamless open worlds.
//
// Positions are stored as signed 64-bit integers in fixed-point "world units"
// (Math::kWorldUnitsPerMeter units == 1 meter). This gives:
//   * Exact integer precision    -> no float drift across planetary distances.
//   * Vast range                 -> +/-9.2e18 units ~= +/-9.0e15 meters.
//   * Sub-millimeter resolution  -> 1/1024 m near the origin.
//
// Rendering uses Camera-Relative Rendering: instead of carrying an ever-growing
// float position, we keep the absolute 64-bit position and, per frame, rebase to
// the camera in 64-bit integer space before converting to a float offset. The
// relative offset stays small, so single-precision float keeps full precision
// near the viewer (see RelativeTo / RebaseSoA).
//

namespace VZ
{
    class WorldPos
    {
    public:
        i64 X = 0;   // world units (1/1024 m)
        i64 Y = 0;
        i64 Z = 0;

        WorldPos() noexcept = default;
        constexpr WorldPos(i64 x, i64 y, i64 z) noexcept : X(x), Y(y), Z(z) {}

        // ---- Construction from meters (double precision) ----
        static WorldPos FromMeters(f64 mx, f64 my, f64 mz) noexcept
        {
            return WorldPos(
                static_cast<i64>(std::llround(mx * static_cast<f64>(Math::kWorldUnitsPerMeter))),
                static_cast<i64>(std::llround(my * static_cast<f64>(Math::kWorldUnitsPerMeter))),
                static_cast<i64>(std::llround(mz * static_cast<f64>(Math::kWorldUnitsPerMeter))));
        }
        static WorldPos FromMeters(const Vec3& m) noexcept { return FromMeters(m.x, m.y, m.z); }

        // ---- Conversion to meters ----
        Vec3 ToMetersF() const noexcept
        {
            return Vec3(
                static_cast<f32>(X) / static_cast<f32>(Math::kWorldUnitsPerMeter),
                static_cast<f32>(Y) / static_cast<f32>(Math::kWorldUnitsPerMeter),
                static_cast<f32>(Z) / static_cast<f32>(Math::kWorldUnitsPerMeter));
        }
        Vec3d ToMetersD() const noexcept
        {
            return Vec3d(
                static_cast<f64>(X) / static_cast<f64>(Math::kWorldUnitsPerMeter),
                static_cast<f64>(Y) / static_cast<f64>(Math::kWorldUnitsPerMeter),
                static_cast<f64>(Z) / static_cast<f64>(Math::kWorldUnitsPerMeter));
        }

        // ---- Camera-relative rebasing (precision preserving) ----
        // Computes (this - origin) as a float vector in meters. The subtraction
        // happens in 64-bit integer space, so no precision is lost before the
        // final, small-magnitude float conversion.
        Vec3 RelativeTo(const WorldPos& origin) const noexcept
        {
            return Vec3(
                static_cast<f32>(X - origin.X) / static_cast<f32>(Math::kWorldUnitsPerMeter),
                static_cast<f32>(Y - origin.Y) / static_cast<f32>(Math::kWorldUnitsPerMeter),
                static_cast<f32>(Z - origin.Z) / static_cast<f32>(Math::kWorldUnitsPerMeter));
        }
        Vec3d RelativeToD(const WorldPos& origin) const noexcept
        {
            return Vec3d(
                static_cast<f64>(X - origin.X) / static_cast<f64>(Math::kWorldUnitsPerMeter),
                static_cast<f64>(Y - origin.Y) / static_cast<f64>(Math::kWorldUnitsPerMeter),
                static_cast<f64>(Z - origin.Z) / static_cast<f64>(Math::kWorldUnitsPerMeter));
        }

        // Euclidean distance to another world position, in meters (double).
        f64 Distance(const WorldPos& o) const noexcept
        {
            const f64 dx = static_cast<f64>(X - o.X);
            const f64 dy = static_cast<f64>(Y - o.Y);
            const f64 dz = static_cast<f64>(Z - o.Z);
            return Math::Sqrt(dx * dx + dy * dy + dz * dz) / static_cast<f64>(Math::kWorldUnitsPerMeter);
        }

        // ---- Arithmetic (offsets are applied in 64-bit space) ----
        WorldPos operator+(const WorldPos& o) const noexcept { return WorldPos(X + o.X, Y + o.Y, Z + o.Z); }
        WorldPos operator-(const WorldPos& o) const noexcept { return WorldPos(X - o.X, Y - o.Y, Z - o.Z); }
        WorldPos& operator+=(const WorldPos& o) noexcept { X += o.X; Y += o.Y; Z += o.Z; return *this; }
        WorldPos& operator-=(const WorldPos& o) noexcept { X -= o.X; Y -= o.Y; Z -= o.Z; return *this; }

        bool operator==(const WorldPos& o) const noexcept { return X == o.X && Y == o.Y && Z == o.Z; }
        bool operator!=(const WorldPos& o) const noexcept { return !(*this == o); }

        // ---- AVX2 batch rebasing (Structure-of-Arrays layout) ----
        // For each i in [0, count): out[i] = position(xs/ys/zs[i]).RelativeTo(origin).
        // xs/ys/zs must each point to `count` contiguous int64 values (SoA).
        // Processes 4 positions per iteration with AVX2; a scalar tail handles any
        // remainder. Falls back to scalar when AVX2 is unavailable at runtime.
        static void RebaseSoA(
            const i64* xs, const i64* ys, const i64* zs,
            usize count,
            const WorldPos& origin,
            Vec3* out) noexcept;
    };
}
