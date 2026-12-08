#include "01_Core/Math/Math.h"
#include "01_Core/Math/Vector.h"
#include "01_Core/Math/Simd.h"
#include "01_Core/Math/WorldPos.h"

//
// Math.cpp - internal self-test for the 01_Core/Math module.
// Call VZ::Math::SelfTest() once at engine startup (e.g. from GameRuntime)
// and assert on the result to catch SIMD / precision regressions early.
//

namespace VZ
{
    namespace Math
    {
        bool SelfTest() noexcept
        {
            // ---- F32x8: elementwise multiply + horizontal sum ----
            const Simd::F32x8 a(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f);
            const Simd::F32x8 b(2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f);
            const Simd::F32x8 c = a * b;

            f32 buf[8];
            c.Store(buf);
            for (int i = 0; i < 8; ++i)
            {
                if (buf[i] != static_cast<f32>((i + 1) * 2)) return false;
            }
            if (Simd::HorizontalSum(a) != 36.0f) return false;
            if (Simd::HorizontalSum(Simd::F64x4(1.0, 2.0, 3.0, 4.0)) != 10.0) return false;

            // ---- Vec4 SIMD: dot + normalize ----
            const Vec4 v(1.0f, 2.0f, 3.0f, 4.0f);
            const Vec4 w(1.0f, 0.0f, 0.0f, 0.0f);
            if (Math::Abs(v.Dot(w) - 1.0f) > 1.0e-5f) return false;
            const Vec4 n = v.Normalized();
            if (Math::Abs(n.Length() - 1.0f) > 1.0e-5f) return false;

            // ---- Vec3: cross + length ----
            const Vec3 up(0.0f, 1.0f, 0.0f);
            const Vec3 fwd(0.0f, 0.0f, 1.0f);
            const Vec3 right = up.Cross(fwd);
            if (Math::Abs(right.x - 1.0f) > 1.0e-5f) return false;
            if (Math::Abs(Vec3(3.0f, 4.0f, 0.0f).Length() - 5.0f) > 1.0e-5f) return false;

            // ---- WorldPos: precision-preserving rebasing ----
            const WorldPos camera = WorldPos::FromMeters(1000.0, 2000.0, 3000.0);
            const WorldPos obj    = WorldPos::FromMeters(1001.0, 2005.0, 3002.0);
            const Vec3 rel = obj.RelativeTo(camera);
            if (Math::Abs(rel.x - 1.0f) > 1.0e-3f) return false;
            if (Math::Abs(rel.y - 5.0f) > 1.0e-3f) return false;
            if (Math::Abs(rel.z - 2.0f) > 1.0e-3f) return false;

            // RelativeToD must agree with RelativeTo at higher precision.
            const Vec3d relD = obj.RelativeToD(camera);
            if (Math::Abs(static_cast<f32>(relD.x) - rel.x) > 1.0e-6f) return false;

            // ---- WorldPos::RebaseSoA (AVX2 path) vs scalar reference ----
            const i64 nPos = 16;
            i64 xs[16], ys[16], zs[16];
            Vec3 outBatch[16];
            Vec3 outScalar[16];
            for (i64 i = 0; i < nPos; ++i)
            {
                xs[i] = camera.X + i * kWorldUnitsPerMeter; // +i meters along X
                ys[i] = camera.Y + (i % 3) * kWorldUnitsPerMeter;
                zs[i] = camera.Z;
            }
            WorldPos::RebaseSoA(xs, ys, zs, static_cast<usize>(nPos), camera, outBatch);
            for (i64 i = 0; i < nPos; ++i)
            {
                outScalar[i] = WorldPos(xs[i], ys[i], zs[i]).RelativeTo(camera);
                if (Math::Abs(outBatch[i].x - outScalar[i].x) > 1.0e-2f) return false;
                if (Math::Abs(outBatch[i].y - outScalar[i].y) > 1.0e-2f) return false;
                if (Math::Abs(outBatch[i].z - outScalar[i].z) > 1.0e-2f) return false;
            }
            // Spot-check the first axis: expected offset is exactly i meters.
            for (i64 i = 0; i < nPos; ++i)
            {
                if (Math::Abs(outBatch[i].x - static_cast<f32>(i)) > 1.0e-2f) return false;
            }

            return true;
        }
    }
}
