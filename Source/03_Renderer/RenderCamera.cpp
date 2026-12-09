#include "03_Renderer/RenderCamera.h"
#include "01_Core/Platform/Input.h"

//
// RenderCamera.cpp - input integration, the camera-relative matrices and the
// frustum plane extraction.
//
// Everything that touches the world position is double precision; the only
// narrowing to float happens in RelativeTo() and in the rotation-only view
// matrix, where the numbers involved are small by construction.
//

namespace VZ
{
    namespace
    {
        constexpr f32 kMaxPitch = 1.5533430343f;     // 89 degrees in radians
        constexpr f32 kMinSpeed = 0.25f;
        constexpr f32 kMaxSpeed = 2000.0f;           // a 10 km world needs range
        constexpr f32 kWheelSpeedStep = 0.2f;        // 20% per wheel notch
        const Vec3  kWorldUp(0.0f, 1.0f, 0.0f);

        // Normalises one plane in place. A degenerate plane (zero normal) is left
        // as an all-zero plane, which the sphere test reads as "inside": a broken
        // plane must never cull the whole scene.
        void NormalizePlane(f32* plane) noexcept
        {
            const f32 lengthSquared = (plane[0] * plane[0]) + (plane[1] * plane[1]) + (plane[2] * plane[2]);
            if (lengthSquared <= 0.0f) return;

            const f32 inverseLength = 1.0f / Math::Sqrt(lengthSquared);
            plane[0] *= inverseLength;
            plane[1] *= inverseLength;
            plane[2] *= inverseLength;
            plane[3] *= inverseLength;
        }
    }

    void RenderCamera::Initialize(const RenderCameraDesc& desc) noexcept
    {
        m_WorldPosition = desc.WorldPosition;
        m_Yaw = desc.Yaw;
        m_Pitch = Math::Clamp(desc.Pitch, -kMaxPitch, kMaxPitch);
        m_FovYDegrees = (desc.FovYDegrees > 1.0f) ? desc.FovYDegrees : 60.0f;
        m_NearZ = (desc.NearZ > 0.0f) ? desc.NearZ : 0.1f;
        m_FarZ = (desc.FarZ > m_NearZ) ? desc.FarZ : (m_NearZ + 1.0f);
        m_MoveSpeed = Math::Clamp(desc.MoveSpeed, kMinSpeed, kMaxSpeed);
        m_FastMultiplier = (desc.FastMultiplier > 1.0f) ? desc.FastMultiplier : 1.0f;
        m_LookSensitivity = (desc.LookSensitivity > 0.0f) ? desc.LookSensitivity : 0.0022f;
    }

    void RenderCamera::Update(const Input& input, f32 deltaSeconds) noexcept
    {
        if (deltaSeconds <= 0.0f) return;

        // ---- look ------------------------------------------------------------
        // Raw mouse Y grows downwards, so the pitch is subtracted to make an
        // upward push look up.
        m_Yaw += input.MouseDeltaX() * m_LookSensitivity;
        m_Pitch -= input.MouseDeltaY() * m_LookSensitivity;
        m_Pitch = Math::Clamp(m_Pitch, -kMaxPitch, kMaxPitch);

        // Keep yaw bounded: after hours of spinning a float yaw loses the low bits
        // of its sine and cosine.
        constexpr f32 kTwoPiF = static_cast<f32>(Math::TwoPi);
        if (m_Yaw > kTwoPiF)  m_Yaw -= kTwoPiF;
        if (m_Yaw < -kTwoPiF) m_Yaw += kTwoPiF;

        // ---- speed -----------------------------------------------------------
        const f32 wheel = input.WheelDelta();
        if (wheel != 0.0f) SetMoveSpeed(m_MoveSpeed * (1.0f + (kWheelSpeedStep * wheel)));

        // ---- movement --------------------------------------------------------
        const Vec3 forward = Forward();
        const Vec3 right = kWorldUp.Cross(forward).Normalized();

        Vec3 direction(0.0f, 0.0f, 0.0f);
        if (input.IsDown(Key::W)) direction += forward;
        if (input.IsDown(Key::S)) direction -= forward;
        if (input.IsDown(Key::D)) direction += right;
        if (input.IsDown(Key::A)) direction -= right;
        if (input.IsDown(Key::E)) direction += kWorldUp;
        if (input.IsDown(Key::Q)) direction -= kWorldUp;

        const f32 speed = m_MoveSpeed * (input.IsDown(Key::LeftShift) ? m_FastMultiplier : 1.0f);

        const f32 lengthSquared = direction.LengthSq();
        if (lengthSquared > 0.0f)
        {
            // Normalising keeps a diagonal from beating a straight line.
            const f32 inverseLength = 1.0f / Math::Sqrt(lengthSquared);
            const f64 step = static_cast<f64>(speed) * static_cast<f64>(deltaSeconds) *
                             static_cast<f64>(inverseLength);
            m_WorldPosition += Vec3d(static_cast<f64>(direction.x) * step,
                                     static_cast<f64>(direction.y) * step,
                                     static_cast<f64>(direction.z) * step);
        }
    }

    Vec3 RenderCamera::Forward() const noexcept
    {
        const f32 cosPitch = static_cast<f32>(std::cos(m_Pitch));
        const f32 sinPitch = static_cast<f32>(std::sin(m_Pitch));
        const f32 cosYaw = static_cast<f32>(std::cos(m_Yaw));
        const f32 sinYaw = static_cast<f32>(std::sin(m_Yaw));
        return Vec3(cosPitch * sinYaw, sinPitch, cosPitch * cosYaw);
    }

    Vec3 RenderCamera::Right() const noexcept
    {
        return kWorldUp.Cross(Forward()).Normalized();
    }

    f64 RenderCamera::DistanceTo(const Vec3d& worldPoint) const noexcept
    {
        const f64 dx = worldPoint.x - m_WorldPosition.x;
        const f64 dy = worldPoint.y - m_WorldPosition.y;
        const f64 dz = worldPoint.z - m_WorldPosition.z;
        return Math::Sqrt((dx * dx) + (dy * dy) + (dz * dz));
    }

    void RenderCamera::AddYaw(f32 radians) noexcept
    {
        m_Yaw += radians;
        // Keep the angle in a sane range so a long run cannot lose precision in the
        // sine/cosine of a five-figure angle.
        constexpr f32 kTwoPi = 6.28318530718f;
        while (m_Yaw > kTwoPi) m_Yaw -= kTwoPi;
        while (m_Yaw < -kTwoPi) m_Yaw += kTwoPi;
    }

    Mat4 RenderCamera::View() const noexcept
    {
        // The eye is the origin - that is the whole point of camera-relative
        // rendering. Nothing in this matrix depends on where the camera is in the
        // absolute world, so it cannot lose precision as the player walks away.
        // LookToLH, not LookAtLH: the camera is at the origin in view space (that is
        // the point of camera-relative rendering), so there is no target to aim at
        // and no translation to undo - only the basis. Built straight from
        // Forward()/Right()/Up, which is the same basis the movement code uses.
        return Mat4::LookToLH(Vec3(0.0f, 0.0f, 0.0f), Forward(), kWorldUp);
    }

    Mat4 RenderCamera::Projection(f32 aspect) const noexcept
    {
        const f32 safeAspect = (aspect > 0.0001f) ? aspect : 1.0f;
        return Mat4::PerspectiveFovLH(Math::Radians(m_FovYDegrees), safeAspect, m_NearZ, m_FarZ);
    }

    Mat4 RenderCamera::ViewProjection(f32 aspect) const noexcept
    {
        // Column vectors: v_clip = P * (V * v), so the projection multiplies from
        // the left.
        return Projection(aspect) * View();
    }

    void RenderCamera::ExtractFrustumPlanes(const Mat4& viewProjection, f32* outPlanes) noexcept
    {
        if (outPlanes == nullptr) return;

        // Gribb/Hartmann: with v' = M*v and clip space (x, y, z, w), a point is
        // inside when -w <= x <= w (and the same for y), 0 <= z <= w. Each of those
        // half-spaces is a plane built from a sum of rows, because a row of the
        // matrix *is* the coefficient vector of one clip coordinate.
        const f32* m = viewProjection.m;

        // rows: r0 = clip x, r1 = clip y, r2 = clip z, r3 = clip w
        const f32 left[4]   = { m[0] + m[12], m[1] + m[13], m[2] + m[14], m[3] + m[15] };
        const f32 right[4]  = { m[12] - m[0], m[13] - m[1], m[14] - m[2], m[15] - m[3] };
        const f32 bottom[4] = { m[4] + m[12], m[5] + m[13], m[6] + m[14], m[7] + m[15] };
        const f32 top[4]    = { m[12] - m[4], m[13] - m[5], m[14] - m[6], m[15] - m[7] };
        const f32 nearPlane[4] = { m[8],  m[9],  m[10],  m[11] };
        const f32 farPlane[4]  = { m[12] - m[8], m[13] - m[9], m[14] - m[10], m[15] - m[11] };

        const f32* source[6] = { left, right, bottom, top, nearPlane, farPlane };
        for (u32 plane = 0; plane < 6u; ++plane)
        {
            f32* destination = outPlanes + (plane * 4u);
            for (u32 component = 0; component < 4u; ++component)
            {
                destination[component] = source[plane][component];
            }
            NormalizePlane(destination);
        }
    }

    void RenderCamera::SetMoveSpeed(f32 metresPerSecond) noexcept
    {
        m_MoveSpeed = Math::Clamp(metresPerSecond, kMinSpeed, kMaxSpeed);
    }
}
