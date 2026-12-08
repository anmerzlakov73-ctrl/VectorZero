#include "06_GameRuntime/FlyCamera.h"
#include "01_Core/Platform/Input.h"

//
// FlyCamera.cpp - input integration for the free camera.
//
// Look is applied before movement so the movement direction uses the orientation
// the player sees this frame. Speed is adjusted with the wheel by a multiplicative
// factor, which keeps the control feeling linear at every zoom level; the result
// is clamped so a stuck wheel cannot make the camera unusable.
//

namespace VZ
{
    namespace
    {
        constexpr f32 kMaxPitch = 1.5533430343f;    // 89 degrees in radians
        constexpr f32 kMinSpeed = 0.25f;
        constexpr f32 kMaxSpeed = 200.0f;
        constexpr f32 kWheelSpeedStep = 0.2f;       // 20% per wheel notch
        const Vec3 kWorldUp(0.0f, 1.0f, 0.0f);
    }

    void FlyCamera::Initialize(const FlyCameraDesc& desc) noexcept
    {
        m_Position = desc.Position;
        m_Yaw = desc.Yaw;
        m_Pitch = Math::Clamp(desc.Pitch, -kMaxPitch, kMaxPitch);
        m_FovYDegrees = (desc.FovYDegrees > 1.0f) ? desc.FovYDegrees : 60.0f;
        m_NearZ = (desc.NearZ > 0.0f) ? desc.NearZ : 0.05f;
        m_FarZ = (desc.FarZ > m_NearZ) ? desc.FarZ : (m_NearZ + 1.0f);
        m_MoveSpeed = Math::Clamp(desc.MoveSpeed, kMinSpeed, kMaxSpeed);
        m_FastMultiplier = (desc.FastMultiplier > 1.0f) ? desc.FastMultiplier : 1.0f;
        m_LookSensitivity = (desc.LookSensitivity > 0.0f) ? desc.LookSensitivity : 0.0022f;
    }

    void FlyCamera::Update(const Input& input, f32 deltaSeconds) noexcept
    {
        if (deltaSeconds <= 0.0f) return;

        // ---- look ----------------------------------------------------------
        // Raw Y grows downwards, so the pitch is *subtracted* to make an upward
        // mouse push look up.
        m_Yaw += input.MouseDeltaX() * m_LookSensitivity;
        m_Pitch -= input.MouseDeltaY() * m_LookSensitivity;
        m_Pitch = Math::Clamp(m_Pitch, -kMaxPitch, kMaxPitch);

        // Keep yaw bounded to avoid float precision loss after long sessions.
        constexpr f32 kTwoPiF = static_cast<f32>(Math::TwoPi);
        if (m_Yaw > kTwoPiF)  m_Yaw -= kTwoPiF;
        if (m_Yaw < -kTwoPiF) m_Yaw += kTwoPiF;

        // ---- speed ---------------------------------------------------------
        const f32 wheel = input.WheelDelta();
        if (wheel != 0.0f)
        {
            SetMoveSpeed(m_MoveSpeed * (1.0f + kWheelSpeedStep * wheel));
        }

        // ---- movement ------------------------------------------------------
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

        // Normalise only the horizontal component: pressing E+W should not fly
        // faster than W alone (a diagonal must not beat a straight line).
        const f32 lengthSq = direction.LengthSq();
        if (lengthSq > 0.0f)
        {
            const f32 inverseLength = 1.0f / Math::Sqrt(lengthSq);
            m_Position += direction * (speed * deltaSeconds * inverseLength);
        }
    }

    Vec3 FlyCamera::Forward() const noexcept
    {
        const f32 cosPitch = static_cast<f32>(std::cos(m_Pitch));
        const f32 sinPitch = static_cast<f32>(std::sin(m_Pitch));
        const f32 cosYaw = static_cast<f32>(std::cos(m_Yaw));
        const f32 sinYaw = static_cast<f32>(std::sin(m_Yaw));
        return Vec3(cosPitch * sinYaw, sinPitch, cosPitch * cosYaw);
    }

    Mat4 FlyCamera::View() const noexcept
    {
        const Vec3 target = m_Position + Forward();
        return Mat4::LookAtLH(m_Position, target, kWorldUp);
    }

    Mat4 FlyCamera::Projection(f32 aspect) const noexcept
    {
        const f32 safeAspect = (aspect > 0.0001f) ? aspect : 1.0f;
        const f32 fovY = Math::Radians(m_FovYDegrees);
        return Mat4::PerspectiveFovLH(fovY, safeAspect, m_NearZ, m_FarZ);
    }

    Mat4 FlyCamera::ViewProjection(f32 aspect) const noexcept
    {
        // Column vectors: v_clip = P * (V * v), i.e. the projection multiplies
        // from the left. `View() * Projection()` would transform the clip-space
        // result by the view - a silent way to break every drawn object.
        return Projection(aspect) * View();
    }

    void FlyCamera::SetMoveSpeed(f32 unitsPerSecond) noexcept
    {
        m_MoveSpeed = Math::Clamp(unitsPerSecond, kMinSpeed, kMaxSpeed);
    }
}
