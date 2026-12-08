// ViewMathTest - pins the camera/projection conventions of the engine with numbers.
//
// The convention under test is DirectX Left-Handed, which is the one the shaders
// and the frustum culling assume:
//
//   * +X right, +Y up, +Z into the screen;
//   * Yaw = 0, Pitch = 0 means Forward = (0, 0, 1);
//   * a point above the camera must land at positive NDC y, a point to the right
//     at positive NDC x, and a nearer point at a smaller NDC z;
//   * NDC depth is [0, 1] (near -> 0, far -> 1), not Vulkan's [-1, 1].
//
// It is deliberately outside the solution: it needs no GPU, no window and no
// Windows, so the conventions can be checked on any host. That is how the
// transposed view matrix below was found: the picture still had the cube
// somewhere on screen, so nothing else complained.
//
//   cd Tools/ViewMathTest
//   g++ -std=c++20 -mavx2 -I../../Source ViewMathTest.cpp ../../Source/03_Renderer/RenderCamera.cpp \
//       -ffunction-sections -Wl,--gc-sections -o ViewMathTest
//   ./ViewMathTest
//
#include "03_Renderer/RenderCamera.h"

#include <cmath>
#include <cstdio>

using namespace VZ;

namespace
{
    int g_Failures = 0;

    void Check(bool condition, const char* what)
    {
        if (!condition)
        {
            std::printf("  FAIL %s\n", what);
            ++g_Failures;
        }
        else
        {
            std::printf("  ok   %s\n", what);
        }
    }

    bool Near(f32 a, f32 b, f32 tolerance = 1.0e-4f)
    {
        return std::fabs(a - b) <= tolerance;
    }

    RenderCamera MakeCamera(f32 yaw, f32 pitch, const Vec3d& position = Vec3d(0.0, 0.0, 0.0))
    {
        RenderCameraDesc desc;
        desc.WorldPosition = position;
        desc.Yaw = yaw;
        desc.Pitch = pitch;
        desc.FovYDegrees = 60.0f;
        desc.NearZ = 0.1f;
        desc.FarZ = 1000.0f;

        RenderCamera camera;
        camera.Initialize(desc);
        return camera;
    }
}

int main()
{
    constexpr f32 kPi = 3.14159265358979323846f;

    // ---- 1. orientation of the basis ----------------------------------------
    std::printf("basis (yaw 0, pitch 0)\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, 0.0f);
        const Vec3 forward = camera.Forward();
        const Vec3 right = camera.Right();

        std::printf("  forward = (%.4f, %.4f, %.4f), right = (%.4f, %.4f, %.4f)\n",
                    forward.x, forward.y, forward.z, right.x, right.y, right.z);

        Check(Near(forward.x, 0.0f) && Near(forward.y, 0.0f) && Near(forward.z, 1.0f),
              "Forward == (0, 0, 1) at yaw 0 / pitch 0");
        Check(Near(right.x, 1.0f) && Near(right.y, 0.0f) && Near(right.z, 0.0f),
              "Right == (1, 0, 0): Cross(up, forward) points right in a left-handed system");
    }

    std::printf("basis (yaw 90 degrees, pitch 0)\n");
    {
        const RenderCamera camera = MakeCamera(kPi * 0.5f, 0.0f);
        const Vec3 forward = camera.Forward();
        std::printf("  forward = (%.4f, %.4f, %.4f)\n", forward.x, forward.y, forward.z);
        Check(Near(forward.x, 1.0f) && Near(forward.y, 0.0f) && Near(forward.z, 0.0f),
              "Forward == (1, 0, 0): positive yaw turns towards +X");
    }

    std::printf("basis (pitch 45 degrees up)\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, kPi * 0.25f);
        const Vec3 forward = camera.Forward();
        std::printf("  forward = (%.4f, %.4f, %.4f)\n", forward.x, forward.y, forward.z);
        Check(forward.y > 0.0f, "positive pitch looks up (Forward.y > 0)");
        Check(Near(forward.z, forward.y), "45 degrees: Forward.y == Forward.z");
    }

    // ---- 2. view space -------------------------------------------------------
    std::printf("view space (camera at the origin)\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, 0.0f);
        const Mat4 view = camera.View();

        const Vec3 viewOfRight = view.TransformPoint(Vec3(1.0f, 0.0f, 10.0f));
        const Vec3 viewOfUp = view.TransformPoint(Vec3(0.0f, 1.0f, 10.0f));
        const Vec3 viewOfForward = view.TransformPoint(Vec3(0.0f, 0.0f, 10.0f));

        std::printf("  (+1,0,10) -> (%.4f, %.4f, %.4f)\n", viewOfRight.x, viewOfRight.y, viewOfRight.z);
        std::printf("  (0,+1,10) -> (%.4f, %.4f, %.4f)\n", viewOfUp.x, viewOfUp.y, viewOfUp.z);
        std::printf("  (0,0,10)  -> (%.4f, %.4f, %.4f)\n", viewOfForward.x, viewOfForward.y, viewOfForward.z);

        Check(Near(viewOfRight.x, 1.0f) && Near(viewOfRight.y, 0.0f) && Near(viewOfRight.z, 10.0f),
              "+X stays +X and +Z stays the view depth");
        Check(Near(viewOfUp.x, 0.0f) && Near(viewOfUp.y, 1.0f) && Near(viewOfUp.z, 10.0f),
              "+Y stays +Y (no vertical flip)");
    }

    std::printf("view space is camera-relative (camera at (0, 3, -5))\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, 0.0f, Vec3d(0.0, 3.0, -5.0));
        const Mat4 view = camera.View();

        // View() carries no translation on purpose: the renderer rebases objects
        // against the camera in double precision first (GpuScene::WriteRelativeObjects),
        // so the view matrix only has to rotate. The world point below is therefore
        // made camera-relative before it is transformed - exactly what the renderer
        // hands to the GPU.
        const Vec3 relative(1.0f, 5.0f - 3.0f, 5.0f - (-5.0f));      // (1, 2, 10)
        const Vec3 viewPoint = view.TransformPoint(relative);
        std::printf("  relative (1,2,10) -> (%.4f, %.4f, %.4f)\n", viewPoint.x, viewPoint.y, viewPoint.z);

        Check(Near(viewPoint.x, 1.0f) && Near(viewPoint.y, 2.0f) && Near(viewPoint.z, 10.0f),
              "a camera-relative point maps to view space exactly");

        // And the same point through the whole chain lands off-centre in the same
        // direction: right and up.
        const Mat4 viewProjection = camera.ViewProjection(16.0f / 9.0f);
        f32 clip[4] = {};
        viewProjection.TransformClip(relative, clip);
        std::printf("  relative (1,2,10) -> ndc (%.4f, %.4f)\n", clip[0] / clip[3], clip[1] / clip[3]);
        Check((clip[0] / clip[3]) > 0.0f, "1 m to the right of the eye is at positive NDC x");
        Check((clip[1] / clip[3]) > 0.0f, "2 m above the eye is at positive NDC y");
    }

    // ---- 3. clip / NDC -------------------------------------------------------
    std::printf("view matrix is a pure rotation (orthonormal basis)\n");
    {
        const RenderCamera camera = MakeCamera(0.7f, 0.35f, Vec3d(12.0, 4.0, -9.0));
        const Mat4 view = camera.View();
        const f32* m = view.m;

        const Vec3 row0(m[0], m[1], m[2]);
        const Vec3 row1(m[4], m[5], m[6]);
        const Vec3 row2(m[8], m[9], m[10]);

        std::printf("  |rows| = %.4f %.4f %.4f\n", row0.Length(), row1.Length(), row2.Length());
        std::printf("  dots   = %.6f %.6f %.6f\n", row0.Dot(row1), row1.Dot(row2), row0.Dot(row2));

        Check(Near(row0.Length(), 1.0f) && Near(row1.Length(), 1.0f) && Near(row2.Length(), 1.0f),
              "every basis row is unit length");
        Check(Near(row0.Dot(row1), 0.0f) && Near(row1.Dot(row2), 0.0f) && Near(row0.Dot(row2), 0.0f),
              "the basis rows are mutually orthogonal (no shear, no scale)");
        Check(Near(m[3], 0.0f) && Near(m[7], 0.0f) && Near(m[11], 0.0f) &&
              Near(m[12], 0.0f) && Near(m[13], 0.0f) && Near(m[14], 0.0f),
              "the view matrix carries no translation: it can only rotate");
        Check(Near(m[15], 1.0f), "the bottom-right element is 1");

        // A right-handed basis would flip one row and turn the world inside out.
        const Vec3 cross = row0.Cross(row1);
        std::printf("  row0 x row1 = (%.4f, %.4f, %.4f), row2 = (%.4f, %.4f, %.4f)\n",
                    cross.x, cross.y, cross.z, row2.x, row2.y, row2.z);
        Check(Near(cross.x, row2.x) && Near(cross.y, row2.y) && Near(cross.z, row2.z),
              "Cross(right, up) == forward: the basis is left-handed, not right-handed");
    }

    std::printf("movement basis (W/S/A/D/E/Q map to Forward/Right/WorldUp)\n");
    {
        // Each key step is one of these vectors, so orthonormality is what makes
        // "fly strictly along the view direction" true.
        const RenderCamera camera = MakeCamera(1.1f, -0.4f, Vec3d(-3.0, 8.0, 21.0));
        const Vec3 forward = camera.Forward();
        const Vec3 right = camera.Right();
        const Vec3 up(0.0f, 1.0f, 0.0f);

        std::printf("  |forward| = %.4f, |right| = %.4f, forward.right = %.6f\n",
                    forward.Length(), right.Length(), forward.Dot(right));
        Check(Near(forward.Length(), 1.0f) && Near(right.Length(), 1.0f),
              "Forward and Right are unit vectors, so a diagonal cannot outrun a straight line");
        Check(Near(forward.Dot(right), 0.0f), "Forward and Right are perpendicular");
        Check(Near(forward.y, static_cast<f32>(std::sin(-0.4))), "Forward.y is sin(pitch): looking down gives a negative y");
        Check(Near(right.y, 0.0f), "Right is horizontal, so A/D never drifts up or down");

        const Mat4 view = camera.View();
        const Vec3 strafed = view.TransformPoint(right * 2.0f);
        std::printf("  D for 2 m -> view (%.4f, %.4f, %.4f)\n", strafed.x, strafed.y, strafed.z);
        Check((strafed.x > 0.0f) && Near(strafed.y, 0.0f) && Near(strafed.z, 0.0f),
              "pressing D moves 2 m to the right in view space, not up and not into the screen");

        const Vec3 climbed = view.TransformPoint(up * 3.0f);
        std::printf("  E for 3 m -> view (%.4f, %.4f, %.4f)\n", climbed.x, climbed.y, climbed.z);
        Check(climbed.y > 0.0f, "pressing E moves up in view space");
    }

    std::printf("projection (60 degrees, aspect 16:9, near 0.1, far 1000)\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, 0.0f);
        const f32 aspect = 16.0f / 9.0f;
        const Mat4 viewProjection = camera.ViewProjection(aspect);

        const auto ndc = [&viewProjection](const Vec3& point, f32& x, f32& y, f32& z, f32& w)
        {
            f32 clip[4] = {};
            viewProjection.TransformClip(point, clip);
            w = clip[3];
            x = clip[0];
            y = clip[1];
            z = clip[2];
        };

        f32 x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;

        ndc(Vec3(0.0f, 1.0f, 10.0f), x, y, z, w);
        std::printf("  (0,1,10)  clip = (%.4f, %.4f, %.4f, %.4f)  ndc y = %.4f\n", x, y, z, w, y / w);
        Check(y > 0.0f, "a point above the camera has positive NDC y (DirectX, not Vulkan)");
        Check(w > 0.0f, "w is the view-space depth");

        ndc(Vec3(1.0f, 0.0f, 10.0f), x, y, z, w);
        std::printf("  (1,0,10)  ndc = (%.4f, %.4f, %.4f)\n", x / w, y / w, z / w);
        Check(x > 0.0f, "a point to the right has positive NDC x");
        Check(Near(z / w, 0.1f, 0.01f) || (z / w > 0.0f && z / w < 1.0f), "near-ish depth stays inside [0, 1]");

        // Near/far mapping.
        f32 xN = 0.0f, yN = 0.0f, zN = 0.0f, wN = 0.0f;
        f32 xF = 0.0f, yF = 0.0f, zF = 0.0f, wF = 0.0f;
        ndc(Vec3(0.0f, 0.0f, 0.1f), xN, yN, zN, wN);
        ndc(Vec3(0.0f, 0.0f, 1000.0f), xF, yF, zF, wF);
        std::printf("  near depth %.4f, far depth %.4f\n", zN / wN, zF / wF);
        Check(Near(zN / wN, 0.0f, 0.001f), "near plane maps to NDC z = 0");
        Check(Near(zF / wF, 1.0f, 0.001f), "far plane maps to NDC z = 1");

        f32 xClose = 0.0f, yClose = 0.0f, zClose = 0.0f, wClose = 0.0f;
        f32 xFar = 0.0f, yFar = 0.0f, zFar = 0.0f, wFar = 0.0f;
        ndc(Vec3(0.0f, 0.0f, 5.0f), xClose, yClose, zClose, wClose);
        ndc(Vec3(0.0f, 0.0f, 50.0f), xFar, yFar, zFar, wFar);
        Check((zClose / wClose) < (zFar / wFar), "a nearer point has smaller NDC z");

        // Behind the camera.
        ndc(Vec3(0.0f, 0.0f, -5.0f), x, y, z, w);
        std::printf("  (0,0,-5)  clip w = %.4f\n", w);
        Check(w < 0.0f, "a point behind the camera has negative w (clipped)");

        // Yawed camera: what was ahead is now to the left.
        const RenderCamera turned = MakeCamera(kPi * 0.5f, 0.0f);
        const Mat4 turnedVp = turned.ViewProjection(aspect);

        // (2,0,10) after a +90 degree yaw: 2 m ahead (view z = 2), 10 m to the left
        // (view x = -10). (0,0,10) would sit exactly on the side plane, where w = 0
        // and the projection is degenerate by definition - not a good test point.
        f32 clip[4] = {};
        turnedVp.TransformClip(Vec3(2.0f, 0.0f, 10.0f), clip);
        std::printf("  yaw 90: (2,0,10) ndc = (%.4f, %.4f)\n", clip[0] / clip[3], clip[1] / clip[3]);
        Check((clip[3] > 0.0f) && ((clip[0] / clip[3]) < 0.0f),
              "after a +90 degree yaw the old forward direction is on the left");

        turnedVp.TransformClip(Vec3(10.0f, 0.0f, 0.0f), clip);
        std::printf("  yaw 90: (10,0,0) ndc = (%.4f, %.4f, %.4f)\n", clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]);
        Check(std::fabs(clip[0] / clip[3]) < 0.01f, "after a +90 degree yaw the new forward is centred");
    }

    // ---- 4. frustum planes ---------------------------------------------------
    std::printf("frustum culling\n");
    {
        const RenderCamera camera = MakeCamera(0.0f, 0.0f);
        const f32 aspect = 16.0f / 9.0f;
        const Mat4 viewProjection = camera.ViewProjection(aspect);

        f32 planes[24] = {};
        RenderCamera::ExtractFrustumPlanes(viewProjection, planes);

        const auto inside = [&planes](const Vec3& centre, f32 radius)
        {
            for (u32 index = 0; index < 6u; ++index)
            {
                const f32* plane = planes + (index * 4u);
                const f32 distance = (plane[0] * centre.x) + (plane[1] * centre.y) +
                                     (plane[2] * centre.z) + plane[3];
                if ((distance + radius) < 0.0f) return false;
            }
            return true;
        };

        Check(inside(Vec3(0.0f, 0.0f, 10.0f), 0.0f), "straight ahead is inside the frustum");
        Check(!inside(Vec3(0.0f, 0.0f, -10.0f), 0.0f), "behind the camera is outside");
        Check(!inside(Vec3(0.0f, 0.0f, 5000.0f), 0.0f), "beyond the far plane is outside");
        Check(!inside(Vec3(100.0f, 0.0f, 10.0f), 0.0f), "far to the right is outside");
        Check(!inside(Vec3(0.0f, 100.0f, 10.0f), 0.0f), "far above is outside");

        // 60 degree vertical FOV at 10 m: the half-height is 10 * tan(30) = 5.77 m.
        Check(inside(Vec3(0.0f, 5.7f, 10.0f), 0.0f), "5.7 m up at 10 m is still inside (half-height 5.77)");
        Check(!inside(Vec3(0.0f, 6.0f, 10.0f), 0.0f), "6.0 m up at 10 m is outside");

        // And the same test with the camera turned: the plane set must follow.
        const RenderCamera turned = MakeCamera(kPi * 0.5f, 0.0f);
        const Mat4 turnedVp = turned.ViewProjection(aspect);
        f32 turnedPlanes[24] = {};
        RenderCamera::ExtractFrustumPlanes(turnedVp, turnedPlanes);

        const auto turnedInside = [&turnedPlanes](const Vec3& centre)
        {
            for (u32 index = 0; index < 6u; ++index)
            {
                const f32* plane = turnedPlanes + (index * 4u);
                if (((plane[0] * centre.x) + (plane[1] * centre.y) + (plane[2] * centre.z) + plane[3]) < 0.0f)
                {
                    return false;
                }
            }
            return true;
        };

        Check(turnedInside(Vec3(10.0f, 0.0f, 0.0f)), "after the yaw, +X is inside the frustum");
        Check(!turnedInside(Vec3(0.0f, 0.0f, 10.0f)), "after the yaw, the old direction is outside");
    }

    std::printf("\n%s (%d failure(s))\n", (g_Failures == 0) ? "ALL PASS" : "FAILURES", g_Failures);
    return g_Failures;
}
