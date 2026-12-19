#include <Windows.h>
#include <cmath>        // sin/cos: a test camera looking along a yaw
#include <cstddef>      // offsetof: the world/renderer instance layouts are pinned together
#include <new>          // placement new: the renderer is constructed in arena memory
#include <type_traits>  // is_trivially_copyable: the instance array is memcpy'd
#include "01_Core/Containers/FlatHashMap.h"
#include "01_Core/Containers/HandleArray.h"
#include "01_Core/Memory/ArenaAllocator.h"
#include "01_Core/Math/Matrix.h"
#include "01_Core/Platform/Input.h"
#include "01_Core/Platform/Window.h"
#include "01_Core/Telemetry/Timer.h"
#include "01_Core/Threading/JobSystem.h"
#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"

#include "06_GameRuntime/DemoRenderer.h"
#include "01_Core/Diagnostics/StartupTrace.h"
#include "03_Renderer/RenderCamera.h"

#include "04_World/ECS/WorldStorage.h"
#include "04_World/Streaming/ChunkStreamer.h"
#include "04_World/Streaming/RenderExtraction.h"

namespace
{
    // ---- Launch options ------------------------------------------------------
    // The default launch has to be a playable application: a visible window that
    // renders until the user closes it. Anything that exits earlier is opt-in.
    // '1'..'4', in level order: index i selects LOD i.
    constexpr VZ::Key kTerrainLodKeys[4] = { VZ::Key::Digit1, VZ::Key::Digit2,
                                             VZ::Key::Digit3, VZ::Key::Digit4 };

    // "--terrain-lod was not given": any value the parser can return is a real level
    // or a typo, and this one is distinguishable from both.
    constexpr VZ::u32 kNoTerrainLod = 0xFFFFFFFFu;

    struct LaunchOptions
    {
        bool SmokeTest = false;         // --smoke: present one frame, then exit 0
        bool ForceDescriptorTable = false;  // --descriptor-table: portable bindless path
        bool ForceWarp = false;             // --warp: software rasterizer (driver triage)
        bool GpuValidation = false;         // --gpu-validation: debug layer's GPU validation
        // --dred: arm Device Removed Extended Data in a build that does not arm it by
        // itself. Auto-breadcrumbs and page-fault reporting are the only mechanism that
        // says *where* the GPU stopped; they are runtime settings, available in a
        // release build, and the 0x887A0006 only happens there.
        bool Dred = false;
        bool StreamTest = false;            // --stream-test: headless streaming determinism run
        bool Turn = false;                  // --turn: yaw the camera each frame (phase-2 test)
        bool Fly = false;                   // --fly: move the camera every frame (freeze test)
        bool Freeze = false;                // --freeze: engage the cull freeze on frame 2
        // --no-triangle-cull: draw the visible instances whole (36 vertices each,
        // rasterizer culling on) instead of the compacted triangle stream. It is the
        // A/B the CI compares pictures with: same camera, same scene, two ways of
        // drawing it - so 'the compute pass removed exactly what the rasterizer
        // would have removed' becomes a pixel count instead of an opinion.
        bool NoTriangleCull = false;
        // --terrain-wire: start with the terrain in wireframe. The 'G' key toggles it
        // interactively; this exists so a headless run can prove the *wireframe* PSO
        // draws too (the solid one is what every other step exercises).
        bool TerrainWire = false;
        // --terrain-landmarks: start with the scale references standing. The 'B' key
        // toggles the same state; the flag exists so a headless run can print the line
        // CI checks without a keyboard.
        bool TerrainLandmarks = false;
        // --with-cubes: draw the two cube passes. They are OFF by default - the frame
        // is the clipmap, which is what makes the rings, the seams and the wireframe the
        // subject of the picture instead of a sliver behind the streamed world. Every
        // culling and geometry gate in CI passes this flag, so those gates keep reading
        // the path they were written for.
        bool WithCubes = false;
        // --terrain-corner-sw / --terrain-corner-ne: stand in one corner of the ground and
        // look across it. The two are each other's opposite (5 385 m apart along the
        // diagonal of the 4 km field), which is what the CI check needs: the level map of
        // one must not describe the other, and the finest ring must be under the camera in
        // both. The default view is the south beach; these exist to move the eye to a
        // known, nameable point.
        bool TerrainCornerSW = false;
        bool TerrainCornerNE = false;
        // --terrain-lod-test: the clipmap as a hard check, CPU only - no device, no window,
        // no frame. It exists because "the ground under the camera went coarse" is not a
        // thing a picture proves: the rectangle list is arithmetic, so the test reads the
        // list. What it reads: the snap (2 * the base cell, within half of it of the camera), the
        // block under it, exact-once coverage of the 4 km field at 315 844 probe points per
        // camera, seams only on ring boundaries, a 3 801-step walk from corner to corner,
        // the four pinned base levels and the altitude bias over them.
        bool TerrainLodTest = false;
        // --terrain-lod N: pin the stack's base level to N (0..3). '1'..'4' do the same
        // interactively; this exists so a headless run can measure all four stacks - the
        // rings stay, the block under the camera and every ring above it move one level
        // at a time, which is what makes the cost of one level a number.
        VZ::u32 TerrainLod = kNoTerrainLod;
        // --no-vsync: present with SyncInterval 0 in a *visible* window. The default
        // is the playable one (vsync on); this is the acceptance mode for the device
        // removal, because the bug only appears when the CPU runs ahead of the GPU -
        // ~500 fps, ~2 ms a frame - and vsync caps that at the refresh rate before the
        // upload ring ever has to wait for a window.
        bool NoVsync = false;
        VZ::u32 SmokeFrameCount = 1;
    };

    // Case-insensitive comparison of a fixed number of wide characters. Avoids
    // <cwchar>/_wcsicmp so nothing platform-specific leaks into the entry point.
    bool EqualsNoCase(const wchar_t* left, const wchar_t* right, VZ::usize count) noexcept
    {
        for (VZ::usize i = 0; i < count; ++i)
        {
            wchar_t a = left[i];
            wchar_t b = right[i];
            if ((a >= L'A') && (a <= L'Z')) a = static_cast<wchar_t>(a - L'A' + L'a');
            if ((b >= L'A') && (b <= L'Z')) b = static_cast<wchar_t>(b - L'A' + L'a');
            if (a != b) return false;
        }
        return true;
    }

    // True when `commandLine` contains `argument` as a whole token.
    bool HasArgument(const wchar_t* commandLine, const wchar_t* argument) noexcept
    {
        if ((commandLine == nullptr) || (argument == nullptr) || (*argument == L'\0')) return false;

        VZ::usize argumentLength = 0;
        while (argument[argumentLength] != L'\0') ++argumentLength;

        for (VZ::usize i = 0; commandLine[i] != L'\0'; ++i)
        {
            const bool atBoundary = (i == 0)
                || (commandLine[i - 1] == L' ')
                || (commandLine[i - 1] == L'\t')
                || (commandLine[i - 1] == L'"');
            if (!atBoundary) continue;
            if (!EqualsNoCase(&commandLine[i], argument, argumentLength)) continue;

            const wchar_t next = commandLine[i + argumentLength];
            if ((next == L'\0') || (next == L' ') || (next == L'\t') || (next == L'"')) return true;
        }
        return false;
    }

    // Reads the digits after `--frames `; 0 means "not given".
    VZ::u32 ParseFrameCount(const wchar_t* commandLine, bool smokeAlready) noexcept
    {
        if (commandLine == nullptr) return 0u;

        for (const wchar_t* cursor = commandLine; *cursor != L'\0'; ++cursor)
        {
            const wchar_t* name = L"--frames";
            VZ::u32 match = 0;
            while ((name[match] != L'\0') && (cursor[match] == name[match])) ++match;
            if (name[match] != L'\0') continue;

            const wchar_t* digits = cursor + match;
            while ((*digits == L' ') || (*digits == L'=')) ++digits;
            if ((*digits < L'0') || (*digits > L'9')) continue;

            VZ::u32 value = 0;
            while ((*digits >= L'0') && (*digits <= L'9'))
            {
                value = (value * 10u) + static_cast<VZ::u32>(*digits - L'0');
                if (value > 100000u) return 100000u;      // a typo must not hang CI
                ++digits;
            }
            return (value == 0u) ? 1u : value;
        }
        (void)smokeAlready;
        return 0u;
    }

    // Reads the digits after <name> (a space or '=' may precede them) and returns
    // `fallback` when the argument is absent, so a caller can tell "not given" from
    // "given as 0". Same shape as ParseFrameCount, which predates it.
    VZ::u32 ParseNumberAfter(const wchar_t* commandLine, const wchar_t* name,
                             VZ::u32 fallback) noexcept
    {
        if ((commandLine == nullptr) || (name == nullptr)) return fallback;

        for (const wchar_t* cursor = commandLine; *cursor != L'\0'; ++cursor)
        {
            VZ::u32 match = 0;
            while ((name[match] != L'\0') && (cursor[match] == name[match])) ++match;
            if (name[match] != L'\0') continue;

            const wchar_t* digits = cursor + match;
            while ((*digits == L' ') || (*digits == L'=')) ++digits;
            if ((*digits < L'0') || (*digits > L'9')) continue;

            VZ::u32 value = 0;
            while ((*digits >= L'0') && (*digits <= L'9'))
            {
                value = (value * 10u) + static_cast<VZ::u32>(*digits - L'0');
                if (value > 100000u) return 100000u;
                ++digits;
            }
            return value;
        }
        return fallback;
    }

    LaunchOptions ParseLaunchOptions(const wchar_t* commandLine) noexcept
    {
        LaunchOptions options;
        options.SmokeTest = HasArgument(commandLine, L"--smoke");
        // Forces the portable bindless path (unbounded SRV descriptor table): the
        // way to reproduce a machine without SM 6.6 heap indexing on one that has it.
        options.ForceDescriptorTable = HasArgument(commandLine, L"--descriptor-table");
        // WARP is the software rasterizer: the way to tell a driver problem from an
        // engine problem without a second machine.
        options.ForceWarp = HasArgument(commandLine, L"--warp");
        // --gpu-validation instruments every shader through the debug layer's GPU-based
        // validation. It is the only thing that reports out-of-range UAV access, reads
        // of uninitialised memory and barrier hazards *before* they become a hang, and
        // it is why the CI smoke run is not just a "did it draw" test.
        options.GpuValidation = HasArgument(commandLine, L"--gpu-validation");
        // --dred arms DRED breadcrumbs in any configuration. A debug build arms them
        // unconditionally because it is the build that gets stepped through; a release
        // build arms them on request, because breadcrumbs cost 2-5% of a frame and that
        // is enough to shift a race that only shows at a few hundred frames a second.
        options.Dred = HasArgument(commandLine, L"--dred");
        // --stream-test: no window and no device. It streams the world across a grid
        // walk, returns to the starting chunk and compares checksums, so the
        // determinism promise is verified by the shipped code on every CI run.
        options.StreamTest = HasArgument(commandLine, L"--stream-test");
        options.Turn = HasArgument(commandLine, L"--turn");
        // --fly moves the render camera through the world every frame. It exists for
        // the freeze test: a frozen culling decision must stay *in the world* while the
        // camera leaves it, which is exactly what the old "freeze the array too"
        // version could not do - there the world followed the camera.
        options.Fly = HasArgument(commandLine, L"--fly");
        // --freeze engages the cull freeze on frame 8 of an automated run. Not on frame
        // 1: the two-phase path needs a pyramid before a freeze has anything to freeze,
        // and the *converged* decision is the one worth looking at - on the second frame
        // phase 1 still trusts a depth map from a frame that drew with occlusion off, so
        // phase 2 has to rescue almost everything it rejected.
        options.Freeze = HasArgument(commandLine, L"--freeze");
        options.NoTriangleCull = HasArgument(commandLine, L"--no-triangle-cull");
        options.TerrainWire = HasArgument(commandLine, L"--terrain-wire");
        options.TerrainLandmarks = HasArgument(commandLine, L"--terrain-landmarks");
        options.WithCubes = HasArgument(commandLine, L"--with-cubes");
        // Two viewpoints 250+ m apart, for the check that the LOD pattern follows the
        // camera instead of some fixed point of the ground.
        options.TerrainCornerSW = HasArgument(commandLine, L"--terrain-corner-sw");
        options.TerrainCornerNE = HasArgument(commandLine, L"--terrain-corner-ne");
        options.TerrainLodTest = HasArgument(commandLine, L"--terrain-lod-test");
        // --terrain-only is what the default does now; it is still accepted so an older
        // command line (and the README of the previous run) keeps meaning what it said.
        options.TerrainLod = ParseNumberAfter(commandLine, L"--terrain-lod", kNoTerrainLod);
        options.NoVsync = HasArgument(commandLine, L"--no-vsync");

        // --frames N: present N frames instead of one and exit. This exists because
        // a one-frame smoke test cannot see a lifetime bug: the upload ring used to
        // die on frame 26, and every check in CI passed because it only ever ran
        // frame 1. Anything that "works at first" needs a run longer than first.
        options.SmokeFrameCount = ParseFrameCount(commandLine, options.SmokeTest);
        if (options.SmokeFrameCount > 1u) options.SmokeTest = true;
        return options;
    }

    // ---- Startup diagnostics ------------------------------------------------
    // A /SUBSYSTEM:WINDOWS process has no console, so a failure would otherwise be
    // a silent non-zero exit. These helpers make the reason visible: an error box
    // for the interactive run and OutputDebugString for everyone (the VS Output
    // window shows it). The dialog is suppressed for --smoke, where a modal box
    // would hang an automated run.
    void AppendText(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, const wchar_t* text) noexcept
    {
        if ((buffer == nullptr) || (text == nullptr) || (capacity == 0u)) return;
        for (VZ::u32 i = 0; (text[i] != L'\0') && ((length + 1u) < capacity); ++i) buffer[length++] = text[i];
        buffer[length] = L'\0';
    }

    // The D3D12 validator speaks ASCII; the dialog speaks UTF-16.
    void AppendAscii(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, const char* text) noexcept
    {
        if ((buffer == nullptr) || (text == nullptr) || (capacity == 0u)) return;
        for (VZ::u32 i = 0; (text[i] != '\0') && ((length + 1u) < capacity); ++i)
        {
            const unsigned char character = static_cast<unsigned char>(text[i]);
            buffer[length++] = static_cast<wchar_t>(character < 0x80u ? character : '?');
        }
        buffer[length] = L'\0';
    }

    void AppendUnsigned(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::u32 value) noexcept
    {
        wchar_t digits[10] = {};
        VZ::u32 count = 0;
        do
        {
            digits[count] = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(value % 10u));
            ++count;
            value /= 10u;
        }
        while ((value != 0u) && (count < 10u));

        while ((count > 0u) && ((length + 1u) < capacity))
        {
            --count;
            buffer[length] = digits[count];
            ++length;
        }
        buffer[length] = L'\0';
    }

    void AppendSigned(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::i32 value) noexcept
    {
        if (value < 0)
        {
            AppendText(buffer, capacity, length, L"-");
            AppendUnsigned(buffer, capacity, length, static_cast<VZ::u32>(-static_cast<VZ::i64>(value)));
        }
        else
        {
            AppendUnsigned(buffer, capacity, length, static_cast<VZ::u32>(value));
        }
    }


    // Thousands-separated integer ("10,000"), because the object count is the
    // number the whole architecture is about and 10000 reads as a mistake.
    void AppendGrouped(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::u32 value) noexcept
    {
        wchar_t digits[16] = {};
        VZ::u32 count = 0;
        do
        {
            digits[count] = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(value % 10u));
            ++count;
            value /= 10u;
        }
        while ((value != 0u) && (count < 16u));

        while (count > 0u)
        {
            --count;

            // One character at a time: digits[] has no NUL between its entries, so
            // appending &digits[count] would append every digit that follows it.
            const wchar_t digit[2] = { digits[count], L'\0' };
            AppendText(buffer, capacity, length, digit);

            if ((count > 0u) && ((count % 3u) == 0u)) AppendText(buffer, capacity, length, L",");
        }
    }

    // One decimal place without <cstdio>: "0.35".
    void AppendFixed2(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::f32 value) noexcept
    {
        if (value < 0.0f) value = 0.0f;
        if (value > 99999.0f) value = 99999.0f;

        const VZ::u32 scaled = static_cast<VZ::u32>(value * 100.0f + 0.5f);
        AppendUnsigned(buffer, capacity, length, scaled / 100u);
        AppendText(buffer, capacity, length, L".");
        const VZ::u32 fraction = scaled % 100u;
        if (fraction < 10u) AppendText(buffer, capacity, length, L"0");
        AppendUnsigned(buffer, capacity, length, fraction);
    }

    // "3.1" or "-3.1": one decimal place with a sign, for a height above or below y = 0.
    void AppendFixed1Signed(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::f32 value) noexcept
    {
        const bool negative = (value < 0.0f);
        if (negative) value = -value;
        if (value > 9999.0f) value = 9999.0f;

        const VZ::u32 scaled = static_cast<VZ::u32>((value * 10.0f) + 0.5f);
        if (negative && (scaled != 0u)) AppendText(buffer, capacity, length, L"-");
        AppendUnsigned(buffer, capacity, length, scaled / 10u);
        AppendText(buffer, capacity, length, L".");
        AppendUnsigned(buffer, capacity, length, scaled % 10u);
    }

    // "terrain: clipmap 58 rect(s) (0:4096 1:3072 ... 8:96 quads) 50624 tris | 79 stitched
    // edge(s) | centre (0.0, -360.0) snapped to 1.0 m | camera (0.0, 6.3, -360.0)", followed
    // by the two level maps - the launch view, where the half-metre block is under the camera
    // on the south beach and the ground coarsens all the way to the 4 km border.
    //
    // The camera in the line is the one the rings were computed from, read back out of the
    // pass: it is RenderCamera::WorldPosition() of the frame just recorded, so "the rings
    // follow the player" is a thing the trace states and not a thing the code is assumed to
    // do. The centre next to it is the camera snapped to 2 * the base level's cell - 1 m on
    // the ground, and coarser only when the altitude bias has moved the whole stack up - the
    // value the geometry is actually built around, printed so a block that moved when it
    // should not have is visible in the trace.
    //
    // The per-level quad counts and the stitch count are what the clipmap *did*: the line
    // is built by the renderer (TerrainSummary) so the trace and the window title cannot
    // describe two different decisions for the same frame. The stitch number is the count
    // of rectangle edges that carry a seam bit - the fixed 2:1 edges between a ring and the
    // one outside it - because a ring that forgot its mask draws a crack and a ring that
    // stitched an internal edge draws a dent, and both would show up here.
    void WriteTerrainLodLine(const VZ::DemoRenderer& renderer) noexcept
    {
        // 384 for the summary and 640 for the whole line: nine rings of histogram is
        // "0:4096 1:3072 ... 8:96", fourteen at the top band, and
        // the summary now also carries the frustum cull's drawn/culled pair (about 50
        // characters), which is what a 512-character line could no longer hold.
        wchar_t summary[384] = {};
        (void)renderer.TerrainSummary(summary, 384);

        wchar_t line[640] = {};
        VZ::u32 length = 0;
        AppendText(line, 640, length, L"terrain: ");
        AppendText(line, 640, length, summary);
        AppendText(line, 640, length, L" | ");
        AppendUnsigned(line, 640, length, renderer.TerrainStitchedEdgeCount());
        AppendText(line, 640, length, L" stitched edge(s) | centre (");
        AppendFixed1Signed(line, 640, length, renderer.TerrainCentreX());
        AppendText(line, 640, length, L", ");
        AppendFixed1Signed(line, 640, length, renderer.TerrainCentreZ());
        // The snap is 2 * the base level's cell, so it travels with the base: 1 m on the
        // ground, 2/4/8/16/32 m at the five altitude bases. Printed from the base in force for
        // the same reason the ladder below is: pinning moves the grid as well as the cells.
        AppendText(line, 640, length, L") snapped to ");
        AppendFixed1Signed(line, 640, length,
                           2.0f * VZ::TerrainDetail::LodCellMetres(renderer.TerrainBaseLodOffset()));
        AppendText(line, 640, length, L" m");
        AppendText(line, 640, length, L" | camera (");
        AppendFixed1Signed(line, 640, length, renderer.TerrainLodCameraX());
        AppendText(line, 640, length, L", ");
        AppendFixed1Signed(line, 640, length, renderer.TerrainLodCameraY());
        AppendText(line, 640, length, L", ");
        AppendFixed1Signed(line, 640, length, renderer.TerrainLodCameraZ());
        AppendText(line, 640, length, L")");
        VZ::StartupTrace::Write(line);
        VZ::StartupTrace::Write(L"\n");

        // The altitude bias, one line below the summary and above the map: how high the
        // camera is over the ground it is looking down at, the base level that bought, and
        // the cell size each ring ended up with. Printed on every run - a frame that did not
        // bias (camera on the ground, pinned level, height field missing and the base field
        // standing in) says so here, in the same place the other frames report the bias.
        {
            wchar_t altitudeLine[384] = {};
            VZ::u32 altitudeLength = 0;
            const bool autoLod = renderer.TerrainAutoLod();
            AppendText(altitudeLine, 384, altitudeLength, L"terrain: base LOD ");
            AppendUnsigned(altitudeLine, 384, altitudeLength, renderer.TerrainBaseLodOffset());
            AppendText(altitudeLine, 384, altitudeLength, autoLod ? L" - camera " : L" (pinned) - camera ");
            AppendFixed1Signed(altitudeLine, 384, altitudeLength, renderer.TerrainAltitudeMetres());
            AppendText(altitudeLine, 384, altitudeLength, L" m above a ");
            AppendFixed1Signed(altitudeLine, 384, altitudeLength, renderer.TerrainGroundMetres());
            AppendText(altitudeLine, 384, altitudeLength, L" m ground at (");
            AppendFixed1Signed(altitudeLine, 384, altitudeLength, renderer.TerrainLodCameraX());
            AppendText(altitudeLine, 384, altitudeLength, L", ");
            AppendFixed1Signed(altitudeLine, 384, altitudeLength, renderer.TerrainLodCameraZ());
            // The ring ladder in force, which is the same ladder in both modes - the base
            // moves, the nine rings do not - so it is printed from the base either way
            // instead of being two different sentences about two different stacks. In
            // centimetres: the finest ring is half a metre, and a ladder that printed
            // "0 m" for the ring the player stands on would be wrong at the one rung that
            // matters most.
            AppendText(altitudeLine, 384, altitudeLength, L") - cells ");
            for (VZ::u32 ring = 0u; ring < VZ::TerrainPass::kLodCount; ++ring)
            {
                if (ring != 0u) AppendText(altitudeLine, 384, altitudeLength, L"/");
                AppendUnsigned(altitudeLine, 384, altitudeLength,
                               static_cast<VZ::u32>(VZ::TerrainDetail::LodCellMetres(
                                   renderer.TerrainBaseLodOffset() + ring) * 100.0f));
            }
            AppendText(altitudeLine, 384, altitudeLength, L" cm, ");
            AppendUnsigned(altitudeLine, 384, altitudeLength, renderer.TerrainTriangleCount());
            AppendText(altitudeLine, 384, altitudeLength, L" tris");
            VZ::StartupTrace::Write(altitudeLine);
            VZ::StartupTrace::Write(L"\n");
        }

        // The map itself, one line below the summary: the level that covers each of the 64
        // blocks of the field, row by row from the southern edge. Over a 4 km field a block is
        // 512 m, so this line is a map of the *world* - where the coarse rings are, and that
        // they moved with the camera - which is what CI compares between two runs started in
        // opposite corners.
        wchar_t grid[128] = {};
        (void)renderer.TerrainLevelGrid(grid, 128);
        wchar_t gridLine[192] = {};
        VZ::u32 gridLength = 0;
        AppendText(gridLine, 192, gridLength, L"terrain: levels ");
        AppendText(gridLine, 192, gridLength, grid);
        AppendText(gridLine, 192, gridLength, L" (whole field, 512 m blocks, south row first, -x to +x)");
        VZ::StartupTrace::Write(gridLine);
        VZ::StartupTrace::Write(L"\n");

        // ...and the same question asked over the camera's own 256 m window in 32 m blocks,
        // because "the half-metre ring is under the player" is the property a 512 m block
        // cannot show. Together the two lines are the whole claim: the stack is fine where
        // the eye is and coarse where it is not, and it follows the eye.
        // Not `near`: windows.h still defines `near` and `far` as empty macros for the sake
        // of 16-bit source, so a local called near is a local with no name at all.
        wchar_t nearGrid[128] = {};
        (void)renderer.TerrainNearGrid(nearGrid, 128);
        wchar_t nearLine[192] = {};
        VZ::u32 nearLength = 0;
        AppendText(nearLine, 192, nearLength, L"terrain: near ");
        AppendText(nearLine, 192, nearLength, nearGrid);
        AppendText(nearLine, 192, nearLength, L" (camera window, 32 m blocks, south row first, -x to +x)");
        VZ::StartupTrace::Write(nearLine);
        VZ::StartupTrace::Write(L"\n");
    }

    // ---------------------------------------------------------------------------
    // --terrain-lod-test: the clipmap, proven without a device
    // ---------------------------------------------------------------------------
    //
    // CI runs on windows-latest, which has no D3D12 device; --frames exits after a fixed
    // number of frames and prints the same trace under WARP. So the properties this
    // architecture exists for are checked here, on the CPU, from the same TerrainPass the
    // GPU reads its constants from - the rectangle list *is* the draw list, so a proof about
    // the list is a proof about the picture.
    //
    // What is proven, and why each one is worth a test rather than a comment:
    //
    //   snapping   the centre is a multiple of 2 * the base cell and within one of those
    //              cells of the camera, so a moving camera cannot make the grid slide by
    //              less than a cell; and the LOD 0 block covers the camera, which is the
    //              one thing the player would
    //              notice (the ground under them coarsening is a visible pop).
    //   coverage   the rectangles tile the field exactly once: 4 000+ probe points, each in
    //              exactly one rectangle, and that rectangle's level equals LevelAt's
    //              answer. A gap is a hole in the ground; an overlap is a seam drawn twice
    //              with two different heights.
    //   seams      every stitched edge is on a ring boundary strictly inside the field, and
    //              no internal edge is stitched. That is the fixed 2:1 rule: the mask is a
    //              property of the ring, so an internal edge carrying one would be a dent
    //              in the middle of a ring, and a boundary edge missing one would be a crack.
    //   walk       a 350 m diagonal walk in half-metre steps: the camera never leaves the
    //              LOD 0 block, the level under it is always 0, the centre only ever moves
    //              in whole 16 m cells, and the tiling stays exact the whole way.
    //   pinned     '1'..'4' move the whole stack's base level: the same rings, restitched,
    //              with strictly fewer triangles and rectangles at each step and 'L' giving
    //              the base back to the altitude.
    //
    // A failure prints the line with a FAILED suffix and makes the process exit with 65, so
    // a stale assertion cannot pass quietly.

    struct TerrainLodProbe
    {
        const wchar_t* Name;
        VZ::f32 X;
        VZ::f32 Z;
    };

    // True when the half-open box [OriginX, OriginX + QuadsX * cell) x [min Z, max Z) holds
    // the point. Half-open is what makes "exactly one rectangle" well defined on the shared
    // edges, which every probe point would otherwise count twice.
    bool RectContains(const VZ::TerrainPass::Rect& rect, VZ::f32 x, VZ::f32 z) noexcept
    {
        const VZ::f32 maxX = rect.OriginX + (static_cast<VZ::f32>(rect.QuadsX) * rect.CellSize);
        const VZ::f32 maxZ = rect.OriginZ + (static_cast<VZ::f32>(rect.QuadsZ) * rect.CellSize);
        return (x >= rect.OriginX) && (x < maxX) && (z >= rect.OriginZ) && (z < maxZ);
    }

    // The seam bits a rectangle must carry, derived from the ring it belongs to rather than
    // from the pass: an edge is stitched exactly when it lies on the square that bounds this
    // ring, a coarser ring exists outside it, and that edge is inside the field (a clip cut
    // at the field border is not a seam - there is no neighbour out there).
    // `base` is the level the stack started at this frame - 0 on the ground, 1..3 once the
    // altitude bias or a pinned level has shifted the rings up - and it is needed because a
    // rectangle carries the *level* it is drawn at, not the ring it belongs to: at a base of
    // 1 the block under the camera is ring 0 at level 1, and its seam square is still ring
    // 0's 32 m one. So the ring is level minus base, and "the outermost ring has nobody
    // outside it" stays a statement about the stack of 8 instead of about the number 3.
    VZ::u32 ExpectedStitchMask(const VZ::TerrainPass::Rect& rect, VZ::f32 centreX, VZ::f32 centreZ,
                               VZ::u32 base) noexcept
    {
        const VZ::u32 ring = rect.Lod - base;
        if (ring >= (VZ::TerrainPass::kLodCount - 1u)) return 0u;

        // `centreX`/`centreZ` are *this ring's* snapped centre, not the clipmap's: the
        // square the seam sits on is the ring's own, and since every ring now snaps the
        // camera to its own grid, an edge measured from the block's centre would be a test
        // of a square the ring does not draw.

        // The square this ring bounds is measured at the *level* it is drawn at: ring 0 at
        // base 1 is 32 cells of 4 m, i.e. 128 m across, not 64. RingHalfMetres takes a level,
        // so the level is what it is given - passing the ring index would be right only on
        // the ground, which is exactly the kind of mistake this test exists to make loud.
        const VZ::f32 half = VZ::TerrainDetail::RingHalfMetres(rect.Lod);
        const VZ::f32 extent = VZ::TerrainPass::kHalfExtent;
        const VZ::f32 maxX = rect.OriginX + (static_cast<VZ::f32>(rect.QuadsX) * rect.CellSize);
        const VZ::f32 maxZ = rect.OriginZ + (static_cast<VZ::f32>(rect.QuadsZ) * rect.CellSize);

        VZ::u32 mask = 0u;
        if ((maxZ == centreZ + half) && ((centreZ + half) < extent)) mask |= VZ::TerrainDetail::kStitchPositiveZ;
        if ((rect.OriginZ == centreZ - half) && ((centreZ - half) > -extent)) mask |= VZ::TerrainDetail::kStitchNegativeZ;
        if ((maxX == centreX + half) && ((centreX + half) < extent)) mask |= VZ::TerrainDetail::kStitchPositiveX;
        if ((rect.OriginX == centreX - half) && ((centreX - half) > -extent)) mask |= VZ::TerrainDetail::kStitchNegativeX;
        return mask;
    }

    VZ::u32 RunTerrainLodCentre(const TerrainLodProbe& probe) noexcept
    {
        VZ::u32 failures = 0u;

        const VZ::f32 camera[3] = { probe.X, VZ::TerrainPass::SampleHeight(probe.X, probe.Z) + 2.0f, probe.Z };
        VZ::TerrainPass terrain;
        terrain.UpdateLods(camera);

        // (0) the rings were computed from the position that was passed in - the check that
        //     fails first if someone hands UpdateLods a camera-relative (0, 0, 0).
        const VZ::f32 dx = terrain.LodCameraX() - camera[0];
        const VZ::f32 dy = terrain.LodCameraY() - camera[1];
        const VZ::f32 dz = terrain.LodCameraZ() - camera[2];
        if (((dx * dx) + (dy * dy) + (dz * dz)) > 1.0e-6f) ++failures;

        // (1) the centre is on the base level's snap grid and clamped inside the field.
        //     The grid is 2 * the base cell - 1 m on the ground, 2/4/8 m when the altitude
        //     bias has lifted the stack - so it is read from the base, not from kSnapMetres:
        //     a frame at 200 m that snapped to 1 m would pass a test of the wrong grid.
        const VZ::f32 snap = VZ::TerrainDetail::SnapMetres(terrain.BaseLodOffset());
        const VZ::f32 cellsX = terrain.CentreX() / snap;
        const VZ::f32 cellsZ = terrain.CentreZ() / snap;
        bool onGrid = (cellsX == static_cast<VZ::f32>(static_cast<int>(cellsX))) &&
                      (cellsZ == static_cast<VZ::f32>(static_cast<int>(cellsZ)));
        if (!onGrid) ++failures;
        if ((VZ::TerrainDetail::Abs(terrain.CentreX()) > VZ::TerrainPass::kHalfExtent) ||
            (VZ::TerrainDetail::Abs(terrain.CentreZ()) > VZ::TerrainPass::kHalfExtent)) ++failures;

        // (2) and within half a snap cell of the camera - the snapped grid follows the
        //     player instead of the player following the grid.
        const VZ::f32 offsetX = probe.X - terrain.CentreX();
        const VZ::f32 offsetZ = probe.Z - terrain.CentreZ();
        const bool close = (VZ::TerrainDetail::Abs(offsetX) <= (snap * 0.5f)) &&
                           (VZ::TerrainDetail::Abs(offsetZ) <= (snap * 0.5f));
        if (!close) ++failures;

        // (2b) and every *ring* is on its own 2 * cell grid and within half of one of those
        //      cells of the camera. This is the per-ring half of the same sentence: a ring
        //      that snapped to the block's metre would be the bug the far mountains showed -
        //      nine rings sliding together under a camera that only ever moved a metre.
        VZ::u32 ringsOnGrid = 0u;
        for (VZ::u32 ring = 0; ring < VZ::TerrainPass::kLodCount; ++ring)
        {
            const VZ::u32 lod = ring + terrain.BaseLodOffset();
            const VZ::f32 ringSnap = VZ::TerrainDetail::RingSnapMetres(lod);
            const VZ::f32 gridX = terrain.RingCentreX(ring) / ringSnap;
            const VZ::f32 gridZ = terrain.RingCentreZ(ring) / ringSnap;
            const bool onRingGrid = (gridX == static_cast<VZ::f32>(static_cast<int>(gridX))) &&
                                    (gridZ == static_cast<VZ::f32>(static_cast<int>(gridZ)));
            const bool nearCamera = (VZ::TerrainDetail::Abs(probe.X - terrain.RingCentreX(ring)) <= (ringSnap * 0.5f)) &&
                                    (VZ::TerrainDetail::Abs(probe.Z - terrain.RingCentreZ(ring)) <= (ringSnap * 0.5f));
            if (!onRingGrid || !nearCamera) ++failures;
            if (onRingGrid && nearCamera) ++ringsOnGrid;
        }

        // (3) the LOD 0 block covers the camera, and the level map agrees.
        bool covered = false;
        for (VZ::u32 index = 0; index < terrain.RectCount(); ++index)
        {
            const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
            if ((rect.Lod == 0u) && RectContains(rect, probe.X, probe.Z)) covered = true;
        }
        if (!covered) ++failures;
        if (!terrain.CameraOverCentreBlock()) ++failures;
        const VZ::u32 levelUnderCamera = terrain.LevelAt(probe.X, probe.Z);
        if (levelUnderCamera != 0u) ++failures;

        wchar_t line[320] = {};
        VZ::u32 length = 0;
        AppendText(line, 320, length, L"terrain-lod-test: centre - ");
        AppendText(line, 320, length, probe.Name);
        AppendText(line, 320, length, L", camera (");
        AppendFixed1Signed(line, 320, length, probe.X);
        AppendText(line, 320, length, L", ");
        AppendFixed1Signed(line, 320, length, probe.Z);
        AppendText(line, 320, length, L") snapped to (");
        AppendFixed1Signed(line, 320, length, terrain.CentreX());
        AppendText(line, 320, length, L", ");
        AppendFixed1Signed(line, 320, length, terrain.CentreZ());
        AppendText(line, 320, length, L"), off by (");
        AppendFixed1Signed(line, 320, length, offsetX);
        AppendText(line, 320, length, L", ");
        AppendFixed1Signed(line, 320, length, offsetZ);
        AppendText(line, 320, length, L") m, LOD 0 block covers the camera, level under it ");
        AppendUnsigned(line, 320, length, levelUnderCamera);
        AppendText(line, 320, length, L", ");
        AppendUnsigned(line, 320, length, ringsOnGrid);
        AppendText(line, 320, length, L" ring(s) on their own grid");
        AppendText(line, 320, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    VZ::u32 RunTerrainLodCoverage(const TerrainLodProbe& probe) noexcept
    {
        const VZ::f32 camera[3] = { probe.X, VZ::TerrainPass::SampleHeight(probe.X, probe.Z) + 2.0f, probe.Z };
        VZ::TerrainPass terrain;
        terrain.UpdateLods(camera);

        // Probes on a 7.3 m lattice pushed 0.37 m off the axes, so no probe sits on a
        // rectangle edge by accident and every cell size (0.5, 1, 2, 4, 8, 16, 32, 64, 128)
        // is hit inside as well as across. ~315 000 points over up to 65 rectangles: a hole
        // or an overlap of one cell would be found by dozens of them. 7.3 is coprime with
        // every cell size in the stack, which is what stops the lattice from tiling the
        // rectangles it is meant to find the edges of.
        const VZ::f32 extent = VZ::TerrainPass::kHalfExtent;
        const VZ::f32 step = 7.3f;
        const VZ::f32 bias = 0.37f;

        VZ::u32 probes = 0u;
        VZ::u32 gaps = 0u;
        VZ::u32 overlaps = 0u;
        VZ::u32 wrongLevel = 0u;
        VZ::u32 badVertices = 0u;

        for (VZ::f32 z = (-extent + bias); z < extent; z += step)
        {
            for (VZ::f32 x = (-extent + bias); x < extent; x += step)
            {
                ++probes;
                VZ::u32 hits = 0u;
                VZ::u32 hitLod = 0u;
                for (VZ::u32 index = 0; index < terrain.RectCount(); ++index)
                {
                    const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
                    if (!RectContains(rect, x, z)) continue;
                    ++hits;
                    hitLod = rect.Lod;
                }
                if (hits == 0u) ++gaps;
                if (hits > 1u) ++overlaps;
                if ((hits == 1u) && (hitLod != terrain.LevelAt(x, z))) ++wrongLevel;
            }
        }

        // Every rectangle is a whole number of 6-vertex quads, and it lands on the field to
        // within one of its own cells: the clip rounds *outward* to the ring's grid (that is
        // what keeps a snapped centre and a 256 m cell compatible), so a rectangle may hang
        // over the border by less than a cell and may never stop short of it.
        for (VZ::u32 index = 0; index < terrain.RectCount(); ++index)
        {
            const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
            if (rect.VertexCount != (6u * (rect.QuadsX + 2u) * (rect.QuadsZ + 2u))) ++badVertices;
            const VZ::f32 maxX = rect.OriginX + (static_cast<VZ::f32>(rect.QuadsX) * rect.CellSize);
            const VZ::f32 maxZ = rect.OriginZ + (static_cast<VZ::f32>(rect.QuadsZ) * rect.CellSize);
            const VZ::f32 slack = rect.CellSize;
            if ((rect.OriginX < (-extent - slack)) || (rect.OriginZ < (-extent - slack)) ||
                (maxX > (extent + slack)) || (maxZ > (extent + slack)) ||
                (rect.QuadsX == 0u) || (rect.QuadsZ == 0u)) ++badVertices;
        }

        const VZ::u32 failures = gaps + overlaps + wrongLevel + badVertices;
        wchar_t line[320] = {};
        VZ::u32 length = 0;
        AppendText(line, 320, length, L"terrain-lod-test: coverage - ");
        AppendUnsigned(line, 320, length, terrain.RectCount());
        AppendText(line, 320, length, L" rect(s) tile the ");
        AppendUnsigned(line, 320, length, static_cast<VZ::u32>(extent * 2.0f));
        AppendText(line, 320, length, L" m field exactly once at ");
        AppendUnsigned(line, 320, length, probes);
        AppendText(line, 320, length, L" probe(s): ");
        AppendUnsigned(line, 320, length, gaps);
        AppendText(line, 320, length, L" gap(s), ");
        AppendUnsigned(line, 320, length, overlaps);
        AppendText(line, 320, length, L" overlap(s), ");
        AppendUnsigned(line, 320, length, wrongLevel);
        AppendText(line, 320, length, L" level mismatch(es), ");
        AppendUnsigned(line, 320, length, badVertices);
        AppendText(line, 320, length, L" bad bounds");
        AppendText(line, 320, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    VZ::u32 RunTerrainLodSeams(const TerrainLodProbe& probe) noexcept
    {
        const VZ::f32 camera[3] = { probe.X, VZ::TerrainPass::SampleHeight(probe.X, probe.Z) + 2.0f, probe.Z };
        VZ::TerrainPass terrain;
        terrain.UpdateLods(camera);

        VZ::u32 edges = 0u;
        VZ::u32 wrong = 0u;
        for (VZ::u32 index = 0; index < terrain.RectCount(); ++index)
        {
            const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
            const VZ::u32 expected = ExpectedStitchMask(rect, terrain.RingCentreX(rect.Ring),
                                                        terrain.RingCentreZ(rect.Ring),
                                                        terrain.BaseLodOffset());
            if (rect.StitchMask != expected) ++wrong;

            const VZ::u32 mask = rect.StitchMask;
            edges += ((mask & VZ::TerrainDetail::kStitchPositiveZ) != 0u) ? 1u : 0u;
            edges += ((mask & VZ::TerrainDetail::kStitchNegativeZ) != 0u) ? 1u : 0u;
            edges += ((mask & VZ::TerrainDetail::kStitchPositiveX) != 0u) ? 1u : 0u;
            edges += ((mask & VZ::TerrainDetail::kStitchNegativeX) != 0u) ? 1u : 0u;
        }

        // The counter the trace prints is the same number the draw loop uses.
        if (edges != terrain.StitchedEdgeCount()) ++wrong;

        const VZ::u32 failures = wrong;
        wchar_t line[288] = {};
        VZ::u32 length = 0;
        AppendText(line, 288, length, L"terrain-lod-test: seams - ");
        AppendUnsigned(line, 288, length, edges);
        AppendText(line, 288, length, L" stitched edge(s) over ");
        AppendUnsigned(line, 288, length, terrain.RectCount());
        AppendText(line, 288, length, L" rect(s), all on a ring boundary inside the field, ");
        AppendUnsigned(line, 288, length, wrong);
        AppendText(line, 288, length, L" wrong");
        AppendText(line, 288, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // A walk from the south-west corner to the north-east one, a metre per step, is the
    // cheap version of the flight the user is asked to do by hand: it crosses all eight ring
    // boundaries twice per axis and every snap line in the field - 3 800 of them per axis
    // now that the block snaps to a metre - and it is where a snapping mistake would show
    // up as the block leaving the camera behind. One metre per step is exactly the block's
    // snap, so every step is a step across a grid line: the harshest case the clipmap has,
    // and the one the geomorph exists for.
    //
    // Every ring snaps to two of its *own* cells now, so the walk is also where the property
    // that fix exists for is counted: ring r may only move on its own 2 * cell grid, which
    // makes the stack 3 800 / 1 900 / 950 / 476 / 238 / 118 / 60 / 30 / 14 moves over the
    // same 3.8 km - each ring standing still exactly as often as it should be. A ring that
    // moved once per metre again, or a hole that stopped being the parent's square, fails
    // here before it can swim on a GPU nobody in CI is watching.
    VZ::u32 RunTerrainLodWalk() noexcept
    {
        VZ::TerrainPass terrain;

        const VZ::f32 start = -1900.0f;
        const VZ::f32 finish = 1900.0f;
        const VZ::f32 step = 1.0f;
        const VZ::u32 steps = static_cast<VZ::u32>(((finish - start) / step) + 0.5f);
        const VZ::f32 extent = VZ::TerrainPass::kHalfExtent;

        VZ::u32 leftBlock = 0u;
        VZ::u32 wrongLevel = 0u;
        VZ::u32 badCentre = 0u;
        VZ::u32 coverageMisses = 0u;
        VZ::u32 centreMoves = 0u;

        // Per ring: how often its own snapped centre moved, whether it stayed on its own
        // 2 * cell grid, and whether its hole was the parent's square moved by at most one
        // cell. Those three are the whole of per-ring snapping.
        VZ::u32 ringMoves[VZ::TerrainPass::kLodCount] = {};
        VZ::u32 badRingGrid = 0u;
        VZ::u32 badHole = 0u;
        VZ::u32 badRectLattice = 0u;
        VZ::u32 rampMisses = 0u;
        VZ::u32 farthestHole = 0u;
        VZ::f32 lastRingX[VZ::TerrainPass::kLodCount] = {};
        VZ::f32 lastRingZ[VZ::TerrainPass::kLodCount] = {};

        VZ::f32 lastCentreX = 0.0f;
        VZ::f32 lastCentreZ = 0.0f;
        bool haveLast = false;

        // Nine probes: the four field corners, the four edge midpoints and the middle. Fixed
        // points, so every step asks the same question of a different rectangle list.
        const VZ::f32 probes[9][2] = {
            { -extent + 0.37f, -extent + 0.37f }, { 0.0f, -extent + 0.37f }, { extent - 0.37f, -extent + 0.37f },
            { -extent + 0.37f, 0.0f },            { 0.0f, 0.0f },            { extent - 0.37f, 0.0f },
            { -extent + 0.37f, extent - 0.37f },  { 0.0f, extent - 0.37f },  { extent - 0.37f, extent - 0.37f },
        };

        for (VZ::u32 index = 0; index <= steps; ++index)
        {
            // Exact metres, not a lerp: index / steps is not representable, so a lerp puts the
            // camera a hair off every whole metre, and whether that hair lands above or below
            // a half-cell decides a tie in the snap - which is how the 8 m ring counted 475
            // moves in Release and 476 in Debug for the same walk. start + step * index is
            // exact in f32 for these numbers, so both configurations ask the same question.
            const VZ::f32 x = start + (step * static_cast<VZ::f32>(index));
            const VZ::f32 z = x;
            const VZ::f32 camera[3] = { x, VZ::TerrainPass::SampleHeight(x, z) + 2.0f, z };
            terrain.UpdateLods(camera);

            if (!terrain.CameraOverCentreBlock()) ++leftBlock;
            if (terrain.LevelAt(x, z) != 0u) ++wrongLevel;

            // The walk never leaves the ground band, so the snap here is the ground's 1 m
            // grid - read from the pass rather than assumed, because a walk that crossed
            // 20 m of altitude would be walking a different grid.
            const VZ::f32 snap = VZ::TerrainDetail::SnapMetres(terrain.BaseLodOffset());
            const VZ::f32 cellsX = terrain.CentreX() / snap;
            const VZ::f32 cellsZ = terrain.CentreZ() / snap;
            if ((cellsX != static_cast<VZ::f32>(static_cast<int>(cellsX))) ||
                (cellsZ != static_cast<VZ::f32>(static_cast<int>(cellsZ)))) ++badCentre;

            if (haveLast)
            {
                const VZ::f32 jumpX = VZ::TerrainDetail::Abs(terrain.CentreX() - lastCentreX);
                const VZ::f32 jumpZ = VZ::TerrainDetail::Abs(terrain.CentreZ() - lastCentreZ);
                if ((jumpX > (snap + 0.001f)) || (jumpZ > (snap + 0.001f))) ++badCentre;
                if ((jumpX > 0.0f) || (jumpZ > 0.0f)) ++centreMoves;
            }
            // The first step is the reference, not a move: if it were counted, every ring
            // would report one move more than it made, and the 3 800 / 1 900 / ... ladder
            // the line publishes would be 3 801 / 1 901 / ...
            const bool havePrevious = haveLast;
            lastCentreX = terrain.CentreX();
            lastCentreZ = terrain.CentreZ();
            haveLast = true;

            for (VZ::u32 ring = 0; ring < VZ::TerrainPass::kLodCount; ++ring)
            {
                const VZ::u32 lod = ring + terrain.BaseLodOffset();
                const VZ::f32 ringSnap = VZ::TerrainDetail::RingSnapMetres(lod);
                const VZ::f32 gridX = terrain.RingCentreX(ring) / ringSnap;
                const VZ::f32 gridZ = terrain.RingCentreZ(ring) / ringSnap;
                if ((gridX != static_cast<VZ::f32>(static_cast<int>(gridX))) ||
                    (gridZ != static_cast<VZ::f32>(static_cast<int>(gridZ)))) ++badRingGrid;
                if (havePrevious && ((terrain.RingCentreX(ring) != lastRingX[ring]) ||
                                     (terrain.RingCentreZ(ring) != lastRingZ[ring]))) ++ringMoves[ring];
                lastRingX[ring] = terrain.RingCentreX(ring);
                lastRingZ[ring] = terrain.RingCentreZ(ring);

                if (ring == 0u) continue;

                // The hole is the parent's square: one parent cell is half of ours, so the
                // offset in *our* cells is 0 or exactly one, and never anything else.
                const VZ::f32 cell = VZ::TerrainDetail::LodCellMetres(lod);
                const VZ::f32 holeX = (terrain.RingCentreX(ring - 1u) - terrain.RingCentreX(ring)) / cell;
                const VZ::f32 holeZ = (terrain.RingCentreZ(ring - 1u) - terrain.RingCentreZ(ring)) / cell;
                const VZ::f32 absHoleX = (holeX < 0.0f) ? -holeX : holeX;
                const VZ::f32 absHoleZ = (holeZ < 0.0f) ? -holeZ : holeZ;
                if ((absHoleX > 1.0f) || (absHoleZ > 1.0f)) ++badHole;
                if (absHoleX > static_cast<VZ::f32>(farthestHole)) farthestHole = static_cast<VZ::u32>(absHoleX);
                if (absHoleZ > static_cast<VZ::f32>(farthestHole)) farthestHole = static_cast<VZ::u32>(absHoleZ);
            }

            // Every rectangle is placed on its own ring's lattice, and says so: the origin it
            // was clipped to and the CellOffsetX/Z the shader blends with are the same cell.
            for (VZ::u32 rectIndex = 0; rectIndex < terrain.RectCount(); ++rectIndex)
            {
                const VZ::TerrainPass::Rect& rect = terrain.GetRect(rectIndex);
                const VZ::f32 latticeX = (rect.OriginX - terrain.RingCentreX(rect.Ring)) / rect.CellSize;
                const VZ::f32 latticeZ = (rect.OriginZ - terrain.RingCentreZ(rect.Ring)) / rect.CellSize;
                if ((latticeX != static_cast<VZ::f32>(static_cast<int>(latticeX))) ||
                    (latticeZ != static_cast<VZ::f32>(static_cast<int>(latticeZ)))) ++badRectLattice;
                if ((rect.CellOffsetX != static_cast<VZ::i32>(latticeX)) ||
                    (rect.CellOffsetZ != static_cast<VZ::i32>(latticeZ))) ++badRectLattice;

                // The ramp, measured the way the shader measures it: from the camera, over
                // this rectangle's four corners. A corner on the ring's outer edge has to be
                // past the end of the ramp (so the edge is fully morphed and meets the
                // neighbour's surface exactly), and a corner on the hole's edge has to be
                // before its start (so the ring hands the finer ring its exact height).
                // Between the two the ramp is free to slide - that sliding is the whole
                // point of measuring from the camera - so these are the two properties of it
                // that can be checked, and the two a wrong ramp breaks.
                const VZ::f32 half = VZ::TerrainDetail::RingHalfMetres(rect.Lod);
                const VZ::f32 holeHalf = half * 0.5f;
                const VZ::f32 farX = rect.OriginX + (static_cast<VZ::f32>(rect.QuadsX) * rect.CellSize);
                const VZ::f32 farZ = rect.OriginZ + (static_cast<VZ::f32>(rect.QuadsZ) * rect.CellSize);
                const VZ::f32 cornerX[4] = { rect.OriginX, farX, rect.OriginX, farX };
                const VZ::f32 cornerZ[4] = { rect.OriginZ, rect.OriginZ, farZ, farZ };
                const VZ::f32 ringX = terrain.RingCentreX(rect.Ring);
                const VZ::f32 ringZ = terrain.RingCentreZ(rect.Ring);
                const VZ::u32 parent = (rect.Ring > 0u) ? (rect.Ring - 1u) : 0u;
                const VZ::f32 holeX = terrain.RingCentreX(parent);
                const VZ::f32 holeZ = terrain.RingCentreZ(parent);
                for (VZ::u32 corner = 0u; corner < 4u; ++corner)
                {
                    const VZ::f32 spanX = VZ::TerrainDetail::Abs(cornerX[corner] - ringX);
                    const VZ::f32 spanZ = VZ::TerrainDetail::Abs(cornerZ[corner] - ringZ);
                    const VZ::f32 fromCentre = (spanX > spanZ) ? spanX : spanZ;
                    const VZ::f32 toCameraX = VZ::TerrainDetail::Abs(cornerX[corner] - x);
                    const VZ::f32 toCameraZ = VZ::TerrainDetail::Abs(cornerZ[corner] - z);
                    const VZ::f32 toCamera = (toCameraX > toCameraZ) ? toCameraX : toCameraZ;
                    if ((fromCentre >= (half - 0.001f)) &&
                        (toCamera < (rect.MorphEndMetres - 0.001f))) ++rampMisses;
                    if (rect.Ring == 0u) continue;   // the block has no hole to hand anything to
                    const VZ::f32 toHoleX = VZ::TerrainDetail::Abs(cornerX[corner] - holeX);
                    const VZ::f32 toHoleZ = VZ::TerrainDetail::Abs(cornerZ[corner] - holeZ);
                    const VZ::f32 toHole = (toHoleX > toHoleZ) ? toHoleX : toHoleZ;
                    // Equality, not a bound: the hole's edge is the corners exactly one
                    // half-width from the parent's centre. Anything farther out is on the
                    // ring's outer edge and has already been asked the other question.
                    if ((toHole >= (holeHalf - 0.001f)) && (toHole <= (holeHalf + 0.001f)) &&
                        (toCamera > (rect.MorphStartMetres + 0.001f))) ++rampMisses;
                }
            }

            for (VZ::u32 probe = 0; probe < 9u; ++probe)
            {
                VZ::u32 hits = 0u;
                for (VZ::u32 rectIndex = 0; rectIndex < terrain.RectCount(); ++rectIndex)
                {
                    if (RectContains(terrain.GetRect(rectIndex), probes[probe][0], probes[probe][1])) ++hits;
                }
                if (hits != 1u) ++coverageMisses;
            }
        }

        const VZ::u32 failures = leftBlock + wrongLevel + badCentre + coverageMisses +
                                 badRingGrid + badHole + badRectLattice + rampMisses;
        wchar_t line[384] = {};
        VZ::u32 length = 0;
        AppendText(line, 384, length, L"terrain-lod-test: walk - ");
        AppendUnsigned(line, 384, length, steps + 1u);
        AppendText(line, 384, length, L" step(s) of ");
        AppendFixed1Signed(line, 384, length, step);
        AppendText(line, 384, length, L" m from (");
        AppendFixed1Signed(line, 384, length, start);
        AppendText(line, 384, length, L", ");
        AppendFixed1Signed(line, 384, length, start);
        AppendText(line, 384, length, L") to (");
        AppendFixed1Signed(line, 384, length, finish);
        AppendText(line, 384, length, L", ");
        AppendFixed1Signed(line, 384, length, finish);
        AppendText(line, 384, length, L"): ");
        AppendUnsigned(line, 384, length, leftBlock);
        AppendText(line, 384, length, L" step(s) off the LOD 0 block, ");
        AppendUnsigned(line, 384, length, wrongLevel);
        AppendText(line, 384, length, L" wrong level(s), ");
        AppendUnsigned(line, 384, length, coverageMisses);
        AppendText(line, 384, length, L" coverage miss(es), ");
        AppendUnsigned(line, 384, length, centreMoves);
        AppendText(line, 384, length, L" block move(s), rings moved ");
        for (VZ::u32 ring = 0; ring < VZ::TerrainPass::kLodCount; ++ring)
        {
            if (ring != 0u) AppendText(line, 384, length, L"/");
            AppendUnsigned(line, 384, length, ringMoves[ring]);
        }
        AppendText(line, 384, length, L" time(s), ");
        AppendUnsigned(line, 384, length, farthestHole);
        AppendText(line, 384, length, L" cell hole offset at most, ");
        AppendUnsigned(line, 384, length, badRingGrid + badHole + badRectLattice);
        AppendText(line, 384, length, L" ring violation(s), ");
        AppendUnsigned(line, 384, length, rampMisses);
        AppendText(line, 384, length, L" edge ramp miss(es)");
        AppendText(line, 384, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // '1'..'4' pin the *base* level of the stack, and this is the whole of what that means:
    // the eight rings stay, they still stitch, the block under the camera and every ring above
    // it move up one level at a time, and the same camera costs strictly fewer triangles and
    // strictly fewer rectangles at each step. 'L' must hand the base back to the altitude -
    // which at 2 m over the ground is 0, i.e. exactly the stack pin 0 drew.
    VZ::u32 RunTerrainLodPinned() noexcept
    {
        const VZ::f32 camera[3] = { 12.0f, VZ::TerrainPass::SampleHeight(12.0f, -37.0f) + 2.0f, -37.0f };
        VZ::TerrainPass terrain;
        terrain.UpdateLods(camera);

        VZ::u32 failures = 0u;
        VZ::u32 tris[4] = {};
        VZ::u32 rects[4] = {};

        for (VZ::u32 lod = 0; lod < 4u; ++lod)
        {
            if (!terrain.SetLod(lod)) ++failures;
            terrain.UpdateLods(camera);

            if (terrain.PinnedLod() != lod) ++failures;
            if (terrain.AutoLod()) ++failures;
            if (terrain.BaseLodOffset() != lod) ++failures;
            if (terrain.LevelAt(camera[0], camera[2]) != lod) ++failures;
            if (terrain.RectCount() <= 1u) ++failures;         // the rings are still there
            if (terrain.StitchedEdgeCount() == 0u) ++failures; // and still stitched
            if (!terrain.CameraOverCentreBlock()) ++failures;

            const VZ::TerrainPass::Rect& block = terrain.GetRect(0u);
            if (block.Lod != lod) ++failures;
            if (block.CellSize != VZ::TerrainDetail::LodCellMetres(lod)) ++failures;

            tris[lod] = terrain.TriangleCount();
            rects[lod] = terrain.RectCount();
            if ((lod != 0u) && (tris[lod] >= tris[lod - 1u])) ++failures;
            if ((lod != 0u) && (rects[lod] >= rects[lod - 1u])) ++failures;
        }

        // 'L' is SetAutoLod(true), not SetLod(kLodCount): a level that does not exist is not a
        // mode, and the pass refuses it rather than silently clamping to the altitude maximum.
        if (terrain.SetLod(VZ::TerrainPass::kLodCount)) ++failures;
        if (terrain.SetLod(VZ::TerrainPass::kMaxLod)) ++failures;
        terrain.SetAutoLod(true);
        if (!terrain.AutoLod()) ++failures;
        terrain.UpdateLods(camera);
        if (terrain.BaseLodOffset() != 0u) ++failures;
        if (terrain.RectCount() != rects[0]) ++failures;
        if (terrain.TriangleCount() != tris[0]) ++failures;
        if (terrain.LevelAt(camera[0], camera[2]) != 0u) ++failures;

        wchar_t line[320] = {};
        VZ::u32 length = 0;
        AppendText(line, 320, length, L"terrain-lod-test: pinned - base LOD 0..3 over one camera: ");
        for (VZ::u32 lod = 0; lod < 4u; ++lod)
        {
            if (lod != 0u) AppendText(line, 320, length, L" / ");
            AppendUnsigned(line, 320, length, tris[lod]);
        }
        AppendText(line, 320, length, L" tris in ");
        for (VZ::u32 lod = 0; lod < 4u; ++lod)
        {
            if (lod != 0u) AppendText(line, 320, length, L" / ");
            AppendUnsigned(line, 320, length, rects[lod]);
        }
        AppendText(line, 320, length, L" rect(s), the rings kept and restitched, and L restored auto at base 0");
        AppendText(line, 320, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // The altitude bias: the level the ground is drawn at follows how far the camera is
    // above it. Six cameras on the launch view's column, one in the middle of each band -
    // 10 m up (under 20) is the finest level, 30 m one coarser, then 60, 120, 200 and 300 m
    // for bands two through five - and each must show the block at that level with that
    // level's cell, no rectangle finer than the block, the field tiled exactly once, and
    // strictly fewer triangles than the band below it. Then the two statements the feature
    // has to keep: at 200 m a pinned level ignores the altitude completely, and the highest
    // band still tiles the field exactly once with its own ring structure. The threshold
    // values themselves are not tested here - they are static_asserts in TerrainPass.h.
    VZ::u32 RunTerrainAltitudeBias() noexcept
    {
        // Mid-band altitudes, not the thresholds themselves: the altitude the pass reports
        // is (ground + h) - ground, which rounding can move by an ulp, and a camera sitting
        // exactly on 20 m by construction would be a test of float addition. The thresholds
        // are pinned exactly where they belong - as static_asserts in TerrainPass.h.
        static const VZ::f32 altitudes[] = { 10.0f, 30.0f, 60.0f, 120.0f, 200.0f, 300.0f };
        static const VZ::u32 expectedBands[] = { 0u, 1u, 2u, 3u, 4u, 5u };

        const VZ::f32 ground = VZ::TerrainPass::SampleHeight(0.0, -124.0);
        VZ::u32 failures = 0u;
        VZ::u32 tris[6] = {};
        VZ::u32 rects[6] = {};

        for (VZ::u32 band = 0u; band < 6u; ++band)
        {
            VZ::TerrainPass terrain;
            const VZ::f32 camera[3] = { 0.0f, ground + altitudes[band], -124.0f };
            terrain.UpdateLods(camera);

            if (terrain.BaseLodOffset() != expectedBands[band]) ++failures;
            const VZ::f32 reported = terrain.AltitudeMetres();
            if ((reported < (altitudes[band] - 0.05f)) || (reported > (altitudes[band] + 0.05f))) ++failures;

            const VZ::TerrainPass::Rect& block = terrain.GetRect(0u);
            if (block.Lod != expectedBands[band]) ++failures;
            if (block.CellSize != VZ::TerrainDetail::LodCellMetres(expectedBands[band])) ++failures;
            if (terrain.LevelAt(0.0f, -124.0f) != expectedBands[band]) ++failures;

            for (VZ::u32 index = 0u; index < terrain.RectCount(); ++index)
            {
                const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
                // Never finer than the block, and always its own level's cell: the 2:1 step
                // between adjacent rings is the structure the bias must not break.
                if (rect.Lod < expectedBands[band]) ++failures;
                if (rect.CellSize != VZ::TerrainDetail::LodCellMetres(rect.Lod)) ++failures;
                // And the seam bits are still the ring's, not the level's: the outermost
                // ring stitches to nothing at any altitude.
                if (rect.StitchMask !=
                    ExpectedStitchMask(rect, terrain.RingCentreX(rect.Ring),
                                       terrain.RingCentreZ(rect.Ring),
                                       terrain.BaseLodOffset())) ++failures;
                // Front to back, at every altitude: the block is rectangle 0 and the
                // rings only ever move outward, which is the order Record() submits
                // them in - near ground first, so early-Z rejects what is behind it.
                if (index == 0u)
                {
                    if (rect.Ring != 0u) ++failures;
                }
                else if (rect.Ring < terrain.GetRect(index - 1u).Ring)
                {
                    ++failures;
                }
            }
            // The last rectangle belongs to the outermost ring that still has area.
            // That is ring 8 on the ground and one ring less per base level: once the
            // ring *inside* an outer one has a square as wide as the field, its hole
            // swallows the field and the outer ring clips away entirely. The list is
            // still front to block-outward - it simply ends where the field ends.
            if (terrain.GetRect(terrain.RectCount() - 1u).Ring !=
                ((VZ::TerrainPass::kLodCount - 1u) - expectedBands[band]))
            {
                ++failures;
            }

            // The centre bind, at altitude: every ring's centre sits on 2 * its own
            // level's cell - the block on 2 * the base cell (1 m on the ground, 8 m at
            // base 3), ring r on 2 * CellSize(r + base). The snap travels with the
            // bias; a centre still on the ground's 1 m grid at base 3 would put the
            // rings on a lattice their own cell size cannot land on.
            for (VZ::u32 ring = 0u; ring < VZ::TerrainPass::kLodCount; ++ring)
            {
                const VZ::u32 lod = ring + terrain.BaseLodOffset();
                const VZ::f32 snap = VZ::TerrainDetail::RingSnapMetres(lod);
                const VZ::f32 gridX = terrain.RingCentreX(ring) / snap;
                const VZ::f32 gridZ = terrain.RingCentreZ(ring) / snap;
                if ((gridX != static_cast<VZ::f32>(static_cast<VZ::i32>(gridX))) ||
                    (gridZ != static_cast<VZ::f32>(static_cast<VZ::i32>(gridZ))))
                {
                    ++failures;
                }
            }

            // The field, tile by tile: the same 7.3 m lattice the ground-level coverage test
            // uses, at this altitude. Shifting the stack must not open a hole at the border
            // (where the outer rings are clipped away) and must not overlap the block.
            const VZ::f32 extent = VZ::TerrainPass::kHalfExtent;
            for (VZ::f32 z = (-extent + 0.37f); z < extent; z += 7.3f)
            {
                for (VZ::f32 x = (-extent + 0.37f); x < extent; x += 7.3f)
                {
                    VZ::u32 hits = 0u;
                    VZ::u32 hitLod = 0u;
                    for (VZ::u32 index = 0u; index < terrain.RectCount(); ++index)
                    {
                        const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
                        if (!RectContains(rect, x, z)) continue;
                        ++hits;
                        hitLod = rect.Lod;
                    }
                    if (hits != 1u) ++failures;
                    else if (hitLod != terrain.LevelAt(x, z)) ++failures;
                }
            }

            tris[band] = terrain.TriangleCount();
            rects[band] = terrain.RectCount();
            if ((band != 0u) && (tris[band] >= tris[band - 1u])) ++failures;
        }

        // 300 m: the block alone is 1 024 m across at 16 m cells, and the stack above it
        // loses exactly the fine rings it no longer needs - so for once a coarser frame is a
        // *cheaper* one. The top band must stay well under the ground stack, and every band
        // between must be strictly cheaper than the one below it (checked in the loop).
        if (rects[5] >= rects[0]) ++failures;
        if ((tris[5] * 4u) > (tris[0] * 3u)) ++failures;   // at most 75% of the ground stack

        // A pinned base level is an explicit statement about the stack, so it ignores the
        // altitude: at 200 m, pinning 0 still starts at the ground - the same 8 rings and the
        // same triangle count as 2 m up, not the bias's reduced stack.
        {
            VZ::TerrainPass pinned;
            const VZ::f32 camera[3] = { 0.0f, ground + 200.0f, -124.0f };
            if (!pinned.SetLod(0u)) ++failures;
            pinned.UpdateLods(camera);
            if (pinned.BaseLodOffset() != 0u) ++failures;
            if (pinned.PinnedLod() != 0u) ++failures;
            if (pinned.GetRect(0u).CellSize != VZ::TerrainDetail::LodCellMetres(0u)) ++failures;
            if (pinned.RectCount() != rects[0]) ++failures;
            if (pinned.TriangleCount() != tris[0]) ++failures;
        }

        // 640, not 512: this line is the longest in the test (six bands, six triangle
        // counts, six rectangle counts and the sentence that says what they mean), and a
        // buffer that cuts it at "...the 8 ring" turns a passing test into a failing needle.
        wchar_t line[640] = {};
        VZ::u32 length = 0;
        AppendText(line, 640, length, L"terrain-lod-test: altitude - 10/30/60/120/200/300 m above the ground give base LOD 0/1/2/3/4/5, ");
        for (VZ::u32 band = 0u; band < 6u; ++band)
        {
            if (band != 0u) AppendText(line, 640, length, L"/");
            AppendUnsigned(line, 640, length, tris[band]);
        }
        AppendText(line, 640, length, L" tris in ");
        for (VZ::u32 band = 0u; band < 6u; ++band)
        {
            if (band != 0u) AppendText(line, 640, length, L"/");
            AppendUnsigned(line, 640, length, rects[band]);
        }
        AppendText(line, 640, length, L" rect(s), the field tiled exactly once with nothing finer than the block, the seam bits still on their own ring, a cheaper stack the higher the eye, and a pinned base 0 at 200 m still the nine rings of the ground, the block first with every ring after it outward, and every centre on 2 of its own cells at the level it was built for");
        AppendText(line, 640, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // ---- the scale references ('B') ------------------------------------------------
    //
    // The trees and blocks exist so a human can tell whether a cliff is 20 m or 200 m, so
    // the test is about the *rule*, not the picture: every reference stands on land above
    // 2 m, on ground flat enough to stand it on, with a trunk of 12..18 m and a crown or a
    // block of 4 m. The placement is a pure function of the height field, so this test and
    // the renderer cannot disagree about where the references are - there is no data to
    // drift, only one function called twice.
    VZ::u32 RunTerrainLandmarks() noexcept
    {
        static VZ::TerrainPass::Landmark landmarks[VZ::TerrainPass::kLandmarkMax] = {};
        const VZ::u32 count = VZ::TerrainPass::CollectLandmarks(landmarks, VZ::TerrainPass::kLandmarkMax);

        VZ::u32 failures = 0u;
        VZ::u32 trees = 0u;
        VZ::u32 blocks = 0u;
        VZ::f32 lowestTrunk = 1.0e9f;
        VZ::f32 highestTrunk = -1.0e9f;
        VZ::f32 steepest = 0.0f;

        if (count == 0u) ++failures;
        if (count > VZ::TerrainPass::kLandmarkMax) ++failures;

        for (VZ::u32 index = 0u; index < count; ++index)
        {
            const VZ::TerrainPass::Landmark& landmark = landmarks[index];

            // On the field, on land, on a site: the three rules the feature is.
            if ((landmark.X <= -VZ::TerrainPass::kHalfExtent) ||
                (landmark.X >= VZ::TerrainPass::kHalfExtent) ||
                (landmark.Z <= -VZ::TerrainPass::kHalfExtent) ||
                (landmark.Z >= VZ::TerrainPass::kHalfExtent)) ++failures;

            const VZ::f32 ground = VZ::TerrainPass::SampleHeight(landmark.X, landmark.Z);
            if (ground != landmark.GroundY) ++failures;
            if (!(ground > VZ::TerrainPass::kLandmarkMinGroundMetres)) ++failures;

            const VZ::f32 slope = VZ::TerrainPass::SlopeAt(landmark.X, landmark.Z);
            if (slope > VZ::TerrainPass::kLandmarkMaxSlope) ++failures;
            if (slope > steepest) steepest = slope;

            if (landmark.Kind == 0u)
            {
                ++trees;
                if (landmark.TrunkHeight < VZ::TerrainPass::kLandmarkMinTrunkMetres) ++failures;
                if (landmark.TrunkHeight > VZ::TerrainPass::kLandmarkMaxTrunkMetres) ++failures;
                if ((landmark.CrownRadius * 2.0f) != VZ::TerrainPass::kLandmarkCrownMetres) ++failures;
                if (landmark.TrunkHeight < lowestTrunk) lowestTrunk = landmark.TrunkHeight;
                if (landmark.TrunkHeight > highestTrunk) highestTrunk = landmark.TrunkHeight;
            }
            else
            {
                ++blocks;
                if ((landmark.BlockSide * 2.0f) != VZ::TerrainPass::kLandmarkBlockMetres) ++failures;
                if (landmark.TrunkHeight != VZ::TerrainPass::kLandmarkBlockMetres) ++failures;
            }
        }

        // Both kinds have to be in the field: a toggle that only ever drew trees would make
        // the square reference useless.
        if ((trees == 0u) || (blocks == 0u)) ++failures;
        // And the trunks have to span the band, not sit on one height, or "12..18 m" would
        // be a comment rather than a measurement.
        if ((count != 0u) && (lowestTrunk == highestTrunk)) ++failures;

        wchar_t line[512] = {};
        VZ::u32 length = 0;
        AppendText(line, 512, length, L"terrain-lod-test: landmarks - ");
        AppendUnsigned(line, 512, length, count);
        AppendText(line, 512, length, L" scale reference(s) on land above 2 m and under a 0.34 slope: ");
        AppendUnsigned(line, 512, length, trees);
        AppendText(line, 512, length, L" tree(s) of ");
        AppendFixed1Signed(line, 512, length, lowestTrunk);
        AppendText(line, 512, length, L"..");
        AppendFixed1Signed(line, 512, length, highestTrunk);
        AppendText(line, 512, length, L" m with 4 m crowns and ");
        AppendUnsigned(line, 512, length, blocks);
        AppendText(line, 512, length, L" block(s) of 4 m, the steepest site ");
        AppendFixed1Signed(line, 512, length, steepest);
        AppendText(line, 512, length, L", and B toggles them");
        AppendText(line, 512, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // ---- the frustum cull, from both ends of the launch view -------------------
    //
    // The terrain's culling is arithmetic on the CPU, so it is checked the way the clipmap
    // itself is: without a device. The planes are built exactly as a frame builds them - a
    // camera-relative view-projection through Mat4::FrustumPlanes - with the engine's
    // camera (60 degrees vertical, 0.1 m to 10 km, the 1280 x 720 window's 16:9), so the
    // numbers below are the numbers a frame sees from that eye and yaw.
    void TerrainCullPlanes(VZ::f32 yawRadians, VZ::f32 pitchRadians, VZ::f32* outPlanes) noexcept
    {
        // Looking along +yaw in the engine's convention: yaw 0 faces +Z. The three lines
        // below are RenderCamera::Forward() verbatim, down to the order of the factors -
        // the numbers this test pins are the numbers a frame sees, and a differently
        // rounded forward vector could put a rectangle on the other side of a plane.
        //
        // The aspect is the window the app asks for, 16:9. A real frame's aspect is whatever
        // its client area is (a hidden window falls back to GetClientRect, and the CI runner
        // gets 1028 x 720), and the wedge's width decides how much of the clipmap survives -
        // so the CI's own gate reads the ratio out of the frame it ran in, while this test,
        // whose frustum is fixed here, keeps the 16:9 numbers.
        const VZ::f32 cosPitch = static_cast<VZ::f32>(std::cos(pitchRadians));
        const VZ::f32 sinPitch = static_cast<VZ::f32>(std::sin(pitchRadians));
        const VZ::f32 cosYaw = static_cast<VZ::f32>(std::cos(yawRadians));
        const VZ::f32 sinYaw = static_cast<VZ::f32>(std::sin(yawRadians));
        const VZ::Vec3 forward(cosPitch * sinYaw, sinPitch, cosPitch * cosYaw);
        const VZ::Vec3 up(0.0f, 1.0f, 0.0f);
        const VZ::Vec3 origin(0.0f, 0.0f, 0.0f);
        const VZ::Mat4 projection =
            VZ::Mat4::PerspectiveFovLH(VZ::Math::Radians(60.0f), 1280.0f / 720.0f, 0.1f, 10000.0f);
        const VZ::Mat4 view = VZ::Mat4::LookToLH(origin, forward, up);
        (projection * view).FrustumPlanes(outPlanes);
    }

    // Points of the ground that are inside the frustum and yet sit in a rectangle the cull
    // pass threw away - i.e. holes. The field is sampled on a 96 x 96 grid over the whole
    // 4 km, each point 1 m inside every plane so a point exactly on the edge of the view
    // cannot be blamed on the cull, and each is looked up in the rectangle list. Zero is
    // the only acceptable answer: a rectangle is kept unless its *box* is provably outside,
    // and the box carries the field's real heights from the min/max grid.
    VZ::u32 TerrainCullHoles(VZ::TerrainPass& terrain, const VZ::f32 eye[3],
                             const VZ::f32* planes, VZ::u32& outProbes) noexcept
    {
        constexpr VZ::u32 kProbeSide = 96u;
        const VZ::f32 step = VZ::TerrainPass::kTerrainMetres / static_cast<VZ::f32>(kProbeSide);

        VZ::u32 probes = 0u;
        VZ::u32 holes = 0u;
        for (VZ::u32 row = 0u; row < kProbeSide; ++row)
        {
            const VZ::f32 z = -VZ::TerrainPass::kHalfExtent +
                              ((static_cast<VZ::f32>(row) + 0.5f) * step);
            for (VZ::u32 column = 0u; column < kProbeSide; ++column)
            {
                const VZ::f32 x = -VZ::TerrainPass::kHalfExtent +
                                  ((static_cast<VZ::f32>(column) + 0.5f) * step);
                const VZ::f32 y = VZ::TerrainPass::SampleHeight(x, z);

                const VZ::f32 point[3] = { x - eye[0], y - eye[1], z - eye[2] };
                bool inside = true;
                for (VZ::u32 plane = 0u; plane < 6u; ++plane)
                {
                    const VZ::f32* p = planes + (plane * 4u);
                    if (((p[0] * point[0]) + (p[1] * point[1]) + (p[2] * point[2]) + p[3]) < 1.0f)
                    {
                        inside = false;
                        break;
                    }
                }
                if (!inside) continue;

                ++probes;

                // The rectangle that draws this point - half-open, because a point on a
                // shared edge is drawn by one of the two and both are tested.
                for (VZ::u32 index = 0u; index < terrain.RectCount(); ++index)
                {
                    const VZ::TerrainPass::Rect& rect = terrain.GetRect(index);
                    const VZ::f32 maxX = rect.OriginX + (static_cast<VZ::f32>(rect.QuadsX) * rect.CellSize);
                    const VZ::f32 maxZ = rect.OriginZ + (static_cast<VZ::f32>(rect.QuadsZ) * rect.CellSize);
                    if ((x < rect.OriginX) || (x > maxX) || (z < rect.OriginZ) || (z > maxZ)) continue;
                    if (!terrain.RectVisible(index)) ++holes;
                    break;
                }
            }
        }

        outProbes = probes;
        return holes;
    }

    VZ::u32 RunTerrainCull() noexcept
    {
        VZ::u32 failures = 0u;

        // The launch eye: on the south beach at the launch's Z, two metres over the ground
        // the vertex shader draws.
        const VZ::f32 eyeX = 0.0f;
        const VZ::f32 eyeZ = -360.0f;
        const VZ::f32 eye[3] = { eyeX, VZ::TerrainPass::SampleHeight(eyeX, eyeZ) + 2.0f, eyeZ };

        VZ::TerrainPass terrain;
        terrain.UpdateLods(eye);
        const VZ::u32 rectCount = terrain.RectCount();
        const VZ::u32 totalTriangles = terrain.TriangleCount();

        // Nothing has been asked yet, so the whole list is drawn: the clipmap without a
        // frustum is the clipmap the older tests pinned.
        if (terrain.CullingActive()) ++failures;
        if (terrain.VisibleRectCount() != rectCount) ++failures;
        if (terrain.VisibleTriangleCount() != totalTriangles) ++failures;

        // Three views of the same eye: the launch's own (yaw 0, three degrees down), and
        // the diagonal the corner view uses (yaw 45, seven degrees down) together with that
        // view turned 180 degrees.
        //
        // Why the diagonal is where the forty per cent is asked for: at 16:9 the frustum is
        // 91.5 degrees wide horizontally, and the rings' rectangles are axis-aligned, eight
        // to a ring. Looking north, three of each ring's eight are behind the camera and the
        // two side pillars still reach into the wedge, so 58 rectangles can lose at most
        // about a third of themselves - 21 of 58, which is what the launch view culls here.
        // Looking along a diagonal the wedge meets the rings corner-on and six of the eight
        // are behind it, which is the 60 per cent below. Both are real views of the app; the
        // gate is applied to the one that can carry it, and the launch view is reported and
        // gated at a third so a regression in either shows up.
        //
        // Narrow the window and the pillars leave the wedge too: at the CI runner's 1.43:1
        // the same launch view culls 35 of 58 (60 per cent), which is why the CI asserts the
        // ratio of the frame it actually ran rather than either of these numbers.
        VZ::f32 planesLaunch[24] = {};
        VZ::f32 planesDiagonal[24] = {};
        VZ::f32 planesDiagonalBack[24] = {};
        TerrainCullPlanes(0.0f, -0.05f, planesLaunch);
        TerrainCullPlanes(0.7853982f, -0.12f, planesDiagonal);
        TerrainCullPlanes(3.9269908f, -0.12f, planesDiagonalBack);

        terrain.SetCullFrustum(eye, planesLaunch);
        const VZ::u32 drawnLaunch = terrain.VisibleRectCount();
        const VZ::u32 culledLaunch = terrain.CulledRectCount();
        const VZ::u32 culledTrisLaunch = terrain.CulledTriangleCount();
        if (!terrain.CullingActive()) ++failures;
        if ((drawnLaunch + culledLaunch) != rectCount) ++failures;
        if ((terrain.VisibleTriangleCount() + culledTrisLaunch) != totalTriangles) ++failures;
        if (static_cast<VZ::u64>(culledLaunch) * 3ull < static_cast<VZ::u64>(rectCount)) ++failures;

        VZ::u32 probesLaunch = 0u;
        const VZ::u32 holesLaunch = TerrainCullHoles(terrain, eye, planesLaunch, probesLaunch);
        if (holesLaunch != 0u) ++failures;
        if (probesLaunch == 0u) ++failures;

        terrain.SetCullFrustum(eye, planesDiagonal);
        const VZ::u32 drawnDiagonal = terrain.VisibleRectCount();
        const VZ::u32 culledDiagonal = terrain.CulledRectCount();
        const VZ::u32 culledTrisDiagonal = terrain.CulledTriangleCount();
        if ((drawnDiagonal + culledDiagonal) != rectCount) ++failures;
        // The forty per cent, on the view whose wedge can cut it.
        if ((static_cast<VZ::u64>(culledDiagonal) * 5ull) < (static_cast<VZ::u64>(rectCount) * 2ull)) ++failures;

        VZ::u32 probesDiagonal = 0u;
        const VZ::u32 holesDiagonal = TerrainCullHoles(terrain, eye, planesDiagonal, probesDiagonal);
        if (holesDiagonal != 0u) ++failures;
        if (probesDiagonal == 0u) ++failures;

        // The same eye turned through 180 degrees: the opposite half is drawn, and a
        // visible point still never lands in a culled rectangle.
        bool drawnBefore[VZ::TerrainPass::kMaxRectangles] = {};
        for (VZ::u32 index = 0u; index < rectCount; ++index) drawnBefore[index] = terrain.RectVisible(index);

        terrain.SetCullFrustum(eye, planesDiagonalBack);
        const VZ::u32 drawnBack = terrain.VisibleRectCount();
        const VZ::u32 culledBack = terrain.CulledRectCount();
        const VZ::u32 culledTrisBack = terrain.CulledTriangleCount();
        if ((drawnBack + culledBack) != rectCount) ++failures;
        if ((static_cast<VZ::u64>(culledBack) * 5ull) < (static_cast<VZ::u64>(rectCount) * 2ull)) ++failures;

        VZ::u32 probesBack = 0u;
        const VZ::u32 holesBack = TerrainCullHoles(terrain, eye, planesDiagonalBack, probesBack);
        if (holesBack != 0u) ++failures;
        if (probesBack == 0u) ++failures;

        // Opposite halves, stated as a number: the two wedges meet along two lines through
        // the eye, so only the rectangles the eye stands on can be drawn by both. An eighth
        // of the list is already generous - the measured answer is one.
        VZ::u32 drawnBoth = 0u;
        for (VZ::u32 index = 0u; index < rectCount; ++index)
        {
            if (drawnBefore[index] && terrain.RectVisible(index)) ++drawnBoth;
        }
        if (static_cast<VZ::u64>(drawnBoth) * 8ull > static_cast<VZ::u64>(rectCount)) ++failures;
        if (drawnBoth * 2u >= drawnDiagonal) ++failures;

        wchar_t line[512] = {};
        VZ::u32 length = 0;
        AppendText(line, 512, length, L"terrain-lod-test: cull - ");
        AppendUnsigned(line, 512, length, rectCount);
        AppendText(line, 512, length, L" rect(s), ");
        AppendUnsigned(line, 512, length, totalTriangles);
        AppendText(line, 512, length, L" tris: launch view (yaw 0) culls ");
        AppendUnsigned(line, 512, length, culledLaunch);
        AppendText(line, 512, length, L" rect(s) and ");
        AppendUnsigned(line, 512, length, culledTrisLaunch);
        AppendText(line, 512, length, L" tris, drawing ");
        AppendUnsigned(line, 512, length, drawnLaunch);
        AppendText(line, 512, length, L"; diagonal (yaw 45) culls ");
        AppendUnsigned(line, 512, length, culledDiagonal);
        AppendText(line, 512, length, L" and ");
        AppendUnsigned(line, 512, length, culledTrisDiagonal);
        AppendText(line, 512, length, L" tris, and 180 degrees from it ");
        AppendUnsigned(line, 512, length, culledBack);
        AppendText(line, 512, length, L" and ");
        AppendUnsigned(line, 512, length, culledTrisBack);
        AppendText(line, 512, length, L" tris, drawing ");
        AppendUnsigned(line, 512, length, drawnDiagonal);
        AppendText(line, 512, length, L" then ");
        AppendUnsigned(line, 512, length, drawnBack);
        AppendText(line, 512, length, L" rect(s); ");
        AppendUnsigned(line, 512, length, drawnBoth);
        AppendText(line, 512, length, L" rect(s) drawn both ways; ");
        AppendUnsigned(line, 512, length, holesLaunch + holesDiagonal + holesBack);
        AppendText(line, 512, length, L" hole(s) in ");
        AppendUnsigned(line, 512, length, probesLaunch + probesDiagonal + probesBack);
        AppendText(line, 512, length, L" visible probe(s)");
        AppendText(line, 512, length, (failures == 0u) ? L"\n" : L" - FAILED\n");
        VZ::StartupTrace::Write(line);

        return failures;
    }

    // ---- the terrain's Hi-Z test, asked on the CPU ------------------------------
    //
    // This test runs with no device, but the test itself is arithmetic: one mip of
    // depth, one matrix, two eyes. A synthetic pyramid answers the three questions the
    // live one has to answer every frame - does a far plane keep the whole list, does a
    // near wall hide the outer rings, and does a camera that has moved too far stand
    // the test down - plus the accounting the summary depends on: frustum and Hi-Z are
    // disjoint and add up to the total, and only ring 2 and outward are ever asked.
    VZ::u32 RunTerrainHiZCull() noexcept
    {
        VZ::u32 failures = 0u;

        const VZ::f32 eyeX = 0.0f;
        const VZ::f32 eyeZ = -360.0f;
        const VZ::f32 eye[3] = { eyeX, VZ::TerrainPass::SampleHeight(eyeX, eyeZ) + 2.0f, eyeZ };

        // The launch view's own matrix, camera-relative exactly like the runtime's:
        // the pyramid matrix SceneRenderer pairs with a slot is
        // RenderCamera::ViewProjection - a rotation with the eye at the origin - and
        // HiZOccluded moves the rectangles' world boxes into that space by subtracting
        // the eye. (A view that *carries* the camera, applied to world boxes, gives
        // the same clip either way; building the shipped pairing here is what makes
        // this test a test of it rather than of a second formulation.)
        const VZ::f32 cosPitch = static_cast<VZ::f32>(std::cos(-0.05));
        const VZ::f32 sinPitch = static_cast<VZ::f32>(std::sin(-0.05));
        const VZ::Vec3 forward(0.0f, sinPitch, cosPitch);
        const VZ::Mat4 projection =
            VZ::Mat4::PerspectiveFovLH(VZ::Math::Radians(60.0f), 1280.0f / 720.0f, 0.1f, 10000.0f);
        const VZ::Mat4 view = VZ::Mat4::LookToLH(VZ::Vec3(0.0f, 0.0f, 0.0f), forward,
                                                  VZ::Vec3(0.0f, 1.0f, 0.0f));
        const VZ::Mat4 viewProjection = projection * view;

        // The readback's shape and the pyramid's base, as plain numbers: this test also
        // compiles in the no-device harness, which has neither SceneRenderer nor
        // HiZPyramid to ask. 64 x 32 is mip 5 of 2048 x 1024 (SceneRenderer's
        // kHiZReadback*), and the pitch is 64 texels because the slot's 256-byte row is
        // exactly that.
        static constexpr VZ::u32 kBaseWidth = 2048u;
        static constexpr VZ::u32 kBaseHeight = 1024u;
        static constexpr VZ::u32 kMipWidth = kBaseWidth >> 5;
        static constexpr VZ::u32 kMipHeight = kBaseHeight >> 5;
        static constexpr VZ::u32 kRowPitch = kMipWidth;      // texels
        static VZ::f32 mip[kMipWidth * kMipHeight];

        const auto setMip = [&](VZ::f32 value)
        {
            for (VZ::u32 index = 0u; index < (kMipWidth * kMipHeight); ++index) mip[index] = value;
        };

        // 1. A slot that never landed (all zeros) keeps everything: depth 0 is a wall at
        //    the near plane, and no field ever produces it, so the guard must send every
        //    rectangle down the keep path rather than behind a phantom ridge.
        {
            setMip(0.0f);
            VZ::TerrainPass terrain;
            terrain.SetHiZCull(mip, kMipWidth, kMipHeight, kRowPitch,
                               kBaseWidth, kBaseHeight,
                               viewProjection.m, eye, eye);
            terrain.UpdateLods(eye);
            if (!terrain.HiZCullActive()) ++failures;
            if (terrain.HiZCulledRectCount() != 0u) ++failures;
            if (terrain.VisibleRectCount() != terrain.RectCount()) ++failures;
        }

        // 2. A far plane everywhere keeps everything too: no rectangle can be deeper
        //    than the farthest surface in its own footprint when that surface is 1.0.
        {
            setMip(1.0f);
            VZ::TerrainPass terrain;
            terrain.SetHiZCull(mip, kMipWidth, kMipHeight, kRowPitch,
                               kBaseWidth, kBaseHeight,
                               viewProjection.m, eye, eye);
            terrain.UpdateLods(eye);
            if (terrain.HiZCulledRectCount() != 0u) ++failures;
            if (terrain.VisibleRectCount() != terrain.RectCount()) ++failures;
        }

        // 3. A wall at mid-depth hides every outer rectangle that lies beyond it: the
        //    block and ring 1 are never asked (the ground under the player is never
        //    cut), rings behind the camera keep themselves (w <= 0), and what is left
        //    in front goes. The accounting has to close both ways.
        {
            setMip(0.5f);
            VZ::TerrainPass terrain;
            terrain.SetHiZCull(mip, kMipWidth, kMipHeight, kRowPitch,
                               kBaseWidth, kBaseHeight,
                               viewProjection.m, eye, eye);
            terrain.UpdateLods(eye);
            const VZ::u32 rectCount = terrain.RectCount();
            if (terrain.HiZCulledRectCount() == 0u) ++failures;
            if (terrain.FrustumCulledRectCount() != 0u) ++failures;
            if ((terrain.VisibleRectCount() + terrain.CulledRectCount()) != rectCount) ++failures;
            if (terrain.CulledRectCount() != terrain.HiZCulledRectCount()) ++failures;
            if (terrain.CulledTriangleCount() != terrain.HiZCulledTriangleCount()) ++failures;
            if (!terrain.RectVisible(0u)) ++failures;            // the block is never asked
            for (VZ::u32 index = 0u; index < rectCount; ++index)
            {
                if (!terrain.RectVisible(index) && (terrain.GetRect(index).Ring < 2u)) ++failures;
            }
            // And the far rings are exactly the ones in front of the eye: at least the
            // first rectangle of the two outermost rings has to be beyond the wall.
            if (terrain.HiZCulledRectCount() >= rectCount) ++failures;
        }

        // 4. The same wall, with the judging eye two kilometres from the eye the
        //    pyramid was built with: the slack has to grow past what the depth range
        //    can prove, and the test stands down rather than culling from a view the
        //    pyramid never saw.
        {
            setMip(0.5f);
            VZ::TerrainPass terrain;
            const VZ::f32 movedEye[3] = { eye[0] + 2048.0f, eye[1], eye[2] };
            terrain.SetHiZCull(mip, kMipWidth, kMipHeight, kRowPitch,
                               kBaseWidth, kBaseHeight,
                               viewProjection.m, eye, movedEye);
            terrain.UpdateLods(movedEye);
            if (terrain.HiZCulledRectCount() != 0u) ++failures;
            if (terrain.VisibleRectCount() != terrain.RectCount()) ++failures;
        }

        // 5. Both tests together: the frustum's share and the pyramid's share are
        //    disjoint, add up to the total, and the frustum's own numbers do not move
        //    when the pyramid arrives.
        {
            setMip(0.5f);
            VZ::TerrainPass terrain;
            terrain.UpdateLods(eye);
            VZ::f32 planes[24] = {};
            TerrainCullPlanes(0.0f, -0.05f, planes);
            terrain.SetCullFrustum(eye, planes);
            const VZ::u32 frustumOnly = terrain.CulledRectCount();
            const VZ::u32 frustumTrisOnly = terrain.CulledTriangleCount();
            if (terrain.HiZCulledRectCount() != 0u) ++failures;   // no pyramid set yet

            terrain.SetHiZCull(mip, kMipWidth, kMipHeight, kRowPitch,
                               kBaseWidth, kBaseHeight,
                               viewProjection.m, eye, eye);
            terrain.SetCullFrustum(eye, planes);                  // re-culls with both
            if (terrain.FrustumCulledRectCount() != frustumOnly) ++failures;
            if (terrain.FrustumCulledTriangleCount() != frustumTrisOnly) ++failures;
            if (terrain.CulledRectCount() !=
                (terrain.FrustumCulledRectCount() + terrain.HiZCulledRectCount())) ++failures;
            if (terrain.CulledTriangleCount() !=
                (terrain.FrustumCulledTriangleCount() + terrain.HiZCulledTriangleCount())) ++failures;
            if ((terrain.VisibleRectCount() + terrain.CulledRectCount()) != terrain.RectCount())
            {
                ++failures;
            }
        }

        wchar_t line[320] = {};
        VZ::u32 length = 0;
        AppendText(line, 320, length, L"terrain-lod-test: hi-z - far plane keeps all, mid-depth wall hides the outer rings, a 2 km jump stands the test down, frustum and Hi-Z disjoint: ");
        AppendUnsigned(line, 320, length, failures);
        AppendText(line, 320, length, (failures == 0u) ? L"\n" : L" failure(s)\n");
        VZ::StartupTrace::Write(line);
        return failures;
    }

    // The whole test, in the order the trace reads: the structure, then five cameras spread
    // over the field (both extreme corners, an edge, the middle, the launch view), then the
    // walk, then the pinned levels.
    VZ::u32 RunTerrainLodTest() noexcept
    {
        {
            wchar_t line[320] = {};
            VZ::u32 length = 0;
            AppendText(line, 320, length, L"terrain-lod-test: clipmap - ");
            AppendUnsigned(line, 320, length, VZ::TerrainPass::kLodCount);
            AppendText(line, 320, length, L" rings of ");
            AppendUnsigned(line, 320, length, VZ::TerrainDetail::kRingCellsPerSide);
            AppendText(line, 320, length, L"x");
            AppendUnsigned(line, 320, length, VZ::TerrainDetail::kRingCellsPerSide);
            AppendText(line, 320, length, L" cells around a ");
            AppendUnsigned(line, 320, length, static_cast<VZ::u32>(VZ::TerrainPass::kCentreSquareMetres));
            AppendText(line, 320, length, L" m block, cells 50 cm..");
            AppendUnsigned(line, 320, length,
                           static_cast<VZ::u32>(VZ::TerrainDetail::LodCellMetres(
                               VZ::TerrainPass::kLodCount - 1u)));
            AppendText(line, 320, length, L" m doubling per ring, base level 0..5 by altitude, each ring snapped to 2 of its own cells and its hole cut around the ring inside it, clipped to +-");
            AppendUnsigned(line, 320, length, static_cast<VZ::u32>(VZ::TerrainPass::kHalfExtent));
            AppendText(line, 320, length, L" m\n");
            VZ::StartupTrace::Write(line);
        }

        // Five cameras over the 4 km field: both extreme corners (the two points furthest
        // apart, where the outer rings are clipped away hardest), the south edge, the middle,
        // and a corner 64 m inside the border - which is the case that needs ring 7 at all.
        static const TerrainLodProbe probes[] = {
            { L"south-west corner", -1904.0f, -1904.0f },
            { L"north-east corner", 1904.0f, 1904.0f },
            { L"south edge", 0.0f, -1990.0f },
            { L"middle", 0.0f, 0.0f },
            { L"north-east edge", 1984.0f, 1984.0f },
        };

        VZ::u32 failures = 0u;
        for (const TerrainLodProbe& probe : probes)
        {
            failures += RunTerrainLodCentre(probe);
            failures += RunTerrainLodCoverage(probe);
            failures += RunTerrainLodSeams(probe);
        }

        failures += RunTerrainLodWalk();
        failures += RunTerrainLodPinned();
        failures += RunTerrainAltitudeBias();
        failures += RunTerrainLandmarks();
        failures += RunTerrainCull();
        failures += RunTerrainHiZCull();

        // The level map is the one artifact both the trace and CI compare as a string, so it
        // is checked here too: from opposite corners the maps must differ (the fine block
        // moved), and each must name level 0 under its own camera.
        {
            wchar_t west[128] = {};
            wchar_t east[128] = {};
            {
                VZ::TerrainPass terrain;
                const VZ::f32 camera[3] = { -1904.0f, VZ::TerrainPass::SampleHeight(-1904.0f, -1904.0f) + 2.0f, -1904.0f };
                terrain.UpdateLods(camera);
                // The map is built from LevelAt exactly like SceneRenderer does it.
                const VZ::f32 block = VZ::TerrainPass::kTerrainMetres / 8.0f;
                wchar_t* out = west;
                for (VZ::u32 row = 0; row < 8u; ++row)
                {
                    if (row != 0u) *out++ = L' ';
                    for (VZ::u32 column = 0; column < 8u; ++column)
                    {
                        const VZ::f32 x = (-VZ::TerrainPass::kHalfExtent) + ((static_cast<VZ::f32>(column) + 0.5f) * block);
                        const VZ::f32 z = (-VZ::TerrainPass::kHalfExtent) + ((static_cast<VZ::f32>(row) + 0.5f) * block);
                        *out++ = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(terrain.LevelAt(x, z)));
                    }
                }
                *out = L'\0';
                if (terrain.LevelAt(-1904.0f, -1904.0f) != 0u) ++failures;
            }
            {
                VZ::TerrainPass terrain;
                const VZ::f32 camera[3] = { 1904.0f, VZ::TerrainPass::SampleHeight(1904.0f, 1904.0f) + 2.0f, 1904.0f };
                terrain.UpdateLods(camera);
                const VZ::f32 block = VZ::TerrainPass::kTerrainMetres / 8.0f;
                wchar_t* out = east;
                for (VZ::u32 row = 0; row < 8u; ++row)
                {
                    if (row != 0u) *out++ = L' ';
                    for (VZ::u32 column = 0; column < 8u; ++column)
                    {
                        const VZ::f32 x = (-VZ::TerrainPass::kHalfExtent) + ((static_cast<VZ::f32>(column) + 0.5f) * block);
                        const VZ::f32 z = (-VZ::TerrainPass::kHalfExtent) + ((static_cast<VZ::f32>(row) + 0.5f) * block);
                        *out++ = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(terrain.LevelAt(x, z)));
                    }
                }
                *out = L'\0';
                if (terrain.LevelAt(1904.0f, 1904.0f) != 0u) ++failures;
            }

            bool same = true;
            for (VZ::u32 index = 0; index < 128u; ++index)
            {
                if (west[index] != east[index]) { same = false; break; }
                if (west[index] == L'\0') break;
            }
            if (same) ++failures;

            wchar_t line[320] = {};
            VZ::u32 length = 0;
            AppendText(line, 320, length, L"terrain-lod-test: maps - south-west corner\n");
            VZ::StartupTrace::Write(line);
            length = 0;
            AppendText(line, 320, length, L"terrain-lod-test:   ");
            AppendText(line, 320, length, west);
            AppendText(line, 320, length, L"\n");
            VZ::StartupTrace::Write(line);
            length = 0;
            AppendText(line, 320, length, L"terrain-lod-test: maps - north-east corner\n");
            VZ::StartupTrace::Write(line);
            length = 0;
            AppendText(line, 320, length, L"terrain-lod-test:   ");
            AppendText(line, 320, length, east);
            AppendText(line, 320, length, (same ? L" - FAILED, identical to the south-west map\n" : L"\n"));
            VZ::StartupTrace::Write(line);
        }

        {
            wchar_t line[256] = {};
            VZ::u32 length = 0;
            AppendText(line, 256, length, (failures == 0u) ? L"terrain-lod-test: passed\n" : L"terrain-lod-test: FAILED, ");
            if (failures != 0u)
            {
                AppendUnsigned(line, 256, length, failures);
                AppendText(line, 256, length, L" check(s) did not hold\n");
            }
            VZ::StartupTrace::Write(line);
        }
        return failures;
    }

    // The window title is the telemetry channel: a /SUBSYSTEM:WINDOWS process has
    // no console, so the frame budget has to be readable in the one place a user
    // always has - the title bar.
    //
    //   VectorZero | 23,760 entities | 81 chunks | chunk (0, -4) | 1 indirect draw |
    //   0.35 ms | 2857 fps | 2,801 visible
    //
    // The chunk fields are the streaming state: where the player is on the infinite
    // grid, how many chunks are live around them, and how many entities that adds up
    // to. A world that stopped streaming shows up here as a frozen chunk coordinate.
    void BuildTelemetry(wchar_t* buffer, VZ::u32 capacity,
                        VZ::f32 frameMilliseconds,
                        VZ::u32 entityCount,
                        VZ::u32 activeChunks,
                        VZ::i32 chunkX,
                        VZ::i32 chunkZ,
                        VZ::u32 drawCount,
                        VZ::u32 visibleCount,
                        bool visibleKnown,
                        VZ::u32 visibleTriangles,
                        VZ::u32 rasterizedTriangles) noexcept
    {
        VZ::u32 length = 0;
        if ((buffer == nullptr) || (capacity == 0u)) return;

        buffer[0] = L'\0';
        AppendText(buffer, capacity, length, L"VectorZero | ");
        AppendGrouped(buffer, capacity, length, entityCount);
        AppendText(buffer, capacity, length, L" entities | ");
        AppendUnsigned(buffer, capacity, length, activeChunks);
        AppendText(buffer, capacity, length, L" chunks | chunk (");
        AppendSigned(buffer, capacity, length, chunkX);
        AppendText(buffer, capacity, length, L", ");
        AppendSigned(buffer, capacity, length, chunkZ);
        AppendText(buffer, capacity, length, L") | ");
        AppendUnsigned(buffer, capacity, length, drawCount);
        AppendText(buffer, capacity, length, (drawCount == 1u) ? L" indirect draw | " : L" indirect draws | ");
        AppendFixed2(buffer, capacity, length, frameMilliseconds);
        AppendText(buffer, capacity, length, L" ms");

        if (frameMilliseconds > 0.0f)
        {
            AppendText(buffer, capacity, length, L" | ");
            AppendUnsigned(buffer, capacity, length,
                           static_cast<VZ::u32>((1000.0f / frameMilliseconds) + 0.5f));
            AppendText(buffer, capacity, length, L" fps");
        }

        if (visibleKnown)
        {
            AppendText(buffer, capacity, length, L" | ");
            AppendGrouped(buffer, capacity, length, visibleCount);
            AppendText(buffer, capacity, length, L" visible");

            // What the geometry pass did with those instances: the triangles they
            // contain, against the triangles that survived the cone, the back-face
            // test and the sub-pixel test. Two draws of the same scene at the same
            // camera read the same numbers; flying behind an object shows the second
            // number fall while the first stays put.
            AppendText(buffer, capacity, length, L" | ");
            AppendGrouped(buffer, capacity, length, rasterizedTriangles);
            AppendText(buffer, capacity, length, L" of ");
            AppendGrouped(buffer, capacity, length, visibleTriangles);
            AppendText(buffer, capacity, length, L" triangles rasterized");
        }
    }

    // "#RRGGBB" of one captured pixel, so a flat frame names its own colour.
    void AppendHexColor(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length,
                        const VZ::u8* pixel) noexcept
    {
        static const wchar_t kDigits[] = L"0123456789abcdef";
        AppendText(buffer, capacity, length, L"#");
        for (VZ::u32 channel = 0; channel < 3u; ++channel)
        {
            const VZ::u8 value = (pixel != nullptr) ? pixel[channel] : 0u;
            wchar_t pair[3] = { kDigits[(value >> 4u) & 0x0Fu], kDigits[value & 0x0Fu], L'\0' };
            AppendText(buffer, capacity, length, pair);
        }
    }

    // One line for everything the GPU decided, written by whoever asks for it.
    //
    // The smoke report and the `--frames` run have to produce byte-identical text,
    // so the four two-phase numbers live in exactly one place: how many objects the
    // frustum kept, how many of those the previous frame's pyramid proved hidden,
    // how many phase 2 had to rescue once this frame's depth existed, and how many
    // indirect draws the two lists turned into.
    void WriteCullLine(const VZ::DemoRenderer& renderer,
                       const wchar_t* prefix,
                       const wchar_t* geometryPrefix) noexcept
    {
        wchar_t line[448] = {};
        VZ::u32 length = 0;
        AppendText(line, 448, length, prefix);
        AppendUnsigned(line, 448, length, renderer.VisibleCount());
        AppendText(line, 448, length, L" of ");
        AppendUnsigned(line, 448, length, renderer.ObjectCount());
        AppendText(line, 448, length, L" objects visible, ");
        AppendUnsigned(line, 448, length, renderer.IndirectDrawCount());
        AppendText(line, 448, length, L" indirect draws | ");
        AppendUnsigned(line, 448, length, renderer.FrustumPassedCount());
        AppendText(line, 448, length, L" passed the frustum | ");
        AppendUnsigned(line, 448, length, renderer.OccludedCount());
        AppendText(line, 448, length, L" occluded by Hi-Z | ");
        AppendUnsigned(line, 448, length, renderer.RescuedCount());
        AppendText(line, 448, length, L" rescued by phase 2 | flags ");
        AppendUnsigned(line, 448, length, renderer.LastCullFlags());
        AppendText(line, 448, length, L" | hi-z: ");
        AppendUnsigned(line, 448, length, renderer.HiZDepthRectCount());
        AppendText(line, 448, length, L" footprints reaching the far plane, ");
        AppendUnsigned(line, 448, length, renderer.HiZBehindCount());
        AppendText(line, 448, length, L" behind | mean nearest/farthest (1e-6): ");
        AppendUnsigned(line, 448, length,
                       (renderer.FrustumPassedCount() > 0u)
                           ? (renderer.HiZNearestSum() / renderer.FrustumPassedCount())
                           : 0u);
        AppendText(line, 448, length, L"/");
        AppendUnsigned(line, 448, length,
                       (renderer.FrustumPassedCount() > 0u)
                           ? (renderer.HiZFarthestSum() / renderer.FrustumPassedCount())
                           : 0u);
        if (!renderer.OcclusionEnabled()) AppendText(line, 448, length, L" | occlusion off");
        if (renderer.CullFrozen()) AppendText(line, 448, length, L" | cull frozen");
        // The terrain's own cull, from the same resolve as the numbers above: how many
        // of the clipmap's rectangles the frustum threw away, and how many the previous
        // frame's pyramid proved hidden behind nearer ground. Rectangles only - the
        // triangles ride the terrain line, and both halves add up to the culled pair
        // the summary prints.
        AppendText(line, 448, length, L" | terrain: ");
        AppendUnsigned(line, 448, length, renderer.StatsTerrainFrustumCulledRects());
        AppendText(line, 448, length, L" frustum, ");
        AppendUnsigned(line, 448, length, renderer.StatsTerrainHiZCulledRects());
        AppendText(line, 448, length, L" Hi-Z culled");
        VZ::StartupTrace::Write(line);
        VZ::StartupTrace::Write(L"\n");

        // ---- the geometry funnel ----------------------------------------------
        //
        // The cull line above counts *instances*; this one counts *triangles*. It
        // starts from the triangles the visible instances contain and works down
        // through the two compute levels: the normal cone (whole clusters, one dot
        // product each) removes a block at a time, then the per-triangle pass
        // removes back faces, off-screen triangles and sub-pixel specks. What is
        // left is what `ExecuteIndirect` was told to rasterize - so the last number
        // is checked against the stream length, not derived from it.
        //
        // A funnel that does not close (tested != emitted + the three rejects) means
        // the pass is dropping geometry it never accounted for; the counts are the
        // only place that would show up.
        wchar_t geometry[512] = {};
        VZ::u32 geometryLength = 0;
        AppendText(geometry, 512, geometryLength, geometryPrefix);
        AppendUnsigned(geometry, 512, geometryLength, renderer.VisibleTriangleCount());
        AppendText(geometry, 512, geometryLength, L" triangles in the visible instances | cone culled ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesConeCulled());
        AppendText(geometry, 512, geometryLength, L" in ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.ClustersConeCulled());
        AppendText(geometry, 512, geometryLength, L" of ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.ClustersTested());
        AppendText(geometry, 512, geometryLength, L" clusters | tested ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesTested());
        AppendText(geometry, 512, geometryLength, L" -> ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesBackface());
        AppendText(geometry, 512, geometryLength, L" back-facing, ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesFrustum());
        AppendText(geometry, 512, geometryLength, L" off-screen, ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesSubpixel());
        AppendText(geometry, 512, geometryLength, L" sub-pixel, ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesEmitted());
        AppendText(geometry, 512, geometryLength, L" emitted | ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.TrianglesDrawn());
        AppendText(geometry, 512, geometryLength, L" reached rasterization (");
        AppendUnsigned(geometry, 512, geometryLength, renderer.MeshletCount());
        AppendText(geometry, 512, geometryLength, L" meshlets, widest ");
        AppendUnsigned(geometry, 512, geometryLength, renderer.MaxTrianglesPerCluster());
        AppendText(geometry, 512, geometryLength, L" triangles)");
        if (!renderer.TriangleCullingEnabled())
        {
            AppendText(geometry, 512, geometryLength, L" | triangle culling off");
        }
        VZ::StartupTrace::Write(geometry);
        VZ::StartupTrace::Write(L"\n");

        // ---- barriers ---------------------------------------------------------
        // One more line, because the claim "the frame batches its barriers" is
        // otherwise untestable from outside: the first number is how many
        // transitions the recording contained, the second how many ResourceBarrier
        // calls carried them. Steady state the two differ by roughly four to one -
        // the cull outputs, the two streams and the pyramid each go out in one call.
        wchar_t barriers[160] = {};
        VZ::u32 barrierLength = 0;
        AppendText(barriers, 160, barrierLength, L"barriers: ");
        AppendUnsigned(barriers, 160, barrierLength, static_cast<VZ::u32>(renderer.BarriersSubmitted()));
        AppendText(barriers, 160, barrierLength, L" transitions in ");
        AppendUnsigned(barriers, 160, barrierLength, static_cast<VZ::u32>(renderer.BarrierCalls()));
        AppendText(barriers, 160, barrierLength, L" ResourceBarrier calls (last recorded frame)");
        VZ::StartupTrace::Write(barriers);
        VZ::StartupTrace::Write(L"\n");
    }

    // Reports a startup/render failure: always to the debugger, and as a message
    // box in the interactive run.
    void ReportFatal(const wchar_t* stage,
                     VZ::i32 code,
                     bool showDialog,
                     const char* detail = nullptr) noexcept
    {
        VZ::StartupTrace::Write(L"VectorZero: FAILED ");
        VZ::StartupTrace::Write(stage);
        VZ::StartupTrace::Write(L"\n");
        if ((detail != nullptr) && (detail[0] != '\0'))
        {
            VZ::StartupTrace::Write(L"  D3D12: ");
            VZ::StartupTrace::WriteAscii(detail);
            VZ::StartupTrace::Write(L"\n");
        }

        if (!showDialog) return;

        wchar_t message[1024] = {};
        VZ::u32 length = 0;
        AppendText(message, 1024, length, L"VectorZero could not start the render loop.\r\n\r\nStage: ");
        AppendText(message, 1024, length, stage);
        AppendText(message, 1024, length, L"\r\nExit code: ");
        AppendSigned(message, 1024, length, code);
        if ((detail != nullptr) && (detail[0] != '\0'))
        {
            AppendText(message, 1024, length, L"\r\n\r\nDirect3D 12 says:\r\n");
            AppendAscii(message, 1024, length, detail);
        }
        AppendText(message, 1024, length, L"\r\n\r\nThe Output window of the debugger carries the same information.");
        (void)MessageBoxW(nullptr, message, L"VectorZero", MB_OK | MB_ICONERROR);
    }

    // ---- 01_Core smoke tests (return 0 on success, non-zero error code) ----

    // Payload of the HandleArray test.
    struct PooledObject
    {
        VZ::i32 Value;
        VZ::f32 Weight;
    };

    constexpr VZ::i32 kPoolItems = 512;
    constexpr VZ::u32 kMapEntries = 4096;

    // Backing store for every container below *and* for the renderer itself: one
    // static block, no new/delete, no large stack frames. The renderer is the big
    // tenant (its scene table alone is 160 KiB, i.e. exactly what C6262 flags), so
    // the block is sized to hold the container tests plus a whole DemoRenderer with
    // room to spare.
    // 8 MiB: the renderer's scene tables, the entity store (1 MiB of SoA rows), the
    // streamer's per-chunk handle table (157 KiB) and the camera-relative instance
    // buffer (640 KiB) all come from here. Still a static block - no heap.
    alignas(64) VZ::u8 g_ArenaMemory[8 * 1024 * 1024];

    // Generational handles: recycling, staleness and dense storage.
    int RunHandleArrayTest(VZ::ArenaAllocator& arena)
    {
        using namespace VZ;

        HandleArray<PooledObject> pool;
        if (!pool.Initialize(&arena, 1024)) return 10;

        Handle handles[kPoolItems];
        for (i32 i = 0; i < kPoolItems; ++i)
        {
            PooledObject object;
            object.Value = i;
            object.Weight = static_cast<f32>(i) * 0.5f;

            handles[i] = pool.Add(object);
            if (!IsHandleValid(handles[i])) return 11;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems)) return 12;

        // Dense storage: [Data(), Data() + Count()) is packed, no holes.
        const PooledObject* dense = pool.Data();
        i64 denseSum = 0;
        for (u32 i = 0; i < pool.Count(); ++i) denseSum += dense[i].Value;
        if (denseSum != ((static_cast<i64>(kPoolItems) * (kPoolItems - 1)) / 2)) return 13;

        // Drop every other object.
        for (i32 i = 0; i < kPoolItems; i += 2)
        {
            if (!pool.Remove(handles[i])) return 14;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems / 2)) return 15;

        // The removed handles are now stale and must never resolve.
        for (i32 i = 0; i < kPoolItems; i += 2)
        {
            if (pool.Get(handles[i]) != nullptr) return 16;
            if (pool.Contains(handles[i])) return 17;
        }

        // Survivors keep their payload.
        for (i32 i = 1; i < kPoolItems; i += 2)
        {
            const PooledObject* object = pool.Get(handles[i]);
            if ((object == nullptr) || (object->Value != i)) return 18;
        }

        // Freed slots are recycled with a bumped generation, so the *old*
        // handles stay dead even though the slot is live again (no ABA).
        for (i32 i = 0; i < kPoolItems / 2; ++i)
        {
            PooledObject object;
            object.Value = -1 - i;
            object.Weight = 1.0f;

            const Handle handle = pool.Add(object);
            if (!IsHandleValid(handle)) return 19;
            if (pool.Get(handle) == nullptr) return 20;
            if (pool.Contains(handles[i * 2])) return 21;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems)) return 22;

        // Dense index -> handle -> object round-trip.
        const Handle first = pool.HandleAt(0);
        const PooledObject* firstObject = pool.Get(first);
        if ((firstObject == nullptr) || (firstObject != pool.Data())) return 23;

        if (!pool.Remove(first)) return 24;
        if (pool.Get(first) != nullptr) return 25;

        pool.Reset();
        if (pool.Count() != 0) return 26;
        if (pool.Get(handles[1]) != nullptr) return 27;    // Reset invalidates everything

        return 0;
    }

    // Open-addressing map: growth/rehash, overwrite, tombstones, iteration.
    int RunFlatHashMapTest(VZ::ArenaAllocator& arena)
    {
        using namespace VZ;

        FlatHashMap<u32, u32> map;
        if (!map.Initialize(&arena, 64)) return 30;

        // i * 0x9E3779B1 is a bijection on u32 (odd multiplier), so all keys are
        // distinct and the table has to grow well past its initial capacity.
        for (u32 i = 0; i < kMapEntries; ++i)
        {
            if (!map.Insert(i * 2654435761u, i)) return 31;
        }
        if (map.Count() != kMapEntries) return 32;
        if (map.Capacity() < kMapEntries) return 33;            // must have grown

        for (u32 i = 0; i < kMapEntries; ++i)
        {
            const u32* value = map.Find(i * 2654435761u);
            if ((value == nullptr) || (*value != i)) return 34;
        }
        if (map.Contains(2u)) return 35;                        // all stored keys are odd

        // Overwriting must not add an entry.
        if (!map.Insert(1u * 2654435761u, 777u)) return 36;
        const u32* overwritten = map.Find(2654435761u);
        if ((overwritten == nullptr) || (*overwritten != 777u)) return 37;
        if (map.Count() != kMapEntries) return 38;

        // Remove half of the entries: lookups must still traverse tombstones.
        for (u32 i = 0; i < kMapEntries; i += 2)
        {
            if (!map.Remove(i * 2654435761u)) return 39;
        }
        if (map.Count() != (kMapEntries / 2)) return 40;
        if (map.Tombstones() == 0) return 41;

        for (u32 i = 0; i < kMapEntries; i += 2)
        {
            if (map.Find(i * 2654435761u) != nullptr) return 42;
        }
        for (u32 i = 1; i < kMapEntries; i += 2)
        {
            const u32 expected = (i == 1) ? 777u : i;   // i == 1 was overwritten above
            const u32* value = map.Find(i * 2654435761u);
            if ((value == nullptr) || (*value != expected)) return 43;
        }

        // Iteration visits exactly the live entries: values are 1, 3, ..., 4095
        // with the entry for key 0x9E3779B1 overwritten to 777.
        u64 sum = 0;
        map.ForEach([&sum](const u32& key, const u32& value)
        {
            (void)key;
            sum += value;
        });
        if (sum != (4195080ull)) return 44;                      // 2048^2 - 1 + 777

        map.Clear();
        if (map.Count() != 0) return 45;
        if (map.Tombstones() != 0) return 46;
        if (map.Find(2654435761u) != nullptr) return 47;

        return 0;
    }

    // Wall clock (QueryPerformanceCounter) + CPU cycle counter (__rdtsc).
    int RunTimerTest()
    {
        using namespace VZ;

        if (Timer::TicksPerSecond() == 0) return 50;
        if (!Timer::IsHighResolution()) return 51;

        const u64 startTicks = Timer::NowTicks();
        if (startTicks == 0) return 52;

        Timer stopwatch;
        stopwatch.Start();

        CpuTimer cycles;
        cycles.Start();

        // volatile keeps the loop alive; plain assignment (not +=) because
        // compound assignment on a volatile is deprecated in C++20.
        volatile f64 accumulator = 0.0;
        for (i32 i = 0; i < 100000; ++i)
        {
            accumulator = accumulator + (static_cast<f64>(i) * 0.25);
        }

        const f64 elapsedSeconds = stopwatch.ElapsedSeconds();
        const f64 elapsedMilliseconds = stopwatch.ElapsedMilliseconds();
        const u64 elapsedCycles = cycles.ElapsedCycles();
        const f64 restartSeconds = stopwatch.RestartSeconds();
        const u64 restartCycles = cycles.RestartCycles();

        if (Timer::NowTicks() < startTicks) return 53;           // monotonic
        if (!(elapsedSeconds > 0.0)) return 54;
        if (elapsedSeconds > 60.0) return 55;                    // sanity: not minutes
        if (!(elapsedMilliseconds > 0.0)) return 56;
        if (elapsedCycles == 0) return 57;
        if (elapsedCycles > 100000000000ull) return 58;          // sanity bound
        if (!(restartSeconds >= 0.0)) return 59;
        if (restartCycles > 100000000000ull) return 60;
        if (Timer::TicksToSeconds(Timer::TicksPerSecond()) != 1.0) return 61;
        if (!(Timer::SecondsToTicks(1.0) > 0.0)) return 62;

        (void)accumulator;
        return 0;
    }
}

int WINAPI wWinMain(
    _In_ HINSTANCE hInstance,
    _In_opt_ HINSTANCE hPrevInstance,
    _In_ PWSTR pCmdLine,
    _In_ int nCmdShow)
{
    // Installed before anything else: the trace file and the crash filter are
    // what make a headless launch diagnosable at all.
    VZ::StartupTrace::SetLogFileFromEnvironment();
    VZ::StartupTrace::InstallCrashHandler();
    VZ::StartupTrace::Write(L"VectorZero: winmain entered\n");
    (void)hInstance;
    (void)hPrevInstance;
    (void)pCmdLine;
    (void)nCmdShow;

    using namespace VZ;

    // --- JobSystem smoke test -------------------------------------------------
    // Dispatch N jobs, each incrementing a shared atomic counter and releasing a
    // JobCounter. After Wait() the counter must be exactly N with zero lost
    // updates (validates the lock-free queue + worker pool end to end).
    VZ::StartupTrace::Write(L"selftest: job system\n");
    if (!JobSystem::Initialize())
        return 1;

    constexpr i32 kJobCount = 20000;
    VZ_CACHE_ALIGN i32 sharedSum = 0;
    JobCounter counter;
    counter.Add(kJobCount);

    // The queue is bounded (4096 slots), so a tight submit loop outruns the
    // workers on a small machine and Submit reports "full". Retrying is the
    // documented backpressure path - dropping the submission would leave the
    // counter (already armed with kJobCount) waiting for a job that never runs.
    constexpr i64 kSubmitSpinBudget = 200000000;
    i64 submitSpins = 0;

    for (i32 i = 0; i < kJobCount; ++i)
    {
        Job job;
        job.Function = [](void* data) {
            VZ::i32* p = static_cast<VZ::i32*>(data);
            VZ::AtomicFetchAdd(p, 1);
        };
        job.Data = &sharedSum;
        job.Counter = &counter;

        while (!JobSystem::Submit(job))
        {
            if (++submitSpins > kSubmitSpinBudget) return 6;   // pool is not draining
            YieldProcessor();
            if ((submitSpins & 0xFF) == 0) SwitchToThread();
        }
    }

    counter.Wait();
    JobSystem::Shutdown();

    if (sharedSum != kJobCount) return 2;        // lost update / race detected
    if (JobSystem::IsInitialized()) return 3;    // Shutdown did not complete

    // --- Containers + Telemetry smoke test ------------------------------------
    // One arena feeds both containers; it owns no memory itself and is never
    // new/delete'd - the static block above is the whole backing store.
    VZ::StartupTrace::Write(L"selftest: containers and telemetry\n");
    ArenaAllocator arena(g_ArenaMemory, sizeof(g_ArenaMemory));
    if (!arena.IsInitialized()) return 4;

    if (const int result = RunHandleArrayTest(arena); result != 0) return result;
    if (const int result = RunFlatHashMapTest(arena); result != 0) return result;
    if (const int result = RunTimerTest(); result != 0) return result;

    if (!arena.Owns(g_ArenaMemory)) return 5;

    // --- Launch options -------------------------------------------------------
    // No arguments: a visible window drawing the terrain clipmap (and nothing else -
    // see `streamingWorld` below) until the user closes it. `--smoke`: one frame, no
    // window on screen, exit 0 - the automation path (and the only way to leave the
    // loop early).
    const LaunchOptions options = ParseLaunchOptions(pCmdLine);
    const bool interactive = !options.SmokeTest;

    // --- the streamed world: off unless a cube run asks for it ----------------
    //
    // The default picture is the ground, and the ground needs no entities: streaming
    // 81 chunks of 32 768 cubes into an instance array that the default frame then
    // extracts, uploads and culls to draw nothing is work that exists only to be
    // discarded. So the world and its streamer are only *brought up* for a run that
    // draws cubes:
    //
    //   --with-cubes   the cube picture, and every culling gate CI measures on it;
    //   --stream-test  the headless streaming determinism walk, which is the streamer
    //                  itself and therefore cannot skip it.
    //
    // Everything else - the terrain, 'G', '1'..'4', 'L', --terrain-lod-test, the
    // --terrain-corner-* views - runs with an empty world: 0 entities, 0 chunks, an
    // instance count of 0 per frame, and no CPU spent filling an array nobody reads.
    const bool streamingWorld = options.WithCubes || options.StreamTest;

    // --- The world: SoA entity store + deterministic chunk streaming ----------
    //
    // Everything the world owns comes from the same arena as the renderer: the
    // entity rows (1 MiB of f64/i32 arrays), the streamer's per-chunk handle table
    // (157 KiB) and the camera-relative instance buffer. Both objects are megabytes,
    // so they are constructed in arena memory rather than on the entry point's
    // stack - and construction is the only thing that ever "allocates".
    constexpr VZ::usize kWorldAlignment =
        (alignof(VZ::WorldStorage) > 64u) ? static_cast<VZ::usize>(alignof(VZ::WorldStorage))
                                          : static_cast<VZ::usize>(64u);

    void* const worldMemory = arena.Allocate(sizeof(VZ::WorldStorage), kWorldAlignment);
    if (worldMemory == nullptr)
    {
        ReportFatal(L"world storage from the arena (the entity store does not fit)", 61, interactive);
        return 61;
    }

    VZ::WorldStorage* const world = new (worldMemory) VZ::WorldStorage();
    if (streamingWorld)
    {
        world->Initialize();                  // 32 768 entities, the streaming ceiling
    }

    void* const streamerMemory = arena.Allocate(sizeof(VZ::ChunkStreamer), 64);
    if (streamerMemory == nullptr)
    {
        ReportFatal(L"streamer storage from the arena (the chunk table does not fit)", 61, interactive);
        return 61;
    }

    VZ::ChunkStreamer* const streamer = new (streamerMemory) VZ::ChunkStreamer();
    if (!streamer->Initialize(world))
    {
        ReportFatal(L"chunk streamer initialisation", 61, interactive);
        return 61;
    }

    // The camera's starting point is also the world's starting point, so the first
    // streamed square is the one the first frame draws.
    //
    // With cubes (--with-cubes) the camera is where it has always been: 110 m above the
    // field and 900 m south of the origin, looking down over the wall rows at the angle
    // the Hi-Z test is measured at. Every culling gate in CI compares against the
    // numbers that view produces, so it must not move.
    //
    // Without cubes - the default - the camera stands on the ground. It now has to, and
    // that is the honest way to say what changed: the ground is 4 km across, which puts
    // its far edge far outside any field of view, so a camera looking at the ground from
    // outside it no longer has an outside to stand in. Standing on it is also the view the
    // rings are about: 2 m cells under the player, then 4, 8, 16, 32, 64, 128 and 256 m
    // cells out to the horizon at 4 km, with all seven seams between them in the frame.
    //
    // The y of a terrain view is *not* written here. The ground under a point is a number
    // only the height field knows - it is a generated archipelago, and moving the generator
    // by one metre would put a hard-coded eye underground, which is exactly what happened
    // the first time this field grew. So a terrain view names (x, z) and an eye height
    // above the ground, and the y is filled in below, once the renderer has the field and
    // before the first frame. The camera line is written there too, so it quotes the eye
    // the run actually used.
    VZ::RenderCameraDesc cameraDesc;
    const wchar_t* viewLine = nullptr;
    bool groundView = false;                    // true: y is measured, not named
    VZ::f32 eyeAboveGround = 0.0f;
    if (options.WithCubes)
    {
        cameraDesc.WorldPosition = VZ::Vec3d(0.0, 110.0, -900.0);
        cameraDesc.Pitch = -0.35f;              // looking down over the wall rows
        viewLine = L"camera: world view - 900 m south of the origin, 110 m up\n";
    }
    else if (options.TerrainCornerSW)
    {
        // Corner to corner: this one looks north-east, --terrain-corner-ne looks back
        // south-west from the opposite end. The two cameras are 5 385 m apart, which is the
        // longest line the ground offers, and the CI compares their level tables to prove
        // the rings follow the camera and not the ground. Both stand over the one corner
        // of the field the generator leaves as deep strait - a corner view is about the
        // rings, and flat ground under them keeps the level table readable.
        cameraDesc.WorldPosition = VZ::Vec3d(-1904.0, 0.0, -1904.0);
        cameraDesc.Yaw = 0.7853982f;            // pi/4: forward is (+x, +z)
        cameraDesc.Pitch = -0.12f;
        groundView = true;
        eyeAboveGround = 2.0f;
        viewLine = L"camera: terrain corner view - south-west corner, looking north-east "
                   L"across the ground\n";
    }
    else if (options.TerrainCornerNE)
    {
        cameraDesc.WorldPosition = VZ::Vec3d(1904.0, 0.0, 1904.0);
        cameraDesc.Yaw = 3.9269908f;            // pi + pi/4: forward is (-x, -z)
        cameraDesc.Pitch = -0.12f;
        groundView = true;
        eyeAboveGround = 2.0f;
        viewLine = L"camera: terrain corner view - north-east corner, looking south-west "
                   L"across the ground\n";
    }
    else
    {
        // On the south beach of the main island, 2 m over it, looking north: shallow water
        // behind, the 15 m terrace underfoot and ahead of it, then the hills and the peaks.
        // 360 m south of the origin is where the generator puts that beach; the eye height
        // is what makes it a view rather than a hole.
        cameraDesc.WorldPosition = VZ::Vec3d(0.0, 0.0, -360.0);
        cameraDesc.Pitch = -0.05f;              // 3 degrees down: the ground fills the frame
        groundView = true;
        eyeAboveGround = 2.0f;
        viewLine = L"camera: terrain view - 360 m south of the origin, on the south beach, "
                   L"looking north along the ground\n";
    }
    // 60 m/s is a comfortable walk. Shift multiplies it by 8: 480 m/s, five seconds to
    // cross the 4 km field, and within the 300..500 m/s the widened world was asked for.
    // 900 m/s was right for a 256 m field and is a slideshow for this one.
    cameraDesc.MoveSpeed = 60.0f;               // metres per second
    cameraDesc.FastMultiplier = 8.0f;           // Shift: 480 m/s
    // 10 km: the ground is 4 km across, so from a corner the opposite corner is 5.4 km away
    // and from an altitude of 2 km the horizon is at 8 km. 12 km drew nothing extra, and
    // 6 km would clip the far edge off the launch view.
    cameraDesc.FarZ = 10000.0f;

    if (streamingWorld) streamer->Update(cameraDesc.WorldPosition);
    {
        wchar_t line[192] = {};
        const VZ::ChunkStreamer::ChunkCoord centre = streamer->CenterChunk();
        VZ::u32 length = 0;
        AppendText(line, 192, length, L"world: ");
        AppendUnsigned(line, 192, length, world->Count());
        AppendText(line, 192, length, L" entities in ");
        AppendUnsigned(line, 192, length, streamer->ActiveChunkCount());
        AppendText(line, 192, length, L" chunks around (");
        AppendSigned(line, 192, length, centre.X);
        AppendText(line, 192, length, L", ");
        AppendSigned(line, 192, length, centre.Z);
        AppendText(line, 192, length, L")");
        if (streamingWorld)
        {
            AppendText(line, 192, length, L", first stream ");
            AppendFixed2(line, 192, length, static_cast<VZ::f32>(streamer->LastStreamMilliseconds()));
            AppendText(line, 192, length, L" ms");
        }
        else
        {
            // Said out loud, with the number: an empty world is the intended default and
            // not a streamer that failed to find its entities.
            AppendText(line, 192, length, L", streaming off - the ground needs no entities "
                                            L"(pass --with-cubes for the cube picture)");
        }
        VZ::StartupTrace::Write(line);
        VZ::StartupTrace::Write(L"\n");
    }

    if (streamer->DroppedEntities() != 0u)
    {
        // A chunk needed more entities than the per-chunk budget allows: the world is
        // silently smaller than it should be, which is a bug, not a tuning choice.
        ReportFatal(L"the per-chunk entity budget was exceeded", 61, interactive);
        return 61;
    }

    // ---- --stream-test: determinism without a window or a device --------------
    //
    // Fly a grid walk that leaves the starting square and comes back, then compare
    // the world checksum with the one taken before the walk. Every step goes through
    // the same StreamToChunk() the render loop uses, so this is the shipped streaming
    // path, not a test-only one.
    // ---- terrain clipmap regression, CPU only --------------------------------
    //
    // The architecture is arithmetic - a centre, a snap, eight rectangles per ring, a clip -
    // so it is checked without a device, a window or a frame: build the pass, hand it a
    // camera, read the rectangle list. Hard check with its own exit code, because "the
    // ground under the camera went coarse" is not something a screenshot proves and "a
    // hole in the middle of the field" is not something a warning catches.
    //
    // The checks are listed at RunTerrainLodTest: snapping, exact-once coverage of the
    // field, seams only on ring boundaries, a 3.8 km walk, and the pinned base levels. They read
    // the same list the draw loop reads, so they cannot pass on a picture the GPU would not
    // produce.
    if (options.TerrainLodTest)
    {
        const VZ::u32 failures = RunTerrainLodTest();
        if (failures != 0u) return 65;
        return 0;
    }

    if (options.StreamTest)
    {
        VZ::StartupTrace::Write(L"stream-test: walking the chunk grid\n");

        const VZ::u64 before = world->Checksum();
        const VZ::u32 beforeCount = world->Count();
        const VZ::ChunkStreamer::ChunkCoord startCentre = streamer->CenterChunk();

        // A ring of moves that never revisits the start until the last step: +x, +z,
        // -x, -z, each 4 chunks, which unloads and reloads the square several times.
        constexpr VZ::i32 kStep = 4;
        const VZ::i32 walk[][2] = {
            { kStep, 0 }, { kStep, kStep }, { 0, kStep }, { -kStep, kStep },
            { -kStep, 0 }, { -kStep, -kStep }, { 0, -kStep }, { kStep, -kStep },
        };

        VZ::ChunkStreamer::ChunkCoord centre = streamer->CenterChunk();
        VZ::f64 worstStepMs = 0.0;
        VZ::u32 steps = 0;

        for (const VZ::i32 (&delta)[2] : walk)
        {
            // Sub-stepped so a "jump" is a series of real boundary crossings, which is
            // what the frame loop does when the camera flies.
            for (VZ::i32 sub = 0; sub < kStep; ++sub)
            {
                centre.X += (delta[0] != 0) ? ((delta[0] > 0) ? 1 : -1) : 0;
                centre.Z += (delta[1] != 0) ? ((delta[1] > 0) ? 1 : -1) : 0;
                streamer->StreamToChunk(centre.X, centre.Z);
                ++steps;
                if (streamer->LastStreamMilliseconds() > worstStepMs)
                {
                    worstStepMs = streamer->LastStreamMilliseconds();
                }
            }
        }

        // Back to the start: the square must regenerate bit for bit. The start chunk was
        // read back before the walk rather than written out here, so changing the
        // camera's spawn point cannot quietly turn this into a comparison of two
        // different places.
        streamer->StreamToChunk(startCentre.X, startCentre.Z);
        const VZ::u64 after = world->Checksum();

        {
            wchar_t line[224] = {};
            VZ::u32 length = 0;
            AppendText(line, 224, length, L"stream-test: ");
            AppendUnsigned(line, 224, length, steps);
            AppendText(line, 224, length, L" crossings | worst ");
            AppendFixed2(line, 224, length, static_cast<VZ::f32>(worstStepMs));
            AppendText(line, 224, length, L" ms | ");
            AppendUnsigned(line, 224, length, world->Count());
            AppendText(line, 224, length, L" entities | ");
            // u64 counters: narrowed on purpose for the log line, and 4 billion chunk
            // transitions is ~40 years of flying at 900 m/s.
            AppendUnsigned(line, 224, length, static_cast<VZ::u32>(streamer->ChunksLoaded()));
            AppendText(line, 224, length, L" loaded / ");
            AppendUnsigned(line, 224, length, static_cast<VZ::u32>(streamer->ChunksUnloaded()));
            AppendText(line, 224, length, L" unloaded");
            VZ::StartupTrace::Write(line);
            VZ::StartupTrace::Write(L"\n");
        }

        const bool deterministic = (after == before) && (world->Count() == beforeCount) &&
                                   (streamer->ActiveChunkCount() == VZ::ChunkStreamer::kChunkSlots) &&
                                   (world->Count() == streamer->EntitiesInActiveChunks());
        if (!deterministic)
        {
            VZ::StartupTrace::Write(L"stream-test: FAILED - the world is not reproducible\n");
            return 62;
        }

        VZ::StartupTrace::Write(world->IsConsistent()
                                    ? L"stream-test: the store stayed packed and consistent\n"
                                    : L"stream-test: FAILED - the store is inconsistent\n");
        if (!world->IsConsistent()) return 63;

        VZ::StartupTrace::Write(L"stream-test: OK - the same chunk regenerated bit for bit\n");
        return 0;
    }

    // --- Platform window + DirectX 12 render loop -----------------------------
    VZ::WindowDesc windowDesc;
    windowDesc.Title = L"VectorZero - bindless DX12 cube (WASD/QE + mouse, Esc to quit)";
    windowDesc.Width = 1280;
    windowDesc.Height = 720;
    windowDesc.Visible = interactive;      // --smoke still needs an HWND, not a visible window

    VZ::StartupTrace::Write(L"selftest: done\n");
    VZ::StartupTrace::Write(L"VectorZero: creating the window\n");
    VZ::Window window;
    if (!window.Create(windowDesc))
    {
        ReportFatal(L"window creation (RegisterClassExW / CreateWindowExW)", 40, interactive);
        return 40;
    }

    // The whole point of the default launch: a window the user can see. CI asserts
    // this line, so "it exited without showing anything" cannot come back silently.
    VZ::StartupTrace::Write(window.IsVisible() ? L"window: visible\n" : L"window: NOT visible\n");

    // Input needs the HWND for Raw Input, and the window forwards every message
    // to it (keyboard, mouse buttons, WM_INPUT).
    VZ::Input input;
    if (!input.Initialize(window.NativeHandle()))
    {
        ReportFatal(L"input initialisation (Raw Input registration)", 44, interactive);
        window.Destroy();
        return 44;
    }
    window.AttachInput(&input);
    if (interactive) input.SetMouseLook(true);     // hide the cursor, keep it on the window

    VZ::StartupTrace::Write(L"VectorZero: creating the D3D12 device\n");
    Rhi::RhiDevice rhiDevice;
    if (options.ForceWarp) VZ::StartupTrace::Write(L"VectorZero: --warp, software rasterizer\n");

    // DRED has to be armed before the device exists, so the decision is made here and
    // not after the first Present fails. Debug builds keep their historic default; a
    // release build arms it when the command line asked, because 0x887A0006 is a
    // release-only visitor in this engine.
#if defined(_DEBUG)
    constexpr bool kDredByDefault = true;
#else
    constexpr bool kDredByDefault = false;
#endif
    const bool armDred = options.Dred || kDredByDefault;

    // The two cases read differently in the trace, and the choice between them is
    // compile-time: /W4 rejects an `if` on a constant, so the split is #if, not &&.
    if (options.Dred)
    {
#if defined(_DEBUG)
        VZ::StartupTrace::Write(L"VectorZero: --dred, this build arms DRED by default anyway\n");
#else
        VZ::StartupTrace::Write(L"VectorZero: --dred, arming DRED in a build that does not arm it by default\n");
#endif
    }

    if (!rhiDevice.Initialize(options.ForceWarp, options.GpuValidation, armDred))  // hardware GPU, else WARP
    {
        ReportFatal(L"Direct3D 12 device creation", 41, interactive);
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 41;
    }

    // ---- wave operations -------------------------------------------------------
    // The culling pass compacts its appends per wave, so the wave intrinsics are not
    // an optimisation the code can fall back from: without them every
    // WaveActiveCountBits() in Cull.hlsl and TriangleCull.hlsl is undefined
    // behaviour. It is a device feature (D3D12_OPTIONS1), not a shader-model one, and
    // WARP always answers yes - which is exactly why this is checked here, on the
    // machine that has the real driver, instead of being inferred from a green CI run.
    {
        const Rhi::DeviceCapabilities& caps = rhiDevice.Capabilities();

        wchar_t line[192] = {};
        VZ::u32 length = 0;
        if (caps.WaveOps)
        {
            AppendText(line, 192, length, L"wave ops: available, ");
            AppendUnsigned(line, 192, length, caps.WaveLaneCountMin);
            AppendText(line, 192, length, L"..");
            AppendUnsigned(line, 192, length, caps.WaveLaneCountMax);
            AppendText(line, 192, length, L" lanes");
        }
        else
        {
            AppendText(line, 192, length, L"wave ops: NOT supported by this device");
        }
        AppendText(line, 192, length, L" | shader model ");
        AppendUnsigned(line, 192, length, caps.ShaderModelMajor);
        AppendText(line, 192, length, L".");
        AppendUnsigned(line, 192, length, caps.ShaderModelMinor);
        AppendText(line, 192, length, rhiDevice.GpuValidationEnabled() ? L" | GPU validation on"
                                                                       : L" | GPU validation off");
        // DRED is what turns "the device was removed" into "the GPU stopped on this
        // dispatch, in this command list, faulting this allocation" - so whether it is
        // armed is part of the run's own record.
        AppendText(line, 192, length, rhiDevice.DeviceRemovedExtendedDataEnabled()
                                          ? L" | DRED armed"
                                          : L" | DRED off");
        VZ::StartupTrace::Write(line);

        // --dred that did not take effect is a fact about the run, not a detail: a
        // device removal from it would arrive with no breadcrumbs and look like a
        // silent hang.
        if (options.Dred && !rhiDevice.DeviceRemovedExtendedDataEnabled())
        {
            VZ::StartupTrace::Write(L"VectorZero: --dred was requested but the Direct3D 12 runtime "
                                    L"refused the DRED settings; a device removal will have no "
                                    L"breadcrumbs\n");
        }
        VZ::StartupTrace::Write(L"\n");

        if (!caps.WaveOps)
        {
            // Refusing here is the honest failure: the alternative is a device removal
            // a few seconds later, blamed on the driver.
            ReportFatal(L"culling requires wave operations (D3D12_OPTIONS1.WaveOps)", 64, interactive);
            rhiDevice.Shutdown();
            window.AttachInput(nullptr);
            input.Shutdown();
            window.Destroy();
            return 64;
        }
    }

    VZ::StartupTrace::Write(L"VectorZero: creating the swap chain\n");
    Rhi::RhiSwapChain swapChain;
    if (!swapChain.Initialize(rhiDevice, window.NativeHandle(), window.ClientWidth(), window.ClientHeight()))
    {
        ReportFatal(L"swap chain creation", 42, interactive);
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 42;
    }

    // A hidden window is never composited, so waiting for a vblank could block
    // forever: the automated run presents without synchronisation.
    // Vsync is on for the interactive run and off for every headless one. It is also a
    // key ('V'): with vsync on, the title bar reports the refresh rate - 60 Hz looks
    // like 16.67 ms no matter how cheap the frame is - so a frame-time comparison
    // needs it off. That is the only way the number in the title can be read as a
    // measurement rather than as a refresh-rate echo.
    bool vsyncEnabled = interactive && !options.NoVsync;
    if (!vsyncEnabled) swapChain.SetVsyncEnabled(false);

    VZ::StartupTrace::Write(L"VectorZero: building the GPU-driven scene pipeline\n");

    // The renderer owns the scene table (10 000 x 16 bytes = 160 KiB) and the mesh
    // data around it, so it is the one object in this function that must not be a
    // local: a 167 KiB stack frame is what C6262 reports, and a frame that size is
    // an overflow waiting for the first deep call chain. The arena hands out the
    // storage - the block is static, so this is still no heap allocation - and the
    // placement new only runs the constructor. Destruction is explicit for the same
    // reason: the storage is not owned by anyone's scope.
    // Alignment, not AllocateArray<u8>: the scene table inside is alignas(64), so
    // the storage has to be cache-line aligned even though it is reached through raw
    // bytes. The request is at least 64 and never less than the type asks for, which
    // makes it correct by construction: g_ArenaMemory is alignas(64) and
    // ArenaAllocator aligns every request up from that base. An earlier version
    // instead asserted alignof(DemoRenderer) >= 64 - and a compiler that computes a
    // smaller alignment for the class then failed the build over a property the
    // allocation never actually needed.
    constexpr VZ::usize kRendererAlignment =
        (alignof(VZ::DemoRenderer) > 64u) ? static_cast<VZ::usize>(alignof(VZ::DemoRenderer))
                                          : static_cast<VZ::usize>(64u);
    static_assert(kRendererAlignment >= 64u, "the arena block below is 64-byte aligned");
    void* const rendererMemory = arena.Allocate(sizeof(VZ::DemoRenderer), kRendererAlignment);
    if (rendererMemory == nullptr)
    {
        ReportFatal(L"renderer storage from the arena (DemoRenderer does not fit)", 45, interactive);
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 45;
    }

    VZ::DemoRenderer* const renderer = new (rendererMemory) VZ::DemoRenderer();
    VZ::StartupTrace::Write(L"renderer: arena storage, ");
    VZ::StartupTrace::Write(L"remaining after it is in place: ");
    {   // one number, so a too-small arena is visible in the trace instead of a crash
        wchar_t bytes[32] = {};
        VZ::u32 length = 0;
        AppendUnsigned(bytes, 32, length, static_cast<VZ::u32>(arena.Remaining()));
        VZ::StartupTrace::Write(bytes);
    }
    VZ::StartupTrace::Write(L" bytes\n");

    if (!renderer->Initialize(rhiDevice, swapChain, options.ForceDescriptorTable))
    {
        const VZ::u32 failureCode = renderer->LastExitCode();     // 50 + InitStage
        ReportFatal(L"scene pipeline creation (50 shaders, 51 heap, 52 root sig, "
                    L"53 PSO, 54 ring, 55 buffer, 56 upload, 57 descriptors, "
                    L"58 scene, 59 culling, 60 indirect arguments + meshlets)",
                    static_cast<VZ::i32>(failureCode),
                    interactive,
                    renderer->LastDiagnostic());
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return static_cast<int>(failureCode);
    }

    // The terrain starts in whichever fill the command line asked for, before the
    // first frame is recorded - so a headless run exercises the same PSO a picture of
    // it would have come from.
    if (options.TerrainWire)
    {
        renderer->SetTerrainWireframe(true);
        VZ::StartupTrace::Write(L"terrain: wireframe (--terrain-wire)\n");
    }
    // The cube draws: off unless asked for. The culling dispatches, the pyramid and the
    // statistics run either way, so a terrain-only run still reports the counters - it
    // just does not put the cubes on the screen.
    renderer->SetWorldDrawn(options.WithCubes);
    VZ::StartupTrace::Write(options.WithCubes
                                ? L"cubes: drawn (--with-cubes)\n"
                                : L"cubes: hidden (the default; --with-cubes draws them)\n");

    // The LOD mode. Auto is the default - nine rings around the camera, rebuilt from it
    // every frame, starting at the level the altitude bias asks for - and --terrain-lod N
    // pins that starting level, which is what the CI sweep uses to measure each stack on
    // its own. A level that does not exist is named rather than silently clamped.
    //
    // The ring layout is printed on the first frame, not here: before a frame has been
    // recorded no camera has been applied, and a line at this point would be describing
    // state nobody chose.
    if (options.TerrainLandmarks)
    {
        renderer->SetTerrainLandmarks(true);
        wchar_t line[224] = {};
        VZ::u32 length = 0;
        AppendText(line, 224, length, L"terrain: scale references on (--terrain-landmarks) - ");
        AppendUnsigned(line, 224, length, renderer->TerrainLandmarkCount());
        AppendText(line, 224, length, L" of them, on land above 2 m\n");
        VZ::StartupTrace::Write(line);
    }

    if (options.TerrainLod != kNoTerrainLod)
    {
        // Pins are 0..3 - the four stacks the cost of one level is measured for. The pass
        // itself accepts up to the altitude maximum (five bands now), but a CLI argument
        // above 3 is a typo, and the refusal line below is what says so.
        if ((options.TerrainLod <= 3u) && renderer->SetTerrainLod(options.TerrainLod))
        {
            // The pinned base, not the ring list: pinning moves a number and the next frame
            // is what builds the rectangles from it, so the first frame prints the line. A
            // summary printed here would say "0 tris, centre (0, 0)" - true of a list that
            // has not been built yet, and read as a bug.
            VZ::StartupTrace::Write(L"terrain: base level pinned by --terrain-lod\n");
        }
        else
        {
            VZ::StartupTrace::Write(L"terrain: --terrain-lod wants 0..3, staying in auto-LOD\n");
        }
    }

    // The A/B switch of the geometry pass, before the first frame is recorded.
    if (options.NoTriangleCull)
    {
        renderer->SetTriangleCullingEnabled(false);
        VZ::StartupTrace::Write(L"triangles: compute culling off (--no-triangle-cull)\n");
    }

    // ---- the eye on the ground -------------------------------------------------
    //
    // The one place a terrain view's y is decided, after the field exists and before the
    // first frame. `SampleHeight` is the renderer's own bilinear read of the height field,
    // i.e. the surface the vertex shader will also interpolate, so the eye is the same two
    // metres above the ground the line below claims it is.
    if (groundView)
    {
        const VZ::f32 ground = VZ::TerrainPass::SampleHeight(
            static_cast<VZ::f32>(cameraDesc.WorldPosition.x),
            static_cast<VZ::f32>(cameraDesc.WorldPosition.z));
        cameraDesc.WorldPosition.y = static_cast<VZ::f64>(ground) +
                                     static_cast<VZ::f64>(eyeAboveGround);
        VZ::StartupTrace::Write(viewLine);

        wchar_t line[192] = {};
        VZ::u32 length = 0;
        AppendText(line, 192, length, L"camera: eye at (");
        AppendFixed2(line, 192, length, static_cast<VZ::f32>(cameraDesc.WorldPosition.x));
        AppendText(line, 192, length, L", ");
        AppendFixed2(line, 192, length, static_cast<VZ::f32>(cameraDesc.WorldPosition.y));
        AppendText(line, 192, length, L", ");
        AppendFixed2(line, 192, length, static_cast<VZ::f32>(cameraDesc.WorldPosition.z));
        AppendText(line, 192, length, L"), ground ");
        AppendFixed2(line, 192, length, ground);
        AppendText(line, 192, length, L" m under it\n");
        VZ::StartupTrace::Write(line);
    }
    else if (viewLine != nullptr)
    {
        // The cube view names its own y: it is a culling measurement, not a landscape.
        VZ::StartupTrace::Write(viewLine);
    }

    // The camera itself is cheap (a position and two angles) and was described
    // above, next to the world it starts in.
    VZ::RenderCamera camera;
    camera.Initialize(cameraDesc);

    // ---- camera-relative instance buffer -------------------------------------
    //
    // One record per live entity, written by 04_World every frame and handed to the
    // renderer as-is. 32 768 * 16 B = 512 KiB, arena-owned, allocated once: the frame
    // loop never allocates, and a chunk loading does not resize anything.
    //
    // The renderer reads instances as GpuObject. The two types are different on
    // purpose - the renderer must not depend on the world module - so the layout is
    // pinned here instead of being assumed: same size, same alignment, same member
    // offsets. If either side ever changes, this does not compile.
    static_assert(sizeof(VZ::WorldRenderInstance) == sizeof(VZ::GpuObject),
                  "the world's instance record and the renderer's GpuObject must stay the same size");
    static_assert(alignof(VZ::WorldRenderInstance) == alignof(VZ::GpuObject),
                  "both records are read as two aligned float4s");
    static_assert(sizeof(VZ::WorldRenderInstance) == 16, "the instance record is one float4");
    static_assert(offsetof(VZ::WorldRenderInstance, Center) == offsetof(VZ::GpuObject, Center), "Center");
    static_assert(offsetof(VZ::WorldRenderInstance, Packed) == offsetof(VZ::GpuObject, Packed), "Packed");
    // The two packers are separate implementations (04_World must not include the
    // renderer's header), so the encoding itself is pinned too: same scale range,
    // same word layout. A divergence here would show up as a silently wrong size or
    // tint, which no CI gate looks for.
    static_assert(VZ::WorldRenderInstance::kMaxScaleMeters == VZ::GpuObject::kMaxScaleMeters,
                  "the two records must agree on the scale range the shader decodes");
    // Both packers, checked against each other rather than separately: the world
    // writes the tint from 0xRRGGBB, the renderer's built-in scene from floats, and
    // the shader decodes one word for both - so the two must land on the same code
    // for the primaries, which is where a swapped field shows up.
    static_assert(VZ::WorldRenderInstance::EncodeColor(0x00FF00u) == 0x07E0u,
                  "RGB565: pure green must land in the middle of the green field");
    static_assert(VZ::GpuObject::EncodeColor(1.0f, 0.0f, 0.0f) == VZ::WorldRenderInstance::EncodeColor(0xFF0000u),
                  "the two packers must agree on red");
    static_assert(VZ::GpuObject::EncodeColor(0.0f, 1.0f, 0.0f) == VZ::WorldRenderInstance::EncodeColor(0x00FF00u),
                  "the two packers must agree on green");
    static_assert(VZ::GpuObject::EncodeColor(0.0f, 0.0f, 1.0f) == VZ::WorldRenderInstance::EncodeColor(0x0000FFu),
                  "the two packers must agree on blue");
    static_assert(std::is_trivially_copyable_v<VZ::WorldRenderInstance>,
                  "the array is handed over by pointer and copied with memcpy");

    VZ::WorldRenderInstance* const instances = static_cast<VZ::WorldRenderInstance*>(
        arena.Allocate(sizeof(VZ::WorldRenderInstance) * VZ::SceneRenderer::kMaxFrameObjects,
                       alignof(VZ::WorldRenderInstance)));
    if (instances == nullptr)
    {
        ReportFatal(L"instance buffer from the arena (the frame record array does not fit)", 45, interactive);
        renderer->Shutdown();
        renderer->~DemoRenderer();
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 45;
    }

    // The extraction pass splits its range across these workers (Extract falls back to
    // one thread when the pool is not running), so a failure to start is reported but
    // not fatal.
    if (!VZ::JobSystem::Initialize())
    {
        VZ::StartupTrace::Write(L"world: the job system did not start, extraction stays serial\n");
    }
    else
    {
        VZ::StartupTrace::Write(L"world: job system running for parallel extraction\n");
    }

    // ---- keyboard self-check (automation path only) --------------------------
    // Posts real WM_KEYDOWN / WM_KEYUP messages, so the whole chain is covered:
    // window procedure -> Input -> RenderCamera. Mouse look arrives through Raw
    // Input, which cannot be synthesised, so that half is only covered by an
    // interactive run.
    if (!interactive)
    {
        VZ::StartupTrace::Write(L"input: posting W to the window\n");

        const VZ::Vec3d before = camera.WorldPosition();
        HWND hwnd = static_cast<HWND>(window.NativeHandle());

        (void)PostMessageW(hwnd, WM_KEYDOWN, static_cast<WPARAM>('W'), 0);
        for (int pump = 0; pump < 4; ++pump) (void)window.PumpMessages();

        camera.Update(input, 1.0f / 60.0f);
        const VZ::Vec3d after = camera.WorldPosition();

        (void)PostMessageW(hwnd, WM_KEYUP, static_cast<WPARAM>('W'), 0);
        for (int pump = 0; pump < 4; ++pump) (void)window.PumpMessages();
        input.EndFrame();

        const VZ::Vec3d moved = after - before;
        if (((moved.x * moved.x) + (moved.y * moved.y) + (moved.z * moved.z)) <= 0.0)
        {
            VZ::StartupTrace::Write(L"input: FAILED - W did not move the camera\n");
            swapChain.WaitForGpu();
            swapChain.Shutdown();
            rhiDevice.Shutdown();
            window.AttachInput(nullptr);
            input.Shutdown();
            window.Destroy();
            return 47;
        }

        VZ::StartupTrace::Write(L"input: keyboard W moved the camera forward\n");

        // Put the camera back where the run was configured to stand. The self-check walks
        // it one frame of movement (~1 m along the view direction), and leaving that in
        // would mean every automated run is drawn from a viewpoint nobody asked for: the
        // first frame's LOD table, its coverage and the camera the trace reports would all
        // describe a point 1 m off the one the command line named. The world's streaming
        // centre was seeded from the configured position too, so restoring keeps the two
        // in agreement.
        camera.SetWorldPosition(before);
        VZ::StartupTrace::Write(L"input: camera returned to its configured position\n");
    }

    VZ::Timer frameTimer;
    frameTimer.Start();

    // Frame-time smoothing: a raw per-frame number flickers too fast to read, and
    // an average over the whole run hides a stall. An exponential average with a
    // 1/16 weight is what a profiler overlay would show.
    VZ::f32 smoothedFrameMs = 0.0f;
    HWND telemetryWindow = static_cast<HWND>(window.NativeHandle());

    const f32 clearColor[4] = { 0.04f, 0.05f, 0.07f, 1.0f };   // dark blue-grey
    VZ::u32 framesPresented = 0;
    // What the terrain line last said about its base and mode: the line repeats when
    // either changes (see its call site), so a reader who climbs a band sees the trace
    // climb with the ground instead of finding a stale "base LOD 0" under the window.
    VZ::u32 printedTerrainBase = 0xFFFFFFFFu;
    bool printedTerrainAuto = false;
    VZ::u32 baselineDrawn = 0;      // coverage of the reference frame (occlusion off)
    VZ::u32 baselineTotal = 0;
    VZ::f32 baselineYaw = camera.Yaw();              // where that reference was
    VZ::Vec3d baselineEye = camera.WorldPosition();  // captured from

    // What the automated freeze test compares: where the camera stood when the cull
    // camera was pinned, and where object 0 was then (as its camera-relative centre).
    VZ::Vec3d freezeCamera = camera.WorldPosition();
    VZ::f32 freezeObject0[3] = { 0.0f, 0.0f, 0.0f };
    bool presented = true;

    // An automated run asks for the visible count once: it costs a readback and a
    // GPU wait, which is exactly what an interactive frame must never do.
    if (options.SmokeTest) renderer->RequestStats();

    VZ::StartupTrace::Write(L"VectorZero: entering the render loop\n");

    while (window.PumpMessages())
    {
        // Minimised or zero-sized client area: nothing to present, do not spin.
        if (window.IsMinimized() || (window.ClientWidth() == 0u) || (window.ClientHeight() == 0u))
        {
            input.EndFrame();          // drop this frame's edges/deltas
            Sleep(16);
            continue;
        }

        // Clamp the delta: a debugging breakpoint or a window drag must not
        // teleport the camera across the map.
        const f32 frameSeconds = static_cast<f32>(frameTimer.RestartSeconds());
        const f32 deltaSeconds = VZ::Math::Clamp(frameSeconds, 0.0f, 0.1f);

        // --- camera: WASD/QE + Raw Input mouse look ---
        // --turn: a steady yaw, so a long automated run exercises the two-phase
        // path instead of testing a still image 240 times. 0.03 rad per frame is
        // about 100 degrees per second at 60 fps: fast enough that phase 1's pyramid
        // is visibly stale, slow enough that nothing teleports.
        if (options.Turn) camera.AddYaw(0.03f);

        // --fly: two metres per frame along the current heading, horizontally. The
        // height stays put so the camera flies over the field instead of into it.
        if (options.Fly)
        {
            const VZ::Vec3 forward = camera.Forward();
            const VZ::f64 length = VZ::Math::Sqrt(static_cast<VZ::f64>(forward.x) * forward.x +
                                                  static_cast<VZ::f64>(forward.z) * forward.z);
            if (length > 1.0e-6)
            {
                const VZ::f64 step = 2.0 / length;
                camera.Translate(VZ::Vec3d(forward.x * step, 0.0, forward.z * step));
            }
        }

        camera.Update(input, deltaSeconds);

        // --- debug keys: occlusion culling and a frozen cull -------------------
        //
        // 'O' turns the Hi-Z test off and on. With it off the frame still runs the
        // same two phases, so the difference on screen is exactly what the pyramid
        // removed - which is the only honest way to look at a culling bug.
        //
        // 'F' freezes the *culling camera* only: its matrix, its instance array and its
        // pyramid stay where the key was pressed, while the render camera - the mouse,
        // the keys, the picture - keeps flying. The frame draws the frozen decision's
        // objects at their live world positions, so flying around it shows the culled
        // geometry as empty space you can look at from the side.
        //
        // Freezing the render camera instead (what handing the draw the frozen,
        // camera-relative array amounts to) glues the world to the screen: the picture
        // stops changing and the debug view is worthless.
        if (input.WasPressed(VZ::Key::O))
        {
            const bool enabled = renderer->ToggleOcclusion();
            VZ::StartupTrace::Write(enabled ? L"occlusion: on\n" : L"occlusion: off\n");
        }

        // 'T' switches the per-triangle stage off and on. Off, the frame draws the
        // visible instances with the mesh pipeline (36 vertices each, rasterizer
        // culling on); on, it draws the compacted stream. Same camera, same scene,
        // one difference - so the geometry line's last number is the only thing that
        // changes, and a bug in the compute test shows up as geometry that vanished
        // rather than as a number that disagrees with the picture.
        if (input.WasPressed(VZ::Key::T))
        {
            const bool enabled = !renderer->TriangleCullingEnabled();
            renderer->SetTriangleCullingEnabled(enabled);
            VZ::StartupTrace::Write(enabled ? L"triangles: compute culling on\n"
                                            : L"triangles: compute culling off\n");
        }

        // 'V' turns vsync off and on. Off is the mode a frame-time comparison needs:
        // with it on the title reports the refresh rate, not the frame.
        if (input.WasPressed(VZ::Key::V))
        {
            vsyncEnabled = !vsyncEnabled;
            swapChain.SetVsyncEnabled(vsyncEnabled);
            VZ::StartupTrace::Write(vsyncEnabled ? L"vsync: on (the title shows the refresh rate)\n"
                                                 : L"vsync: off (the title shows the frame time)\n");
        }

        // 'G' switches the terrain between solid fill and wireframe. Both pipeline
        // states were built at startup, so this only changes which one the next frame
        // binds - there is nothing here that can fail, stall or rebuild.
        if (input.WasPressed(VZ::Key::G))
        {
            const bool wireframe = renderer->ToggleTerrainWireframe();
            VZ::StartupTrace::Write(wireframe ? L"terrain: wireframe\n" : L"terrain: solid fill\n");
        }

        // '1'..'4' pin the stack's base level; 'L' hands it back to the altitude. Neither
        // rebuilds a PSO or touches a resource - the rectangle list is CPU state and each
        // rectangle's draw reads it - so neither can stall. The line is printed by the next
        // frame, which is the first one whose rectangles were built from the new base.
        for (VZ::u32 lod = 0u; lod < 4u; ++lod)
        {
            if (input.WasPressed(kTerrainLodKeys[lod]))
            {
                (void)renderer->SetTerrainLod(lod);
                VZ::StartupTrace::Write(L"terrain: base level pinned\n");
            }
        }
        // 'B' drops the scale references - the 12..18 m trees and the 4 m blocks - or
        // takes them away again. They are collected once (they do not move), so this is a
        // flag and, on the first press, one pass over a 16 x 16 lattice of height-field
        // samples: no resource is created, nothing is uploaded, no frame stalls.
        if (input.WasPressed(VZ::Key::B))
        {
            const bool landmarks = renderer->ToggleTerrainLandmarks();
            if (landmarks)
            {
                wchar_t line[224] = {};
                VZ::u32 length = 0;
                AppendText(line, 224, length, L"terrain: scale references on (B) - ");
                AppendUnsigned(line, 224, length, renderer->TerrainLandmarkCount());
                AppendText(line, 224, length, L" of them, on land above 2 m\n");
                VZ::StartupTrace::Write(line);
            }
            else
            {
                VZ::StartupTrace::Write(L"terrain: scale references off (B)\n");
            }
        }

        if (input.WasPressed(VZ::Key::L))
        {
            renderer->SetTerrainAutoLod(true);
            // The rings are rebuilt from the camera on the next frame, so the line here
            // can only name the mode; the next frame's terrain line carries the numbers.
            VZ::StartupTrace::Write(L"terrain: rings restored (L)\n");
        }

        if (input.WasPressed(VZ::Key::F))
        {
            if (renderer->CullFrozen())
            {
                renderer->SetCullFrozen(false);
                // The square was pinned to the anchor for as long as the freeze lasted.
                // Forget the centred chunk so the streaming block below re-sources the
                // 9x9 around the live camera in this same frame - without it, the world
                // around the player stays unloaded until the camera happens to cross a
                // chunk boundary, because Update() early-outs on the chunk it remembers.
                if (streamingWorld) streamer->InvalidateAnchor();
                VZ::StartupTrace::Write(L"cull: live\n");
            }
            else
            {
                renderer->FreezeCullingHere(camera.WorldPosition());
                VZ::StartupTrace::Write(L"cull: frozen\n");
            }
        }

        // --- world: stream the square, then rebase the live entities -----------
        //
        // Update() is two integer comparisons while the camera stays inside a chunk,
        // which is the steady state. On a boundary crossing it unloads the chunks that
        // left and generates the ones that arrived - all through swap-and-pop, all from
        // the arena, so no frame ever waits for an allocation or a file.
        // While the culling camera is frozen, the streaming world is pinned to it. The
        // frozen visible list is a list of *indices* into the instance array; a chunk
        // streaming out underneath it would renumber the objects those indices name and
        // the frame would draw a different set of entities than the one that was culled.
        // Pinning the streamer keeps the array's contents and order identical, so the
        // indices stay valid while the render camera flies wherever it likes.
        //
        // With no streamed world there is nothing to stream and nothing to extract: the
        // count is 0, the array is not touched, and the per-frame cost of the whole block
        // is one predictable branch. That is the default picture - the ground - and it is
        // the reason a terrain run does not pay for 32 768 cubes it will never draw.
        VZ::u32 instanceCount = 0u;
        if (streamingWorld)
        {
            const VZ::Vec3d& streamCentre = renderer->CullFrozen() ? renderer->CullAnchor()
                                                                   : camera.WorldPosition();
            const VZ::ChunkStreamer::ChunkCoord previousChunk = streamer->CenterChunk();
            streamer->Update(streamCentre);
            const VZ::ChunkStreamer::ChunkCoord currentChunk = streamer->CenterChunk();

            if ((currentChunk.X != previousChunk.X) || (currentChunk.Z != previousChunk.Z))
            {
                wchar_t line[192] = {};
                VZ::u32 length = 0;
                AppendText(line, 192, length, L"stream: chunk (");
                AppendSigned(line, 192, length, currentChunk.X);
                AppendText(line, 192, length, L", ");
                AppendSigned(line, 192, length, currentChunk.Z);
                AppendText(line, 192, length, L") | ");
                AppendUnsigned(line, 192, length, streamer->ActiveChunkCount());
                AppendText(line, 192, length, L" chunks | ");
                AppendUnsigned(line, 192, length, world->Count());
                AppendText(line, 192, length, L" entities | ");
                AppendFixed2(line, 192, length, static_cast<VZ::f32>(streamer->LastStreamMilliseconds()));
                AppendText(line, 192, length, L" ms");
                VZ::StartupTrace::Write(line);
                VZ::StartupTrace::Write(L"\n");
            }

            instanceCount = VZ::RenderExtraction::Extract(
                *world, camera.WorldPosition(), instances, VZ::SceneRenderer::kMaxFrameObjects);
        }
        if (!renderer->SetFrameObjects(reinterpret_cast<const VZ::GpuObject*>(instances), instanceCount))
        {
            VZ::StartupTrace::Write(L"world: the frame's instance array was rejected\n");
            presented = false;
            break;
        }

        // --- the automated freeze (--freeze) -----------------------------------
        //
        // The frames before this one are drawn live (frame 1 is also the smoke run's
        // coverage reference), and the cull camera is pinned on frame 8, once the
        // two-phase loop has converged on a decision worth freezing.
        // From then on the render camera keeps flying. The tail of the run prints both
        // halves of the proof: how far the render camera has travelled, and how far
        // object 0 has travelled *in the world* (camera position plus its
        // camera-relative centre). The array is live, so that second number stays at
        // zero; the old code, which handed the draw the frozen array, made it equal the
        // first one - the world followed the camera and the picture never changed.
        if (options.Freeze && !renderer->CullFrozen() && (framesPresented == 8u) && (instanceCount > 0u))
        {
            renderer->FreezeCullingHere(camera.WorldPosition());
            freezeCamera = camera.WorldPosition();
            freezeObject0[0] = instances[0].Center[0];
            freezeObject0[1] = instances[0].Center[1];
            freezeObject0[2] = instances[0].Center[2];
            VZ::StartupTrace::Write(L"cull: frozen by --freeze on frame 8 | the culling camera stays, "
                                    L"the render camera does not\n");
        }

        // --- what the GPU is about to be handed ------------------------------
        //
        // A frame that fills the viewport with one flat colour has two possible
        // causes: the geometry is wrong (a scale of kilometres), or the draw reads
        // the wrong buffer. The numbers below separate them, and the smoke run is
        // the only place they are cheap enough to print.
        if (options.SmokeTest && (framesPresented == 0u))
        {
            VZ::f32 maxScale = 0.0f;
            VZ::f32 maxRadius = 0.0f;
            VZ::u32 giants = 0;
            for (VZ::u32 index = 0; index < instanceCount; ++index)
            {
                // Decoded from the packed word: this line is what proves the packing
                // survived the trip, so it must not read a member that was never
                // quantised in the first place.
                const VZ::WorldRenderInstance& instance = instances[index];
                const VZ::f32 scale = instance.Scale();
                const VZ::f32 radius = instance.Radius();
                if (scale > maxScale) maxScale = scale;
                if (radius > maxRadius) maxRadius = radius;
                if (scale > 200.0f) ++giants;
            }

            wchar_t line[192] = {};
            VZ::u32 length = 0;
            AppendText(line, 192, length, L"objects: ");
            AppendUnsigned(line, 192, length, instanceCount);
            AppendText(line, 192, length, L" | max half-extent ");
            AppendFixed2(line, 192, length, maxScale);
            AppendText(line, 192, length, L" m | max radius ");
            AppendFixed2(line, 192, length, maxRadius);
            AppendText(line, 192, length, L" m | larger than 200 m: ");
            AppendUnsigned(line, 192, length, giants);
            // Only read when there is a first instance: with cubes off the array is
            // never filled, and "first centre (0.00, 0.00, 0.00)" would be a number
            // invented from uninitialised memory.
            AppendText(line, 192, length, L" | first centre ");
            if (instanceCount > 0u)
            {
                AppendText(line, 192, length, L"(");
                AppendFixed2(line, 192, length, instances[0].Center[0]);
                AppendText(line, 192, length, L", ");
                AppendFixed2(line, 192, length, instances[0].Center[1]);
                AppendText(line, 192, length, L", ");
                AppendFixed2(line, 192, length, instances[0].Center[2]);
                AppendText(line, 192, length, L")");
            }
            else
            {
                AppendText(line, 192, length, L"(none - no streamed world)");
            }
            VZ::StartupTrace::Write(line);
            VZ::StartupTrace::Write(L"\n");
        }

        // --- GPU-driven frame: culling dispatch + one indirect draw ---
        // The automated run captures its frame and inspects it: with back-face
        // culling enabled a winding mistake draws nothing at all, and with GPU-side
        // culling a plane mistake does the same - "nothing at all" looks exactly
        // like a successful launch from the outside.
        // The reference for the coverage comparison is captured at frame one, but a
        // long automated run turns the camera: two views hundreds of degrees apart
        // are two different pictures - the horizon moves and the sky (the clear
        // colour, which is not "drawn") grows and shrinks - so the 2 % tolerance,
        // which only ever meant "the camera moved a few centimetres", starts
        // measuring the turn instead of the pyramid. When the camera has actually
        // travelled since the reference, the frame before the last one re-captures
        // the reference with occlusion off, at the final pose; the last frame then
        // compares against a picture of its own view, which is what the check was
        // always meant to judge: that the pyramid removed nothing that was on
        // screen. Static runs never leave the reference, so they keep the exact
        // frame-one behaviour they were tuned on.
        const VZ::Vec3d eyeNow = camera.WorldPosition();
        const VZ::f32 yawDelta = camera.Yaw() - baselineYaw;
        const VZ::f64 eyeDeltaX = eyeNow.x - baselineEye.x;
        const VZ::f64 eyeDeltaY = eyeNow.y - baselineEye.y;
        const VZ::f64 eyeDeltaZ = eyeNow.z - baselineEye.z;
        const bool cameraLeftReference =
            ((yawDelta > 0.02f) || (-yawDelta > 0.02f)) ||
            (((eyeDeltaX * eyeDeltaX) + (eyeDeltaY * eyeDeltaY) +
              (eyeDeltaZ * eyeDeltaZ)) > 1.0);
        constexpr VZ::u32 kStatsTailFrames = 8u;
        // Every frame of the tail that would compare against a reference the camera
        // has long left re-captures that reference instead - except the final frame,
        // which must be the one that compares. The pyramid and its matrix stay a
        // consistent pair while occlusion is off (SceneRenderer gates both together),
        // so phase 1 of the final frame tests against the last reference's depth and
        // phase 2 re-checks its rejects against this frame's fresh pyramid: exactly
        // the staleness the two-phase design exists to absorb.
        const bool rebaselineThisFrame =
            options.SmokeTest && !options.Freeze && (framesPresented > 0u) &&
            (framesPresented + 1u < options.SmokeFrameCount) &&
            ((framesPresented + kStatsTailFrames) >= options.SmokeFrameCount) &&
            cameraLeftReference;
        const bool captureThisFrame = options.SmokeTest &&
                                      ((framesPresented == 0u) || rebaselineThisFrame);

        // The last frames of an automated run say out loud which way the coverage
        // reference is going: a turning run must re-capture it at the final pose,
        // and this line is how a run that did not (or did) is told apart in the
        // trace without a debugger.
        if (options.SmokeTest &&
            ((framesPresented + kStatsTailFrames) >= options.SmokeFrameCount))
        {
            wchar_t coverage[224] = {};
            VZ::u32 coverageLength = 0;
            AppendText(coverage, 224, coverageLength, L"coverage: frame ");
            AppendUnsigned(coverage, 224, coverageLength, framesPresented);
            AppendText(coverage, 224, coverageLength, L" of ");
            AppendUnsigned(coverage, 224, coverageLength, options.SmokeFrameCount);
            AppendText(coverage, 224, coverageLength, L", rebaseline ");
            AppendAscii(coverage, 224, coverageLength, rebaselineThisFrame ? "yes" : "no");
            AppendText(coverage, 224, coverageLength, L", left reference ");
            AppendAscii(coverage, 224, coverageLength, cameraLeftReference ? "yes" : "no");
            AppendText(coverage, 224, coverageLength, L", yaw delta ");
            AppendFixed2(coverage, 224, coverageLength, yawDelta);
            VZ::StartupTrace::Write(coverage);
            VZ::StartupTrace::Write(L"\n");
        }

        // Also ask for the numbers on the very last frame of a long run: the scene
        // disappearing after a while is exactly what a first-frame-only check cannot
        // see, and a visible count of 0 on frame N is unambiguous.
        // The tail of an automated run, not just its last frame. A single frame's
        // numbers are a coin toss for the phase-2 count: the camera may be facing a
        // wall, nothing opened up, and "0 rescued" says nothing about whether the
        // second dispatch works. Eight frames of tail make the statistic stable
        // without turning every frame of a 240-frame run into a GPU stall.
        const bool lastSmokeFrame = options.SmokeTest &&
                                    ((framesPresented + kStatsTailFrames) >= options.SmokeFrameCount);
        // A frozen run asks for no readback. Everything its gate needs (how far the
        // camera flew, where object 0 is, how many objects the frozen frame saw) is
        // already known on the CPU, and the counter readback is the one path that does
        // not survive a device reset on the Debug runner - it reports zeros and the next
        // Present comes back as "device removed". The interactive freeze reads nothing
        // back either, so this also keeps the automated run honest about which numbers
        // the feature actually depends on.
        if (lastSmokeFrame && !captureThisFrame && !options.Freeze) renderer->RequestStats();

        // The last frame of a multi-frame run is captured too, and that capture is
        // the proof that the occlusion pass is *conservative*: frame one is drawn
        // with occlusion off (no pyramid exists yet), the last one with it on, and
        // correct culling removes geometry nobody can see - so the two pictures must
        // cover the same pixels. A drop means the Hi-Z test rejected something that
        // was visible, which is the one failure mode a visible-count cannot show.
        // ... except in the freeze run. Its frame is the frozen decision drawn from a
        // camera that has flown away, so comparing its coverage with the reference frame
        // would compare two different pictures - the run is judged on the "frozen:" line
        // and on the cull numbers instead, and the back-buffer readback (the one path
        // that does not survive a device reset in a debug build) is not needed for
        // either.
        const bool captureLastFrame = options.SmokeTest && lastSmokeFrame && !captureThisFrame &&
                                      !options.Freeze;
        const bool captureAnyFrame = captureThisFrame || captureLastFrame;

        // The reference frame is drawn with the pyramid switched off - frame one
        // has no pyramid yet, a re-captured reference disables it for that frame
        // and puts it straight back on afterwards.
        const bool occlusionWasOn = rebaselineThisFrame && renderer->OcclusionEnabled();
        if (occlusionWasOn) renderer->SetOcclusionEnabled(false);

        if (!renderer->RenderFrame(camera, clearColor, captureAnyFrame))
        {
            // The old code broke out of the loop and said nothing, so "the window
            // went black after a second" arrived here as a screenshot instead of a
            // reason. The diagnostic carries the numbers now.
            {
                wchar_t frames[32] = {};
                VZ::u32 framesLength = 0;
                AppendUnsigned(frames, 32, framesLength, framesPresented);

                VZ::StartupTrace::Write(L"render loop: frame failed after ");
                VZ::StartupTrace::Write(frames);
                VZ::StartupTrace::Write(L" presented frame(s): ");
                VZ::StartupTrace::WriteAscii((renderer->LastDiagnostic()[0] != '\0')
                                                 ? renderer->LastDiagnostic()
                                                 : "no diagnostic");
                VZ::StartupTrace::Write(L"\n");
            }
            presented = false;
            break;
        }
        if (occlusionWasOn) renderer->SetOcclusionEnabled(true);
        ++framesPresented;

        // Periodic, CPU-side-only status: frames, frame time and how much of the
        // per-frame upload window the frame used. No readback, no stall - but a ring
        // that starts filling up, or a frame rate that collapses, is visible in the
        // trace instead of being inferred from a screenshot.
        if ((framesPresented % 128u) == 0u)
        {
            wchar_t status[160] = {};
            VZ::u32 length = 0;
            AppendText(status, 160, length, L"status: ");
            AppendUnsigned(status, 160, length, framesPresented);
            AppendText(status, 160, length, L" frames | ");
            AppendFixed2(status, 160, length, smoothedFrameMs);
            AppendText(status, 160, length, L" ms | ring ");
            AppendUnsigned(status, 160, length, static_cast<VZ::u32>(renderer->UploadRingFrameUsedBytes()));
            AppendText(status, 160, length, L" of ");
            AppendUnsigned(status, 160, length, static_cast<VZ::u32>(renderer->UploadRingFrameWindowBytes()));
            AppendText(status, 160, length, L" bytes");
            VZ::StartupTrace::Write(status);
            VZ::StartupTrace::Write(L"\n");
        }

        // A frozen run says where it is every sixteen frames: a frame that fails while
        // the cull camera is pinned is otherwise indistinguishable from a startup bug,
        // and the trace is the only channel a CI run has.
        if (renderer->CullFrozen() && ((framesPresented % 16u) == 0u))
        {
            const VZ::Vec3d& now = camera.WorldPosition();
            const VZ::f64 dx = now.x - freezeCamera.x;
            const VZ::f64 dz = now.z - freezeCamera.z;
            wchar_t progress[160] = {};
            VZ::u32 progressLength = 0;
            AppendText(progress, 160, progressLength, L"frozen: frame ");
            AppendUnsigned(progress, 160, progressLength, framesPresented);
            AppendText(progress, 160, progressLength, L" presented, render camera ");
            AppendFixed2(progress, 160, progressLength,
                         static_cast<VZ::f32>(VZ::Math::Sqrt(dx * dx + dz * dz)));
            AppendText(progress, 160, progressLength, L" m from the pinned cull camera");
            VZ::StartupTrace::Write(progress);
            VZ::StartupTrace::Write(L"\n");
        }

        if (captureAnyFrame)
        {
            // The GPU decided this: the CPU never read the draw count to draw. The
            // four numbers are the story of the frame - how many objects survived the
            // frustum, how many of those the *previous* frame's pyramid proved hidden,
            // how many of those phase 2 had to rescue once this frame's depth existed,
            // and how many indirect draws the two lists became.
            if (captureThisFrame && renderer->StatsAvailable())
            {
                WriteCullLine(*renderer, L"cull: ", L"geometry: ");

                // The head of the GPU's visible list: the indices the vertex shader
                // will turn into objects. A list of zeros draws object 0 for every
                // instance and fills the screen with one colour, which is exactly
                // what a bindless slot mix-up looks like from the outside.
                const VZ::u32* const probe = renderer->VisibleProbe();
                wchar_t listLine[256] = {};
                VZ::u32 listLength = 0;
                AppendText(listLine, 256, listLength, L"cull list: ");
                for (VZ::u32 index = 0; index < 8u; ++index)
                {
                    if (index != 0u) AppendText(listLine, 256, listLength, L",");
                    AppendUnsigned(listLine, 256, listLength, probe[index]);
                }
                AppendText(listLine, 256, listLength, L" | object 0: centre ");
                AppendFixed2(listLine, 256, listLength, instances[0].Center[0]);
                AppendText(listLine, 256, listLength, L", ");
                AppendFixed2(listLine, 256, listLength, instances[0].Center[2]);
                AppendText(listLine, 256, listLength, L" | half-extent ");
                AppendFixed2(listLine, 256, listLength, instances[0].Scale());
                VZ::StartupTrace::Write(listLine);
                VZ::StartupTrace::Write(L"\n");

                // Sixteen depths from the middle row of the screen, in millionths:
                // 1000000 means "the far plane", i.e. nothing was drawn there. If the
                // pyramid is all far while the depth buffer is not, the build is
                // wrong; if both are far, the draws never wrote depth at all.
                {
                    const VZ::f32* const pyramidDepth = renderer->PyramidProbe();
                    const VZ::f32* const sceneDepth = renderer->DepthProbe();
                    wchar_t probeLine[224] = {};
                    VZ::u32 probeLength = 0;
                    AppendText(probeLine, 224, probeLength, L"depth probe: pyramid ");
                    for (VZ::u32 index = 0; index < 4u; ++index)
                    {
                        if (index != 0u) AppendText(probeLine, 224, probeLength, L",");
                        AppendUnsigned(probeLine, 224, probeLength,
                                       static_cast<VZ::u32>(pyramidDepth[index] * 1000000.0f));
                    }
                    AppendText(probeLine, 224, probeLength, L" | depth buffer ");
                    for (VZ::u32 index = 0; index < 4u; ++index)
                    {
                        if (index != 0u) AppendText(probeLine, 224, probeLength, L",");
                        AppendUnsigned(probeLine, 224, probeLength,
                                       static_cast<VZ::u32>(sceneDepth[index] * 1000000.0f));
                    }
                    VZ::StartupTrace::Write(probeLine);
                    VZ::StartupTrace::Write(L"\n");
                }
            }

            if (!renderer->ImageCaptured())
            {
                VZ::StartupTrace::Write(L"image: the frame could not be captured for verification\n");
            }
            else
            {
                const VZ::u32 total = renderer->CapturedPixelCount();
                const VZ::u32 drawn = renderer->NonClearPixelCount();
                const VZ::u32 percent = (total > 0u) ? ((drawn * 100u) / total) : 0u;

                VZ::StartupTrace::Write(captureThisFrame ? L"image: " : L"image(last): ");
                {
                    wchar_t numbers[64] = {};
                    VZ::u32 length = 0;
                    AppendUnsigned(numbers, 64, length, drawn);
                    AppendText(numbers, 64, length, L" of ");
                    AppendUnsigned(numbers, 64, length, total);
                    AppendText(numbers, 64, length, L" pixels drawn (");
                    AppendUnsigned(numbers, 64, length, percent);
                    AppendText(numbers, 64, length, L"%)");
                    VZ::StartupTrace::Write(numbers);
                }
                VZ::StartupTrace::Write(L"\n");

                // An empty frame is still the unambiguous failure it always was: a
                // winding mistake, a bad plane or a lost draw leaves the clear colour
                // everywhere. Full coverage, on the other hand, is now the *expected*
                // result - the streamed world has towers on the horizon and a ground
                // plane under the camera, so a single cube's "it must not fill the
                // viewport" rule would fail a correct frame. What separates a real
                // picture from a flat one is shading: a clear colour is one shade, a
                // shader-lit world is hundreds.
                const VZ::u32 shades = renderer->DistinctColorCount();
                {
                    wchar_t detail[64] = {};
                    VZ::u32 detailLength = 0;
                    AppendUnsigned(detail, 64, detailLength, shades);
                    AppendText(detail, 64, detailLength, L" distinct shades");
                    VZ::StartupTrace::Write(L"image: ");
                    VZ::StartupTrace::Write(detail);
                    VZ::StartupTrace::Write(L"\n");
                }

                {
                    // The colour samples ride in the trace: a flat frame that names
                    // its own colour is diagnosable from an annotation, a percentage
                    // is not.
                    const VZ::u8* const samples = renderer->SamplePixels();
                    wchar_t colours[160] = {};
                    VZ::u32 coloursLength = 0;
                    AppendText(colours, 160, coloursLength, L"image: corners ");
                    AppendHexColor(colours, 160, coloursLength, samples + 0);
                    AppendText(colours, 160, coloursLength, L" ");
                    AppendHexColor(colours, 160, coloursLength, samples + 4);
                    AppendText(colours, 160, coloursLength, L" ");
                    AppendHexColor(colours, 160, coloursLength, samples + 8);
                    AppendText(colours, 160, coloursLength, L" ");
                    AppendHexColor(colours, 160, coloursLength, samples + 12);
                    AppendText(colours, 160, coloursLength, L" | centre ");
                    AppendHexColor(colours, 160, coloursLength, samples + 16);
                    VZ::StartupTrace::Write(colours);
                    VZ::StartupTrace::Write(L"\n");
                }

                if ((drawn == 0u) && renderer->CullFrozen())
                {
                    // Expected: the frame draws exactly the frozen decision's objects,
                    // and the camera may have flown past all of them.
                    VZ::StartupTrace::Write(L"image: nothing in view - the frozen decision is behind the camera\n");
                }

                if ((drawn == 0u) && !renderer->CullFrozen())
                {
                    VZ::StartupTrace::Write(L"image: nothing was drawn - everything was culled\n");
                    presented = false;
                    break;
                }

                // Frame one - or a reference re-captured at the final pose of a
                // turning run - is drawn with occlusion off, so its coverage is what
                // the frame looks like when nothing is culled.
                if (captureThisFrame)
                {
                    baselineDrawn = drawn;
                    baselineTotal = total;
                    baselineYaw = camera.Yaw();
                    baselineEye = camera.WorldPosition();
                }
                else if (renderer->CullFrozen())
                {
                    // A frozen frame is a *subset* of the world (only what the pinned
                    // culling camera could see) drawn from somewhere else entirely, so
                    // comparing its coverage with the live reference frame would be
                    // comparing two different pictures. The freeze run is judged on the
                    // "frozen:" line and on the cull counters instead.
                    VZ::StartupTrace::Write(L"image: frozen culling view - coverage is not comparable with the live frame\n");
                }
                else if ((baselineDrawn > 0u) && (baselineTotal > 0u))
                {
                    wchar_t compare[128] = {};
                    VZ::u32 compareLength = 0;
                    AppendText(compare, 128, compareLength, L"image: occlusion kept ");
                    // 64-bit: 740 160 pixels times 10 000 is past 2^32, and the
                    // first version wrapped there and reported "2041 per 10 000".
                    AppendUnsigned(compare, 128, compareLength,
                                   static_cast<VZ::u32>((static_cast<VZ::u64>(drawn) * 10000u) /
                                                        baselineDrawn));
                    AppendText(compare, 128, compareLength,
                               L" per 10 000 pixels of the reference frame");
                    VZ::StartupTrace::Write(compare);
                    VZ::StartupTrace::Write(L"\n");

                    // Anything below 98% means the pyramid rejected geometry that
                    // was on screen. 2% is the tolerance for the camera having moved
                    // a few centimetres between the two frames.
                    if ((static_cast<VZ::u64>(drawn) * 100u) < (static_cast<VZ::u64>(baselineDrawn) * 98u))
                    {
                        VZ::StartupTrace::Write(L"image: occlusion culled visible geometry - "
                                                L"the two frames disagree\n");
                        presented = false;
                        break;
                    }
                }

                if ((shades < 3u) && renderer->CullFrozen())
                {
                    VZ::StartupTrace::Write(L"image: the frozen view is nearly empty - expected, the decision is fixed\n");
                }

                if ((shades < 3u) && !renderer->CullFrozen() && renderer->WorldDrawn())
                {
                    // One or two shades over the whole viewport: something is drawn,
                    // but not a shaded scene - the draw arguments pointed at a single
                    // flat object, or the depth state hides all but one face.
                    VZ::StartupTrace::Write(L"image: the frame is flat - a shaded scene is not\n");
                    presented = false;
                    break;
                }

                if ((shades < 3u) && !renderer->WorldDrawn())
                {
                    // Two shades is what a terrain-only frame *is*: one flat colour on
                    // the clear colour. The cube palette is what the "flat frame" gate
                    // is about, and this run deliberately drew no cubes. What stays
                    // armed is drawn == 0 above - the ground not reaching the screen is
                    // still a failure.
                    VZ::StartupTrace::Write(L"image: cubes hidden - one flat colour over the clear colour\n");
                }
            }
        }

        // --- telemetry: FPS, frame time and what the GPU decided to draw ------
        // The window title is the telemetry channel of a /SUBSYSTEM:WINDOWS
        // process: there is no console, so the frame budget has to be readable in
        // the one place a user always has. It is updated a few times a second
        // rather than every frame, because SetWindowTextW is a window-manager call
        // and a title bar that changes 300 times a second is unreadable anyway.
        {
            // The delta the simulation just used *is* the frame time; there is no
            // second clock and no second source of truth.
            const VZ::f32 frameMilliseconds = frameSeconds * 1000.0f;

            // Seed on the first frame, then follow with a 1/16 EMA. Seeding matters:
            // an EMA that starts at zero reports a sixteenth of the real frame time
            // for its first sample, which turns the first (and, in a --smoke run, only)
            // telemetry line into a fantasy: 0.01 ms and 150,000 fps.
            if (framesPresented <= 1u)
            {
                smoothedFrameMs = frameMilliseconds;
            }
            else
            {
                smoothedFrameMs += (frameMilliseconds - smoothedFrameMs) * (1.0f / 16.0f);
            }

            // 384 characters of telemetry, and 768 for the whole title: the instance
            // count, the triangle funnel, the terrain (nine rings of histogram plus the
            // drawn/culled pair) and the debug-mode tags. A title clipped at 512 would
            // silently drop the tail - and the tail is now the terrain's cull numbers.
            wchar_t title[768] = {};
            const VZ::ChunkStreamer::ChunkCoord displayedChunk = streamer->CenterChunk();
            const bool refreshTitle = (telemetryWindow != nullptr) && ((framesPresented % 8u) == 0u);
            if (refreshTitle || (framesPresented == 1u))
            {
                BuildTelemetry(title, 384, smoothedFrameMs,
                               world->Count(),
                               streamer->ActiveChunkCount(),
                               displayedChunk.X,
                               displayedChunk.Z,
                               renderer->IndirectDrawCount(),
                               renderer->VisibleCount(),
                               renderer->StatsAvailable(),
                               renderer->VisibleTriangleCount(),
                               renderer->TrianglesDrawn());
            }

            // The two debug modes are part of the title: a frozen frame looks like a
            // bug otherwise, and "occlusion off" explains a visible-count jump.
            if (refreshTitle || (framesPresented == 1u))
            {
                VZ::u32 titleLength = 0;
                while ((title[titleLength] != L'\0') && (titleLength < 767u)) ++titleLength;

                // The terrain first: it is the default picture now, so which mode it is
                // in, how many rectangles the rings came to, how the quads are split over
                // the eight levels, what that costs in triangles and which fill is bound
                // are the numbers a person looking at the window wants. All of them come from the pass (through
                // TerrainSummary), not from a table here, so the title cannot describe a
                // decision the draw did not make.
                // 320: nine rings of histogram, fourteen numbers at the top altitude band
                // plus the drawn pair and its frustum/Hi-Z split. A 160-char buffer would
                // truncate the coarsest ring out of the line silently, which is exactly the
                // ring it is there to report.
                wchar_t terrain[320] = {};
                (void)renderer->TerrainSummary(terrain, 320);
                AppendText(title, 768, titleLength, L" | Terrain ");
                AppendText(title, 768, titleLength, terrain);
                AppendText(title, 768, titleLength, L" | Wireframe: ");
                AppendText(title, 768, titleLength, renderer->TerrainWireframe() ? L"ON" : L"OFF");

                if (!renderer->WorldDrawn()) AppendText(title, 768, titleLength, L" | cubes hidden");
                if (!renderer->OcclusionEnabled()) AppendText(title, 768, titleLength, L" | occlusion off");
                if (!renderer->TriangleCullingEnabled())
                {
                    AppendText(title, 768, titleLength, L" | triangle culling off");
                }
                if (renderer->CullFrozen()) AppendText(title, 768, titleLength, L" | cull frozen");
            }

            if (refreshTitle) (void)SetWindowTextW(telemetryWindow, title);

            // The first frame's line goes into the trace as well, so a headless run
            // reports the same numbers the title bar does.
            if (framesPresented == 1u)
            {
                VZ::StartupTrace::Write(L"telemetry: ");
                VZ::StartupTrace::Write(title);
                VZ::StartupTrace::Write(L"\n");
            }
        }

        // The first frame is the first frame whose rings were built around a real camera,
        // so it is where the layout is worth printing: a --smoke run has one frame, and
        // this is the line that says the block moved under the player and the rings
        // around it stepped down. It repeats whenever the decision *changes* - the
        // camera climbs into another band, a digit key pins the base, 'L' hands it back
        // - because a line printed once at frame 1 would still say "base LOD 0" after
        // the ground under a climbing camera had gone three levels coarser.
        if ((framesPresented == 1u) ||
            (renderer->TerrainBaseLodOffset() != printedTerrainBase) ||
            (renderer->TerrainAutoLod() != printedTerrainAuto))
        {
            WriteTerrainLodLine(*renderer);
            printedTerrainBase = renderer->TerrainBaseLodOffset();
            printedTerrainAuto = renderer->TerrainAutoLod();
        }

        // The final frame of a --frames run reports what the GPU decided then, not
        // what it decided on frame one.
        if (lastSmokeFrame && !captureThisFrame && renderer->StatsAvailable())
        {
            // This is the line a multi-frame run is judged on: the pyramid exists,
            // phase 1 has actually rejected objects and phase 2 has had a chance to
            // rescue them, so the counts are the real two-phase ones instead of the
            // first frame's "nothing was hidden yet" zeros. It is printed for every
            // frame of the tail, and CI judges the maximum over them.
            WriteCullLine(*renderer, L"cull(last): ", L"geometry(last): ");
        }

        // While the cull camera is frozen, the two cameras have to be seen to be
        // separate: the render camera has travelled, object 0 has not moved in the
        // world, and the frozen list still names the same objects. This is the line
        // that says the freeze freezes the *decision* and not the player - and it needs
        // no readback, which is why it is not inside the stats block above.
        if (options.Freeze && lastSmokeFrame && !captureThisFrame && renderer->CullFrozen() &&
            (instanceCount > 0u))
        {
            const VZ::Vec3d& now = camera.WorldPosition();
            const VZ::f64 dx = now.x - freezeCamera.x;
            const VZ::f64 dz = now.z - freezeCamera.z;
            const VZ::f64 cameraMoved = VZ::Math::Sqrt(dx * dx + dz * dz);

            // The array is camera-relative, so an object's world position is
            // camera + centre. For a live array the two displacements cancel and
            // this is zero; for the frozen array it would equal cameraMoved - the
            // world would be riding along with the camera.
            const VZ::f64 objectMovedX = dx + static_cast<VZ::f64>(instances[0].Center[0] - freezeObject0[0]);
            const VZ::f64 objectMovedZ = dz + static_cast<VZ::f64>(instances[0].Center[2] - freezeObject0[2]);
            const VZ::f64 objectMoved = VZ::Math::Sqrt(objectMovedX * objectMovedX + objectMovedZ * objectMovedZ);

            wchar_t frozenLine[256] = {};
            VZ::u32 frozenLength = 0;
            AppendText(frozenLine, 256, frozenLength, L"frozen: render camera moved ");
            AppendFixed2(frozenLine, 256, frozenLength, static_cast<VZ::f32>(cameraMoved));
            AppendText(frozenLine, 256, frozenLength, L" m | object 0 moved in the world ");
            AppendFixed2(frozenLine, 256, frozenLength, static_cast<VZ::f32>(objectMoved));
            // Distances only: AppendFixed2 clamps at zero, so the anchor's signed
            // world coordinates would print as "0.00" on the negative side.
            AppendText(frozenLine, 256, frozenLength, L" m | the freeze frame listed ");
            AppendUnsigned(frozenLine, 256, frozenLength, renderer->FrozenObjectCount());
            AppendText(frozenLine, 256, frozenLength, L" objects");
            // The geometry decision is frozen with the instance one: the stream the
            // draw reads is the freeze frame's, so this number must not move while
            // the render camera flies behind the object.
            AppendText(frozenLine, 256, frozenLength, L" | the frozen stream holds ");
            AppendUnsigned(frozenLine, 256, frozenLength, renderer->TrianglesDrawn());
            AppendText(frozenLine, 256, frozenLength, L" triangles");
            VZ::StartupTrace::Write(frozenLine);
            VZ::StartupTrace::Write(L"\n");
        }

        // Consume this frame's edges / mouse deltas (see Input.h protocol).
        input.EndFrame();

        // Nothing on screen (covered window, locked session, remote desktop):
        // Windows still accepts the frames but shows none, so idle instead of
        // burning a core on presents nobody sees.
        if (swapChain.IsOccluded()) Sleep(16);

        // The single legitimate early exit: an automated one-frame run.
        if (options.SmokeTest && (framesPresented >= options.SmokeFrameCount))
        {
            if (options.SmokeFrameCount > 1u)
            {
                wchar_t frames[32] = {};
                VZ::u32 framesLength = 0;
                AppendUnsigned(frames, 32, framesLength, framesPresented);
                VZ::StartupTrace::Write(L"VectorZero: --frames presented ");
                VZ::StartupTrace::Write(frames);
                VZ::StartupTrace::Write(L" frame(s), exiting\n");
            }
            else
            {
                VZ::StartupTrace::Write(L"VectorZero: --smoke presented its frame, exiting\n");
            }
            break;
        }
    }

    VZ::StartupTrace::Write(L"VectorZero: leaving the render loop\n");

    // ---- the run's verdict on its own API usage -------------------------------
    //
    // The scene drained the debug layer after every recorded frame; this last pass
    // catches anything the final present raised. Printing the count - instead of
    // leaving validation to scroll past in a debugger window nobody watches - is
    // what turns "the debug layer complained" into a number the CI run can gate on.
    renderer->DrainDebugLayerErrors();
    {
        wchar_t line[160] = {};
        VZ::u32 length = 0;
        AppendText(line, 160, length, L"d3d12: ");
        AppendUnsigned(line, 160, length, renderer->DebugLayerErrorCount());
        AppendText(line, 160, length, L" debug layer error(s), ");
        AppendUnsigned(line, 160, length, renderer->DebugLayerMessageCount());
        AppendText(line, 160, length, L" message(s), layer ");
        AppendText(line, 160, length, rhiDevice.DebugLayerEnabled() ? L"active" : L"off");
        VZ::StartupTrace::Write(line);
        VZ::StartupTrace::Write(L"\n");
    }

    // ---- the run's verdict on its own frame pacing ---------------------------
    //
    // The upload ring is where "the CPU was ahead of the GPU" becomes visible, and it
    // is the only place in a GPU-driven renderer where the CPU writes memory a recorded
    // frame is still reading. Three numbers decide whether that stayed safe:
    //   * blocked: a slot's fence had not retired when this frame asked for it, so the
    //     CPU waited for the GPU. Without vsync at a few hundred fps this must NOT be
    //     zero - if it is, the CPU never caught up, the run never contended, and the
    //     acceptance claim would rest on frames that proved nothing;
    //   * ring waits: the ring blocked on a window's own fence. Normally zero, and that
    //     is not a hole - the ring's window *is* the frame slot, and the swap chain has
    //     already waited for the same fence value before it handed out the allocator, so
    //     by the time the ring looks the value is retired. It is a second proof, not the
    //     first one;
    //   * refusals: a frame could not be proven safe and was dropped. Never legitimate;
    //     non-zero means a fence was never signalled (or the two disagree about slots),
    //     which is a bug to see here rather than as a device removal two frames later.
    {
        wchar_t line[256] = {};
        VZ::u32 length = 0;
        AppendText(line, 256, length, L"upload ring: ");
        AppendUnsigned(line, 256, length, renderer->SwapChainFenceBlocks());
        AppendText(line, 256, length, L" slot wait(s) that blocked, ");
        AppendUnsigned(line, 256, length, renderer->UploadRingWindowWaits());
        AppendText(line, 256, length, L" ring wait(s), ");
        AppendUnsigned(line, 256, length, renderer->UploadRingWindowRejects());
        AppendText(line, 256, length, L" refused frame(s), window ");
        AppendUnsigned(line, 256, length, static_cast<VZ::u32>(renderer->UploadRingFrameWindowBytes()));
        AppendText(line, 256, length, L" bytes per frame, last frame used ");
        AppendUnsigned(line, 256, length, static_cast<VZ::u32>(renderer->UploadRingFrameUsedBytes()));
        VZ::StartupTrace::Write(line);
        VZ::StartupTrace::Write(L"\n");
    }

    // The pool was started for the world's extraction pass and lives exactly as long
    // as the render loop does.
    VZ::JobSystem::Shutdown();

    renderer->Shutdown();
    renderer->~DemoRenderer();      // storage belongs to the arena, the object does not
    swapChain.WaitForGpu();     // flush before tearing the objects down
    swapChain.Shutdown();
    rhiDevice.Shutdown();
    input.SetMouseLook(false);
    window.AttachInput(nullptr);
    input.Shutdown();
    window.Destroy();

    if (!presented)
    {
        // A lost device is a different beast from an invalid present call, and the
        // diagnostic text carries the HRESULT either way.
        const bool deviceLost = renderer->DeviceWasRemoved();
        const VZ::i32 failureCode = deviceLost ? 48 : 43;
        ReportFatal(deviceLost
                        ? L"the graphics device was removed (driver reset / TDR)"
                        : L"frame presentation (Present failed)",
                    failureCode,
                    interactive,
                    renderer->LastDiagnostic());
        return failureCode;
    }

    // Exit code 0 must mean "the user closed a working window" (or --smoke ran).
    // Anything else is a bug worth surfacing instead of a silent success.
    if (interactive && (framesPresented == 0u))
    {
        ReportFatal(L"the message loop exited before the first frame was presented", 46, interactive);
        return 46;
    }

    return 0;
}
