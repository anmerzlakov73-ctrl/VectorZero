#include "03_Renderer/SceneRenderer.h"

#include <cstring>

#include "02_RHI/DxilInfo.h"

#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"
#include "01_Core/Diagnostics/StartupTrace.h"
#include "01_Core/Geometry/Meshlets.h"
#include "01_Core/Geometry/UnitCube.h"
#include "03_Renderer/MeshletAsset.h"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <windows.h>
#include <d3d12sdklayers.h>
#endif

//
// SceneRenderer.cpp - pipeline creation and the GPU-driven frame.
//
// Geometry: a unit cube, six quads in six flat colours, built once as a constexpr
// table and uploaded through GpuBuffer::UploadSync(). Every one of the 10 000
// objects is this same cube, scaled and tinted per instance by the vertex shader -
// which is why a whole scene costs 864 bytes of vertex data.
//

namespace VZ
{
    namespace
    {
        // Unsigned decimal into the startup trace, without <cstdio>.
        void WriteDecimal(u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            char text[21] = {};
            u32 length = 0;
            while (count > 0u)
            {
                --count;
                text[length] = digits[count];
                ++length;
            }
            text[length] = '\0';
            VZ::StartupTrace::WriteAscii(text);
        }

        // Unsigned decimal into a diagnostic buffer.
        char* AppendNumber(char* out, char* end, u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            while ((count > 0u) && (out < end))
            {
                --count;
                *out++ = digits[count];
            }
            *out = '\0';
            return out;
        }

        // The cube is not defined here any more: 01_Core/Geometry/UnitCube.h owns
        // it, because 05_AssetCooker cuts that same table into meshlets and a
        // second copy would be a second chance for the cooked clusters to describe a
        // mesh nobody draws. What stays here is the compile-time proof that the
        // table faces outwards - the rasterizer's winding rule is not negotiable and
        // a flipped cube looks like a culling bug, not like a winding bug.
        using Geometry::kUnitCubeIndices;
        using Geometry::kUnitCubeVertexCount;
        using Geometry::kUnitCubeVertices;
        using Geometry::UnitCubeVertex;

        static_assert(sizeof(UnitCubeVertex) == SceneRenderer::kVertexStride,
                      "the pulled vertex layout must stay at 8 bytes");
        static_assert(SceneRenderer::kVertexStride == 8,
                      "TriangleCull.hlsl pulls 8 bytes per vertex and hard-codes nothing else");
        static_assert(kUnitCubeVertexCount == SceneRenderer::kVertexCount,
                      "the renderer's vertex count must match the shared cube");

        // ---- winding guard (compile time) --------------------------------------
        // D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE means: a triangle
        // is front-facing when its vertices run clockwise as seen by the viewer.
        // In this left-handed engine that is exactly "the right-hand-rule normal
        // (v1 - v0) x (v2 - v0) points away from the object". The check runs at
        // compile time, so no build can produce a cube the rasterizer draws inside
        // out - which is invisible in a header and obvious on screen.
        //
        // It also pins the convention the *compute* back-face test uses (see
        // TriangleCull.hlsl): a front face has a positive signed area in
        // render-target space, which is the same statement as this one.
        constexpr bool CubeWindingFacesOutward() noexcept
        {
            for (u32 triangle = 0; triangle < (kUnitCubeVertexCount / 3u); ++triangle)
            {
                // Positions are SNORM16 in the buffer now, so the guard decodes the
                // very values the GPU will see, not the ones the table was written
                // from. It is the unpacking itself that is under test here.
                f32 a[3] = {};
                f32 b[3] = {};
                f32 c[3] = {};
                Geometry::DecodePosition(kUnitCubeVertices[(triangle * 3u) + 0u], a);
                Geometry::DecodePosition(kUnitCubeVertices[(triangle * 3u) + 1u], b);
                Geometry::DecodePosition(kUnitCubeVertices[(triangle * 3u) + 2u], c);

                const f32 edge1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
                const f32 edge2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };

                const f32 normal[3] = {
                    (edge1[1] * edge2[2]) - (edge1[2] * edge2[1]),
                    (edge1[2] * edge2[0]) - (edge1[0] * edge2[2]),
                    (edge1[0] * edge2[1]) - (edge1[1] * edge2[0])
                };

                const f32 lengthSquared = (normal[0] * normal[0]) + (normal[1] * normal[1]) +
                                          (normal[2] * normal[2]);
                if (lengthSquared <= 0.0f) return false;      // degenerate triangle

                const f32 centroid[3] = { (a[0] + b[0] + c[0]) / 3.0f,
                                          (a[1] + b[1] + c[1]) / 3.0f,
                                          (a[2] + b[2] + c[2]) / 3.0f };

                const f32 outward = (normal[0] * centroid[0]) + (normal[1] * centroid[1]) +
                                    (normal[2] * centroid[2]);
                if (outward <= 0.0f) return false;
            }
            return true;
        }

        static_assert(CubeWindingFacesOutward(),
                      "cube triangles must be wound clockwise as seen from outside "
                      "(right-hand-rule normal pointing away from the centre), or "
                      "D3D12_CULL_MODE_BACK will cull the visible faces");

        namespace
        {
            char* AppendText(char* out, char* end, const char* text) noexcept
            {
                if (text == nullptr) return out;
                while ((*text != '\0') && (out < end)) *out++ = *text++;
                *out = '\0';
                return out;
            }

            // Wide-char helpers for trace lines: StartupTrace::Write takes wchar_t and
            // every diagnostic above is narrow. Only the terrain's init line needs
            // them, so they live here instead of in a shared header.
            wchar_t* AppendWideText(wchar_t* out, wchar_t* end, const wchar_t* text) noexcept
            {
                if (text == nullptr) return out;
                while ((*text != L'\0') && (out < end)) *out++ = *text++;
                *out = L'\0';
                return out;
            }

            // "<the parent of the shader directory>\Terrain\world.heightmap.bin".
            //
            // The same derivation 05_AssetCooker and MeshletAsset use, for the same reason:
            // the cooker writes the blob next to the blobs it compiled, and the runtime
            // finds it there without an environment variable. Returns false when the
            // directory has no parent, i.e. the caller has no path to hand the pass.
            bool DeriveTerrainAssetPath(const wchar_t* shaderDirectory,
                                        const wchar_t* fileName,
                                        wchar_t (&out)[512]) noexcept
            {
                out[0] = L'\0';
                if ((shaderDirectory == nullptr) || (shaderDirectory[0] == L'\0')) return false;

                u32 length = 0;
                while ((shaderDirectory[length] != L'\0') && (length < 511u))
                {
                    out[length] = shaderDirectory[length];
                    ++length;
                }
                while ((length > 0u) && ((out[length - 1u] == L'\\') || (out[length - 1u] == L'/'))) --length;
                while ((length > 0u) && (out[length - 1u] != L'\\') && (out[length - 1u] != L'/')) --length;
                if (length == 0u)
                {
                    out[0] = L'\0';
                    return false;
                }

                const wchar_t* tail = L"Terrain\\";
                for (u32 index = 0; (tail[index] != L'\0') && (length < 511u); ++index) out[length++] = tail[index];
                for (u32 index = 0; (fileName[index] != L'\0') && (length < 511u); ++index) out[length++] = fileName[index];
                out[length] = L'\0';
                return true;
            }

            wchar_t* AppendWideNumber(wchar_t* out, wchar_t* end, u64 value) noexcept
            {
                wchar_t digits[21] = {};
                u32 count = 0;
                do
                {
                    digits[count] = static_cast<wchar_t>(L'0' + (value % 10u));
                    ++count;
                    value /= 10u;
                }
                while ((value != 0u) && (count < 20u));

                while ((count > 0u) && (out < end))
                {
                    --count;
                    *out++ = digits[count];
                }
                *out = L'\0';
                return out;
            }

            // Signed decimal, for the one line that prints a height range: "-563 .. 561
            // cm" says more than "0 .. 1124 cents above the floor" ever would.
            wchar_t* AppendWideSignedNumber(wchar_t* out, wchar_t* end, i64 value) noexcept
            {
                if ((value < 0) && (out < end)) *out++ = L'-';
                const u64 magnitude = (value < 0) ? (0ull - static_cast<u64>(value))
                                                 : static_cast<u64>(value);
                return AppendWideNumber(out, end, magnitude);
            }


            char* AppendHex(char* out, char* end, unsigned long value) noexcept
            {
                const char digits[16] = { '0', '1', '2', '3', '4', '5', '6', '7',
                                          '8', '9', 'A', 'B', 'C', 'D', 'E', 'F' };

                if ((end - out) < 11) return out;

                *out++ = '0';
                *out++ = 'x';
                for (int shift = 28; shift >= 0; shift -= 4) *out++ = digits[(value >> shift) & 0xFu];
                *out = '\0';
                return out;
            }
        }

#if defined(_MSC_VER) && defined(_DEBUG)
        // Pulls the last D3D12 debug-layer messages into the trace. A failed
        // CreateGraphicsPipelineState is otherwise just E_INVALIDARG, with the
        // reason ("shader model not supported", "root signature mismatch") lost.
        void DumpDebugLayerMessages(ID3D12Device* device) noexcept
        {
            if (device == nullptr) return;

            ID3D12InfoQueue* infoQueue = nullptr;
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(&infoQueue))) || (infoQueue == nullptr))
            {
                VZ::StartupTrace::Write(L"  (no D3D12 info queue: debug layer not enabled)\n");
                return;
            }

            const UINT64 stored = infoQueue->GetNumStoredMessages();
            VZ::StartupTrace::Write(L"  D3D12 debug layer messages:\n");

            constexpr UINT64 kDumpLimit = 10;
            const UINT64 first = (stored > kDumpLimit) ? (stored - kDumpLimit) : 0ull;

            alignas(16) static unsigned char messageBuffer[4096];

            for (UINT64 index = first; index < stored; ++index)
            {
                SIZE_T size = 0;
                if (FAILED(infoQueue->GetMessage(index, nullptr, &size)) || (size == 0)) continue;
                if (size > sizeof(messageBuffer)) size = sizeof(messageBuffer);

                auto* message = reinterpret_cast<D3D12_MESSAGE*>(messageBuffer);
                if (FAILED(infoQueue->GetMessage(index, message, &size))) continue;
                if (message->pDescription == nullptr) continue;

                VZ::StartupTrace::WriteAscii("    ");
                VZ::StartupTrace::WriteAscii(message->pDescription);
                VZ::StartupTrace::WriteAscii("\n");
            }

            infoQueue->Release();
        }
#endif
    }

    bool SceneRenderer::WriteDiagnostic(const char* prefix, const char* detail) noexcept
    {
        char* out = m_Diagnostic;
        char* end = m_Diagnostic + kDiagnosticCapacity - 1;
        m_Diagnostic[0] = '\0';
        out = AppendText(out, end, prefix);
        if (detail != nullptr) out = AppendText(out, end, detail);
        (void)out;
        return false;
    }

    bool SceneRenderer::Initialize(Rhi::RhiDevice& device,
                                   Rhi::RhiSwapChain& swapChain,
                                   bool forceDescriptorTable) noexcept
    {
        Shutdown();

        if (!device.IsValid() || !swapChain.IsValid()) return false;

        m_Device = &device;
        m_SwapChain = &swapChain;       // borrowed: the depth buffer the pyramid reads
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        // ---- cooked shaders ---------------------------------------------------
        m_LastStage = InitStage::Shaders;
        VZ::StartupTrace::Write(L"  stage 50: cooked DXIL blobs\n");
        if (!m_Shaders.LoadFromDefaultLocations())
        {
            WriteDiagnostic("cooked shaders: ", m_Shaders.FailureReason());
            VZ::StartupTrace::WriteAscii("  shaders: ");
            VZ::StartupTrace::WriteAscii(m_Shaders.FailureReason());
            VZ::StartupTrace::WriteAscii("\n");
            return false;
        }

        VZ::StartupTrace::Write(L"  shaders: ");
        VZ::StartupTrace::Write(m_Shaders.Directory());
        VZ::StartupTrace::Write(L"\n");

        // Every blob announces its own shader model. This is the line that turns
        // "CreateComputePipelineState refused CullArgs.cs" into "the blob is
        // cs_6_6 and the device is cs_6_5" without a debugger.
        for (u32 id = 0; id < static_cast<u32>(ShaderCache::Id::Count); ++id)
        {
            const ShaderCache::Id shaderId = static_cast<ShaderCache::Id>(id);
            const DxilBlobInfo info = DescribeDxilBlob(m_Shaders.Bytecode(shaderId),
                                                       m_Shaders.Size(shaderId));
            const wchar_t* const name = ShaderCache::FileName(shaderId);

            VZ::StartupTrace::Write(L"  blob ");
            VZ::StartupTrace::Write((name != nullptr) ? name : L"?");
            VZ::StartupTrace::Write(L": ");

            if (!info.Valid)
            {
                VZ::StartupTrace::WriteAscii("unreadable, ");
                VZ::StartupTrace::WriteAscii((info.Problem != nullptr) ? info.Problem : "unknown");
                VZ::StartupTrace::Write(L"\n");
                continue;
            }

            char profile[16] = {};
            VZ::StartupTrace::WriteAscii(WriteDxilProfile(info, profile, 16));
            VZ::StartupTrace::Write(L", ");
            WriteDecimal(info.SizeBytes);
            VZ::StartupTrace::Write(L" bytes\n");
        }

        // ---- bindless heap ----------------------------------------------------
        m_LastStage = InitStage::BindlessHeap;
        VZ::StartupTrace::Write(L"  stage 51: bindless descriptor heap\n");
        if (!m_Bindless.Initialize(d3dDevice, 64, L"VectorZero Bindless Heap")) return false;

        // ---- unit cube vertices ----------------------------------------------
        m_LastStage = InitStage::VertexBuffer;
        VZ::StartupTrace::Write(L"  stage 55: unit cube vertex buffer\n");
        if (!m_CubeVertices.Initialize(d3dDevice, kVertexBufferSize, D3D12_RESOURCE_STATE_COMMON,
                                       L"VectorZero Cube Vertices"))
        {
            return false;
        }

        m_LastStage = InitStage::VertexUpload;
        VZ::StartupTrace::Write(L"  stage 56: cube vertex upload (blocking copy)\n");
        if (!m_CubeVertices.UploadSync(d3dDevice, device.CommandQueue(), kUnitCubeVertices,
                                       kVertexBufferSize, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            VZ::StartupTrace::Write(L"  vertex upload failed at step ");
            VZ::StartupTrace::WriteHex(L"", static_cast<unsigned long>(m_CubeVertices.LastUploadStep()));
            VZ::StartupTrace::WriteHex(L"  detail=", static_cast<unsigned long>(m_CubeVertices.LastUploadResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return WriteDiagnostic("cube vertex upload failed at step ", nullptr);
        }

        // ---- upload ring ------------------------------------------------------
        m_LastStage = InitStage::UploadRing;
        VZ::StartupTrace::Write(L"  stage 54: upload ring\n");
        // 8 MiB: one frame writes up to 32 768 * 16 B of camera-relative objects
        // plus the matrices, and three frames can be in flight.
        if (!m_UploadRing.Initialize(d3dDevice, 8ull * 1024ull * 1024ull, L"VectorZero Upload Ring")) return false;

        // One frame writes the constants and the whole object array (the streaming
        // world's live entities) into its own window of the ring. If a window cannot hold that, every frame after the
        // first few would fail - which is exactly how the previous head/tail ring
        // died a second into a run (it filled up and never wrapped). Say it at
        // startup instead, with both numbers.
        {
            const u64 frameBytes = FrameObjectBufferBytes() + (4ull * 1024ull);
            if (m_UploadRing.FrameWindowBytes() < frameBytes)
            {
                return FailIndirect(device, "upload ring window is too small for one frame "
                                           "(capacity / kFramesInFlight must exceed the object array)");
            }
            VZ::StartupTrace::Write(L"  upload ring: ");
            WriteDecimal(m_UploadRing.FrameWindowBytes());
            VZ::StartupTrace::Write(L" bytes per frame, frame needs ");
            WriteDecimal(frameBytes);
            VZ::StartupTrace::Write(L"\n");
        }

        // ---- mesh pipeline (with the portable fallback) ----------------------
        const Rhi::DeviceCapabilities& caps = device.Capabilities();
        VZ::StartupTrace::Write(L"  device: shader model ");
        VZ::StartupTrace::WriteHex(L"", caps.ShaderModelMajor);
        VZ::StartupTrace::WriteHex(L"  minor=", caps.ShaderModelMinor);
        VZ::StartupTrace::WriteHex(L"  binding tier=", caps.ResourceBindingTier);

        using BindingMode = Rhi::RootSignature::BindingMode;

        const bool preferDirect = caps.DirectHeapIndexing && !forceDescriptorTable;
        if (forceDescriptorTable && caps.DirectHeapIndexing)
        {
            VZ::StartupTrace::Write(L"  bindless: direct heap indexing forced off (--descriptor-table)\n");
        }

        InitStage failedStage = InitStage::RootSignature;
        bool pipelineReady = CreateMeshPipeline(device, swapChain,
                                                preferDirect ? BindingMode::DirectHeapIndexing
                                                             : BindingMode::DescriptorTable,
                                                failedStage);

        if (!pipelineReady && preferDirect && caps.DescriptorTable)
        {
            // The preferred path was rejected (old runtime, no tier 3, driver
            // quirk). Fall back instead of failing the launch: same draw, only the
            // descriptor plumbing differs.
            VZ::StartupTrace::Write(L"  bindless: falling back to the descriptor table\n");
            failedStage = InitStage::RootSignature;
            pipelineReady = CreateMeshPipeline(device, swapChain, BindingMode::DescriptorTable, failedStage);
        }

        if (!pipelineReady)
        {
            m_LastStage = failedStage;
            return false;
        }

        VZ::StartupTrace::Write(UsingDescriptorTable()
                                    ? L"  bindless: descriptor table (unbounded SRV array)\n"
                                    : L"  bindless: direct heap indexing (ResourceDescriptorHeap)\n");

        // ---- the terrain MVP --------------------------------------------------
        //
        // Same stage number as the mesh PSO: a failure here is still "a graphics
        // pipeline state could not be created", and the trace line names which one.
        // Both fills are built now, not on the first 'G' - a PSO that only exists
        // after a key press is a PSO no automated run ever validates.
        failedStage = InitStage::PipelineState;
        VZ::StartupTrace::Write(L"  stage 53: terrain pipeline state (solid, wireframe + landmarks)\n");

        // The world height field the terrain's vertex shader samples: the cooked blob next
        // to the shaders. A missing or malformed one is not a launch failure - the pass
        // bakes the base field into the same texture - but it is always reported, because
        // "the ground is flat because the file was not there" must never be a guess.
        wchar_t terrainPath[512] = {};
        const bool haveTerrainPath = DeriveTerrainAssetPath(m_Shaders.Directory(),
                                                            L"world.heightmap.bin", terrainPath);

        // The cooked albedo array, same derivation: next to the blobs, under Terrain\.
        // Without it the pass still starts - it loads the neutral stub - but the trace
        // below says so in as many words.
        wchar_t albedoPath[512] = {};
        const bool haveAlbedoPath = DeriveTerrainAssetPath(m_Shaders.Directory(),
                                                           L"terrain_albedo.vtex", albedoPath);

        // The cooked normal map array, same derivation again: next to the blobs,
        // under Terrain\. Without it the pass still starts - it loads the flat
        // stub - and the trace says so below.
        wchar_t normalsPath[512] = {};
        const bool haveNormalsPath = DeriveTerrainAssetPath(m_Shaders.Directory(),
                                                            L"terrain_normals.vtex",
                                                            normalsPath);

        if (!m_Terrain.Initialize(device.Device(), m_Shaders, Binding(),
                                  swapChain.RenderTargetFormat(), swapChain.DepthStencilFormat(),
                                  m_Bindless, device.CommandQueue(),
                                  haveTerrainPath ? terrainPath : nullptr,
                                  haveAlbedoPath ? albedoPath : nullptr,
                                  haveNormalsPath ? normalsPath : nullptr,
                                  L"VectorZero Terrain"))
        {
            m_LastStage = failedStage;
            VZ::StartupTrace::WriteHex(L"  terrain CreateGraphicsPipelineState hresult=",
                                       static_cast<unsigned long>(m_Terrain.LastResult()));
            char detail[kDiagnosticCapacity] = {};
            char* out = detail;
            char* end = detail + kDiagnosticCapacity - 1;
            out = AppendText(out, end, "terrain pipeline (solid, wireframe + landmarks): hresult=");
            out = AppendNumber(out, end, static_cast<u32>(m_Terrain.LastResult()));
            (void)out;
            return WriteDiagnostic("", detail);
        }

        {
            // The structure the pass just built, in the trace. The numbers here are the
            // static ones (how the ground is split, what a ring is); which rectangle is
            // where is decided per frame from the camera, and the first frame prints that
            // from the runtime, where the camera exists.
            wchar_t line[512] = {};
            wchar_t* out = line;
            wchar_t* end = line + 511;
            out = AppendWideText(out, end, L"  terrain: ");
            out = AppendWideNumber(out, end, TerrainPass::kLodCount);
            out = AppendWideText(out, end, L" rings around a ");
            out = AppendWideNumber(out, end, static_cast<u64>(TerrainPass::kCentreSquareMetres));
            out = AppendWideText(out, end, L" m block of ");
            out = AppendWideText(out, end,
                                 (TerrainPass::kFinestCellMetres < 1.0f) ? L"50 cm cells" : L"cells");
            out = AppendWideText(out, end, L", each ring snapped to 2 of its own cells (");
            out = AppendWideNumber(out, end, static_cast<u64>(TerrainPass::kSnapMetres));
            out = AppendWideText(out, end,
                                 L" m for the block on the ground, up to ");
            out = AppendWideNumber(out, end,
                                   static_cast<u64>(TerrainDetail::RingSnapMetres(
                                       TerrainPass::kLodCount - 1u)));
            out = AppendWideText(out, end,
                                 L" m for the outermost), every hole cut around the ring inside it, each "
                                 L"ring morphed over the twelve cells before its own edge as seen from the "
                                 L"camera; solid, wireframe and landmark PSOs ready (G toggles, 1..4 pin "
                                 L"the base level, L returns it to the altitude, B drops scale references)\n");
            (void)out;
            VZ::StartupTrace::Write(line);
        }

        {
            // The height field, quoted from the pass: the grid, where it came from, the
            // relief it actually contains, and how the vertex shader reaches it. This line
            // is what separates "the ground is flat" (the generator, or a file that did
            // not load) from "the ground is flat because someone cooked a flat file".
            wchar_t line[512] = {};
            wchar_t* out = line;
            wchar_t* end = line + 511;
            out = AppendWideText(out, end, L"  terrain: height field ");
            out = AppendWideNumber(out, end, HeightField::kSide);
            out = AppendWideText(out, end, L"x");
            out = AppendWideNumber(out, end, HeightField::kSide);
            out = AppendWideText(out, end, L" R32_FLOAT, ");
            // Texel size in centimetres, derived: one texel is 2 m now, and a line that
            // said "50 cm" while the grid was 2 m would be the kind of stale constant
            // nobody notices until they measure the ground.
            out = AppendWideNumber(out, end,
                                   static_cast<u64>(HeightField::kTexelMetres * 100.0f));
            out = AppendWideText(out, end, L" cm texels over ");
            out = AppendWideNumber(out, end, static_cast<u64>(HeightField::kMetres));
            out = AppendWideText(out, end, L" m, ");

            if (TerrainPass::HeightmapFromFile())
            {
                out = AppendWideText(out, end, L"from ");
                out = AppendWideText(out, end, haveTerrainPath ? terrainPath : L"the cooked blob");
            }
            else
            {
                out = AppendWideText(out, end, L"from the archipelago (");
                out = AppendWideText(out, end,
                                     (TerrainPass::LastHeightmapProblem() != nullptr)
                                         ? TerrainPass::LastHeightmapProblem()
                                         : L"no cooked blob");
                out = AppendWideText(out, end, L")");
            }

            out = AppendWideText(out, end, L", range ");
            out = AppendWideSignedNumber(out, end,
                                         static_cast<i64>(TerrainPass::HeightmapMinMetres() * 100.0f));
            out = AppendWideText(out, end, L" .. ");
            out = AppendWideSignedNumber(out, end,
                                         static_cast<i64>(TerrainPass::HeightmapMaxMetres() * 100.0f));
            out = AppendWideText(out, end,
                                 L" cm, sampler: t1 root table [2] + static linear CLAMP s0\n");
            (void)out;
            VZ::StartupTrace::Write(line);
        }

        {
            // The albedo array, quoted from the pass: what the pixel shader will
            // actually sample, or the reason it will not. This is the line that answers
            // "why is the ground procedural" without a debugger, and the line that says
            // the user's files arrived - a stub here is the CI configuration, not a
            // fault, so it is a statement of state rather than a warning.
            wchar_t line[512] = {};
            wchar_t* out = line;
            wchar_t* end = line + 511;
            out = AppendWideText(out, end, L"  terrain: albedo BC1_UNORM_SRGB, 4 layers, ");

            if (TerrainPass::HasCustomAlbedo())
            {
                out = AppendWideText(out, end, L"from the user's textures, triplanar + aniso x8\n");
            }
            else
            {
                out = AppendWideText(out, end, L"neutral stub (");
                out = AppendWideText(out, end,
                                     (TerrainPass::LastAlbedoProblem() != nullptr)
                                         ? TerrainPass::LastAlbedoProblem()
                                         : L"no user texture files");
                out = AppendWideText(out, end, L"), procedural grade\n");
            }
            (void)out;
            VZ::StartupTrace::Write(line);

            // And the normal maps, in the same voice: what the pixel shader will
            // tilt the ground with, or the flat stub it will not tilt at all.
            wchar_t normalsLine[512] = {};
            wchar_t* nOut = normalsLine;
            wchar_t* nEnd = normalsLine + 511;
            nOut = AppendWideText(nOut, nEnd, L"  terrain: normals BC5_UNORM, 4 layers, ");

            if (TerrainPass::HasCustomNormals())
            {
                nOut = AppendWideText(nOut, nEnd,
                                      L"from the user's maps, whiteout triplanar + aniso x8\n");
            }
            else
            {
                nOut = AppendWideText(nOut, nEnd, L"neutral stub (");
                nOut = AppendWideText(nOut, nEnd,
                                      (TerrainPass::LastNormalsProblem() != nullptr)
                                          ? TerrainPass::LastNormalsProblem()
                                          : L"no user *_normal files");
                nOut = AppendWideText(nOut, nEnd, L"), macro normal only\n");
            }
            (void)nOut;
            VZ::StartupTrace::Write(normalsLine);
        }

        {
            // The rings themselves, quoted from the pass so the trace cannot disagree with
            // the geometry: cell size and square size per level, and the field they are
            // clipped to. A ring is its square minus the square inside it, which is what
            // makes the seam between them a fixed 2:1 edge rather than a search.
            wchar_t line[512] = {};
            wchar_t* out = line;
            wchar_t* end = line + 511;
            out = AppendWideText(out, end, L"  terrain: rings ");
            for (u32 lod = 0; lod < TerrainPass::kLodCount; ++lod)
            {
                if (lod != 0u) out = AppendWideText(out, end, L", ");
                out = AppendWideNumber(out, end, lod);
                out = AppendWideText(out, end, L" = ");
                // The finest ring is half a metre, so a whole-metre cell would print "0 m"
                // here and the ladder would be a lie at exactly the level it matters most.
                const f32 cellMetres = TerrainPass::LodCellMetres(lod);
                if (cellMetres < 1.0f)
                {
                    out = AppendWideNumber(out, end, static_cast<u64>(cellMetres * 100.0f));
                    out = AppendWideText(out, end, L" cm cells in ");
                }
                else
                {
                    out = AppendWideNumber(out, end, static_cast<u64>(cellMetres));
                    out = AppendWideText(out, end, L" m cells in ");
                }
                out = AppendWideNumber(out, end, static_cast<u64>(TerrainPass::RingHalfMetres(lod) * 2.0f));
                out = AppendWideText(out, end, L" m");
            }
            out = AppendWideText(out, end, L", clipped to +-");
            out = AppendWideNumber(out, end, static_cast<u64>(TerrainPass::kHalfExtent));
            out = AppendWideText(out, end,
                                 L" m, one level and one snap grid per ring, every hole cut around the "
                                 L"ring inside it, the stack shifted by the altitude bias, morphed over "
                                 L"the twelve cells before the edge of every ring, measured from the "
                                 L"live camera\n");
            (void)out;
            VZ::StartupTrace::Write(line);
        }

        // ---- bindless slots ---------------------------------------------------
        // The cube and the object array get their descriptors here. The visible
        // list cannot: the buffer does not exist until stage 60, so its descriptor
        // is created together with the buffer (CreateIndirectResources).
        m_LastStage = InitStage::Descriptor;
        VZ::StartupTrace::Write(L"  stage 57: bindless SRVs (cube, object array)\n");
        m_VertexSlot = m_Bindless.CreateRawBufferSrv(m_CubeVertices);
        if (m_VertexSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return WriteDiagnostic("bindless SRV for the cube failed (heap full)", nullptr);
        }

        // The object array lives in the upload ring and moves every frame, so its
        // slots are created here and re-pointed in RecordFrame(). One per frame in
        // flight, because a descriptor is read by the GPU when it executes a command
        // list: a single slot rewritten every frame races the frames still in the
        // queue, and at 500 fps without vsync (where the CPU is two frames ahead) the
        // driver can read a half-written 64-bit address and fault on it. With one slot
        // per frame, the descriptor written this frame belongs to the slot whose own
        // frame the ring has already proven retired.
        for (u32 slotIndex = 0; slotIndex < Rhi::UploadRingBuffer::kFramesInFlight; ++slotIndex)
        {
            m_ObjectSlots[slotIndex] =
                m_Bindless.CreateRawBufferSrv(m_UploadRing.Resource(), 0, FrameObjectBufferBytes());
            if (m_ObjectSlots[slotIndex] == Rhi::BindlessHeap::kInvalidSlot)
            {
                return WriteDiagnostic("bindless SRV for the object array failed (one per frame "
                                       "in flight, see SceneRenderer::m_ObjectSlots)", nullptr);
            }
        }

        // ---- the scene --------------------------------------------------------
        // Generated after the GPU objects exist: a failure here cannot leave a
        // half-built pipeline behind.
        m_LastStage = InitStage::Scene;
        VZ::StartupTrace::Write(L"  stage 58: generating 10 000 objects over 10 x 10 km\n");
        m_Scene.Generate();

        // ---- culling ----------------------------------------------------------
        if (!CreateCullPipeline(device, failedStage))
        {
            m_LastStage = failedStage;
            return false;
        }

        if (!CreateIndirectResources(device, failedStage))
        {
            m_LastStage = failedStage;
            return false;
        }

        if (!CreateMeshletResources(device, failedStage))
        {
            m_LastStage = failedStage;
            return false;
        }

        m_LastStage = InitStage::Count;
        VZ::StartupTrace::Write(L"  pipeline ready: two-phase cull - 2 indirect draws per frame\n");
        return true;
    }

    bool SceneRenderer::CreateMeshPipeline(Rhi::RhiDevice& device,
                                           Rhi::RhiSwapChain& swapChain,
                                           Rhi::RootSignature::BindingMode mode,
                                           InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        const bool useTable = (mode == Rhi::RootSignature::BindingMode::DescriptorTable);

        // ---- root signature ---------------------------------------------------
        stage = InitStage::RootSignature;
        VZ::StartupTrace::Write(L"  stage 52: mesh root signature\n");
        if (!m_RootSignature.Initialize(d3dDevice, mode, kRootConstantCount, true, L"VectorZero Root Signature"))
        {
            VZ::StartupTrace::Write(useTable ? L"  root signature (descriptor table) refused\n"
                                             : L"  root signature (direct heap) refused\n");
            VZ::StartupTrace::WriteHex(L"  hresult=", static_cast<unsigned long>(m_RootSignature.LastResult()));
            if (m_RootSignature.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  validator: ");
                VZ::StartupTrace::WriteAscii(m_RootSignature.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");

                char detail[kDiagnosticCapacity] = {};
                char* out = detail;
                char* end = detail + kDiagnosticCapacity - 1;
                out = AppendText(out, end, "root signature (");
                out = AppendText(out, end, useTable ? "descriptor table" : "direct heap");
                out = AppendText(out, end, "): ");
                out = AppendText(out, end, m_RootSignature.LastErrorText());
                (void)out;
                WriteDiagnostic("", detail);
            }
            return false;
        }

        // ---- pipeline state ---------------------------------------------------
        stage = InitStage::PipelineState;
        VZ::StartupTrace::Write(L"  stage 53: mesh pipeline state\n");

        Rhi::PipelineDesc pipelineDesc;
        pipelineDesc.VertexShaderBytecode = m_Shaders.Bytecode(useTable ? ShaderCache::Id::MeshTableVS
                                                                       : ShaderCache::Id::MeshVS);
        pipelineDesc.VertexShaderSize = m_Shaders.Size(useTable ? ShaderCache::Id::MeshTableVS
                                                               : ShaderCache::Id::MeshVS);
        pipelineDesc.PixelShaderBytecode = m_Shaders.Bytecode(useTable ? ShaderCache::Id::MeshTablePS
                                                                      : ShaderCache::Id::MeshPS);
        pipelineDesc.PixelShaderSize = m_Shaders.Size(useTable ? ShaderCache::Id::MeshTablePS
                                                              : ShaderCache::Id::MeshPS);
        pipelineDesc.RenderTargetFormat = swapChain.RenderTargetFormat();
        pipelineDesc.DepthStencilFormat = swapChain.DepthStencilFormat();
        // Back-face culling with the D3D12 default winding (see the static_assert
        // above): the geometry is proven to face outwards at compile time.
        pipelineDesc.CullMode = D3D12_CULL_MODE_BACK;
        pipelineDesc.FrontCounterClockwise = false;
        pipelineDesc.DepthEnable = true;

        if (!m_PipelineState.Initialize(d3dDevice, m_RootSignature.Get(), pipelineDesc,
                                        useTable ? L"VectorZero Mesh PSO (table)" : L"VectorZero Mesh PSO"))
        {
            VZ::StartupTrace::WriteHex(L"  CreateGraphicsPipelineState hresult=",
                                       static_cast<unsigned long>(m_PipelineState.LastResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            // Leave no half-configured state behind for the fallback attempt.
            m_PipelineState.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        // ---- the triangle-stream pipeline state ---------------------------------
        //
        // Same pixel shader, different vertex shader (the one that pulls the packed
        // stream), and - the point of the exercise - no rasterizer culling at all.
        // The back faces were removed by the compute pass before this draw was
        // issued, so leaving D3D12_CULL_MODE_NONE here is what makes the geometry
        // cut verifiable: if the compute test were wrong, the picture would show
        // the inside of the cube instead of quietly being rescued by the rasterizer.
        Rhi::PipelineDesc trianglesDesc = pipelineDesc;
        trianglesDesc.VertexShaderBytecode =
            m_Shaders.Bytecode(useTable ? ShaderCache::Id::MeshTableTrianglesVS : ShaderCache::Id::MeshTrianglesVS);
        trianglesDesc.VertexShaderSize =
            m_Shaders.Size(useTable ? ShaderCache::Id::MeshTableTrianglesVS : ShaderCache::Id::MeshTrianglesVS);
        trianglesDesc.CullMode = D3D12_CULL_MODE_NONE;
        trianglesDesc.FrontCounterClockwise = false;

        if (!m_TrianglePipelineState.Initialize(d3dDevice, m_RootSignature.Get(), trianglesDesc,
                                                useTable ? L"VectorZero Triangle Mesh PSO (table)"
                                                         : L"VectorZero Triangle Mesh PSO"))
        {
            VZ::StartupTrace::WriteHex(L"  CreateGraphicsPipelineState(triangles) hresult=",
                                       static_cast<unsigned long>(m_TrianglePipelineState.LastResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            m_TrianglePipelineState.Shutdown();
            m_PipelineState.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        return true;
    }

    bool SceneRenderer::CreateCullPipeline(Rhi::RhiDevice& device, InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        VZ::StartupTrace::Write(L"  stage 59: culling root signature + compute pipeline states\n");
        stage = InitStage::CullPipeline;

        if (!m_CullPipeline.Initialize(d3dDevice,
                                       m_Shaders.Bytecode(ShaderCache::Id::CullPhase1CS),
                                       m_Shaders.Size(ShaderCache::Id::CullPhase1CS),
                                       m_Shaders.Bytecode(ShaderCache::Id::CullArguments1CS),
                                       m_Shaders.Size(ShaderCache::Id::CullArguments1CS),
                                       m_Shaders.Bytecode(ShaderCache::Id::CullPhase2CS),
                                       m_Shaders.Size(ShaderCache::Id::CullPhase2CS),
                                       m_Shaders.Bytecode(ShaderCache::Id::CullArguments2CS),
                                       m_Shaders.Size(ShaderCache::Id::CullArguments2CS),
                                       L"VectorZero Cull Pipeline"))
        {
            stage = InitStage::CullPipeline;

            VZ::StartupTrace::WriteHex(L"  culling hresult=",
                                       static_cast<unsigned long>(m_CullPipeline.LastResult()));
            if (m_CullPipeline.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  culling: ");
                VZ::StartupTrace::WriteAscii(m_CullPipeline.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");
                WriteDiagnostic("culling pipeline: ", m_CullPipeline.LastErrorText());
            }
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

        // ---- hierarchical depth pyramid --------------------------------------
        // Created under the same stage as the culling pipeline because the two are
        // one mechanism: a frame cannot cull without the pyramid and the pyramid
        // has no purpose without the culling dispatches.
        VZ::StartupTrace::Write(L"  stage 59: Hi-Z pyramid + build pipelines\n");
        if (!m_HiZ.Initialize(d3dDevice, m_Bindless,
                              m_Shaders.Bytecode(ShaderCache::Id::HiZCopyCS),
                              m_Shaders.Size(ShaderCache::Id::HiZCopyCS),
                              m_Shaders.Bytecode(ShaderCache::Id::HiZDownsampleCS),
                              m_Shaders.Size(ShaderCache::Id::HiZDownsampleCS),
                              HiZPyramid::kBaseWidth, HiZPyramid::kBaseHeight,
                              L"VectorZero Hi-Z"))
        {
            VZ::StartupTrace::WriteHex(L"  Hi-Z hresult=",
                                       static_cast<unsigned long>(m_HiZ.LastResult()));
            if (m_HiZ.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  Hi-Z: ");
                VZ::StartupTrace::WriteAscii(m_HiZ.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");
                WriteDiagnostic("Hi-Z pyramid: ", m_HiZ.LastErrorText());
            }
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

        VZ::StartupTrace::Write(L"  Hi-Z: ");
        WriteDecimal(m_HiZ.BaseWidth());
        VZ::StartupTrace::Write(L"x");
        WriteDecimal(m_HiZ.BaseHeight());
        VZ::StartupTrace::Write(L", ");
        WriteDecimal(m_HiZ.MipCount());
        VZ::StartupTrace::Write(L" mips, ");
        WriteDecimal(m_HiZ.DispatchCount());
        VZ::StartupTrace::Write(L" build dispatches\n");

        // ---- two-level geometry culling --------------------------------------
        // Same stage as the instance culling: they are one mechanism (which
        // objects, then which triangles of those objects), and a frame cannot run
        // one without the other - the draws read the triangle stream.
        VZ::StartupTrace::Write(L"  stage 59: triangle cull root signature + pipeline states\n");
        if (!m_TriangleCull.Initialize(d3dDevice,
                                       m_Shaders.Bytecode(ShaderCache::Id::ConeCullCS),
                                       m_Shaders.Size(ShaderCache::Id::ConeCullCS),
                                       m_Shaders.Bytecode(ShaderCache::Id::TriangleCullCS),
                                       m_Shaders.Size(ShaderCache::Id::TriangleCullCS),
                                       m_Shaders.Bytecode(ShaderCache::Id::TriangleArgumentsCS),
                                       m_Shaders.Size(ShaderCache::Id::TriangleArgumentsCS),
                                       L"VectorZero Triangle Cull Root Signature"))
        {
            stage = InitStage::CullPipeline;
            VZ::StartupTrace::WriteHex(L"  triangle cull hresult=",
                                       static_cast<unsigned long>(m_TriangleCull.LastResult()));
            if (m_TriangleCull.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  triangle cull: ");
                VZ::StartupTrace::WriteAscii(m_TriangleCull.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");
                WriteDiagnostic("triangle cull pipeline: ", m_TriangleCull.LastErrorText());
            }
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

        return true;
    }

    bool SceneRenderer::CreateIndirectResources(Rhi::RhiDevice& device, InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        stage = InitStage::CullBuffers;
        VZ::StartupTrace::Write(L"  stage 60: visible list, counter, draw arguments\n");

        // All three live in COMMON until the first frame establishes their states.
        // Nothing is uploaded: the visible list's contents are never read before the
        // culling pass writes them, the draw arguments are rewritten every frame, and
        // the single value that must start at zero - the append index - is cleared on
        // the GPU in the first frame (ClearIndirectData). A CPU-side copy at startup
        // would mean a staging buffer, a second command list and a fence for eight
        // bytes, which is exactly the kind of fragile startup plumbing this engine
        // keeps trying to lose.
        // Three index lists, two argument buffers and one counter block. None of
        // them is uploaded: nothing is read before a dispatch writes it, and the
        // only value that must start at zero - the append indices - is cleared on
        // the GPU in every frame. A CPU-side copy at startup would mean a staging
        // buffer, a second command list and a fence, which is exactly the fragile
        // startup plumbing this engine keeps trying to lose.
        if (!m_VisiblePhase1.Initialize(d3dDevice, kVisibleBufferBytes, D3D12_RESOURCE_STATE_COMMON,
                                        L"VectorZero Visible List (phase 1)", true /* UAV */))
        {
            return FailIndirect(device, "phase-1 visible list creation failed");
        }

        // The vertex shader reads each list through a bindless slot, one per phase,
        // because the two ExecuteIndirect calls read different buffers.
        m_VisibleSlot = m_Bindless.CreateRawBufferSrv(m_VisiblePhase1);
        if (m_VisibleSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return FailIndirect(device, "bindless SRV for the phase-1 list failed");
        }

        if (!m_Candidates.Initialize(d3dDevice, kVisibleBufferBytes, D3D12_RESOURCE_STATE_COMMON,
                                     L"VectorZero Occlusion Candidates", true /* UAV */))
        {
            return FailIndirect(device, "candidate list creation failed");
        }

        if (!m_VisiblePhase2.Initialize(d3dDevice, kVisibleBufferBytes, D3D12_RESOURCE_STATE_COMMON,
                                        L"VectorZero Visible List (phase 2)", true /* UAV */))
        {
            return FailIndirect(device, "phase-2 visible list creation failed");
        }

        m_VisiblePhase2Slot = m_Bindless.CreateRawBufferSrv(m_VisiblePhase2);
        if (m_VisiblePhase2Slot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return FailIndirect(device, "bindless SRV for the phase-2 list failed");
        }

        if (!m_Counter.Initialize(d3dDevice, kCounterBytes, D3D12_RESOURCE_STATE_COMMON,
                                  L"VectorZero Cull Counters", true /* UAV: atomics + clear */))
        {
            return FailIndirect(device, "cull counter creation failed");
        }

        m_CounterUavSlot = m_Bindless.CreateRawBufferUav(m_Counter);
        if (m_CounterUavSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return FailIndirect(device, "bindless UAV for the cull counter failed");
        }

        // The clear needs the view twice: the GPU handle above (from the shader-visible
        // heap, which the command list binds every frame) and a CPU handle from a heap
        // the CPU may read. Both describe the same buffer; the second one lives in a
        // D3D12_DESCRIPTOR_HEAP_FLAG_NONE heap, because a shader-visible heap is
        // write-only for the CPU and the clear reads that descriptor while recording.
        m_CounterClearView = m_Bindless.CreateClearUav(m_Counter.Resource(), m_Counter.Size());
        if (m_CounterClearView == Rhi::BindlessHeap::kInvalidClearView)
        {
            return FailIndirect(device, "CPU-side UAV for the cull counter clear failed");
        }

        VZ::StartupTrace::Write(L"  indirect: the counter clear reads its view out of a separate "
                                L"FLAG_NONE descriptor heap\n");

        if (!m_ArgumentsPhase1.Initialize(d3dDevice, kArgumentBytes, D3D12_RESOURCE_STATE_COMMON,
                                          L"VectorZero Draw Arguments (phase 1)", true /* UAV */))
        {
            return FailIndirect(device, "phase-1 argument buffer creation failed");
        }

        if (!m_ArgumentsPhase2.Initialize(d3dDevice, kArgumentBytes, D3D12_RESOURCE_STATE_COMMON,
                                          L"VectorZero Draw Arguments (phase 2)", true /* UAV */))
        {
            return FailIndirect(device, "phase-2 argument buffer creation failed");
        }

        // A DRAW command signature: one argument, D3D12_DRAW_ARGUMENTS (16 bytes).
        // Both ExecuteIndirect calls share it; they differ only in which buffer they
        // read the arguments from.
        D3D12_INDIRECT_ARGUMENT_DESC argumentDesc{};
        argumentDesc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;

        D3D12_COMMAND_SIGNATURE_DESC signatureDesc{};
        signatureDesc.ByteStride = static_cast<UINT>(kArgumentBytes);
        signatureDesc.NumArgumentDescs = 1;
        signatureDesc.pArgumentDescs = &argumentDesc;
        signatureDesc.NodeMask = 0;

        if (FAILED(d3dDevice->CreateCommandSignature(&signatureDesc, nullptr,
                                                     IID_PPV_ARGS(&m_CommandSignature))) ||
            (m_CommandSignature == nullptr))
        {
            m_CommandSignature = nullptr;
            return FailIndirect(device, "CreateCommandSignature(DRAW) failed");
        }
        (void)m_CommandSignature->SetName(L"VectorZero Draw Signature");

        // Telemetry readback: the counter block of the last frame, copied on request.
        D3D12_HEAP_PROPERTIES readbackHeap{};
        readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
        readbackHeap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        readbackHeap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        readbackHeap.CreationNodeMask = 1;
        readbackHeap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC readbackDesc{};
        readbackDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        readbackDesc.Width = kStatsBytes;
        readbackDesc.Height = 1;
        readbackDesc.DepthOrArraySize = 1;
        readbackDesc.MipLevels = 1;
        readbackDesc.Format = DXGI_FORMAT_UNKNOWN;
        readbackDesc.SampleDesc.Count = 1;
        readbackDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        if (FAILED(d3dDevice->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &readbackDesc,
                                                      D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                      IID_PPV_ARGS(&m_StatsBuffer))) ||
            (m_StatsBuffer == nullptr))
        {
            m_StatsBuffer = nullptr;
            return FailIndirect(device, "telemetry readback buffer creation failed");
        }

        // The terrain's pyramid shadow (see kHiZReadback*): the same readback heap and
        // the same COPY_DEST state, three slots so the slot the swap chain's frame
        // index names was written by a frame whose fence has already retired. One
        // buffer rather than three: the slots are a placement, not a lifetime.
        readbackDesc.Width = kHiZReadbackBytes;
        if (FAILED(d3dDevice->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &readbackDesc,
                                                      D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                      IID_PPV_ARGS(&m_HiZReadback))) ||
            (m_HiZReadback == nullptr))
        {
            m_HiZReadback = nullptr;
            return FailIndirect(device, "Hi-Z terrain readback buffer creation failed");
        }

        return true;
    }

    bool SceneRenderer::CreateMeshletResources(Rhi::RhiDevice& device, InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        stage = InitStage::CullBuffers;
        VZ::StartupTrace::Write(L"  stage 60: meshlet table, triangle stream, cluster lists\n");

        // ---- the cooked blob --------------------------------------------------
        // Read, then cross-check against the cube the renderer already uploaded.
        // Both steps report through the same path: the trace gets the file name and
        // the reason, the caller gets a one-line diagnostic.
        const bool loaded = m_MeshletAsset.Load(m_Shaders.Directory()) &&
                            m_MeshletAsset.Validate(kVertexCount, Geometry::kUnitCubeTriangleCount,
                                                    Geometry::kUnitCubeIndices, kMaxClustersPerObject);
        if (!loaded)
        {
            VZ::StartupTrace::Write(L"  meshlets: ");
            if (m_MeshletAsset.Path()[0] != L'\0')
            {
                VZ::StartupTrace::Write(m_MeshletAsset.Path());
            }
            else
            {
                VZ::StartupTrace::Write(L"(not loaded)");
            }
            VZ::StartupTrace::Write(L"\n  meshlets: ");
            VZ::StartupTrace::WriteAscii(m_MeshletAsset.FailureReason());
            VZ::StartupTrace::Write(L"\n");
            return WriteDiagnostic("cooked meshlet table: ", m_MeshletAsset.FailureReason());
        }

        const Geometry::MeshletBlobView& view = m_MeshletAsset.View();
        m_MeshletCount = view.MeshletCount;
        m_MeshTriangleCount = view.TriangleCount;
        m_MaxTrianglesPerCluster = view.MaxTrianglesPerCluster;

        // Every instance can contribute the whole mesh at most, and each triangle
        // reserves three entries. Rounded up to a multiple of three so a clamp can
        // never split a triangle.
        m_StreamCapacity = kMaxFrameObjects * m_MeshTriangleCount * kStreamEntriesPerTriangle;

        VZ::StartupTrace::Write(L"  meshlets: ");
        WriteDecimal(m_MeshletCount);
        VZ::StartupTrace::Write(L" clusters for ");
        WriteDecimal(m_MeshTriangleCount);
        VZ::StartupTrace::Write(L" triangles (widest cluster ");
        WriteDecimal(m_MaxTrianglesPerCluster);
        VZ::StartupTrace::Write(L" triangles), sphere + normal cone per cluster\n");

        // ---- the two tables the culling pass reads ----------------------------
        const u64 indexBytes = static_cast<u64>(m_MeshTriangleCount) * 3ull * 4ull;
        if (!m_MeshIndices.Initialize(d3dDevice, indexBytes, D3D12_RESOURCE_STATE_COMMON,
                                      L"VectorZero Mesh Indices"))
        {
            return WriteDiagnostic("mesh index buffer creation failed", nullptr);
        }
        if (!m_MeshIndices.UploadSync(d3dDevice, device.CommandQueue(), view.Indices, indexBytes,
                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            return WriteDiagnostic("mesh index upload failed", nullptr);
        }

        const u64 meshletBytes = static_cast<u64>(m_MeshletCount) * 48ull;
        if (!m_MeshletTable.Initialize(d3dDevice, meshletBytes, D3D12_RESOURCE_STATE_COMMON,
                                       L"VectorZero Meshlet Table"))
        {
            return WriteDiagnostic("meshlet table creation failed", nullptr);
        }
        if (!m_MeshletTable.UploadSync(d3dDevice, device.CommandQueue(), view.Meshlets, meshletBytes,
                                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            return WriteDiagnostic("meshlet table upload failed", nullptr);
        }

        // ---- per-phase cluster lists, triangle streams and arguments ----------
        // Sized for the ceiling, never for "what usually happens": a list that is
        // clipped by a buffer that was too small draws less than the frame contains,
        // which is the one failure mode this whole pass exists to make visible.
        const u64 clusterBytes = static_cast<u64>(kMaxFrameObjects) * m_MeshletCount * 4ull;
        const u64 streamBytes = static_cast<u64>(m_StreamCapacity) * 4ull;

        // The shaders clamp every append to these numbers, so they are the last word on
        // what the GPU may write. Two properties have to hold for the clamp to be the
        // seat belt rather than the plan:
        //   * the stream is whole triangles (3 u32 per triangle), or a clamp could split
        //     one and the draw would read a triangle nobody wrote;
        //   * the lists are at least as large as the dispatch ceiling, so a frame that
        //     fills them is a bug to see, not a frame that silently draws less.
        if ((m_StreamCapacity % 3u) != 0u)
        {
            return WriteDiagnostic("triangle stream capacity is not a whole number of triangles",
                                   nullptr);
        }
        // The upload window, the command allocator, the back buffer and the per-slot
        // fence are addressed by one index. If these two ever disagree, the ring writes
        // into a window the swap chain has not retired - the one failure mode that is
        // invisible at 60 Hz with vsync and immediate at 500 fps without it. Both are
        // compile-time constants, so this is a compile error, not a started run that
        // misbehaves three seconds in (and not an `if` on a constant, which /W4 rejects
        // as C4127 precisely because it can never be anything else).
        static_assert(Rhi::UploadRingBuffer::kFramesInFlight == Rhi::RhiSwapChain::kBufferCount,
                      "the upload ring and the swap chain must agree on the number of frame "
                      "contexts: the window index is the command allocator, back buffer and "
                      "fence slot index");

        if (!m_ClusterList1.Initialize(d3dDevice, clusterBytes, D3D12_RESOURCE_STATE_COMMON,
                                       L"VectorZero Cluster List (phase 1)", true) ||
            !m_ClusterList2.Initialize(d3dDevice, clusterBytes, D3D12_RESOURCE_STATE_COMMON,
                                       L"VectorZero Cluster List (phase 2)", true))
        {
            return WriteDiagnostic("cluster list creation failed", nullptr);
        }

        if (!m_TriangleStream1.Initialize(d3dDevice, streamBytes, D3D12_RESOURCE_STATE_COMMON,
                                          L"VectorZero Triangle Stream (phase 1)", true) ||
            !m_TriangleStream2.Initialize(d3dDevice, streamBytes, D3D12_RESOURCE_STATE_COMMON,
                                          L"VectorZero Triangle Stream (phase 2)", true))
        {
            return WriteDiagnostic("triangle stream creation failed", nullptr);
        }

        if (!m_TriangleArguments1.Initialize(d3dDevice, kArgumentBytes, D3D12_RESOURCE_STATE_COMMON,
                                             L"VectorZero Triangle Arguments (phase 1)", true) ||
            !m_TriangleArguments2.Initialize(d3dDevice, kArgumentBytes, D3D12_RESOURCE_STATE_COMMON,
                                             L"VectorZero Triangle Arguments (phase 2)", true))
        {
            return WriteDiagnostic("triangle argument buffer creation failed", nullptr);
        }

        // The draws read the streams through the bindless heap, like every other
        // buffer the vertex shader pulls from.
        m_TriangleStreamSlot1 = m_Bindless.CreateRawBufferSrv(m_TriangleStream1);
        m_TriangleStreamSlot2 = m_Bindless.CreateRawBufferSrv(m_TriangleStream2);
        if ((m_TriangleStreamSlot1 == Rhi::BindlessHeap::kInvalidSlot) ||
            (m_TriangleStreamSlot2 == Rhi::BindlessHeap::kInvalidSlot))
        {
            return WriteDiagnostic("bindless SRV for the triangle streams failed (heap full)", nullptr);
        }

        VZ::StartupTrace::Write(L"  triangles: stream capacity ");
        WriteDecimal(m_StreamCapacity / 3u);
        VZ::StartupTrace::Write(L" triangles per phase, ");
        WriteDecimal(clusterBytes / 1024ull);
        VZ::StartupTrace::Write(L" KiB of cluster list, ");
        WriteDecimal(clusterBytes / 4ull);
        VZ::StartupTrace::Write(L" cluster slots for a ceiling of ");
        WriteDecimal(static_cast<u32>(kMaxFrameObjects) * m_MeshletCount);
        VZ::StartupTrace::Write(L"\n");

        return true;
    }

    void SceneRenderer::Shutdown() noexcept
    {
        // The batch holds a raw command list pointer; drop it before everything it
        // points at goes away. Nothing can be pending here - a recording always ends
        // with the list still open and the batch flushed.
        m_Barriers.Detach();

        if (m_StatsBuffer != nullptr)
        {
            m_StatsBuffer->Release();
            m_StatsBuffer = nullptr;
        }
        if (m_HiZReadback != nullptr)
        {
            m_HiZReadback->Release();
            m_HiZReadback = nullptr;
        }
        if (m_CommandSignature != nullptr)
        {
            m_CommandSignature->Release();
            m_CommandSignature = nullptr;
        }
        m_TriangleArguments1.Shutdown();
        m_TriangleArguments2.Shutdown();
        m_TriangleStream1.Shutdown();
        m_TriangleStream2.Shutdown();
        m_ClusterList1.Shutdown();
        m_ClusterList2.Shutdown();
        m_MeshletTable.Shutdown();
        m_MeshIndices.Shutdown();
        m_MeshletAsset.Shutdown();

        m_ArgumentsPhase1.Shutdown();
        m_ArgumentsPhase2.Shutdown();
        m_Counter.Shutdown();
        m_Candidates.Shutdown();
        m_VisiblePhase2.Shutdown();
        m_VisiblePhase1.Shutdown();
        m_CubeVertices.Shutdown();

        if (m_Bindless.IsValid()) m_HiZ.ReleaseDescriptors(m_Bindless);
        m_HiZ.Shutdown();
        m_TriangleCull.Shutdown();
        m_TrianglePipelineState.Shutdown();
        m_CullPipeline.Shutdown();
        m_PipelineState.Shutdown();
        m_RootSignature.Shutdown();
        m_UploadRing.Shutdown();

        if (m_Bindless.IsValid())
        {
            for (u32 slotIndex = 0; slotIndex < Rhi::UploadRingBuffer::kFramesInFlight; ++slotIndex)
            {
                m_Bindless.Release(m_ObjectSlots[slotIndex]);
            }
            m_Bindless.Release(m_CounterUavSlot);
            m_Bindless.Release(m_VisibleSlot);
            m_Bindless.Release(m_VisiblePhase2Slot);
            m_Bindless.Release(m_VertexSlot);
            m_Bindless.Release(m_TriangleStreamSlot1);
            m_Bindless.Release(m_TriangleStreamSlot2);
        }
        m_TriangleStreamSlot1 = Rhi::BindlessHeap::kInvalidSlot;
        m_TriangleStreamSlot2 = Rhi::BindlessHeap::kInvalidSlot;
        m_MeshletCount = 0;
        m_MeshTriangleCount = 0;
        m_MaxTrianglesPerCluster = 0;
        m_StreamCapacity = 0;
        m_Cluster1State = D3D12_RESOURCE_STATE_COMMON;
        m_Cluster2State = D3D12_RESOURCE_STATE_COMMON;
        m_Stream1State = D3D12_RESOURCE_STATE_COMMON;
        m_Stream2State = D3D12_RESOURCE_STATE_COMMON;
        m_TriangleArguments1State = D3D12_RESOURCE_STATE_COMMON;
        m_TriangleArguments2State = D3D12_RESOURCE_STATE_COMMON;
        // Back to the default, not to "off": Initialize() begins with Shutdown(),
        // and a reset that turned the pass off would leave every run drawing the
        // fallback path while the telemetry said it was culling.
        m_TriangleCullingEnabled = true;
        m_ClustersTested = 0;
        m_ClustersConeCulled = 0;
        m_TrianglesConeCulled = 0;
        m_TrianglesTested = 0;
        m_TrianglesBackface = 0;
        m_TrianglesFrustum = 0;
        m_TrianglesSubpixel = 0;
        m_TrianglesEmitted = 0;
        m_TrianglesDrawn = 0;
        m_TriangleCullingActive = false;
        m_CounterUavSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_CounterClearView = Rhi::BindlessHeap::kInvalidClearView;
        m_IndirectReady = false;
        m_HasCullResults = false;
        m_OcclusionEnabled = true;
        m_CullFrozen = false;
        m_TerrainCullValid = false;
        m_FrozenRecorded = false;
        m_FrozenObjectCount = 0;
        m_CullHistoryDirty = false;
        m_FrustumCount = 0;
        m_OccludedCount = 0;
        m_RescuedCount = 0;
        m_DepthResource = nullptr;
        m_DepthState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        m_Visible1State = D3D12_RESOURCE_STATE_COMMON;
        m_Visible2State = D3D12_RESOURCE_STATE_COMMON;
        m_CandidatesState = D3D12_RESOURCE_STATE_COMMON;
        m_CounterState = D3D12_RESOURCE_STATE_COMMON;
        m_Arguments1State = D3D12_RESOURCE_STATE_COMMON;
        m_Arguments2State = D3D12_RESOURCE_STATE_COMMON;
        m_HiZState = D3D12_RESOURCE_STATE_COMMON;
        for (u32 index = 0; index < 16u; ++index) m_PrevViewProjection[index] = 0.0f;
        m_PrevCullEye = Vec3d::Zero();
        m_SwapChain = nullptr;
        for (u32 slotIndex = 0; slotIndex < Rhi::UploadRingBuffer::kFramesInFlight; ++slotIndex)
        {
            m_ObjectSlots[slotIndex] = Rhi::BindlessHeap::kInvalidSlot;
        }
        m_VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_VisiblePhase2Slot = Rhi::BindlessHeap::kInvalidSlot;
        m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;

        m_Bindless.Shutdown();
        m_Shaders.Shutdown();

        m_StatsAvailable = false;
        m_StatsRequested = false;
        m_VisibleCount = 0;
        m_LastStage = InitStage::Count;
        m_Diagnostic[0] = '\0';
        m_Device = nullptr;
    }

    // Failure path for the indirect-resource creation: the D3D12 debug layer
    // usually knows exactly what was refused, and "creation failed" never explained
    // anything.
    bool SceneRenderer::FailIndirect(Rhi::RhiDevice& device, const char* message) noexcept
    {
#if defined(_MSC_VER) && defined(_DEBUG)
        DumpDebugLayerMessages(device.Device());
#else
        (void)device;
#endif
        return WriteDiagnostic(message, nullptr);
    }

    bool SceneRenderer::ClearCounter(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || !m_Counter.IsValid() ||
            (m_CounterUavSlot == Rhi::BindlessHeap::kInvalidSlot) ||
            (m_CounterClearView == Rhi::BindlessHeap::kInvalidClearView))
        {
            return WriteDiagnostic("cull counter cannot be cleared", nullptr);
        }

        // The clear takes the view's GPU handle out of the shader-visible heap, so
        // the heap has to be bound on this command list first.
        m_Bindless.Bind(commandList);

        // ClearUnorderedAccessViewUint repeats its four values across the whole
        // buffer, so four zeros clear all sixteen counters - append indices,
        // statistics and the reserved slots - in one call.
        //
        // Two handles, two heaps, and they are not interchangeable: the GPU handle
        // identifies a view inside the bound shader-visible heap, the CPU handle has to
        // come from a non-shader-visible heap because the runtime reads it on the CPU.
        // Passing the shader-visible heap's CPU handle - which is what this used to do -
        // is the debug layer's EXECUTION ERROR #646 INVALID_DESCRIPTOR_HANDLE.
        const UINT zeroes[4] = { 0u, 0u, 0u, 0u };
        commandList->ClearUnorderedAccessViewUint(m_Bindless.GpuHandleFor(m_CounterUavSlot),
                                                  m_Bindless.ClearCpuHandle(m_CounterClearView),
                                                  m_Counter.Resource(),
                                                  zeroes, 0, nullptr);

        // A clear is a UAV *write*, and D3D12 tracks no UAV hazards for you: without a
        // barrier the culling dispatch that follows is free to read the counters while
        // the clear is still replacing them. A driver that executes the clear as a
        // deferred operation - which is what a real GPU does and WARP does not - then
        // hands the pass the *previous* frame's append cursors, every list it writes
        // starts at a non-zero offset, and the draw arguments built from those counters
        // describe entries nobody wrote. On hardware that is 0x887A0006; the bounds
        // checks in the shaders are the seat belt, this is the brake.
        m_Barriers.Uav(nullptr);
        FlushBarriers();
        return true;
    }

    void SceneRenderer::TransitionTo(ID3D12GraphicsCommandList* commandList,
                                     ID3D12Resource* resource,
                                     D3D12_RESOURCE_STATES& current,
                                     D3D12_RESOURCE_STATES next) noexcept
    {
        if ((commandList == nullptr) || (resource == nullptr) || (current == next)) return;

        // Batched: the transition joins whatever else is pending for this list and
        // goes out with the next FlushBarriers(). The tracked state moves here, so a
        // second transition of the same resource inside the same burst starts from the
        // right state - and a transition to the state it is already in records nothing
        // at all, which is why a steady-state frame submits far fewer barriers than it
        // has call sites.
        if (m_Barriers.Target() == commandList)
        {
            m_Barriers.Transition(resource, current, next);
            return;
        }

        // No batch open for this list: record it the old way rather than lose it.
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.Transition.pResource = resource;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = current;
        barrier.Transition.StateAfter = next;

        commandList->ResourceBarrier(1, &barrier);
        current = next;
    }

    void SceneRenderer::RecordTriangleDraw(ID3D12GraphicsCommandList* commandList,
                                           ID3D12Resource* arguments,
                                           u32 triangleSlot,
                                           u32 objectSlot,
                                           D3D12_GPU_VIRTUAL_ADDRESS frameConstants) noexcept
    {
        m_Bindless.Bind(commandList);        // SetDescriptorHeaps
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());
        commandList->SetPipelineState(m_TrianglePipelineState.Get());

        if (UsingDescriptorTable())
        {
            commandList->SetGraphicsRootDescriptorTable(kDescriptorTableRootParameter, m_Bindless.TableStart());
        }

        commandList->SetGraphicsRootConstantBufferView(1, frameConstants);

        // Same root constants as RecordDraw, except the index list: there is none.
        // The vertex shader reads the compact stream the compute pass wrote and
        // turns each entry into (instance, mesh vertex) itself, so the draw needs
        // no index buffer bound at all - VertexCountPerInstance is 3 * triangles.
        DrawConstants draw{};
        draw.VertexSlot = m_VertexSlot;
        draw.VisibleSlot = m_VisibleSlot;
        draw.ObjectSlot = objectSlot;
        draw.VertexCount = kVertexCount;
        draw.TriangleSlot = triangleSlot;
        draw.VertexShift = Geometry::kVertexShift;
        draw.MeshletSlot = Rhi::BindlessHeap::kInvalidSlot;
        draw.ObjectCount = FrameObjectCount();
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);

        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        commandList->ExecuteIndirect(m_CommandSignature,
                                     1,                              // one draw command
                                     arguments,
                                     0,                              // argument offset
                                     nullptr,                        // count buffer
                                     0);                             // count offset
    }

    bool SceneRenderer::RecordTriangleCull(ID3D12GraphicsCommandList* commandList,
                                           ID3D12Resource* visibleList,
                                           ID3D12Resource* clusterList,
                                           D3D12_RESOURCE_STATES& clusterState,
                                           ID3D12Resource* stream,
                                           D3D12_RESOURCE_STATES& streamState,
                                           ID3D12Resource* arguments,
                                           D3D12_RESOURCE_STATES& argumentsState,
                                           D3D12_GPU_VIRTUAL_ADDRESS frameConstants,
                                           D3D12_GPU_VIRTUAL_ADDRESS objects,
                                           u32 phaseNumber,
                                           u32 phaseCounterIndex) noexcept
    {
        if ((commandList == nullptr) || (visibleList == nullptr) || (clusterList == nullptr) ||
            (stream == nullptr) || (arguments == nullptr))
        {
            return WriteDiagnostic("triangle cull: a resource is missing", nullptr);
        }
        if (!m_TriangleCull.IsValid())
        {
            return WriteDiagnostic("triangle cull: ", m_TriangleCull.LastErrorText());
        }

        // The instance list was written by the cull pass; the rest of the pass owns
        // its outputs for the whole dispatch chain.
        TransitionTo(commandList, clusterList, clusterState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, stream, streamState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, arguments, argumentsState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        TriangleCullPipeline::Constants constants{};
        constants.VisibleCapacity = kMaxFrameObjects;
        constants.ClusterCapacity = kMaxFrameObjects * m_MeshletCount;
        constants.MaxTrianglesPerCluster = m_MaxTrianglesPerCluster;
        constants.StreamCapacity = m_StreamCapacity;
        constants.MeshletCount = m_MeshletCount;
        constants.PhaseCountIndex = phaseCounterIndex;
        constants.VertexShift = Geometry::kVertexShift;
        constants.VertexStride = kVertexStride;
        constants.ClusterAppendIndex = static_cast<u32>(phaseNumber == 1u ? CullCounter::ClusterAppend1
                                                                         : CullCounter::ClusterAppend2);
        constants.StreamAppendIndex = static_cast<u32>(phaseNumber == 1u ? CullCounter::StreamAppend1
                                                                        : CullCounter::StreamAppend2);
        // What the two kernels validate their own lists against. A stale entry then
        // costs a triangle instead of an out-of-range load, which on hardware is the
        // difference between a missing triangle and 0x887A0006.
        constants.ObjectCount = FrameObjectCount();
        constants.MeshTriangleCount = m_MeshTriangleCount;

        TriangleCullPipeline::Resources resources{};
        resources.FrameConstants = frameConstants;
        resources.Objects = objects;
        resources.Visible = visibleList->GetGPUVirtualAddress();
        resources.Indices = m_MeshIndices.GpuAddress();
        resources.Vertices = m_CubeVertices.GpuAddress();
        resources.Meshlets = m_MeshletTable.GpuAddress();
        resources.ClusterList = clusterList->GetGPUVirtualAddress();
        resources.Stream = stream->GetGPUVirtualAddress();
        resources.Counters = m_Counter.GpuAddress();
        resources.Arguments = arguments->GetGPUVirtualAddress();

        // D3D12 does not track UAV hazards for you: two dispatches on the same
        // command list that communicate through a UAV *must* be separated by a
        // barrier, or the second one reads whatever happened to be in flight. A
        // global barrier (pResource = nullptr) is the cheap, correct form here -
        // every dispatch in the chain touches the same three buffers.
        //
        // The hazard joins the batch rather than going out on its own: the three
        // transitions above and the hazard that opens the chain are one call, and each
        // of the two between-dispatch hazards is its own call because there is
        // nothing else to put in it.
        const auto uavBarrier = [this]() noexcept
        {
            m_Barriers.Uav(nullptr);
            FlushBarriers();
        };

        m_TriangleCull.Bind(commandList, constants, resources);

        // The transitions are what the first dispatch depends on, so they go out now,
        // together with the hazard that makes the previous frame's UAV writes visible.
        uavBarrier();
        m_TriangleCull.DispatchCone(commandList, kMaxFrameObjects * m_MeshletCount);
        uavBarrier();       // the cluster list the next dispatch enumerates

        // The triangle dispatch cannot be sized from the CPU: how many clusters
        // survived is a GPU-side number. So the cone pass and the triangle pass use
        // the same ceiling and each thread reads the survive list it was given -
        // level 2 reads the cluster list the cone pass just built, and the cursor
        // tells it how much of it is real.
        const u32 ceiling = kMaxFrameObjects * m_MeshletCount;
        m_TriangleCull.DispatchTriangles(commandList, ceiling * m_MaxTrianglesPerCluster);
        uavBarrier();       // the stream length the argument builder reads

        m_TriangleCull.DispatchArguments(commandList);

        // One barrier closes the chain: the draws are recorded right after this, and
        // nothing between here and them reads the stream on the CPU. It is left in the
        // batch on purpose - the caller records the stream/arguments transitions
        // immediately afterwards and both go out in the same call.
        m_Barriers.Uav(nullptr);

        return true;
    }

    void SceneRenderer::RecordDraw(ID3D12GraphicsCommandList* commandList,
                                   ID3D12Resource* arguments,
                                   u32 visibleSlot,
                                   u32 objectSlot,
                                   D3D12_GPU_VIRTUAL_ADDRESS frameConstants) noexcept
    {
        m_Bindless.Bind(commandList);        // SetDescriptorHeaps
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());
        commandList->SetPipelineState(m_PipelineState.Get());

        if (UsingDescriptorTable())
        {
            commandList->SetGraphicsRootDescriptorTable(kDescriptorTableRootParameter, m_Bindless.TableStart());
        }

        commandList->SetGraphicsRootConstantBufferView(1, frameConstants);

        DrawConstants draw{};
        draw.VertexSlot = m_VertexSlot;
        draw.VisibleSlot = visibleSlot;
        draw.ObjectSlot = objectSlot;
        draw.VertexCount = kVertexCount;
        draw.ObjectCount = FrameObjectCount();
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);

        // Vertex pulling: the input assembler only needs a topology.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        commandList->ExecuteIndirect(m_CommandSignature,
                                     1,                              // one draw command
                                     arguments,
                                     0,                              // argument offset
                                     nullptr,                        // count buffer
                                     0);                             // count offset
    }

    // The ring's wait, in the one form it can have from inside the renderer: ask the
    // swap chain (which owns the fence) to block until that value is retired.
    bool SceneRenderer::WaitForUploadWindow(void* context, u64 fenceValue) noexcept
    {
        auto* swapChain = static_cast<Rhi::RhiSwapChain*>(context);
        return (swapChain != nullptr) && swapChain->WaitForFenceValue(fenceValue);
    }

    bool SceneRenderer::RecordFrame(ID3D12GraphicsCommandList* commandList,
                                    const RenderCamera& camera,
                                    f32 aspect,
                                    u64 completedFenceValue) noexcept
    {
        if ((commandList == nullptr) || !IsValid() || (m_SwapChain == nullptr)) return false;

        // Every transition this recording makes goes through one batch, which is
        // re-aimed at this list and has its accounting cleared. Flushed (by destructor
        // or explicitly) long before the list is closed, so a missed FlushBarriers()
        // cannot lose a barrier - though every dispatch, draw and copy has one in
        // front of it, because that is where the ordering must be preserved.
        m_Barriers.Reset(commandList);

        // ---- the upload window, proven free before a byte goes into it ---------
        //
        // The window index is the frame context the swap chain is recording into
        // (CurrentFrameIndex()), i.e. the same index that selects the command
        // allocator, the back buffer and the fence value the GPU will signal for this
        // frame - not a counter of the ring's own, which can drift from the swap chain
        // and then hand out a window whose frame is still queued.
        //
        // Then it waits on that window's own fence. Without vsync at ~500 fps the CPU
        // arrives here two or three frames ahead of the GPU, and this wait is the only
        // thing between the GPU and numbers written by a later frame. If the fence does
        // not retire - wedged GPU, removed device - the frame is refused instead of
        // recorded, because recording it is what turns a slow frame into 0x887A0006.
        const u32 frameSlot = m_SwapChain->CurrentFrameIndex();
        if (!m_UploadRing.BeginFrame(frameSlot, completedFenceValue,
                                     &SceneRenderer::WaitForUploadWindow, m_SwapChain))
        {
            char text[192] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring: window ");
            out = AppendNumber(out, end, frameSlot);
            out = AppendText(out, end, " is still in flight (fence ");
            out = AppendNumber(out, end, m_UploadRing.ActiveWindowFenceValue());
            out = AppendText(out, end, " has not retired)");
            return WriteDiagnostic(text, nullptr);
        }

        // ---- per-frame constants ---------------------------------------------
        const Rhi::UploadRingBuffer::Allocation constants =
            m_UploadRing.Allocate(sizeof(FrameConstants), Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!constants.IsValid())
        {
            char text[160] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring window is too small (frame constants): window ");
            out = AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
            out = AppendText(out, end, " bytes, this frame already used ");
            (void)AppendNumber(out, end, m_UploadRing.FrameUsedBytes());
            return WriteDiagnostic(text, nullptr);
        }

        const Mat4 viewProjection = camera.ViewProjection(aspect);
        FrameConstants* frame = static_cast<FrameConstants*>(constants.Cpu);
        for (u32 index = 0; index < 16u; ++index) frame->ViewProjection[index] = viewProjection.m[index];

        // The six flat face colours, in the order FaceIndexOf() in the shaders names
        // them (+X, -X, +Y, -Y, +Z, -Z). Written every frame because the constant
        // block is ring-allocated, and cheap: 96 bytes.
        for (u32 face = 0; face < Geometry::kUnitCubeFaceCount; ++face)
        {
            frame->FaceColor[face][0] = Geometry::kCubeFaceColor[face][0];
            frame->FaceColor[face][1] = Geometry::kCubeFaceColor[face][1];
            frame->FaceColor[face][2] = Geometry::kCubeFaceColor[face][2];
            frame->FaceColor[face][3] = 1.0f;
        }

        // The culling pass needs both matrices: the one the pyramid was rasterised
        // with (previous frame) and this frame's. They travel in a root CBV because
        // two 4x4 matrices plus the six frustum planes do not fit the 64-DWORD
        // root-constant budget.
        const Rhi::UploadRingBuffer::Allocation cullAllocation =
            m_UploadRing.Allocate(sizeof(CullFrameConstants), Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!cullAllocation.IsValid())
        {
            char text[160] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring window is too small (cull constants): window ");
            out = AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
            out = AppendText(out, end, " bytes, this frame already used ");
            (void)AppendNumber(out, end, m_UploadRing.FrameUsedBytes());
            return WriteDiagnostic(text, nullptr);
        }

        CullFrameConstants* cullFrame = static_cast<CullFrameConstants*>(cullAllocation.Cpu);

        // The two-phase history belongs to the *cull* camera, and it is only honest
        // while the pyramid, the "previous" matrix and the eye that built them still
        // describe one frame: a freeze that just ended leaves all three behind, and
        // a teleport throws them further out than any delta can describe - so in
        // both cases the first live frame runs without the occlusion test and
        // rebuilds all three.
        //
        // The delta is what makes the honest case work at all. Object centres reach
        // the GPU relative to *this* frame's eye - camera-relative rendering
        // rebases them every frame - while phase 1 reprojects them with the
        // previous matrix. eyeNow - m_PrevCullEye, subtracted in double and
        // narrowed to f32 once, is the correction the shader adds back before the
        // previous matrix sees a centre: without it, any translation between the
        // frames slides the reprojection sideways and the pyramid rejects objects
        // that are on screen, which is exactly how fast flight made cubes vanish.
        // Both members are stored together under one gate at the end of the frame,
        // so the delta always spans exactly the frame the pyramid was built in.
        const Vec3d& eyeNow = camera.WorldPosition();
        const f64 eyeDeltaX = eyeNow.x - m_PrevCullEye.x;
        const f64 eyeDeltaY = eyeNow.y - m_PrevCullEye.y;
        const f64 eyeDeltaZ = eyeNow.z - m_PrevCullEye.z;

        // A jump larger than 50 m in one frame is a teleport, not flight: the
        // pyramid is a picture of somewhere else entirely, and no delta repairs
        // that. One frame frustum-only, then a fresh pyramid - the same recovery
        // an unfreeze gets. Measured only while not frozen: a freeze keeps its
        // history by definition, and the render camera flying fifty metres past
        // the anchor during a freeze must not invalidate the very decision the
        // freeze exists to keep.
        constexpr f64 kCullJumpMetres = 50.0;
        const f64 eyeDeltaLengthSq = (eyeDeltaX * eyeDeltaX) + (eyeDeltaY * eyeDeltaY) +
                                     (eyeDeltaZ * eyeDeltaZ);
        const bool cameraJumped = !m_CullFrozen &&
                                  (eyeDeltaLengthSq > (kCullJumpMetres * kCullJumpMetres));
        const bool historyValid = m_HasCullResults && !m_CullHistoryDirty && !cameraJumped;
        bool frozen = m_CullFrozen && historyValid;

        // A NaN anywhere in the matrix turns every "inside the frustum" test false
        // and the frame goes black while everything else keeps running: the failure
        // looks like a rendering bug and is actually a camera bug. Refuse the frame
        // and say which of the two went non-finite.
        for (u32 index = 0; index < 16u; ++index)
        {
            if (!Math::IsFinite(viewProjection.m[index]))
            {
                return WriteDiagnostic("camera produced a non-finite view-projection matrix", nullptr);
            }
        }

        // ---- the objects this frame draws -------------------------------------
        //
        // Always the live world records, relative to the *render* camera: 04_World
        // already subtracted the camera in double, so the copy is a memcpy. A debug
        // freeze must not swap this array out - handing the draw the frozen,
        // camera-relative one is what glued the world to the screen and made a frozen
        // frame look like a stopped camera. The cull camera gets its own copy below.
        const GpuObject* objectSource = m_FrameObjects;
        const u32 frameObjectCount = (m_FrameObjects != nullptr) ? m_FrameObjectCount : GpuScene::kObjectCount;

        if (objectSource == nullptr)
        {
            return WriteDiagnostic("scene rejected the object buffer", nullptr);
        }

        // A frame with no streamed world (the default: the ground needs no entities) has
        // no records to copy - but the cull chain is bound *somewhere*, so the window is
        // one zeroed record: the smallest descriptor D3D12 accepts, and one no dispatch
        // reads, because every pass sees GpuObjectCount = 0 and loops zero times.
        const u32 uploadedObjectCount = (frameObjectCount != 0u) ? frameObjectCount : 1u;
        const u64 frameObjectBytes = static_cast<u64>(uploadedObjectCount) * static_cast<u64>(sizeof(GpuObject));
        const Rhi::UploadRingBuffer::Allocation objects =
            m_UploadRing.Allocate(frameObjectBytes, Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!objects.IsValid())
        {
            char text[192] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring window cannot hold the object array: needs ");
            out = AppendNumber(out, end, FrameObjectBufferBytes());
            out = AppendText(out, end, " more than the ");
            out = AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
            return WriteDiagnostic(out, nullptr);
        }

        if (frameObjectCount != 0u)
        {
            std::memcpy(objects.Cpu, objectSource, static_cast<usize>(frameObjectBytes));
        }
        else
        {
            std::memset(objects.Cpu, 0, static_cast<usize>(sizeof(GpuObject)));
        }

        // Re-point *this frame's* descriptor at this frame's segment. The slice is the
        // slot's: the frame that used it last has retired (BeginFrame waited for its
        // fence before the ring handed the window over), so nothing is still reading
        // the descriptor being written - which is the whole reason there are three of
        // them. frameSlot comes from the swap chain's back-buffer index; the modulo is
        // the array bound rather than a belief about that index.
        const u32 objectSlot = m_ObjectSlots[frameSlot % Rhi::UploadRingBuffer::kFramesInFlight];
        m_Bindless.UpdateRawBufferSrv(objectSlot, m_UploadRing.Resource(), objects.Offset, objects.Size);

        // ---- the culling camera ------------------------------------------------
        //
        // Everything above is the *render* camera: the picture follows it, always. The
        // culling passes get a second camera, which is invisible as long as nothing is
        // frozen - but a freeze stops it dead: from the frame 'F' was pressed the
        // dispatches below are not recorded at all, so the visible lists, the draw
        // arguments and the pyramid stay exactly as that frame left them, while the
        // camera this frame is drawn with keeps flying. Each index in those frozen
        // lists still names the same object, because the streaming world is pinned to
        // CullAnchor() for the duration (see wWinMain).
        if (frozen && !m_FrozenRecorded)
        {
            m_FrozenObjectCount = frameObjectCount;
            m_FrozenRecorded = true;
            VZ::StartupTrace::Write(L"cull: frozen - the culling camera stops here, the render camera does not\n");
        }
        else if (!frozen && m_FrozenRecorded)
        {
            m_FrozenRecorded = false;
            m_FrozenObjectCount = 0;
        }

        if (frozen && (frameObjectCount < m_FrozenObjectCount))
        {
            // The frozen list reaches past the end of the live array: the streaming
            // world was not pinned to the anchor, so those indices no longer name the
            // same objects. Losing the freeze for a frame is the only honest recovery.
            VZ::StartupTrace::Write(L"cull: the frozen list no longer fits the live array - unfreezing\n");
            m_CullFrozen = false;
            m_FrozenRecorded = false;
            m_FrozenObjectCount = 0;
            frozen = false;
        }

        // ---- cull constants ----------------------------------------------------
        // The "previous" matrix only means something when the pyramid describes the
        // same view, which is exactly what a freeze keeps true and an unfreeze breaks.
        const f32* const previousProjection = historyValid ? m_PrevViewProjection : viewProjection.m;
        for (u32 index = 0; index < 16u; ++index)
        {
            cullFrame->PrevViewProjection[index] = previousProjection[index];
            cullFrame->ViewProjection[index] = viewProjection.m[index];
        }
        cullFrame->HiZWidth = static_cast<f32>(m_HiZ.BaseWidth());
        cullFrame->HiZHeight = static_cast<f32>(m_HiZ.BaseHeight());
        cullFrame->HiZMipCount = static_cast<f32>(m_HiZ.MipCount());
        cullFrame->Reserved = 0.0f;

        // ---- triangle cull constants -------------------------------------------
        // The triangle pass tests with the *render* camera's matrix, because that is
        // the matrix the draw uses: what it rejects must be what the picture would
        // not have shown. (The instance lists come from the cull camera; the geometry
        // inside them is judged by the eye that is drawing the frame.)
        const Rhi::UploadRingBuffer::Allocation triangleFrameAllocation =
            m_UploadRing.Allocate(sizeof(TriangleCullPipeline::FrameConstants),
                                  Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!triangleFrameAllocation.IsValid())
        {
            return WriteDiagnostic("upload ring window is too small (triangle cull constants)", nullptr);
        }

        TriangleCullPipeline::FrameConstants* triangleFrame =
            static_cast<TriangleCullPipeline::FrameConstants*>(triangleFrameAllocation.Cpu);
        for (u32 index = 0; index < 16u; ++index)
        {
            triangleFrame->ViewProjection[index] = viewProjection.m[index];
        }
        const f32 screenWidth = static_cast<f32>(m_SwapChain->Width() > 0u ? m_SwapChain->Width() : 1u);
        const f32 screenHeight = static_cast<f32>(m_SwapChain->Height() > 0u ? m_SwapChain->Height() : 1u);
        triangleFrame->Screen[0] = screenWidth;
        triangleFrame->Screen[1] = screenHeight;
        triangleFrame->Screen[2] = 1.0f / screenWidth;
        triangleFrame->Screen[3] = 1.0f / screenHeight;

        // ---- the depth buffer and the pyramid ---------------------------------
        ID3D12Resource* const depth = m_SwapChain->DepthBuffer();
        if (depth == nullptr) return WriteDiagnostic("the swap chain has no depth buffer", nullptr);

        if (depth != m_DepthResource)
        {
            // A resize reallocated it: a fresh depth buffer starts in DEPTH_WRITE,
            // and the pyramid's SRV has to point at the new resource.
            m_DepthResource = depth;
            m_DepthState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        }

        const D3D12_RESOURCE_DESC depthDesc = depth->GetDesc();
        if (!m_HiZ.PrepareDepthSource(depth, static_cast<u32>(depthDesc.Width),
                                      static_cast<u32>(depthDesc.Height), m_Bindless))
        {
            return WriteDiagnostic("Hi-Z depth source: ", m_HiZ.LastErrorText());
        }

        // One line, once: the numbers a bindless bug shows up in. Two passes sharing
        // a slot is invisible in a shader and unmissable here.
        if (!m_SlotsReported)
        {
            m_SlotsReported = true;
            VZ::StartupTrace::Write(L"  bindless slots: vertex ");
            wchar_t numbers[96] = {};
            VZ::u32 length = 0;
            auto appendSlot = [&](u32 value)
            {
                if (length != 0u) numbers[length++] = L',';
                wchar_t digits[12] = {};
                VZ::u32 count = 0;
                do { digits[count++] = static_cast<wchar_t>(L'0' + (value % 10u)); value /= 10u; }
                while ((value != 0u) && (count < 12u));
                while ((count > 0u) && (length < 95u)) numbers[length++] = digits[--count];
            };
            appendSlot(m_VertexSlot);
            appendSlot(m_ObjectSlots[0]);
            appendSlot(m_ObjectSlots[1]);
            appendSlot(m_ObjectSlots[2]);
            appendSlot(m_VisibleSlot);
            appendSlot(m_VisiblePhase2Slot);
            appendSlot(m_CounterUavSlot);
            appendSlot(m_HiZ.DepthSrvSlot());
            appendSlot(m_HiZ.SrvSlot());
            numbers[length] = L'\0';
            VZ::StartupTrace::Write(numbers);
            VZ::StartupTrace::Write(L" (vertex, objects frame 0/1/2, phase1 list, phase2 list, "
                                    L"counter, depth SRV, pyramid SRV)\n");
        }

        // ---- every buffer back to UAV ----------------------------------------
        //
        // One line per buffer, all through TransitionTo(): the first frame goes
        // COMMON -> UNORDERED_ACCESS, every later frame goes from whatever the last
        // frame left behind, and a state that already matches costs nothing. That is
        // what keeps the resize path, the very first frame and a mid-run toggle of
        // the occlusion key on one code path.
        TransitionTo(commandList, m_VisiblePhase1.Resource(), m_Visible1State,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, m_VisiblePhase2.Resource(), m_Visible2State,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, m_Candidates.Resource(), m_CandidatesState,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, m_Counter.Resource(), m_CounterState,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, m_ArgumentsPhase1.Resource(), m_Arguments1State,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        TransitionTo(commandList, m_ArgumentsPhase2.Resource(), m_Arguments2State,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // Six transitions in one call, and the clear below is the first thing that
        // depends on them.
        FlushBarriers();

        // Occlusion needs a pyramid that describes a real frame; the first frame
        // builds one and gets to use it from the second frame on.
        const bool occlusionActive = m_OcclusionEnabled && historyValid;

        // ---- the terrain MVP --------------------------------------------------
        //
        // Drawn FIRST, before the cull dispatches and before the pyramid is rebuilt
        // from this frame's depth - the order the occlusion work exists for. The
        // ground writes depth at the head of the frame, so BuildHiZ below folds it
        // into the pyramid the next frame's phase 1 reads: the terrain becomes an
        // occluder, which is what lets a distant ring rectangle be skipped when a
        // near ridge already covers it. The same depth also meets the cube draws
        // with LESS_EQUAL, exactly as it did when the pass ran last.
        //
        // No barrier: BeginFrame cleared the render target and left the depth buffer
        // in DEPTH_WRITE, and this pass writes only those two - the states every
        // later draw in this list finds them in.
        if (m_Terrain.Enabled())
        {
            const Rhi::UploadRingBuffer::Allocation terrainConstants =
                m_UploadRing.Allocate(sizeof(TerrainPass::FrameConstants),
                                      Rhi::UploadRingBuffer::kDefaultAlignment);
            if (!terrainConstants.IsValid())
            {
                char text[160] = {};
                char* end = text + sizeof(text) - 1;
                char* out = AppendText(text, end, "upload ring window is too small (terrain constants): ");
                out = AppendNumber(out, end, sizeof(TerrainPass::FrameConstants));
                out = AppendText(out, end, " bytes, window has ");
                (void)AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
                return WriteDiagnostic(text, nullptr);
            }

            // The camera position goes in as f32 metres - the shader subtracts it from
            // each rectangle's absolute grid coordinates. The field is 4 km across, so
            // that is still exact to better than a millimetre at the far corner (2^22 m is
            // where f32 stops resolving one); the cubes keep their double-precision
            // subtraction on the CPU because they are streamed at ten kilometres.
            const Vec3d& eye = camera.WorldPosition();
            const f32 cameraPosition[3] = { static_cast<f32>(eye.x), static_cast<f32>(eye.y),
                                            static_cast<f32>(eye.z) };

            // ---- the previous frame's pyramid, for the outer rings -------------
            //
            // The slot this frame's index names was written three frames ago (the
            // swap chain's fence proves its copy retired), paired with the matrix and
            // eye that frame built its pyramid with. Both halves are needed: the
            // matrix because the footprint has to land where that depth was
            // rasterised, the eye because the slack grows with how far the camera has
            // moved since. A slot never written - the first frames of a run, or a
            // pyramid that has never been built - simply means the test does not run.
            bool hiZMapped = false;
            if (occlusionActive && (m_HiZReadback != nullptr) && m_HiZSlotValid[frameSlot])
            {
                const D3D12_RANGE readRange{ 0, kHiZReadbackBytes };
                void* mapped = nullptr;
                if (SUCCEEDED(m_HiZReadback->Map(0, &readRange, &mapped)) && (mapped != nullptr))
                {
                    const usize slotOffset = static_cast<usize>(frameSlot) * kHiZReadbackSlotBytes;
                    const f32* slotData = reinterpret_cast<const f32*>(
                        static_cast<const u8*>(mapped) + slotOffset);
                    m_Terrain.SetHiZCull(slotData,
                                         kHiZReadbackWidth, kHiZReadbackHeight,
                                         static_cast<u32>(kHiZReadbackRowPitch / sizeof(f32)),
                                         m_HiZ.BaseWidth(), m_HiZ.BaseHeight(),
                                         m_HiZSlotViewProjection[frameSlot],
                                         m_HiZSlotEye[frameSlot],
                                         cameraPosition);
                    hiZMapped = true;
                }
            }
            if (!hiZMapped) m_Terrain.ClearHiZCull();

            // The rings are built here, once per frame, before the draws are recorded:
            // snap the camera to 2 * the base level's cell (1 m on the ground), append the
            // block and the eight rings at level (ring + base), clip each rectangle to the
            // field. It reads only the camera, which is why it cannot disagree with the
            // picture it is about to make.
            m_Terrain.UpdateLods(cameraPosition);

            // ---- the terrain's cull camera ------------------------------------
            //
            // The ground culls against the same camera the objects do: the render
            // camera, every frame, unless 'F' has stopped the cull camera - and then it
            // is the *frozen* camera, the one whose planes were captured when the freeze
            // began. That is what makes the debug view mean something: flying around a
            // frozen decision in wireframe ('G') shows the ground sector that was kept
            // and the one that was thrown away, exactly as it shows the objects.
            //
            // Captured rather than recomputed: a freeze keeps one set of planes for as
            // long as it lasts, so the ground cannot creep back in as the render camera
            // turns. On the frame the key is pressed the picture has not moved yet, so
            // the planes taken *there* are the frame's own - which is why m_CullFrozen
            // is what is tested here and not the local `frozen` above: a freeze whose
            // history is still invalid still starts its camera on this frame.
            if (!m_CullFrozen || !m_TerrainCullValid)
            {
                RenderCamera::ExtractFrustumPlanes(viewProjection, m_TerrainCullPlanes);
                m_TerrainCullEye = camera.WorldPosition();
                m_TerrainCullValid = true;
            }
            const f32 cullEye[3] = { static_cast<f32>(m_TerrainCullEye.x),
                                     static_cast<f32>(m_TerrainCullEye.y),
                                     static_cast<f32>(m_TerrainCullEye.z) };
            m_Terrain.SetCullFrustum(cullEye, m_TerrainCullPlanes);

            TerrainPass::WriteFrameConstants(terrainConstants.Cpu, viewProjection.m, cameraPosition);

            const bool terrainRecorded = m_Terrain.Record(commandList, terrainConstants.Gpu);

            // The slot's memory is only described while it is mapped; every path out
            // of this block after the Map goes through here.
            if (hiZMapped) m_HiZReadback->Unmap(0, nullptr);

            if (!terrainRecorded)
            {
                return WriteDiagnostic("terrain: the draw could not be recorded", nullptr);
            }
        }

        // ---- the cull dispatch ------------------------------------------------
        //
        // Not while frozen. This is the whole mechanism of the debug view: the lists
        // the draws read below are the ones the freeze frame produced, and nothing
        // overwrites them until the freeze ends. Running the dispatches with frozen
        // inputs instead would look equivalent and is not - phase 2 tests the *current*
        // matrix against a pyramid from the previous frame, so with a pyramid that is
        // never rebuilt it rescues almost everything phase 1 rejected and the "frozen
        // decision" draws four times the objects the frame it was taken from drew.
        if (!frozen)
        {
            // The append indices are cleared on the GPU every frame, never only on
            // the first one: a missing dispatch then costs one frame of culling, not
            // a permanently full list.
            if (!ClearCounter(commandList)) return false;

            CullConstants cull{};
            RenderCamera::ExtractFrustumPlanes(viewProjection, cull.Planes);

            for (u32 index = 0; index < 24u; ++index)
            {
                if (!Math::IsFinite(cull.Planes[index]))
                {
                    return WriteDiagnostic("camera produced a non-finite frustum plane", nullptr);
                }
            }

            // The dispatch, the append caps and the lists all follow the number of
            // objects that are actually alive this frame - which is what makes the
            // streaming world (32 400 objects at the horizon, or 200 after a jump)
            // cost only what it holds.
            cull.ObjectCount = frameObjectCount;
            cull.VertexCount = kVertexCount;
            cull.Phase1Capacity = kMaxFrameObjects;
            cull.Phase2Capacity = kMaxFrameObjects;
            cull.CandidateCapacity = kMaxFrameObjects;
            cull.Flags = occlusionActive ? kCullFlagOcclusion : 0u;
            m_LastCullFlags = cull.Flags;

            // The eye delta computed for historyValid above, narrowed once and
            // shipped in root constants: phase 1 needs it on every thread, every
            // frame, and the shader has no way to derive it - the eye history
            // lives on this side of the fence.
            cull.CameraDelta[0] = static_cast<f32>(eyeDeltaX);
            cull.CameraDelta[1] = static_cast<f32>(eyeDeltaY);
            cull.CameraDelta[2] = static_cast<f32>(eyeDeltaZ);

            m_CullPipeline.Bind(commandList, cull, cullAllocation.Gpu,
                                m_Bindless.GpuHandleFor(m_HiZ.SrvSlot()),
                                objects.Gpu,
                                m_VisiblePhase1.GpuAddress(),
                                m_Candidates.GpuAddress(),
                                m_VisiblePhase2.GpuAddress(),
                                m_Counter.GpuAddress(),
                                m_ArgumentsPhase1.GpuAddress(),
                                m_ArgumentsPhase2.GpuAddress());

            m_CullPipeline.DispatchPhase1(commandList, frameObjectCount);
            m_CullPipeline.BuildArgumentsPhase1(commandList);
        }

        // ---- draw 1: everything phase 1 kept ---------------------------------
        //
        // The UAV hazard that closes the cull chain and the transition that hands the
        // list to the vertex shader are one barrier call, not two.
        m_Barriers.Uav(nullptr);

        TransitionTo(commandList, m_VisiblePhase1.Resource(), m_Visible1State,
                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // ---- the triangle pass of phase 1 -------------------------------------
        //
        // Runs only when this frame *recorded* the instance culling: while frozen the
        // whole geometry pass is frozen with it, so the stream and its draw arguments
        // are still the ones the freeze frame wrote. That is the point of pressing F -
        // the picture moves and the set of triangles that survived compute does not.
        const bool triangleActive = m_TriangleCullingEnabled && !frozen;
        m_TriangleCullingActive = triangleActive;

        if (triangleActive)
        {
            FlushBarriers();
            if (!RecordTriangleCull(commandList, m_VisiblePhase1.Resource(),
                                    m_ClusterList1.Resource(), m_Cluster1State,
                                    m_TriangleStream1.Resource(), m_Stream1State,
                                    m_TriangleArguments1.Resource(), m_TriangleArguments1State,
                                    triangleFrameAllocation.Gpu, objects.Gpu, 1u,
                                    static_cast<u32>(CullCounter::Phase1Count)))
            {
                return false;
            }
        }

        // The cube draws, when this run asked for them (--with-cubes). The culling
        // dispatches above run either way: the statistics and the whole compute chain
        // are the same ones a world-rendering frame produces, which is what keeps the
        // cull numbers in the CI gates meaningful in a terrain-only run.
        if (m_TriangleCullingEnabled && m_WorldDrawn)
        {
            // The vertex shader pulls the stream; the draw command reads the arguments.
            TransitionTo(commandList, m_TriangleStream1.Resource(), m_Stream1State,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            TransitionTo(commandList, m_TriangleArguments1.Resource(), m_TriangleArguments1State,
                         D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

            FlushBarriers();
            RecordTriangleDraw(commandList, m_TriangleArguments1.Resource(), m_TriangleStreamSlot1,
                               objectSlot, constants.Gpu);
        }
        else if (m_WorldDrawn)
        {
            TransitionTo(commandList, m_ArgumentsPhase1.Resource(), m_Arguments1State,
                         D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

            FlushBarriers();
            RecordDraw(commandList, m_ArgumentsPhase1.Resource(), m_VisibleSlot, objectSlot,
                       constants.Gpu);
        }

        // The list is written again by the next frame's phase 1; keeping it a UAV
        // between the draws means the phase-2 binding sees the same states as the
        // phase-1 one.
        TransitionTo(commandList, m_VisiblePhase1.Resource(), m_Visible1State,
                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        // ---- rebuild the pyramid from the depth draw 1 just wrote -------------
        //
        // Not while frozen. The pyramid belongs to the cull camera: rebuilding it from
        // a frame the *render* camera drew would hand phase 1 a depth buffer of a view
        // its matrix never saw, which is the one mistake the two-phase design exists to
        // avoid. A frozen frame therefore keeps the pyramid it was frozen with.
        if (!frozen && m_OcclusionEnabled)
        {
            TransitionTo(commandList, depth, m_DepthState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            TransitionTo(commandList, m_HiZ.Resource(), m_HiZState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            FlushBarriers();
            if (!m_HiZ.Build(commandList, m_Bindless))
            {
                return WriteDiagnostic("Hi-Z build: ", m_HiZ.LastErrorText());
            }

            // ---- depth probe (telemetry frames only) ---------------------------
            //
            // One row of sixteen texels out of pyramid mip 0 and the same row out of
            // the depth buffer, both taken from the middle of the screen where the
            // frame demonstrably drew something. A pyramid full of 1.0 with a depth
            // buffer full of real values means the build is wrong; both full of 1.0
            // means the draws never wrote depth. Without this the two are
            // indistinguishable from the outside, and "nothing was occluded" is the
            // only symptom either way.
            if (m_StatsRequested && (m_StatsBuffer != nullptr))
            {
                const auto copyRow = [&](ID3D12Resource* source, u32 subresource, u32 x, u32 y,
                                         u32 offset) noexcept
                {
                    D3D12_TEXTURE_COPY_LOCATION destination{};
                    destination.pResource = m_StatsBuffer;
                    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    destination.PlacedFootprint.Offset = offset;
                    destination.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
                    destination.PlacedFootprint.Footprint.Width = kProbeTexels;
                    destination.PlacedFootprint.Footprint.Height = 1;
                    destination.PlacedFootprint.Footprint.Depth = 1;
                    destination.PlacedFootprint.Footprint.RowPitch = kProbeRowPitch;

                    D3D12_TEXTURE_COPY_LOCATION sourceLocation{};
                    sourceLocation.pResource = source;
                    sourceLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    sourceLocation.SubresourceIndex = subresource;

                    D3D12_BOX box{};
                    box.left = x;
                    box.top = y;
                    box.front = 0;
                    box.right = x + kProbeTexels;
                    box.bottom = y + 1;
                    box.back = 1;
                    commandList->CopyTextureRegion(&destination, 0, 0, 0, &sourceLocation, &box);
                };

                TransitionTo(commandList, m_HiZ.Resource(), m_HiZState, D3D12_RESOURCE_STATE_COPY_SOURCE);
                FlushBarriers();
                const u32 pyramidX = (m_HiZ.BaseWidth() > kProbeTexels)
                                         ? ((m_HiZ.BaseWidth() / 2u) - (kProbeTexels / 2u))
                                         : 0u;
                copyRow(m_HiZ.Resource(), 0u, pyramidX, m_HiZ.BaseHeight() / 2u, kProbePyramidOffset);
                TransitionTo(commandList, m_HiZ.Resource(), m_HiZState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                TransitionTo(commandList, depth, m_DepthState, D3D12_RESOURCE_STATE_COPY_SOURCE);
                FlushBarriers();
                const u32 depthX = (static_cast<u32>(depthDesc.Width) > kProbeTexels)
                                       ? ((static_cast<u32>(depthDesc.Width) / 2u) - (kProbeTexels / 2u))
                                       : 0u;
                copyRow(depth, 0u, depthX, static_cast<u32>(depthDesc.Height) / 2u, kProbeDepthOffset);
                TransitionTo(commandList, depth, m_DepthState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }

            // ---- the pyramid's shadow for the terrain --------------------------
            //
            // One coarse mip into this frame's readback slot, paired with the matrix and
            // the eye the pyramid was just built with - the pair is what makes a slot
            // that is read three frames later honest. The terrain tests its outer
            // rectangles against that data without ever waiting on the GPU: the swap
            // chain's slot fence is what proves this copy retired before the frame that
            // maps the slot begins, and the age that leaves is exactly what the
            // terrain's camera-motion slack pays for.
            //
            // Slots that were never written get a copy of this same pyramid too. A slot
            // that becomes valid only one frame in three would make the terrain's
            // decision flicker at that duty cycle, and a frozen cull camera (which
            // stops rebuilding the pyramid but not this copy) then keeps every slot
            // paired with the freeze frame's matrix.
            if ((m_HiZReadback != nullptr) && (m_HiZ.MipCount() > kHiZReadbackMip))
            {
                for (u32 index = 0u; index < 16u; ++index)
                {
                    m_HiZBuiltViewProjection[index] = viewProjection.m[index];
                }
                const Vec3d& builtEye = camera.WorldPosition();
                m_HiZBuiltEye[0] = static_cast<f32>(builtEye.x);
                m_HiZBuiltEye[1] = static_cast<f32>(builtEye.y);
                m_HiZBuiltEye[2] = static_cast<f32>(builtEye.z);

                TransitionTo(commandList, m_HiZ.Resource(), m_HiZState,
                             D3D12_RESOURCE_STATE_COPY_SOURCE);
                FlushBarriers();

                D3D12_TEXTURE_COPY_LOCATION source{};
                source.pResource = m_HiZ.Resource();
                source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                source.SubresourceIndex = kHiZReadbackMip;

                for (u32 slot = 0u; slot < kHiZReadbackSlots; ++slot)
                {
                    if ((slot != frameSlot) && m_HiZSlotValid[slot]) continue;

                    D3D12_TEXTURE_COPY_LOCATION destination{};
                    destination.pResource = m_HiZReadback;
                    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    destination.PlacedFootprint.Offset =
                        static_cast<UINT64>(slot) * static_cast<UINT64>(kHiZReadbackSlotBytes);
                    destination.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
                    destination.PlacedFootprint.Footprint.Width = kHiZReadbackWidth;
                    destination.PlacedFootprint.Footprint.Height = kHiZReadbackHeight;
                    destination.PlacedFootprint.Footprint.Depth = 1;
                    destination.PlacedFootprint.Footprint.RowPitch = kHiZReadbackRowPitch;
                    commandList->CopyTextureRegion(&destination, 0u, 0u, 0u, &source, nullptr);

                    m_HiZSlotValid[slot] = true;
                    for (u32 index = 0u; index < 16u; ++index)
                    {
                        m_HiZSlotViewProjection[slot][index] = m_HiZBuiltViewProjection[index];
                    }
                    for (u32 index = 0u; index < 3u; ++index)
                    {
                        m_HiZSlotEye[slot][index] = m_HiZBuiltEye[index];
                    }
                }
                // Left in COPY_SOURCE on purpose: the transition below is the block's
                // own exit, and the batch folds the two into one barrier.
            }

            // The pyramid is sampled by the culling dispatch of this frame and of
            // every frame until it is rebuilt, so it ends the build readable.
            TransitionTo(commandList, m_HiZ.Resource(), m_HiZState,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            TransitionTo(commandList, depth, m_DepthState, D3D12_RESOURCE_STATE_DEPTH_WRITE);
            FlushBarriers();        // both are read again by the phase-2 dispatch below
        }

        // Phase 2 and its argument builder are part of the same frozen decision: while
        // frozen the phase-2 list and its arguments are the freeze frame's, and the
        // second ExecuteIndirect draws what that frame's phase 2 rescued - nothing at
        // all in the common case.
        if (!frozen)
        {
            if (occlusionActive)
            {
                FlushBarriers();
                // Same bindings, new pyramid, current matrix: only what is *still*
                // hidden stays hidden.
                m_CullPipeline.DispatchPhase2(commandList, kMaxFrameObjects);
            }

            // With occlusion off (or a freeze that just ended) the second
            // ExecuteIndirect must draw zero instances, not last frame's count.
            m_CullPipeline.BuildArgumentsPhase2(commandList);
        }

        // ---- the triangle pass of phase 2 -------------------------------------
        // Same three dispatches over the second list, with the second pair of append
        // cursors: phase 2's survivors are a second stream, not an extension of the
        // first one.
        if (m_TriangleCullingEnabled)
        {
            // The phase-1 stream and arguments are read by the draw that just ran;
            // hand them back to the cull pass so the pass that owns them can use them
            // again on the next frame without a state the debug layer would flag.
            TransitionTo(commandList, m_VisiblePhase2.Resource(), m_Visible2State,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            FlushBarriers();
            if (!frozen)
            {
                if (!RecordTriangleCull(commandList, m_VisiblePhase2.Resource(),
                                        m_ClusterList2.Resource(), m_Cluster2State,
                                        m_TriangleStream2.Resource(), m_Stream2State,
                                        m_TriangleArguments2.Resource(), m_TriangleArguments2State,
                                        triangleFrameAllocation.Gpu, objects.Gpu, 2u,
                                        static_cast<u32>(CullCounter::AppendPhase2)))
                {
                    return false;
                }
            }

            TransitionTo(commandList, m_TriangleStream2.Resource(), m_Stream2State,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            TransitionTo(commandList, m_TriangleArguments2.Resource(), m_TriangleArguments2State,
                         D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        }

        // ---- telemetry readback (smoke runs only) ----------------------------
        if (m_StatsRequested && (m_StatsBuffer != nullptr))
        {
            TransitionTo(commandList, m_Counter.Resource(), m_CounterState,
                         D3D12_RESOURCE_STATE_COPY_SOURCE);
            FlushBarriers();

            commandList->CopyBufferRegion(m_StatsBuffer, 0, m_Counter.Resource(), 0, kCounterBytes);

            TransitionTo(commandList, m_Counter.Resource(), m_CounterState,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            // Same request, second buffer: the head of the phase-1 list. Both copies
            // are read back together, so the counters and the list they describe
            // can never come from different frames.
            TransitionTo(commandList, m_VisiblePhase1.Resource(), m_Visible1State,
                         D3D12_RESOURCE_STATE_COPY_SOURCE);
            FlushBarriers();
            commandList->CopyBufferRegion(m_StatsBuffer, kCounterBytes, m_VisiblePhase1.Resource(), 0,
                                          kVisibleProbeBytes);
            TransitionTo(commandList, m_VisiblePhase1.Resource(), m_Visible1State,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }

        // ---- draw 2: whatever phase 2 rescued --------------------------------
        //
        // Same shape as draw 1: the hazard that closes the chain and whatever the
        // draw needs transitioned travel as one call.
        m_Barriers.Uav(nullptr);

        if (m_TriangleCullingEnabled && m_WorldDrawn)
        {
            FlushBarriers();
            RecordTriangleDraw(commandList, m_TriangleArguments2.Resource(), m_TriangleStreamSlot2,
                               objectSlot, constants.Gpu);
        }
        else if (m_WorldDrawn)
        {
            TransitionTo(commandList, m_VisiblePhase2.Resource(), m_Visible2State,
                         D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            TransitionTo(commandList, m_ArgumentsPhase2.Resource(), m_Arguments2State,
                         D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

            FlushBarriers();
            RecordDraw(commandList, m_ArgumentsPhase2.Resource(), m_VisiblePhase2Slot, objectSlot,
                       constants.Gpu);
        }

        // The matrix the pyramid was just built with becomes "previous" for the next
        // frame's phase 1. It is deliberately not updated when the pyramid was not
        // rebuilt (frozen or occlusion off): phase 1 would then compare this frame's
        // objects against an older depth with a matrix that depth never saw.
        if (!frozen && m_OcclusionEnabled)
        {
            for (u32 index = 0; index < 16u; ++index) m_PrevViewProjection[index] = viewProjection.m[index];
            // The same gate as the matrix - and as the pyramid rebuild further
            // up - so the delta phase 1 adds next frame spans exactly the frame
            // all three describe. One gate, one frame, one pairing: this is the
            // invariant the CameraDelta correction leans on, and updating the eye
            // anywhere else would quietly break it.
            m_PrevCullEye = camera.WorldPosition();
        }

        m_HasCullResults = true;
        m_CullHistoryDirty = false;

        // Everything this frame recorded has been through the debug layer by now, so
        // this is where a validation error gets attributed to the frame that caused
        // it instead of to a mysterious device removal later.
        DrainDebugLayerErrors();

        return true;
    }

    void SceneRenderer::DrainDebugLayerErrors() noexcept
    {
#if defined(_MSC_VER) && defined(_DEBUG)
        if ((m_Device == nullptr) || !m_Device->DebugLayerEnabled()) return;

        ID3D12Device* d3dDevice = m_Device->Device();
        if (d3dDevice == nullptr) return;

        ID3D12InfoQueue* infoQueue = nullptr;
        if (FAILED(d3dDevice->QueryInterface(IID_PPV_ARGS(&infoQueue))) || (infoQueue == nullptr)) return;

        const UINT64 stored = infoQueue->GetNumStoredMessages();
        if (stored > m_SeenDebugMessages)
        {
            alignas(16) static unsigned char messageBuffer[4096];

            for (UINT64 index = m_SeenDebugMessages; index < stored; ++index)
            {
                SIZE_T size = 0;
                if (FAILED(infoQueue->GetMessage(index, nullptr, &size)) || (size == 0)) continue;
                if (size > sizeof(messageBuffer)) size = sizeof(messageBuffer);

                auto* message = reinterpret_cast<D3D12_MESSAGE*>(messageBuffer);
                if (FAILED(infoQueue->GetMessage(index, message, &size))) continue;

                ++m_DebugLayerMessages;

                // Severity is the number that matters: a run is clean only when no
                // D3D12_MESSAGE_SEVERITY_ERROR (or CORRUPTION) was ever stored. The
                // workflow gates on the printed count, not on this log text.
                const bool isError = (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR) ||
                                     (message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION);
                if (isError) ++m_DebugLayerErrors;

                // Info-level chatter is counted but not printed: the layer emits a
                // few of those per resource state change and they would bury the one
                // line that matters. Warnings and errors are always printed.
                if (message->Severity == D3D12_MESSAGE_SEVERITY_INFO) continue;
                if (message->Severity == D3D12_MESSAGE_SEVERITY_MESSAGE) continue;

                VZ::StartupTrace::Write(L"  D3D12 ");
                if (message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION)
                {
                    VZ::StartupTrace::Write(L"ERROR (corruption)");
                }
                else if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR)
                {
                    VZ::StartupTrace::Write(L"ERROR");
                }
                else
                {
                    VZ::StartupTrace::Write(L"WARNING");
                }

                VZ::StartupTrace::Write(L" #");
                WriteDecimal(static_cast<u64>(message->ID));
                VZ::StartupTrace::Write(L": ");
                if (message->pDescription != nullptr)
                {
                    VZ::StartupTrace::WriteAscii(message->pDescription);
                }
                VZ::StartupTrace::Write(L"\n");
            }
        }

        // Drain means drain: the store has a fixed capacity and silently drops the
        // oldest messages once it is full - which would eventually swallow the very
        // error this exists to surface. Clearing it every frame keeps the count
        // honest and the cursor at zero.
        infoQueue->ClearStoredMessages();
        m_SeenDebugMessages = 0;
        infoQueue->Release();
#endif
    }

    void SceneRenderer::EndFrame(u64 fenceValueForCurrentFrame) noexcept
    {
        m_UploadRing.EndFrame(fenceValueForCurrentFrame);
    }

    u32 SceneRenderer::TerrainLevelGrid(wchar_t* buffer, u32 capacity) const noexcept
    {
        if ((buffer == nullptr) || (capacity == 0u)) return 0u;

        // Row 0 is the southern row of blocks, row 7 the northern one; inside a row, x runs
        // from -2048 m to +2048 m in 512 m steps, i.e. the whole 4 km field in 64 digits.
        // Each digit is the level that covers the block's centre, which is exactly the
        // coverage the rectangles tile, so "the smallest square containing the point" names
        // the level the ground is drawn at there.
        //
        // A pinned base makes every digit a level above the pin - the map is built from the
        // same question either way, so it cannot describe a grid the draw is not using. Level
        // 10 (an altitude bias of 3 on the outermost ring) is printed as 9: one digit per
        // block is the whole point of the line, and the ladder above it has the exact cells.
        wchar_t* out = buffer;
        const wchar_t* end = buffer + capacity - 1;
        const u32 perSide = 8u;
        const f32 blockMetres = TerrainPass::kTerrainMetres / static_cast<f32>(perSide);
        for (u32 row = 0; row < perSide; ++row)
        {
            if (row != 0u)
            {
                if (out >= end) break;
                *out++ = L' ';
            }
            for (u32 column = 0; column < perSide; ++column)
            {
                if (out >= end) break;
                const f32 x = (-TerrainPass::kHalfExtent) + ((static_cast<f32>(column) + 0.5f) * blockMetres);
                const f32 z = (-TerrainPass::kHalfExtent) + ((static_cast<f32>(row) + 0.5f) * blockMetres);
                const u32 lod = m_Terrain.LevelAt(x, z);
                *out++ = static_cast<wchar_t>(L'0' + static_cast<wchar_t>((lod < 10u) ? lod : 9u));
            }
        }
        *out = L'\0';
        return static_cast<u32>(out - buffer);
    }

    u32 SceneRenderer::TerrainNearGrid(wchar_t* buffer, u32 capacity) const noexcept
    {
        if ((buffer == nullptr) || (capacity == 0u)) return 0u;

        // The same map again, asked over the neighbourhood instead of the world: 8 x 8 blocks
        // of one LOD 0 block each (32 m) centred on the snapped centre, so the window is the
        // 256 m the rings start from, the digits are 0..3 on the ground, and the one under the
        // camera's own block is the finest ring's. Two maps rather than one because a single
        // grid cannot be both 512 m wide enough to hold a 4 km world and 32 m fine enough to
        // show the half-metre block under the player.
        //
        // It is anchored to the *snapped* centre and not to the raw camera position: the map
        // must not flicker with sub-cell motion, or the trace line would differ between two
        // frames that drew the same rectangles.
        //
        // (No local here may be called `near` or `far`: windows.h defines both as empty
        // macros, which would leave the declaration without a name.)
        wchar_t* out = buffer;
        const wchar_t* end = buffer + capacity - 1;
        const u32 perSide = 8u;
        // One map cell per block: the finest ring is as wide as this map is fine, so the
        // digits count the rings out from the camera rather than resampling one of them.
        const f32 blockMetres = TerrainPass::kCentreSquareMetres;
        const f32 halfBlocks = static_cast<f32>(perSide) * 0.5f;
        const f32 originX = m_Terrain.CentreX();
        const f32 originZ = m_Terrain.CentreZ();
        for (u32 row = 0; row < perSide; ++row)
        {
            if (row != 0u)
            {
                if (out >= end) break;
                *out++ = L' ';
            }
            for (u32 column = 0; column < perSide; ++column)
            {
                if (out >= end) break;
                const f32 x = originX + (((static_cast<f32>(column) + 0.5f) - halfBlocks) * blockMetres);
                const f32 z = originZ + (((static_cast<f32>(row) + 0.5f) - halfBlocks) * blockMetres);
                const u32 lod = m_Terrain.LevelAt(x, z);
                *out++ = static_cast<wchar_t>(L'0' + static_cast<wchar_t>((lod < 10u) ? lod : 9u));
            }
        }
        *out = L'\0';
        return static_cast<u32>(out - buffer);
    }

    u32 SceneRenderer::TerrainSummary(wchar_t* buffer, u32 capacity) const noexcept
    {
        if ((buffer == nullptr) || (capacity == 0u)) return 0u;

        wchar_t* out = buffer;
        wchar_t* end = buffer + capacity - 1;

        if (m_Terrain.AutoLod())
        {
            // The distribution is the point of the rings: if every rectangle were at the
            // same level, the camera would not be deciding anything. The numbers are quads
            // per level *after* the clip, i.e. the cells this frame actually drew.
            // Levels 0..(base + 8): with the altitude bias the rings carry the *levels*
            // above the base, so a histogram that stopped at 8 would leave the coarsest rings
            // out of the tally it is meant to explain. On the ground the base is 0 and this
            // is 0..8, nine numbers because there are nine rings.
            out = AppendWideText(out, end, L"clipmap ");
            out = AppendWideNumber(out, end, m_Terrain.RectCount());
            out = AppendWideText(out, end, L" rect(s) (");
            const u32 highestLod = m_Terrain.BaseLodOffset() + (TerrainPass::kLodCount - 1u);
            for (u32 lod = 0; lod <= highestLod; ++lod)
            {
                if (lod != 0u) out = AppendWideText(out, end, L" ");
                out = AppendWideNumber(out, end, lod);
                out = AppendWideText(out, end, L":");
                out = AppendWideNumber(out, end, m_Terrain.QuadsAtLod(lod));
            }
            out = AppendWideText(out, end, L" quads) ");
        }
        else
        {
            // Pinned: the base level is fixed and the rings are still the rings, so the
            // histogram above would be just as informative - but the pinned number is the
            // decision the run was asked to make, and it belongs first on the line.
            out = AppendWideText(out, end, L"clipmap LOD ");
            out = AppendWideNumber(out, end, m_Terrain.PinnedLod());
            out = AppendWideText(out, end, L" base fixed, rings kept ");
        }

        out = AppendWideNumber(out, end, m_Terrain.TriangleCount());
        out = AppendWideText(out, end, L" tris");

        // What the frustum test kept, and what it therefore costs. Printed only when the
        // pass has a frustum - a pass built without a camera (the extracted clipmap tests)
        // draws its whole list, and saying "58/58 drawn" there would be a sentence about a
        // decision that was never made. The pair is the point: the clipmap covers 4 km and
        // the view is a wedge, so the culled half is the pass earning its keep.
        if (m_Terrain.CullingActive())
        {
            out = AppendWideText(out, end, L" | ");
            out = AppendWideNumber(out, end, m_Terrain.VisibleRectCount());
            out = AppendWideText(out, end, L"/");
            out = AppendWideNumber(out, end, m_Terrain.RectCount());
            out = AppendWideText(out, end, L" rect(s) drawn, culled ");
            out = AppendWideNumber(out, end, m_Terrain.CulledRectCount());
            out = AppendWideText(out, end, L" (");
            out = AppendWideNumber(out, end, m_Terrain.CulledTriangleCount());
            out = AppendWideText(out, end, L" tris)");

            // Which test threw those rectangles away. The frustum is the view; the Hi-Z
            // is the previous frame's pyramid, and a line that only said "culled" could
            // not tell a narrow window from a hidden hollow. The pair adds up to the
            // total above by construction - CullRects counts each rectangle into
            // exactly one of them.
            out = AppendWideText(out, end, L" | frustum ");
            out = AppendWideNumber(out, end, m_Terrain.FrustumCulledRectCount());
            out = AppendWideText(out, end, L" (");
            out = AppendWideNumber(out, end, m_Terrain.FrustumCulledTriangleCount());
            out = AppendWideText(out, end, L" tris), Hi-Z ");
            out = AppendWideNumber(out, end, m_Terrain.HiZCulledRectCount());
            out = AppendWideText(out, end, L" (");
            out = AppendWideNumber(out, end, m_Terrain.HiZCulledTriangleCount());
            out = AppendWideText(out, end, L" tris)");
        }
        return static_cast<u32>(out - buffer);
    }

    bool SceneRenderer::ResolveStats() noexcept
    {
        if (!m_StatsRequested || (m_StatsBuffer == nullptr)) return false;

        void* mapped = nullptr;
        const D3D12_RANGE readRange{ 0, kStatsBytes };
        if (FAILED(m_StatsBuffer->Map(0, &readRange, &mapped)) || (mapped == nullptr)) return false;

        const auto* counters = static_cast<const u32*>(mapped);
        m_VisibleCount = counters[static_cast<u32>(CullCounter::Visible)];
        m_FrustumCount = counters[static_cast<u32>(CullCounter::FrustumPassed)];
        m_OccludedCount = counters[static_cast<u32>(CullCounter::OccludedPhase1)];
        m_RescuedCount = counters[static_cast<u32>(CullCounter::AppendPhase2)];
        m_HiZDepthRects = counters[static_cast<u32>(CullCounter::HiZFarRects)];
        m_HiZBehind = counters[static_cast<u32>(CullCounter::HiZBehind)];
        m_HiZNearestSum = counters[static_cast<u32>(CullCounter::HiZNearestSum)];
        m_HiZFarthestSum = counters[static_cast<u32>(CullCounter::HiZFarthestSum)];

        // The triangle funnel, from the same readback as the instance numbers: one
        // copy, so a frame's instance counts and its triangle counts always describe
        // the same frame.
        m_ClustersTested = counters[static_cast<u32>(CullCounter::ClustersTested)];
        m_ClustersConeCulled = counters[static_cast<u32>(CullCounter::ClustersConeCulled)];
        m_TrianglesConeCulled = counters[static_cast<u32>(CullCounter::TrianglesConeCulled)];
        m_TrianglesTested = counters[static_cast<u32>(CullCounter::TrianglesTested)];
        m_TrianglesBackface = counters[static_cast<u32>(CullCounter::TrianglesBackface)];
        m_TrianglesFrustum = counters[static_cast<u32>(CullCounter::TrianglesFrustum)];
        m_TrianglesSubpixel = counters[static_cast<u32>(CullCounter::TrianglesSubpixel)];
        m_TrianglesEmitted = counters[static_cast<u32>(CullCounter::TrianglesEmitted)];
        m_TrianglesDrawn = counters[static_cast<u32>(CullCounter::TrianglesDrawn)];

        const auto* probe = reinterpret_cast<const u32*>(
            static_cast<const u8*>(mapped) + kCounterBytes);
        for (u32 index = 0; index < kVisibleProbeEntries; ++index) m_VisibleProbe[index] = probe[index];

        // The terrain's cull split is resolved here too, though its counters live on
        // the CPU: this is the moment a frame's numbers become reportable, and
        // snapping the two counts alongside the GPU's means the cull line reads one
        // frame's worth of one frame instead of whatever the pass decided since.
        m_StatsTerrainFrustumCulled = m_Terrain.FrustumCulledRectCount();
        m_StatsTerrainHiZCulled = m_Terrain.HiZCulledRectCount();

        const auto* pyramidRow = reinterpret_cast<const f32*>(
            static_cast<const u8*>(mapped) + kProbePyramidOffset);
        const auto* depthRow = reinterpret_cast<const f32*>(
            static_cast<const u8*>(mapped) + kProbeDepthOffset);
        for (u32 index = 0; index < kProbeTexels; ++index)
        {
            m_PyramidProbe[index] = pyramidRow[index];
            m_DepthProbe[index] = depthRow[index];
        }

        m_StatsBuffer->Unmap(0, nullptr);

        m_StatsAvailable = true;
        m_StatsRequested = false;
        return true;
    }
}
