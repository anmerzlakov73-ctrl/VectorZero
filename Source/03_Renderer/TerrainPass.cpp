#include "03_Renderer/TerrainPass.h"

#if defined(_MSC_VER)
#include <windows.h>        // HRESULT/E_FAIL, and the same order PipelineState.cpp uses
#include <cmath>            // sinf/cosf: the CPU copy of the shader's height field
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

//
// TerrainPass.cpp - root signature, two rasterizer states, the clipmap rectangle list.
//
// The two pipeline states differ in exactly two fields of
// D3D12_RASTERIZER_DESC:
//
//   solid       FillMode = SOLID      CullMode = BACK   (the winding is proven up)
//   wireframe   FillMode = WIREFRAME  CullMode = NONE   (a wireframe must show the
//                                                        far side's edges too, and
//                                                        a line has no facing to
//                                                        cull by)
//
// Everything else - depth state, blend state, render target formats, the root
// signature, both shaders - is identical, so pressing 'G' changes the picture and
// nothing else. Both are created at initialization: a PSO that only exists after a
// key press is a PSO no automated run ever validates.
//

namespace VZ
{
    bool TerrainPass::Initialize(ID3D12Device* device,
                                 const ShaderCache& shaders,
                                 Rhi::RootSignature::BindingMode mode,
                                 DXGI_FORMAT renderTargetFormat,
                                 DXGI_FORMAT depthStencilFormat,
                                 const wchar_t* debugName) noexcept
    {
        Shutdown();
        m_LastResult = 0;

        if (device == nullptr) return false;

        const void* vertexShader = shaders.Bytecode(ShaderCache::Id::TerrainVS);
        const u32 vertexShaderSize = shaders.Size(ShaderCache::Id::TerrainVS);
        const void* pixelShader = shaders.Bytecode(ShaderCache::Id::TerrainPS);
        const u32 pixelShaderSize = shaders.Size(ShaderCache::Id::TerrainPS);
        if ((vertexShader == nullptr) || (vertexShaderSize == 0) ||
            (pixelShader == nullptr) || (pixelShaderSize == 0))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // ---- root signature ---------------------------------------------------
        //
        // The same two-parameter shape the mesh pass uses (b0 root constants, b1 root
        // CBV), through the same helper, so the terrain cannot end up with a binding
        // layout that only works in one of the two binding modes. In
        // DescriptorTable mode the helper also adds the unbounded SRV table at [2];
        // this shader never reads it, and an unbound, unused root parameter is legal.
        if (!m_RootSignature.Initialize(device, mode, kRootConstantCount, true, debugName))
        {
            m_LastResult = m_RootSignature.LastResult();
            return false;
        }

        Rhi::PipelineDesc desc;
        desc.VertexShaderBytecode = vertexShader;
        desc.VertexShaderSize = vertexShaderSize;
        desc.PixelShaderBytecode = pixelShader;
        desc.PixelShaderSize = pixelShaderSize;
        desc.RenderTargetFormat = renderTargetFormat;
        desc.DepthStencilFormat = depthStencilFormat;
        desc.DepthEnable = true;
        desc.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        // CW front faces: the same convention as the cube, and the same one
        // TerrainDetail::WindingFacesUp() proves for this grid at compile time.
        desc.FrontCounterClockwise = false;

        desc.CullMode = D3D12_CULL_MODE_BACK;
        desc.Wireframe = false;
        if (!m_Solid.Initialize(device, m_RootSignature.Get(), desc,
                                (debugName != nullptr) ? debugName : L"VectorZero Terrain Solid PSO"))
        {
            m_LastResult = m_Solid.LastResult();
            m_Solid.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        desc.CullMode = D3D12_CULL_MODE_NONE;
        desc.Wireframe = true;
        if (!m_Wireframe.Initialize(device, m_RootSignature.Get(), desc,
                                    (debugName != nullptr) ? debugName : L"VectorZero Terrain Wireframe PSO"))
        {
            m_LastResult = m_Wireframe.LastResult();
            m_Wireframe.Shutdown();
            m_Solid.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        return true;
    }

    void TerrainPass::Shutdown() noexcept
    {
        m_Wireframe.Shutdown();
        m_Solid.Shutdown();
        m_RootSignature.Shutdown();
        m_WireframeEnabled = false;
        m_Enabled = true;
        m_AutoLod = true;
        m_PinnedLod = 0u;
        m_RectCount = 0u;
        m_CentreX = 0.0f;
        m_CentreZ = 0.0f;
        m_CameraOverBlock = false;
        RefreshCounters();
        m_LastResult = 0;
    }

    // ---- the clipmap ------------------------------------------------------------
    //
    // Two ways to fill the rectangle list, and nothing else in the pass:
    //
    //   1. auto (the default): snap the camera to the 16 m grid, then walk the rings -
    //      the LOD 0 block, then eight rectangles for each of rings 1..3 - and clip each
    //      rectangle to the field. A rectangle lost to the clip is simply not appended:
    //      the ring's square is the previous ring's square plus its frame, so the parts
    //      of a frame that hang over the edge are parts no other ring has either;
    //   2. pinned ('1'..'4'): one rectangle over the whole field at one level, which is
    //      what the four grids look like in isolation and what the CI measures.
    //
    // The seam bits are decided per rectangle by the ring it belongs to (see RingRect),
    // and then cleared by the clip where the edge it names is the field border rather
    // than another ring's edge. There is no neighbour search left anywhere: the ring
    // structure *is* the neighbour information.
    bool TerrainPass::SetLod(u32 lod) noexcept
    {
        if (lod >= kLodCount) return false;

        m_AutoLod = false;
        m_PinnedLod = lod;
        ApplyPinnedLevel();
        return true;
    }

    void TerrainPass::ApplyPinnedLevel() noexcept
    {
        m_RectCount = 0u;

        const f32 cell = TerrainDetail::LodCellMetres(m_PinnedLod);
        const u32 quads = TerrainDetail::UniformQuadsPerSide(m_PinnedLod);

        Rect rect{};
        rect.OriginX = -kHalfExtent;
        rect.OriginZ = -kHalfExtent;
        rect.CellSize = cell;
        rect.QuadsX = quads;
        rect.QuadsZ = quads;
        rect.VertexCount = quads * quads * TerrainDetail::kVerticesPerQuad;
        // A uniform grid has no seam inside it and nothing outside it: every edge of the
        // one rectangle is the edge of the ground.
        rect.StitchMask = 0u;
        rect.Lod = m_PinnedLod;
        m_Rects[0] = rect;
        m_RectCount = 1u;

        // Pinned mode has no rings, so the centre it reports is the field's, and the
        // camera is inside the block whenever it is on the ground at all.
        m_CentreX = 0.0f;
        m_CentreZ = 0.0f;
        m_CameraOverBlock = true;
        RefreshCounters();
    }

    f32 TerrainPass::TerrainHeightAt(f32 x, f32 z) noexcept
    {
        // Mirrors TerrainHeight() in Terrain.vs.hlsl:
        //   amplitude * sin(x * fx) * cos(z * fz) + diagonal * sin((x + z) * 2 * fx)
        return (kAmplitude * std::sin(x * kFrequencyX) * std::cos(z * kFrequencyZ)) +
               (kDiagonalAmplitude * std::sin((x + z) * (kFrequencyX * 2.0f)));
    }

    void TerrainPass::AppendRect(const TerrainDetail::ClippedRect& clipped, u32 lod) noexcept
    {
        if (!clipped.Valid) return;
        if (m_RectCount >= kMaxRectangles) return;

        Rect rect{};
        rect.OriginX = clipped.OriginX;
        rect.OriginZ = clipped.OriginZ;
        rect.CellSize = TerrainDetail::LodCellMetres(lod);
        rect.QuadsX = clipped.QuadsX;
        rect.QuadsZ = clipped.QuadsZ;
        rect.VertexCount = clipped.QuadsX * clipped.QuadsZ * TerrainDetail::kVerticesPerQuad;
        rect.StitchMask = clipped.StitchMask;
        rect.Lod = lod;
        m_Rects[m_RectCount] = rect;
        ++m_RectCount;
    }

    void TerrainPass::UpdateLods(const f32 cameraWorldPosition[3]) noexcept
    {
        // Kept for the trace whether or not the rings are rebuilt below: the pinned path
        // does not use a camera, but the line still has to name the camera of the frame.
        if (cameraWorldPosition != nullptr)
        {
            m_LodCamera[0] = cameraWorldPosition[0];
            m_LodCamera[1] = cameraWorldPosition[1];
            m_LodCamera[2] = cameraWorldPosition[2];
        }
        else
        {
            m_LodCamera[0] = 0.0f;
            m_LodCamera[1] = 0.0f;
            m_LodCamera[2] = 0.0f;
        }

        if (!m_AutoLod)
        {
            // Pinned: one uniform grid over the field, no rings.
            ApplyPinnedLevel();
            return;
        }

        if (cameraWorldPosition == nullptr)
        {
            // No camera, no centre: the block under the origin is the honest default - it
            // is what the ground looks like when nothing has been decided yet.
            m_CentreX = 0.0f;
            m_CentreZ = 0.0f;
            m_CameraOverBlock = false;
            m_RectCount = 0u;
            AppendRect(TerrainDetail::ClipRect(TerrainDetail::BlockRect(), 0u, 0.0f, 0.0f), 0u);
            for (u32 lod = 1u; lod < kLodCount; ++lod)
            {
                for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
                {
                    AppendRect(TerrainDetail::ClipRect(TerrainDetail::RingRect(index), lod, 0.0f, 0.0f), lod);
                }
            }
            RefreshCounters();
            return;
        }

        // The centre: the camera snapped to the 16 m grid. Only X and Z take part - the
        // ground is a height field, and the camera's height is the player's, not the
        // terrain's. The 16 m grid is the coarsest cell, and a multiple of every finer
        // one, so all four rings keep their vertices on shared lines; it is also why the
        // block under the player only ever moves in 16 m steps while the camera walks
        // freely, which is the whole "the ground does not swim" property.
        m_CentreX = TerrainDetail::SnapCentre(cameraWorldPosition[0]);
        m_CentreZ = TerrainDetail::SnapCentre(cameraWorldPosition[2]);

        const f32 offsetX = cameraWorldPosition[0] - m_CentreX;
        const f32 offsetZ = cameraWorldPosition[2] - m_CentreZ;
        const f32 blockHalf = kCentreSquareMetres * 0.5f;
        m_CameraOverBlock = ((offsetX >= -blockHalf) && (offsetX <= blockHalf) &&
                             (offsetZ >= -blockHalf) && (offsetZ <= blockHalf));

        m_RectCount = 0u;

        // The block, then the rings around it. Each rectangle is clipped to the field
        // before it is kept, so nothing outside [-128, +128] is ever drawn and the shader
        // never has to clamp.
        AppendRect(TerrainDetail::ClipRect(TerrainDetail::BlockRect(), 0u, m_CentreX, m_CentreZ), 0u);
        for (u32 lod = 1u; lod < kLodCount; ++lod)
        {
            for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
            {
                AppendRect(TerrainDetail::ClipRect(TerrainDetail::RingRect(index), lod, m_CentreX, m_CentreZ), lod);
            }
        }

        RefreshCounters();
    }

    void TerrainPass::RefreshCounters() noexcept
    {
        for (u32 lod = 0u; lod < kLodCount; ++lod)
        {
            m_RectsAtLod[lod] = 0u;
            m_QuadsAtLod[lod] = 0u;
        }

        u32 quads = 0u;
        u32 vertices = 0u;
        u32 triangles = 0u;
        u32 stitched = 0u;
        for (u32 index = 0u; index < m_RectCount; ++index)
        {
            const Rect& rect = m_Rects[index];
            const u32 rectQuads = rect.QuadsX * rect.QuadsZ;
            quads += rectQuads;
            vertices += rect.VertexCount;
            triangles += rectQuads * TerrainDetail::kTrianglesPerQuad;
            if (rect.Lod < kLodCount)
            {
                ++m_RectsAtLod[rect.Lod];
                m_QuadsAtLod[rect.Lod] += rectQuads;
            }
            for (u32 direction = 0u; direction < TerrainDetail::kStitchDirections; ++direction)
            {
                if ((rect.StitchMask & (1u << direction)) != 0u) ++stitched;
            }
        }

        m_QuadsDrawn = quads;
        m_VerticesDrawn = vertices;
        m_TrianglesDrawn = triangles;
        m_StitchedEdges = stitched;
    }

    u32 TerrainPass::LevelAt(f32 x, f32 z) const noexcept
    {
        // Pinned first, and it is not a convenience: ApplyPinnedLevel parks the centre at the
        // origin because there are no rings to place, so the ring rule would answer 0 for the
        // middle of the field at every pinned level - a level nothing is drawn at. The map the
        // trace prints and the level the draw uses have to be the same question.
        if (!m_AutoLod) return m_PinnedLod;
        return TerrainDetail::LevelCovering(x, z, m_CentreX, m_CentreZ);
    }

    void TerrainPass::WriteFrameConstants(void* destination,
                                          const f32 viewProjection[16],
                                          const f32 cameraPosition[3]) noexcept
    {
        if ((destination == nullptr) || (viewProjection == nullptr) || (cameraPosition == nullptr))
        {
            return;
        }

        auto* frame = static_cast<FrameConstants*>(destination);

        // Written field by field, like every other constant block in this tree: the
        // memory comes from a ring window that the last frame used, so any field left
        // alone would be that frame's value - the one class of "uninitialised" that a
        // debug build cannot show, because debug builds get zeroed pages and a
        // release build gets whatever the GPU finished reading.
        for (u32 index = 0; index < 16u; ++index) frame->ViewProjection[index] = viewProjection[index];

        frame->CameraPosition[0] = cameraPosition[0];
        frame->CameraPosition[1] = cameraPosition[1];
        frame->CameraPosition[2] = cameraPosition[2];
        frame->CameraPosition[3] = 1.0f;

        frame->BaseColor[0] = kBaseColor[0];
        frame->BaseColor[1] = kBaseColor[1];
        frame->BaseColor[2] = kBaseColor[2];
        frame->BaseColor[3] = 1.0f;

        frame->WaveParams[0] = kAmplitude;
        frame->WaveParams[1] = kFrequencyX;
        frame->WaveParams[2] = kFrequencyZ;
        frame->WaveParams[3] = kDiagonalAmplitude;
    }

    bool TerrainPass::Record(ID3D12GraphicsCommandList* commandList,
                             D3D12_GPU_VIRTUAL_ADDRESS frameConstantsGpu) noexcept
    {
        // Off is not a failure: the caller decides whether the frame has a terrain,
        // and a disabled pass that returned false would look like a device problem.
        if (!m_Enabled) return true;
        if (commandList == nullptr) return false;
        if (!IsValid() || (frameConstantsGpu == 0ull)) return false;

        const Rhi::PipelineState& state = m_WireframeEnabled ? m_Wireframe : m_Solid;

        commandList->SetPipelineState(state.Get());
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());

        // The draw is a plain non-indexed triangle list: the vertex shader enumerates
        // the grid from SV_VertexID, so there is no vertex buffer to bind and no
        // index buffer to describe. The topology is set explicitly rather than
        // inherited from the mesh pass - a pass that depends on another pass' IA
        // state is a pass that breaks when the other one changes.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // A rectangle is exactly its root constants: origin, grid, cell size and stitch
        // mask. The CPU has already clipped it to the field, so the shader places the
        // cells it is told and nothing else.
        //
        // b1 once, then one draw per rectangle with its own eight root constants. The
        // frame block (matrices, camera, colour, wave) is shared by all of them, so it is
        // bound outside the loop; everything that differs between rectangles is in b0.
        // Twenty-five draws is the most a frame can have: the block and three rings.
        commandList->SetGraphicsRootConstantBufferView(1, frameConstantsGpu);

        for (u32 index = 0; index < m_RectCount; ++index)
        {
            const Rect& rect = m_Rects[index];

            DrawConstants draw{};
            draw.QuadsX = rect.QuadsX;
            draw.QuadsZ = rect.QuadsZ;
            draw.VertexCount = rect.VertexCount;
            draw.FillMode = m_WireframeEnabled ? 1u : 0u;
            draw.CellSize = rect.CellSize;
            draw.OriginX = rect.OriginX;
            draw.OriginZ = rect.OriginZ;
            draw.StitchMask = rect.StitchMask;

            commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);
            commandList->DrawInstanced(draw.VertexCount, 1u, 0u, 0u);
        }
        return true;
    }
}
