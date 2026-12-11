#include "03_Renderer/TerrainPass.h"

#if defined(_MSC_VER)
#include <windows.h>        // HRESULT/E_FAIL, and the same order PipelineState.cpp uses
#include <cmath>            // sinf/cosf: the CPU copy of the shader's height field
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

//
// TerrainPass.cpp - root signature, two rasterizer states, one draw.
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
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            m_PatchLod[index] = 0u;
            m_PatchStitch[index] = 0u;
        }
        m_NearestDistance = 0.0f;
        m_NearestHeight = 0.0f;
        RefreshCounters();
        m_LastResult = 0;
    }

    // ---- the LOD decision -------------------------------------------------------
    //
    // Three passes, each of them cheap enough to run per frame:
    //
    //   1. distance: level = the first band in kLodDistanceMetres (45/90/150 m) that
    //      still covers the 3D distance from the camera to the patch centre - and the
    //      centre is a point on the ground, at the height the shader's wave gives it,
    //      not a point on the y = 0 plane;
    //   2. gradient: a neighbour may be at most one level away (see the stitch rule), so
    //      a patch is refined until `lod <= min(neighbour) + 1` holds everywhere. The
    //      update only ever *lowers* a level number - it refines, never coarsens - so it
    //      terminates (below 0 it cannot go) and it never takes detail away from a patch
    //      the distance rule decided on;
    //   3. mask: each of the four directions is stitched when that neighbour ended up
    //      coarser. One level coarser, never two, because of pass 2 - which is what makes
    //      a single midpoint per odd vertex sufficient.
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
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            m_PatchLod[index] = static_cast<u8>(m_PinnedLod);
        }
        // A uniform grid has no seams: every neighbour is at the same level.
        for (u32 index = 0; index < kPatchCount; ++index) m_PatchStitch[index] = 0u;
        RefreshCounters();
    }

    u32 TerrainPass::NeighbourIndex(u32 index, u32 direction) noexcept
    {
        const u32 px = index % kPatchesPerSide;
        const u32 pz = index / kPatchesPerSide;

        switch (direction)
        {
        case 0u: return ((pz + 1u) < kPatchesPerSide) ? (index + kPatchesPerSide) : kNoNeighbour;
        case 1u: return (pz > 0u) ? (index - kPatchesPerSide) : kNoNeighbour;
        case 2u: return ((px + 1u) < kPatchesPerSide) ? (index + 1u) : kNoNeighbour;
        default: return (px > 0u) ? (index - 1u) : kNoNeighbour;
        }
    }

    f32 TerrainPass::TerrainHeightAt(f32 x, f32 z) noexcept
    {
        // Mirrors TerrainHeight() in Terrain.vs.hlsl:
        //   amplitude * sin(x * fx) * cos(z * fz) + diagonal * sin((x + z) * 2 * fx)
        return (kAmplitude * std::sin(x * kFrequencyX) * std::cos(z * kFrequencyZ)) +
               (kDiagonalAmplitude * std::sin((x + z) * (kFrequencyX * 2.0f)));
    }

    void TerrainPass::UpdateLods(const f32 cameraWorldPosition[3]) noexcept
    {
        // Kept for the trace whether or not the table is recomputed below: the pinned path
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
            // Pinned: the table is already uniform and the counters follow it.
            ApplyPinnedLevel();
            return;
        }

        if (cameraWorldPosition == nullptr)
        {
            // No camera, no distance: the finest level everywhere is the honest default -
            // it is what the ground looks like when nothing has been decided yet.
            for (u32 index = 0; index < kPatchCount; ++index) m_PatchLod[index] = 0u;
            m_NearestDistance = 0.0f;
            m_NearestHeight = 0.0f;
            ComputeStitchMasks();
            RefreshCounters();
            return;
        }

        // 1. Distance from the camera to the patch centre, in 3D and *to the ground*: the
        //    centre's height comes from the same analytic wave the shader displaces the
        //    patch with, so the rule measures to the surface that will be drawn. Hills of
        //    +-5.6 m against a 6 m camera and a 45 m first band make that worth doing:
        //    measuring to y = 0 would understate or overstate the distance by up to a
        //    fifth of the shortest band.
        f32 nearestDistance = 0.0f;
        f32 nearestHeight = 0.0f;
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            const f32 centreX = TerrainDetail::PatchCentreX(index);
            const f32 centreZ = TerrainDetail::PatchCentreZ(index);
            const f32 centreY = TerrainHeightAt(centreX, centreZ);

            // From the frame's eye to this patch's centre - the whole rule in three
            // subtractions. No reference point of the ground's own (its centre, the
            // origin) appears here: a patch's level depends on the camera and on nothing
            // else, which is what makes the level pattern move with the player.
            const f32 dx = centreX - cameraWorldPosition[0];
            const f32 dy = centreY - cameraWorldPosition[1];
            const f32 dz = centreZ - cameraWorldPosition[2];
            const f32 distanceSquared = (dx * dx) + (dy * dy) + (dz * dz);

            // Compared squared: the decision is a threshold, so a square root per patch
            // would buy nothing at all. The bands are walked in order, so a coarse level
            // can never be chosen ahead of the band that covers it.
            u32 lod = 0u;
            while ((lod + 1u) < kLodCount)
            {
                const f32 band = TerrainDetail::LodDistanceMetres(lod);
                if (distanceSquared < (band * band)) break;
                ++lod;
            }
            m_PatchLod[index] = static_cast<u8>(lod);

            const f32 distance = std::sqrt(distanceSquared);
            if ((index == 0u) || (distance < nearestDistance))
            {
                nearestDistance = distance;
                nearestHeight = centreY;
            }
        }
        m_NearestDistance = nearestDistance;
        m_NearestHeight = nearestHeight;

        // 2. Gradient limit: at most one level between neighbours. kLodCount passes are
        //    enough because each pass can only lower a level by the difference the
        //    previous one left, and the ladder is four rungs deep.
        for (u32 pass = 0; pass < kLodCount; ++pass)
        {
            bool changed = false;
            for (u32 index = 0; index < kPatchCount; ++index)
            {
                u32 finestNeighbour = kLodCount;
                for (u32 direction = 0; direction < TerrainDetail::kStitchDirections; ++direction)
                {
                    const u32 neighbour = NeighbourIndex(index, direction);
                    if (neighbour == kNoNeighbour) continue;

                    const u32 neighbourLod = m_PatchLod[neighbour];
                    if (neighbourLod < finestNeighbour) finestNeighbour = neighbourLod;
                }

                if ((finestNeighbour < kLodCount) &&
                    (static_cast<u32>(m_PatchLod[index]) > (finestNeighbour + 1u)))
                {
                    m_PatchLod[index] = static_cast<u8>(finestNeighbour + 1u);
                    changed = true;
                }
            }
            if (!changed) break;
        }

        // 3. Seams.
        ComputeStitchMasks();
        RefreshCounters();
    }

    void TerrainPass::ComputeStitchMasks() noexcept
    {
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            u32 mask = 0u;
            for (u32 direction = 0; direction < TerrainDetail::kStitchDirections; ++direction)
            {
                const u32 neighbour = NeighbourIndex(index, direction);
                if (neighbour == kNoNeighbour) continue;

                const u32 neighbourLod = m_PatchLod[neighbour];
                const u32 myLod = m_PatchLod[index];
                if (neighbourLod > myLod) mask |= kStitchBit(direction);
            }
            m_PatchStitch[index] = static_cast<u8>(mask);
        }
    }

    void TerrainPass::RefreshCounters() noexcept
    {
        for (u32 lod = 0; lod < kLodCount; ++lod) m_PatchCountAtLod[lod] = 0u;

        u32 vertices = 0u;
        u32 triangles = 0u;
        u32 stitched = 0u;
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            const u32 lod = m_PatchLod[index];
            if (lod < kLodCount) ++m_PatchCountAtLod[lod];

            vertices += TerrainDetail::LodVerticesPerPatch(lod);
            triangles += TerrainDetail::LodTrianglesPerPatch(lod);
            for (u32 direction = 0; direction < TerrainDetail::kStitchDirections; ++direction)
            {
                if ((m_PatchStitch[index] & kStitchBit(direction)) != 0u) ++stitched;
            }
        }

        m_VerticesDrawn = vertices;
        m_TrianglesDrawn = triangles;
        m_StitchedEdges = stitched;

        // The stitch rule's precondition, measured on the table the draw will read: one
        // midpoint per odd vertex is enough only while neighbours are at most one level
        // apart, so the largest difference is what the telemetry reports.
        u32 gradient = 0u;
        for (u32 index = 0; index < kPatchCount; ++index)
        {
            const u32 myLod = m_PatchLod[index];
            for (u32 direction = 0; direction < TerrainDetail::kStitchDirections; ++direction)
            {
                const u32 neighbour = NeighbourIndex(index, direction);
                if (neighbour == kNoNeighbour) continue;

                const u32 neighbourLod = m_PatchLod[neighbour];
                const u32 difference = (myLod > neighbourLod) ? (myLod - neighbourLod)
                                                              : (neighbourLod - myLod);
                if (difference > gradient) gradient = difference;
            }
        }
        m_MaxGradient = gradient;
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

        // A patch is exactly its root constants: origin, grid, cell size and stitch
        // mask. GridResolution and CellSize come from the same table on the CPU and in
        // the shader's arithmetic and always multiply out to the patch's 32 m, so a
        // level changes the sampling of one patch and never its share of the ground.
        //
        // b1 once, then one draw per patch with its own seven root constants. The frame
        // block (matrices, camera, colour, wave) is shared by all 64 patches, so it is
        // bound outside the loop; everything that differs between patches is in b0.
        commandList->SetGraphicsRootConstantBufferView(1, frameConstantsGpu);

        for (u32 index = 0; index < kPatchCount; ++index)
        {
            const u32 lod = m_PatchLod[index];

            DrawConstants draw{};
            draw.GridResolution = TerrainDetail::LodQuadsPerPatch(lod);
            draw.VertexCount = TerrainDetail::LodVerticesPerPatch(lod);
            draw.FillMode = m_WireframeEnabled ? 1u : 0u;
            draw.CellSize = TerrainDetail::LodCellSize(lod);
            draw.PatchOriginX = TerrainDetail::PatchOriginX(index);
            draw.PatchOriginZ = TerrainDetail::PatchOriginZ(index);
            draw.StitchMask = m_PatchStitch[index];

            commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);
            commandList->DrawInstanced(draw.VertexCount, 1u, 0u, 0u);
        }
        return true;
    }
}
