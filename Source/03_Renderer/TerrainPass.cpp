#include "03_Renderer/TerrainPass.h"

#if defined(_MSC_VER)
#include <windows.h>        // HRESULT/E_FAIL, and the same order PipelineState.cpp uses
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
        m_Lod = 0u;
        m_Enabled = true;
        m_LastResult = 0;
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

        // The level of detail is exactly this: the two numbers the shader enumerates
        // the grid from. GridResolution and CellSize are derived from the same table on
        // the CPU and in the shader's arithmetic, and their product is the patch's 256 m
        // at every level, so switching levels changes the sampling and not the ground.
        DrawConstants draw{};
        draw.GridResolution = GridResolution();
        draw.VertexCount = VertexCount();
        draw.FillMode = m_WireframeEnabled ? 1u : 0u;
        draw.CellSize = CellSize();
        draw.HalfExtent = kHalfExtent;
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);
        commandList->SetGraphicsRootConstantBufferView(1, frameConstantsGpu);

        commandList->DrawInstanced(VertexCount(), 1u, 0u, 0u);
        return true;
    }
}
