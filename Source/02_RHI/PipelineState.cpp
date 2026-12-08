#include "02_RHI/PipelineState.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// PipelineState.cpp - D3D12_GRAPHICS_PIPELINE_STATE_DESC with
// InputLayout = {0, nullptr}.
//
// Rasterizer: solid fill; CullMode and the winding convention come from
// PipelineDesc. The engine is left-handed, so FrontCounterClockwise = FALSE means
// "front faces run clockwise as seen from outside", i.e. the right-hand-rule
// normal of a front face points away from the object.
// Blend and depth-stencil states are the simple single-target defaults.
//

namespace VZ
{
    namespace Rhi
    {
        bool PipelineState::Initialize(ID3D12Device* device,
                                      ID3D12RootSignature* rootSignature,
                                      const PipelineDesc& desc,
                                      const wchar_t* debugName) noexcept
        {
            Shutdown();

            if ((device == nullptr) || (rootSignature == nullptr)) return false;
            if ((desc.VertexShaderBytecode == nullptr) || (desc.VertexShaderSize == 0)) return false;
            if ((desc.PixelShaderBytecode == nullptr) || (desc.PixelShaderSize == 0)) return false;

            D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
            pso.pRootSignature = rootSignature;

            // Vertex pulling: the IA has no vertex buffers to describe.
            pso.InputLayout = { nullptr, 0 };
            // SV_VertexID enumeration only; no index buffer either.
            pso.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
            pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;

            pso.VS = { desc.VertexShaderBytecode, static_cast<SIZE_T>(desc.VertexShaderSize) };
            pso.PS = { desc.PixelShaderBytecode, static_cast<SIZE_T>(desc.PixelShaderSize) };

            pso.DSVFormat = desc.DepthEnable ? desc.DepthStencilFormat : DXGI_FORMAT_UNKNOWN;

            pso.RasterizerState.FillMode = desc.Wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
            pso.RasterizerState.CullMode = desc.CullMode;
            pso.RasterizerState.FrontCounterClockwise = desc.FrontCounterClockwise ? TRUE : FALSE;
            pso.RasterizerState.DepthBias = D3D12_DEFAULT_DEPTH_BIAS;
            pso.RasterizerState.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
            pso.RasterizerState.SlopeScaledDepthBias = D3D12_DEFAULT_SLOPE_SCALED_DEPTH_BIAS;
            pso.RasterizerState.DepthClipEnable = TRUE;
            pso.RasterizerState.MultisampleEnable = FALSE;
            pso.RasterizerState.AntialiasedLineEnable = FALSE;
            pso.RasterizerState.ForcedSampleCount = 0;
            pso.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

            pso.BlendState.AlphaToCoverageEnable = FALSE;
            pso.BlendState.IndependentBlendEnable = FALSE;
            pso.BlendState.RenderTarget[0].BlendEnable = FALSE;
            pso.BlendState.RenderTarget[0].LogicOpEnable = FALSE;
            pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
            pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ZERO;
            pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
            pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
            pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
            pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
            pso.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
            pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

            pso.DepthStencilState.DepthEnable = desc.DepthEnable ? TRUE : FALSE;
            pso.DepthStencilState.DepthWriteMask = desc.DepthEnable ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
            pso.DepthStencilState.DepthFunc = desc.DepthFunc;
            pso.DepthStencilState.StencilEnable = FALSE;
            pso.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
            pso.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_WRITE_MASK;
            pso.DepthStencilState.FrontFace.StencilFailOp = D3D12_STENCIL_OP_KEEP;
            pso.DepthStencilState.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_KEEP;
            pso.DepthStencilState.FrontFace.StencilPassOp = D3D12_STENCIL_OP_KEEP;
            pso.DepthStencilState.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
            pso.DepthStencilState.BackFace = pso.DepthStencilState.FrontFace;

            pso.SampleMask = UINT_MAX;
            pso.SampleDesc.Count = 1;
            pso.SampleDesc.Quality = 0;
            pso.NodeMask = 0;
            pso.CachedPSO = { nullptr, 0 };
            pso.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

            if (desc.RenderTargetFormat != DXGI_FORMAT_UNKNOWN)
            {
                pso.NumRenderTargets = 1;
                pso.RTVFormats[0] = desc.RenderTargetFormat;
            }

            m_LastResult = static_cast<long>(device->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&m_PipelineState)));
            if (FAILED(static_cast<HRESULT>(m_LastResult)))
            {
                m_PipelineState = nullptr;
                return false;
            }

            if (debugName != nullptr) (void)m_PipelineState->SetName(debugName);
            return true;
        }

        void PipelineState::Shutdown() noexcept
        {
            if (m_PipelineState != nullptr)
            {
                m_PipelineState->Release();
                m_PipelineState = nullptr;
            }
        }
    }
}
