#include "02_RHI/RootSignature.h"

#if defined(_MSC_VER)
#include <windows.h>
#include <d3dcommon.h>
#include <wrl/client.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// RootSignature.cpp - serialises the root signature through
// D3D12SerializeRootSignature (still exported by d3d12.dll) and hands the blob to
// CreateRootSignature.
//
// The error blob is released unconditionally; when serialisation fails its text
// is dropped here rather than propagated, because the RHI has no logging channel
// yet - the HRESULT-driven S_OK/S_FALSE return is what callers act on.
//

namespace VZ
{
    namespace Rhi
    {
        bool RootSignature::Initialize(ID3D12Device* device,
                                       u32 rootConstantCount,
                                       bool withRootConstantBuffer,
                                       const wchar_t* debugName) noexcept
        {
            Shutdown();

            if (device == nullptr) return false;
            if ((rootConstantCount == 0) || (rootConstantCount > kMaxRootConstants)) return false;

#if !defined(_MSC_VER)
            (void)debugName;
            return false;
#else
            D3D12_ROOT_PARAMETER parameters[2] = {};

            // [0] b0 - 32-bit root constants (per-draw scalars).
            parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameters[0].Constants.ShaderRegister = 0;
            parameters[0].Constants.RegisterSpace = 0;
            parameters[0].Constants.Num32BitValues = rootConstantCount;
            parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

            // [1] b1 - root CBV (per-frame matrices in the upload ring).
            parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
            parameters[1].Descriptor.ShaderRegister = 1;
            parameters[1].Descriptor.RegisterSpace = 0;
            parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

            D3D12_ROOT_SIGNATURE_DESC desc{};
            desc.NumParameters = withRootConstantBuffer ? 2u : 1u;
            desc.pParameters = parameters;
            desc.NumStaticSamplers = 0;
            desc.pStaticSamplers = nullptr;
            // The bindless shaders index ResourceDescriptorHeap/SamplerDescriptorHeap
            // directly. D3D12 rejects the PSO unless the matching flags are set here
            // ("Root Signature doesn't match Vertex Shader: Shader uses resource
            // descriptor heap indexing, but root signature is missing the
            // CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED flag"), and E_INVALIDARG is all the
            // non-debug-layer build would report.
            desc.Flags = static_cast<D3D12_ROOT_SIGNATURE_FLAGS>(
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED);

            ID3DBlob* signatureBlob = nullptr;
            ID3DBlob* errorBlob = nullptr;

            const HRESULT serializeResult = D3D12SerializeRootSignature(&desc,
                                                                        D3D_ROOT_SIGNATURE_VERSION_1,
                                                                        &signatureBlob,
                                                                        &errorBlob);

            if (errorBlob != nullptr) errorBlob->Release();

            if (FAILED(serializeResult) || (signatureBlob == nullptr))
            {
                if (signatureBlob != nullptr) signatureBlob->Release();
                return false;
            }

            const HRESULT createResult = device->CreateRootSignature(0,
                                                                     signatureBlob->GetBufferPointer(),
                                                                     signatureBlob->GetBufferSize(),
                                                                     IID_PPV_ARGS(&m_RootSignature));
            signatureBlob->Release();

            if (FAILED(createResult))
            {
                m_RootSignature = nullptr;
                return false;
            }

            if (debugName != nullptr) (void)m_RootSignature->SetName(debugName);

            m_RootConstantCount = rootConstantCount;
            m_HasRootConstantBuffer = withRootConstantBuffer;
            return true;
#endif
        }

        void RootSignature::Shutdown() noexcept
        {
            if (m_RootSignature != nullptr)
            {
                m_RootSignature->Release();
                m_RootSignature = nullptr;
            }
            m_RootConstantCount = 0;
            m_HasRootConstantBuffer = false;
        }
    }
}
