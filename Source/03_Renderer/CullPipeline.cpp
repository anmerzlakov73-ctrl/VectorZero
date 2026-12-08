#include "03_Renderer/CullPipeline.h"

//
// CullPipeline.cpp - root signature, compute pipeline state and the dispatch.
//
// Root parameters, in the order Cull.hlsl declares them:
//
//   [0] 32-bit constants, b0  - the six planes and the three counts (28 DWORDs)
//   [1] root SRV,        t0  - the camera-relative object array
//   [2] root UAV,        u0  - the compacted visible list
//   [3] root UAV,        u1  - the counter pair (visible count, append index)
//   [4] root UAV,        u2  - the D3D12_DRAW_ARGUMENTS ExecuteIndirect reads
//
// Every failure keeps the serialiser's own text: a root signature refused with
// E_INVALIDARG and nothing else is untraceable, and this is exactly the layer
// where the reasons ("root parameter N is invalid") live.
//

namespace VZ
{
    namespace
    {
        void CopyErrorText(char* destination, u32 capacity, const char* source) noexcept
        {
            if ((destination == nullptr) || (capacity == 0u)) return;

            u32 index = 0;
            if (source != nullptr)
            {
                for (; (source[index] != '\0') && (index < (capacity - 1u)); ++index)
                {
                    destination[index] = source[index];
                }
            }
            destination[index] = '\0';
        }
    }

    u32 CullPipeline::GroupCount(u32 objectCount) noexcept
    {
        const u32 groups = (objectCount + kThreadGroupSize - 1u) / kThreadGroupSize;

        // D3D12 allows at most 65535 groups per dimension; the object count would
        // have to exceed four million to reach this, but a clamp keeps a future
        // scene size from turning into a device removal.
        return (groups > 65535u) ? 65535u : groups;
    }

    bool CullPipeline::Initialize(ID3D12Device* device,
                                  const void* cullShader,
                                  u32 cullShaderSize,
                                  const void* argumentsShader,
                                  u32 argumentsShaderSize,
                                  const wchar_t* debugName) noexcept
    {
        Shutdown();

        if ((device == nullptr) || (cullShader == nullptr) || (cullShaderSize == 0u))
        {
            m_LastStep = Step::RootSignature;
            return false;
        }

        // ---- root signature ---------------------------------------------------
        m_LastStep = Step::RootSignature;

        D3D12_ROOT_PARAMETER parameters[5] = {};

        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[0].Constants.ShaderRegister = 0;         // b0
        parameters[0].Constants.RegisterSpace = 0;
        parameters[0].Constants.Num32BitValues = kRootConstantCount;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[1].Descriptor.ShaderRegister = 0;        // t0
        parameters[1].Descriptor.RegisterSpace = 0;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[2].Descriptor.ShaderRegister = 0;        // u0
        parameters[2].Descriptor.RegisterSpace = 0;
        parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[3] = parameters[2];
        parameters[3].Descriptor.ShaderRegister = 1;        // u1

        parameters[4] = parameters[2];
        parameters[4].Descriptor.ShaderRegister = 2;        // u2

        D3D12_ROOT_SIGNATURE_DESC signatureDesc{};
        signatureDesc.NumParameters = 5;
        signatureDesc.pParameters = parameters;
        signatureDesc.NumStaticSamplers = 0;
        signatureDesc.pStaticSamplers = nullptr;
        // No input assembler flags: this is a compute signature. The shader stages
        // are not restricted either way - a compute root signature is only bound to
        // a compute pipeline state.
        signatureDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ID3DBlob* signatureBlob = nullptr;
        ID3DBlob* errorBlob = nullptr;

        HRESULT result = D3D12SerializeRootSignature(&signatureDesc,
                                                     D3D_ROOT_SIGNATURE_VERSION_1,
                                                     &signatureBlob,
                                                     &errorBlob);
        m_LastResult = static_cast<long>(result);

        if (FAILED(result) || (signatureBlob == nullptr))
        {
            if (errorBlob != nullptr)
            {
                CopyErrorText(m_LastError, kMaxErrorText,
                              static_cast<const char*>(errorBlob->GetBufferPointer()));
                errorBlob->Release();
            }
            if (signatureBlob != nullptr) signatureBlob->Release();
            return false;
        }

        result = device->CreateRootSignature(0,
                                             signatureBlob->GetBufferPointer(),
                                             signatureBlob->GetBufferSize(),
                                             IID_PPV_ARGS(&m_RootSignature));
        signatureBlob->Release();
        if (errorBlob != nullptr) errorBlob->Release();

        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_RootSignature == nullptr))
        {
            m_RootSignature = nullptr;
            CopyErrorText(m_LastError, kMaxErrorText, "CreateRootSignature refused the culling signature");
            return false;
        }

        if (debugName != nullptr) m_RootSignature->SetName(debugName);

        // ---- compute pipeline state -------------------------------------------
        m_LastStep = Step::PipelineState;

        D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
        pipelineDesc.pRootSignature = m_RootSignature;
        pipelineDesc.CS.pShaderBytecode = cullShader;
        pipelineDesc.CS.BytecodeLength = cullShaderSize;
        pipelineDesc.NodeMask = 0;
        pipelineDesc.CachedPSO = {};
        pipelineDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

        // The argument builder runs as a second dispatch with the same signature
        // and the same bindings, so it lives in its own PSO rather than in a
        // second root signature.
        if ((argumentsShader != nullptr) && (argumentsShaderSize > 0u))
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC argumentsDesc = pipelineDesc;
            argumentsDesc.CS.pShaderBytecode = argumentsShader;
            argumentsDesc.CS.BytecodeLength = argumentsShaderSize;

            m_LastResult = static_cast<long>(device->CreateComputePipelineState(
                &argumentsDesc, IID_PPV_ARGS(&m_ArgumentsPipelineState)));
            if (FAILED(m_LastResult) || (m_ArgumentsPipelineState == nullptr))
            {
                m_ArgumentsPipelineState = nullptr;
                CopyErrorText(m_LastError, kMaxErrorText,
                              "CreateComputePipelineState refused CullArgs.cs (the argument builder)");
                return false;
            }
        }

        result = device->CreateComputePipelineState(&pipelineDesc, IID_PPV_ARGS(&m_PipelineState));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_PipelineState == nullptr))
        {
            m_PipelineState = nullptr;
            CopyErrorText(m_LastError, kMaxErrorText,
                          "CreateComputePipelineState refused Cull.cs (the frustum culler)");
            return false;
        }

        m_LastStep = Step::Ok;
        return true;
    }

    void CullPipeline::Shutdown() noexcept
    {
        if (m_ArgumentsPipelineState != nullptr)
        {
            m_ArgumentsPipelineState->Release();
            m_ArgumentsPipelineState = nullptr;
        }
        if (m_PipelineState != nullptr)
        {
            m_PipelineState->Release();
            m_PipelineState = nullptr;
        }
        if (m_RootSignature != nullptr)
        {
            m_RootSignature->Release();
            m_RootSignature = nullptr;
        }

        m_LastStep = Step::None;
        m_LastResult = 0;
        m_LastError[0] = '\0';
    }

    void CullPipeline::Dispatch(ID3D12GraphicsCommandList* commandList,
                                const CullConstants& constants,
                                D3D12_GPU_VIRTUAL_ADDRESS objects,
                                D3D12_GPU_VIRTUAL_ADDRESS visible,
                                D3D12_GPU_VIRTUAL_ADDRESS counter,
                                D3D12_GPU_VIRTUAL_ADDRESS arguments) const noexcept
    {
        if ((commandList == nullptr) || !IsValid()) return;

        commandList->SetComputeRootSignature(m_RootSignature);
        commandList->SetComputeRoot32BitConstants(0, kRootConstantCount, &constants, 0);
        commandList->SetComputeRootShaderResourceView(1, objects);
        commandList->SetComputeRootUnorderedAccessView(2, visible);
        commandList->SetComputeRootUnorderedAccessView(3, counter);
        commandList->SetComputeRootUnorderedAccessView(4, arguments);

        // ---- pass 1: frustum cull -------------------------------------------
        commandList->SetPipelineState(m_PipelineState);

        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.UAV.pResource = nullptr;      // global: covers counter and visible list

        commandList->Dispatch(GroupCount(constants.ObjectCount), 1, 1);

        // The argument builder reads the counter the first pass just wrote.
        commandList->ResourceBarrier(1, &barrier);

        // ---- pass 2: draw arguments -----------------------------------------
        if (m_ArgumentsPipelineState != nullptr)
        {
            commandList->SetPipelineState(m_ArgumentsPipelineState);
            commandList->Dispatch(1, 1, 1);
        }
    }
}
