#include "03_Renderer/CullPipeline.h"

#include "02_RHI/DxilInfo.h"
#include "01_Core/Diagnostics/StartupTrace.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")

//
// CullPipeline.cpp - root signature, four compute pipeline states and the binding
// order of the two phases.
//
// One root signature serves all four entry points: they differ only in which
// buffers they touch, and a shared signature is what lets the renderer bind the
// whole culling state once per phase instead of once per dispatch.
//

namespace VZ
{
    namespace
    {
        void AppendText(char* out, char* end, const char* text) noexcept
        {
            if (text == nullptr) return;
            while ((*text != '\0') && (out < end)) *out++ = *text++;
            *out = '\0';
        }

        void AppendHex(char* out, char* end, unsigned long value) noexcept
        {
            const char digits[16] = { '0', '1', '2', '3', '4', '5', '6', '7',
                                      '8', '9', 'A', 'B', 'C', 'D', 'E', 'F' };
            if ((end - out) < 11) return;
            *out++ = '0';
            *out++ = 'x';
            for (int shift = 28; shift >= 0; shift -= 4) *out++ = digits[(value >> shift) & 0xFu];
            *out = '\0';
        }

        void AppendNumber(char* out, char* end, u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count++] = static_cast<char>('0' + (value % 10u));
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            while ((count > 0u) && (out < end)) *out++ = digits[--count];
            *out = '\0';
        }

        // The device's highest supported shader model, encoded like
        // DxilShaderModelValue (major << 8 | minor). 0 means "the device would not
        // say", in which case the blob's own header is the only check.
        u32 QueryDeviceShaderModel(ID3D12Device* device) noexcept
        {
            if (device == nullptr) return 0u;

            D3D12_FEATURE_DATA_SHADER_MODEL model{};
            model.HighestShaderModel = D3D_SHADER_MODEL_6_0;
            if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))))
            {
                return 0u;
            }
            return DxilShaderModelValue(static_cast<u32>(model.HighestShaderModel) >> 4u,
                                        static_cast<u32>(model.HighestShaderModel) & 0xFu);
        }
    }

    u32 CullPipeline::GroupCount(u32 objectCount) noexcept
    {
        const u32 groups = (objectCount + kThreadGroupSize - 1u) / kThreadGroupSize;
        return (groups != 0u) ? groups : 1u;
    }

    bool CullPipeline::Initialize(ID3D12Device* device,
                                  const void* cullPhase1Shader, u32 cullPhase1Size,
                                  const void* argumentsPhase1Shader, u32 argumentsPhase1Size,
                                  const void* cullPhase2Shader, u32 cullPhase2Size,
                                  const void* argumentsPhase2Shader, u32 argumentsPhase2Size,
                                  const wchar_t* debugName) noexcept
    {
        Shutdown();

        if (device == nullptr) return false;
        if ((cullPhase1Shader == nullptr) || (cullPhase1Size == 0u)) return false;
        if ((argumentsPhase1Shader == nullptr) || (argumentsPhase1Size == 0u)) return false;
        if ((cullPhase2Shader == nullptr) || (cullPhase2Size == 0u)) return false;
        if ((argumentsPhase2Shader == nullptr) || (argumentsPhase2Size == 0u)) return false;

        // ---- root signature ---------------------------------------------------
        m_LastStep = Step::RootSignature;

        D3D12_DESCRIPTOR_RANGE hiZRange{};
        hiZRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        hiZRange.NumDescriptors = 1;
        hiZRange.BaseShaderRegister = 0;                     // t0: the depth pyramid
        hiZRange.RegisterSpace = 0;
        hiZRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_ROOT_PARAMETER parameters[10] = {};

        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[0].Constants.ShaderRegister = 0;          // b0
        parameters[0].Constants.RegisterSpace = 0;
        parameters[0].Constants.Num32BitValues = kRootConstantCount;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;           // b1
        parameters[1].Descriptor.ShaderRegister = 1;
        parameters[1].Descriptor.RegisterSpace = 0;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[2].DescriptorTable.NumDescriptorRanges = 1;
        parameters[2].DescriptorTable.pDescriptorRanges = &hiZRange;
        parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;           // t1: objects
        parameters[3].Descriptor.ShaderRegister = 1;
        parameters[3].Descriptor.RegisterSpace = 0;
        parameters[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        for (u32 index = 0; index < 6u; ++index)
        {
            D3D12_ROOT_PARAMETER& parameter = parameters[4 + index];
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;           // u0..u5
            parameter.Descriptor.ShaderRegister = index;
            parameter.Descriptor.RegisterSpace = 0;
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 10;
        desc.pParameters = parameters;
        desc.NumStaticSamplers = 0;
        desc.pStaticSamplers = nullptr;
        desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ID3DBlob* blob = nullptr;
        ID3DBlob* error = nullptr;
        HRESULT result = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
        m_LastResult = static_cast<long>(result);

        char* const end = m_LastError + kMaxErrorText - 1;
        m_LastError[0] = '\0';

        if (FAILED(result) || (blob == nullptr))
        {
            AppendText(m_LastError, end, "D3D12SerializeRootSignature(cull) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            if (error != nullptr)
            {
                AppendText(m_LastError, end, ": ");
                AppendText(m_LastError, end, static_cast<const char*>(error->GetBufferPointer()));
                error->Release();
            }
            if (blob != nullptr) blob->Release();
            return false;
        }

        result = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                             IID_PPV_ARGS(&m_RootSignature));
        m_LastResult = static_cast<long>(result);
        blob->Release();
        if (error != nullptr) error->Release();

        if (FAILED(result) || (m_RootSignature == nullptr))
        {
            m_RootSignature = nullptr;
            AppendText(m_LastError, end, "CreateRootSignature(cull) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }

        (void)m_RootSignature->SetName((debugName != nullptr) ? debugName : L"VectorZero Cull Root Signature");

        // ---- pipeline states --------------------------------------------------
        m_LastStep = Step::PipelineState;

        const u32 deviceModel = QueryDeviceShaderModel(device);

        struct BlobSpec
        {
            const void* Data;
            u32 Size;
            const char* Name;
            ID3D12PipelineState** Destination;
        };

        BlobSpec specs[4] = {
            { cullPhase1Shader, cullPhase1Size, "Cull.cs.dxil", &m_Phase1PipelineState },
            { argumentsPhase1Shader, argumentsPhase1Size, "CullArgs.cs.dxil", &m_Phase1ArgumentsPipelineState },
            { cullPhase2Shader, cullPhase2Size, "CullAgain.cs.dxil", &m_Phase2PipelineState },
            { argumentsPhase2Shader, argumentsPhase2Size, "CullArgsAgain.cs.dxil", &m_Phase2ArgumentsPipelineState },
        };

        for (u32 index = 0; index < 4u; ++index)
        {
            const BlobSpec& spec = specs[index];
            const DxilBlobInfo info = DescribeDxilBlob(spec.Data, spec.Size);

            // A stale, truncated or wrongly targeted blob is reported as exactly
            // that, instead of as the E_INVALIDARG the driver would return.
            if (!info.Valid || (info.ShaderKind != static_cast<u32>(DxilShaderKind::Compute)))
            {
                char profile[16] = {};
                m_LastError[0] = '\0';
                AppendText(m_LastError, end, spec.Name);
                AppendText(m_LastError, end, " is not a usable compute blob (");
                AppendText(m_LastError, end, info.Valid ? DxilShaderKindName(info.ShaderKind)
                                                        : ((info.Problem != nullptr) ? info.Problem : "unreadable"));
                AppendText(m_LastError, end, "; ");
                AppendText(m_LastError, end, WriteDxilProfile(info, profile, 16));
                AppendText(m_LastError, end, "); re-cook the shaders");
                m_LastResult = static_cast<long>(E_INVALIDARG);
                return false;
            }

            if ((deviceModel != 0u) && (DxilShaderModelValue(info.Major, info.Minor) > deviceModel))
            {
                m_LastError[0] = '\0';
                AppendText(m_LastError, end, spec.Name);
                AppendText(m_LastError, end, " was cooked for a higher model than the device supports (device SM ");
                AppendNumber(m_LastError, end, (deviceModel >> 8u) & 0x0Fu);
                AppendText(m_LastError, end, ".");
                AppendNumber(m_LastError, end, deviceModel & 0x0Fu);
                AppendText(m_LastError, end, ")");
                m_LastResult = static_cast<long>(E_INVALIDARG);
                return false;
            }

            D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
            pipelineDesc.pRootSignature = m_RootSignature;
            pipelineDesc.CS.pShaderBytecode = spec.Data;
            pipelineDesc.CS.BytecodeLength = spec.Size;
            pipelineDesc.NodeMask = 0;
            pipelineDesc.CachedPSO = {};
            pipelineDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

            const HRESULT createResult = device->CreateComputePipelineState(&pipelineDesc,
                                                                            IID_PPV_ARGS(spec.Destination));
            m_LastResult = static_cast<long>(createResult);
            if (FAILED(createResult) || (*spec.Destination == nullptr))
            {
                *spec.Destination = nullptr;
                char profile[16] = {};
                m_LastError[0] = '\0';
                AppendText(m_LastError, end, "CreateComputePipelineState(");
                AppendText(m_LastError, end, spec.Name);
                AppendText(m_LastError, end, ") failed, hresult=");
                AppendHex(m_LastError, end, static_cast<unsigned long>(createResult));
                AppendText(m_LastError, end, " blob=");
                AppendText(m_LastError, end, WriteDxilProfile(info, profile, 16));
                return false;
            }
        }

        (void)m_Phase1PipelineState->SetName(L"VectorZero Cull Phase 1 PSO");
        (void)m_Phase1ArgumentsPipelineState->SetName(L"VectorZero Cull Args Phase 1 PSO");
        (void)m_Phase2PipelineState->SetName(L"VectorZero Cull Phase 2 PSO");
        (void)m_Phase2ArgumentsPipelineState->SetName(L"VectorZero Cull Args Phase 2 PSO");

        m_LastStep = Step::Ok;
        return true;
    }

    void CullPipeline::Shutdown() noexcept
    {
        ID3D12PipelineState** states[4] = { &m_Phase2ArgumentsPipelineState, &m_Phase2PipelineState,
                                            &m_Phase1ArgumentsPipelineState, &m_Phase1PipelineState };
        for (u32 index = 0; index < 4u; ++index)
        {
            if (*states[index] != nullptr)
            {
                (*states[index])->Release();
                *states[index] = nullptr;
            }
        }

        if (m_RootSignature != nullptr)
        {
            m_RootSignature->Release();
            m_RootSignature = nullptr;
        }

        m_Bindings = Bindings{};
        m_BindingsValid = false;

        m_LastStep = Step::None;
        m_LastResult = 0;
        m_LastError[0] = '\0';
    }

    void CullPipeline::Bind(ID3D12GraphicsCommandList* commandList,
                            const CullConstants& constants,
                            D3D12_GPU_VIRTUAL_ADDRESS frameConstants,
                            D3D12_GPU_DESCRIPTOR_HANDLE hiZTable,
                            D3D12_GPU_VIRTUAL_ADDRESS objects,
                            D3D12_GPU_VIRTUAL_ADDRESS visiblePhase1,
                            D3D12_GPU_VIRTUAL_ADDRESS candidates,
                            D3D12_GPU_VIRTUAL_ADDRESS visiblePhase2,
                            D3D12_GPU_VIRTUAL_ADDRESS counters,
                            D3D12_GPU_VIRTUAL_ADDRESS argumentsPhase1,
                            D3D12_GPU_VIRTUAL_ADDRESS argumentsPhase2) noexcept
    {
        if ((commandList == nullptr) || !IsValid())
        {
            m_BindingsValid = false;
            return;
        }

        m_Bindings.Constants = constants;
        m_Bindings.FrameConstants = frameConstants;
        m_Bindings.HiZTable = hiZTable;
        m_Bindings.Objects = objects;
        m_Bindings.VisiblePhase1 = visiblePhase1;
        m_Bindings.Candidates = candidates;
        m_Bindings.VisiblePhase2 = visiblePhase2;
        m_Bindings.Counters = counters;
        m_Bindings.ArgumentsPhase1 = argumentsPhase1;
        m_Bindings.ArgumentsPhase2 = argumentsPhase2;
        m_BindingsValid = true;

        ApplyBindings(commandList);
    }

    void CullPipeline::ApplyBindings(ID3D12GraphicsCommandList* commandList) const noexcept
    {
        // The root signature goes first, every time. D3D12 declares all root parameter
        // bindings undefined as soon as the root signature changes - and it does change
        // in the middle of a frame: the Hi-Z build records its own compute signature
        // between phase 1 and phase 2. Setting only the pipeline state from there on
        // meant phase 2 and the two argument builders dispatched a PSO built against
        // *this* signature while the *Hi-Z* one was current, which is the debug layer's
        //     EXECUTION ERROR #953: COMMAND_LIST_DISPATCH_ROOT_SIGNATURE_MISMATCH.
        commandList->SetComputeRootSignature(m_RootSignature);
        commandList->SetComputeRoot32BitConstants(0, kRootConstantCount, &m_Bindings.Constants, 0);
        commandList->SetComputeRootConstantBufferView(1, m_Bindings.FrameConstants);
        commandList->SetComputeRootDescriptorTable(2, m_Bindings.HiZTable);
        commandList->SetComputeRootShaderResourceView(3, m_Bindings.Objects);
        commandList->SetComputeRootUnorderedAccessView(4, m_Bindings.VisiblePhase1);
        commandList->SetComputeRootUnorderedAccessView(5, m_Bindings.Candidates);
        commandList->SetComputeRootUnorderedAccessView(6, m_Bindings.VisiblePhase2);
        commandList->SetComputeRootUnorderedAccessView(7, m_Bindings.Counters);
        commandList->SetComputeRootUnorderedAccessView(8, m_Bindings.ArgumentsPhase1);
        commandList->SetComputeRootUnorderedAccessView(9, m_Bindings.ArgumentsPhase2);
    }

    void CullPipeline::DispatchPhase1(ID3D12GraphicsCommandList* commandList, u32 objectCount) noexcept
    {
        if ((commandList == nullptr) || (m_Phase1PipelineState == nullptr) || !m_BindingsValid) return;

        ApplyBindings(commandList);
        commandList->SetPipelineState(m_Phase1PipelineState);
        commandList->Dispatch(GroupCount(objectCount), 1, 1);
    }

    void CullPipeline::BuildArgumentsPhase1(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || (m_Phase1ArgumentsPipelineState == nullptr) || !m_BindingsValid) return;

        ApplyBindings(commandList);

        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.UAV.pResource = nullptr;         // covers the counters and the lists

        commandList->ResourceBarrier(1, &barrier);

        commandList->SetPipelineState(m_Phase1ArgumentsPipelineState);
        commandList->Dispatch(1, 1, 1);
    }

    void CullPipeline::DispatchPhase2(ID3D12GraphicsCommandList* commandList,
                                      u32 candidateCapacity) noexcept
    {
        if ((commandList == nullptr) || (m_Phase2PipelineState == nullptr) || !m_BindingsValid) return;

        ApplyBindings(commandList);

        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.UAV.pResource = nullptr;         // the candidate list the test reads

        commandList->ResourceBarrier(1, &barrier);

        commandList->SetPipelineState(m_Phase2PipelineState);
        commandList->Dispatch(GroupCount(candidateCapacity), 1, 1);
    }

    void CullPipeline::BuildArgumentsPhase2(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || (m_Phase2ArgumentsPipelineState == nullptr) || !m_BindingsValid) return;

        ApplyBindings(commandList);

        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.UAV.pResource = nullptr;

        commandList->ResourceBarrier(1, &barrier);

        commandList->SetPipelineState(m_Phase2ArgumentsPipelineState);
        commandList->Dispatch(1, 1, 1);
    }
}
