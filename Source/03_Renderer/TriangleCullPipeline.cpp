#include "03_Renderer/TriangleCullPipeline.h"

#include "01_Core/Diagnostics/StartupTrace.h"
#include "02_RHI/DxilInfo.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")

//
// TriangleCullPipeline.cpp - root signature, three compute pipeline states, and
// the binding order that keeps them from dispatching against the wrong signature.
//
// The root signature is built by hand rather than through 02_RHI/RootSignature.h:
// that class describes the *mesh* signature (root constants, a CBV, an optional
// unbounded SRV table) and the culling passes need a different layout - two root
// constants blocks, ten root descriptors and no table. CullPipeline.cpp does the
// same, for the same reason.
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
    }

    u32 TriangleCullPipeline::GroupCount(u32 threadCount) noexcept
    {
        const u32 groups = (threadCount + kThreadGroupSize - 1u) / kThreadGroupSize;
        return (groups != 0u) ? groups : 1u;
    }

    bool TriangleCullPipeline::Initialize(ID3D12Device* device,
                                          const void* coneShader, u32 coneSize,
                                          const void* triangleShader, u32 triangleSize,
                                          const void* argumentsShader, u32 argumentsSize,
                                          const wchar_t* debugName) noexcept
    {
        Shutdown();

        if (device == nullptr) return false;
        if ((coneShader == nullptr) || (coneSize == 0u)) return false;
        if ((triangleShader == nullptr) || (triangleSize == 0u)) return false;
        if ((argumentsShader == nullptr) || (argumentsSize == 0u)) return false;

        m_LastError[0] = '\0';
        char* const end = m_LastError + kMaxErrorText - 1;

        // ---- root signature ---------------------------------------------------
        m_LastStep = Step::RootSignature;

        D3D12_ROOT_PARAMETER parameters[11] = {};

        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;   // b0
        parameters[0].Constants.ShaderRegister = 0;
        parameters[0].Constants.RegisterSpace = 0;
        parameters[0].Constants.Num32BitValues = kRootConstantCount;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;               // b1
        parameters[1].Descriptor.ShaderRegister = 1;
        parameters[1].Descriptor.RegisterSpace = 0;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        // t0..t4: objects, visible list, mesh indices, mesh vertices, meshlets.
        for (u32 index = 0; index < 5u; ++index)
        {
            D3D12_ROOT_PARAMETER& parameter = parameters[2 + index];
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            parameter.Descriptor.ShaderRegister = index;
            parameter.Descriptor.RegisterSpace = 0;
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }

        // u0..u3: cluster list, triangle stream, counters, draw arguments.
        for (u32 index = 0; index < 4u; ++index)
        {
            D3D12_ROOT_PARAMETER& parameter = parameters[7 + index];
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            parameter.Descriptor.ShaderRegister = index;
            parameter.Descriptor.RegisterSpace = 0;
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 11;
        desc.pParameters = parameters;
        desc.NumStaticSamplers = 0;
        desc.pStaticSamplers = nullptr;
        desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ID3DBlob* blob = nullptr;
        ID3DBlob* error = nullptr;
        HRESULT result = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
        m_LastResult = static_cast<long>(result);

        if (FAILED(result) || (blob == nullptr))
        {
            AppendText(m_LastError, end, "D3D12SerializeRootSignature(triangle cull) failed, hresult=");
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
            AppendText(m_LastError, end, "CreateRootSignature(triangle cull) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }

        (void)m_RootSignature->SetName((debugName != nullptr) ? debugName
                                                             : L"VectorZero Triangle Cull Root Signature");

        // ---- pipeline states ---------------------------------------------------
        m_LastStep = Step::PipelineState;

        struct BlobSpec
        {
            const void* Data;
            u32 Size;
            const char* Name;
            ID3D12PipelineState** Destination;
        };

        BlobSpec specs[3] = {
            { coneShader, coneSize, "ConeCull.cs.dxil", &m_ConePipelineState },
            { triangleShader, triangleSize, "TriangleCull.cs.dxil", &m_TrianglePipelineState },
            { argumentsShader, argumentsSize, "TriangleArgs.cs.dxil", &m_ArgumentsPipelineState },
        };

        for (u32 index = 0; index < 3u; ++index)
        {
            const BlobSpec& spec = specs[index];

            // A stale or wrongly targeted blob is reported as exactly that instead of
            // as the E_INVALIDARG the driver would return.
            const DxilBlobInfo info = DescribeDxilBlob(spec.Data, spec.Size);
            if (!info.Valid || (info.ShaderKind != static_cast<u32>(DxilShaderKind::Compute)))
            {
                m_LastError[0] = '\0';
                AppendText(m_LastError, end, spec.Name);
                AppendText(m_LastError, end, " is not a usable compute blob (");
                AppendText(m_LastError, end, info.Valid
                                                ? DxilShaderKindName(info.ShaderKind)
                                                : ((info.Problem != nullptr) ? info.Problem : "unreadable"));
                AppendText(m_LastError, end, "); re-cook the shaders");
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
                m_LastError[0] = '\0';
                AppendText(m_LastError, end, "CreateComputePipelineState(");
                AppendText(m_LastError, end, spec.Name);
                AppendText(m_LastError, end, ") failed, hresult=");
                AppendHex(m_LastError, end, static_cast<unsigned long>(createResult));
                return false;
            }
        }

        (void)m_ConePipelineState->SetName(L"VectorZero Cone Cull PSO");
        (void)m_TrianglePipelineState->SetName(L"VectorZero Triangle Cull PSO");
        (void)m_ArgumentsPipelineState->SetName(L"VectorZero Triangle Args PSO");

        m_LastStep = Step::Ok;
        return true;
    }

    void TriangleCullPipeline::Shutdown() noexcept
    {
        ID3D12PipelineState** states[3] = { &m_ArgumentsPipelineState, &m_TrianglePipelineState,
                                            &m_ConePipelineState };
        for (u32 index = 0; index < 3u; ++index)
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

        m_Constants = Constants{};
        m_Resources = Resources{};
        m_Bound = false;

        m_LastStep = Step::None;
        m_LastResult = 0;
        m_LastError[0] = '\0';
    }

    void TriangleCullPipeline::Bind(ID3D12GraphicsCommandList* commandList,
                                    const Constants& constants,
                                    const Resources& resources) noexcept
    {
        if ((commandList == nullptr) || !IsValid())
        {
            m_Bound = false;
            return;
        }

        m_Constants = constants;
        m_Resources = resources;
        m_Bound = true;

        ApplyBindings(commandList);
    }

    void TriangleCullPipeline::ApplyBindings(ID3D12GraphicsCommandList* commandList) const noexcept
    {
        // Signature first, then every parameter it describes. Anything left bound
        // from the instance culling pass or the Hi-Z build is invalid from this call
        // on, and a Dispatch against the wrong signature is what the debug layer
        // reports as COMMAND_LIST_DISPATCH_ROOT_SIGNATURE_MISMATCH.
        commandList->SetComputeRootSignature(m_RootSignature);
        commandList->SetComputeRoot32BitConstants(0, kRootConstantCount, &m_Constants, 0);
        commandList->SetComputeRootConstantBufferView(1, m_Resources.FrameConstants);
        commandList->SetComputeRootShaderResourceView(2, m_Resources.Objects);
        commandList->SetComputeRootShaderResourceView(3, m_Resources.Visible);
        commandList->SetComputeRootShaderResourceView(4, m_Resources.Indices);
        commandList->SetComputeRootShaderResourceView(5, m_Resources.Vertices);
        commandList->SetComputeRootShaderResourceView(6, m_Resources.Meshlets);
        commandList->SetComputeRootUnorderedAccessView(7, m_Resources.ClusterList);
        commandList->SetComputeRootUnorderedAccessView(8, m_Resources.Stream);
        commandList->SetComputeRootUnorderedAccessView(9, m_Resources.Counters);
        commandList->SetComputeRootUnorderedAccessView(10, m_Resources.Arguments);
    }

    void TriangleCullPipeline::DispatchCone(ID3D12GraphicsCommandList* commandList,
                                            u32 threadCount) noexcept
    {
        if ((commandList == nullptr) || (m_ConePipelineState == nullptr) || !m_Bound) return;

        ApplyBindings(commandList);
        commandList->SetPipelineState(m_ConePipelineState);
        commandList->Dispatch(GroupCount(threadCount), 1, 1);
    }

    void TriangleCullPipeline::DispatchTriangles(ID3D12GraphicsCommandList* commandList,
                                                 u32 threadCount) noexcept
    {
        if ((commandList == nullptr) || (m_TrianglePipelineState == nullptr) || !m_Bound) return;

        ApplyBindings(commandList);
        commandList->SetPipelineState(m_TrianglePipelineState);
        commandList->Dispatch(GroupCount(threadCount), 1, 1);
    }

    void TriangleCullPipeline::DispatchArguments(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || (m_ArgumentsPipelineState == nullptr) || !m_Bound) return;

        ApplyBindings(commandList);
        commandList->SetPipelineState(m_ArgumentsPipelineState);
        commandList->Dispatch(1, 1, 1);
    }
}
