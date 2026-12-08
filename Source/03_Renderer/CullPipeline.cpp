#include "03_Renderer/CullPipeline.h"

#include "02_RHI/DxilInfo.h"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <d3d12sdklayers.h>
#endif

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
        // What the device itself claims to support. A blob compiled for a higher
        // model than this is refused with the same E_INVALIDARG as a broken
        // signature, so the two numbers have to be printed together.
        u32 DeviceShaderModel(ID3D12Device* device) noexcept
        {
            if (device == nullptr) return 0u;

            D3D12_FEATURE_DATA_SHADER_MODEL model{};
            model.HighestShaderModel = D3D_SHADER_MODEL_6_6;
            if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))))
            {
                return 0u;
            }
            return DxilShaderModelValue(static_cast<u32>(model.HighestShaderModel >> 4u) & 0x0Fu,
                                        static_cast<u32>(model.HighestShaderModel) & 0x0Fu);
        }

        void AppendAscii(char* destination, u32 capacity, u32& length, const char* source) noexcept
        {
            if ((destination == nullptr) || (capacity == 0u) || (source == nullptr)) return;
            for (u32 index = 0; (source[index] != '\0') && (length < (capacity - 1u)); ++index)
            {
                destination[length] = source[index];
                ++length;
            }
            destination[length] = '\0';
        }

        void AppendHex(char* destination, u32 capacity, u32& length, u64 value) noexcept
        {
            static const char kDigits[] = "0123456789ABCDEF";
            char text[19] = {};
            u32 count = 0;
            do
            {
                text[count] = kDigits[value & 0xFu];
                ++count;
                value >>= 4u;
            }
            while ((value != 0u) && (count < 16u));
            text[count] = '\0';

            AppendAscii(destination, capacity, length, "0x");
            while (count > 0u)
            {
                --count;
                const char one[2] = { text[count], '\0' };
                AppendAscii(destination, capacity, length, one);
            }
        }

        void AppendNumber(char* destination, u32 capacity, u32& length, u32 value) noexcept
        {
            char digits[11] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 10u));

            while (count > 0u)
            {
                --count;
                const char one[2] = { digits[count], '\0' };
                AppendAscii(destination, capacity, length, one);
            }
        }

        // The debug layer knows why CreateComputePipelineState returned E_INVALIDARG
        // and the HRESULT does not. Debug builds only: the interface is not part of
        // a release runtime.
        void AppendDebugLayerMessages(ID3D12Device* device, char* destination, u32 capacity) noexcept
        {
#if defined(_MSC_VER) && defined(_DEBUG)
            if ((device == nullptr) || (destination == nullptr) || (capacity == 0u)) return;

            ID3D12InfoQueue* queue = nullptr;
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(&queue))) || (queue == nullptr)) return;

            const UINT64 stored = queue->GetNumStoredMessages();
            constexpr UINT64 kMessageLimit = 6;
            const UINT64 first = (stored > kMessageLimit) ? (stored - kMessageLimit) : 0ull;

            u32 length = 0;
            while ((length < capacity) && (destination[length] != '\0')) ++length;

            // One static scratch buffer, like SceneRenderer's dump: this is a
            // failure path, and it must not be the thing that fails.
            alignas(16) static unsigned char messageBuffer[2048];

            for (UINT64 index = first; index < stored; ++index)
            {
                SIZE_T size = 0;
                if (FAILED(queue->GetMessage(index, nullptr, &size)) || (size == 0u)) continue;
                if (size > sizeof(messageBuffer)) continue;

                auto* message = reinterpret_cast<D3D12_MESSAGE*>(messageBuffer);
                if (FAILED(queue->GetMessage(index, message, &size))) continue;
                if ((message->pDescription == nullptr) || (message->Severity > D3D12_MESSAGE_SEVERITY_WARNING)) continue;

                AppendAscii(destination, capacity, length, " | debug layer: ");
                AppendAscii(destination, capacity, length, message->pDescription);
            }

            queue->ClearStoredMessages();
            queue->Release();
#else
            (void)device;
            (void)destination;
            (void)capacity;
#endif
        }

        // Builds "Cull.cs.dxil is vs_6_0, not a compute shader" style text, then the
        // device model, then the debug layer. Everything a support call needs.
        void DescribeRefusal(char* destination,
                             u32 capacity,
                             const char* fileName,
                             const DxilBlobInfo& info,
                             u32 deviceModel,
                             HRESULT result,
                             ID3D12Device* device) noexcept
        {
            if ((destination == nullptr) || (capacity == 0u)) return;
            destination[0] = '\0';

            u32 length = 0;
            AppendAscii(destination, capacity, length, fileName);
            AppendAscii(destination, capacity, length, ": CreateComputePipelineState refused (HRESULT ");
            AppendHex(destination, capacity, length, static_cast<u32>(result));
            AppendAscii(destination, capacity, length, ")");

            if (info.Valid)
            {
                char profile[16] = {};
                AppendAscii(destination, capacity, length, "; blob is ");
                AppendAscii(destination, capacity, length, WriteDxilProfile(info, profile, 16));
            }
            else
            {
                AppendAscii(destination, capacity, length, "; blob does not describe a shader model (");
                AppendAscii(destination, capacity, length, (info.Problem != nullptr) ? info.Problem : "unknown");
                AppendAscii(destination, capacity, length, ")");
            }

            AppendAscii(destination, capacity, length, ", device supports ");
            AppendAscii(destination, capacity, length, "SM ");
            AppendNumber(destination, capacity, length, (deviceModel >> 8u) & 0x0Fu);
            AppendAscii(destination, capacity, length, ".");
            AppendNumber(destination, capacity, length, deviceModel & 0x0Fu);

            AppendDebugLayerMessages(device, destination, capacity);
        }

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

        // ---- blob sanity, before the driver is asked anything -----------------
        // CreateComputePipelineState answers E_INVALIDARG for "wrong shader model",
        // "not a compute shader", "truncated blob" and "driver does not like it"
        // alike, so the blob is read here first: a stale or mismatched cook then
        // reports itself instead of hiding behind the driver.
        const DxilBlobInfo cullInfo = DescribeDxilBlob(cullShader, cullShaderSize);
        const DxilBlobInfo argumentsInfo = DescribeDxilBlob(argumentsShader, argumentsShaderSize);
        const u32 deviceModel = DeviceShaderModel(device);

        m_LastStep = Step::PipelineState;

        if (!cullInfo.Valid)
        {
            u32 length = 0;
            m_LastError[0] = '\0';
            AppendAscii(m_LastError, kMaxErrorText, length, "Cull.cs.dxil is not a usable DXIL blob (");
            AppendAscii(m_LastError, kMaxErrorText, length,
                        (cullInfo.Problem != nullptr) ? cullInfo.Problem : "unknown");
            AppendAscii(m_LastError, kMaxErrorText, length, "); re-cook the shaders (05_AssetCooker)");
            m_LastResult = static_cast<long>(E_INVALIDARG);
            return false;
        }

        if (cullInfo.ShaderKind != static_cast<u32>(DxilShaderKind::Compute))
        {
            u32 length = 0;
            char profile[16] = {};
            m_LastError[0] = '\0';
            AppendAscii(m_LastError, kMaxErrorText, length, "Cull.cs.dxil is ");
            AppendAscii(m_LastError, kMaxErrorText, length, WriteDxilProfile(cullInfo, profile, 16));
            AppendAscii(m_LastError, kMaxErrorText, length,
                        ", not a compute shader: the manifest entry and the blob do not match");
            m_LastResult = static_cast<long>(E_INVALIDARG);
            return false;
        }

        if ((deviceModel != 0u) &&
            (DxilShaderModelValue(cullInfo.Major, cullInfo.Minor) > deviceModel))
        {
            u32 length = 0;
            m_LastError[0] = '\0';
            AppendAscii(m_LastError, kMaxErrorText, length, "Cull.cs.dxil was cooked for a higher model than the device supports (");
            AppendAscii(m_LastError, kMaxErrorText, length, "device SM ");
            AppendNumber(m_LastError, kMaxErrorText, length, (deviceModel >> 8u) & 0x0Fu);
            AppendAscii(m_LastError, kMaxErrorText, length, ".");
            AppendNumber(m_LastError, kMaxErrorText, length, deviceModel & 0x0Fu);
            AppendAscii(m_LastError, kMaxErrorText, length, "); the manifest must target a supported profile");
            m_LastResult = static_cast<long>(E_INVALIDARG);
            return false;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
        pipelineDesc.pRootSignature = m_RootSignature;
        pipelineDesc.CS.pShaderBytecode = cullShader;
        pipelineDesc.CS.BytecodeLength = cullShaderSize;
        pipelineDesc.NodeMask = 0;
        pipelineDesc.CachedPSO = {};
        pipelineDesc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

        // The frustum culler is created first: it is the shader the frame cannot do
        // without, so if the device refuses *everything* its name should be on the
        // error. (The argument builder used to be created first, which made a
        // device-wide refusal look like a problem with CullArgs.cs.)
        {
            const HRESULT cullResult = device->CreateComputePipelineState(&pipelineDesc,
                                                                          IID_PPV_ARGS(&m_PipelineState));
            m_LastResult = static_cast<long>(cullResult);
            if (FAILED(cullResult) || (m_PipelineState == nullptr))
            {
                m_PipelineState = nullptr;
                DescribeRefusal(m_LastError, kMaxErrorText, "Cull.cs.dxil", cullInfo, deviceModel,
                                cullResult, device);
                return false;
            }
        }

        // Same signature, same bindings, separate entry point: the arguments can
        // only be filled once every culling thread has finished.
        if ((argumentsShader != nullptr) && (argumentsShaderSize > 0u))
        {
            if (!argumentsInfo.Valid || (argumentsInfo.ShaderKind != static_cast<u32>(DxilShaderKind::Compute)))
            {
                u32 length = 0;
                m_LastError[0] = '\0';
                AppendAscii(m_LastError, kMaxErrorText, length, "CullArgs.cs.dxil is not a usable compute blob (");
                AppendAscii(m_LastError, kMaxErrorText, length,
                            (argumentsInfo.Problem != nullptr) ? argumentsInfo.Problem : "wrong shader kind");
                AppendAscii(m_LastError, kMaxErrorText, length, "); re-cook the shaders");
                m_LastResult = static_cast<long>(E_INVALIDARG);
                return false;
            }

            D3D12_COMPUTE_PIPELINE_STATE_DESC argumentsDesc = pipelineDesc;
            argumentsDesc.CS.pShaderBytecode = argumentsShader;
            argumentsDesc.CS.BytecodeLength = argumentsShaderSize;

            const HRESULT argumentsResult = device->CreateComputePipelineState(&argumentsDesc,
                                                                               IID_PPV_ARGS(&m_ArgumentsPipelineState));
            m_LastResult = static_cast<long>(argumentsResult);
            if (FAILED(argumentsResult) || (m_ArgumentsPipelineState == nullptr))
            {
                m_ArgumentsPipelineState = nullptr;
                DescribeRefusal(m_LastError, kMaxErrorText, "CullArgs.cs.dxil", argumentsInfo, deviceModel,
                                argumentsResult, device);
                return false;
            }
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
