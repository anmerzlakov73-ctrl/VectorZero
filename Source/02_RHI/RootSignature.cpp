#include "02_RHI/RootSignature.h"

#if defined(_MSC_VER)
#include <windows.h>
#include <d3dcommon.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// RootSignature.cpp - serialises the root signature and reports *why* it failed.
//
// Two serialisation paths, tried in order:
//
//   1. D3D12SerializeVersionedRootSignature with D3D_ROOT_SIGNATURE_VERSION_1_1,
//      which can express D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE and is
//      the only path that understands the heap-indexing flags on newer runtimes;
//   2. D3D12SerializeVersionedRootSignature with version 1_0 (the same logical
//      description without the 1.1-only flags), for older d3d12.dll builds.
//
// The ID3DBlob the serialiser fills on failure carries the validator's message;
// it is copied into a fixed buffer instead of being dropped, because there is no
// other way to learn what the validator objected to.
//

namespace VZ
{
    namespace Rhi
    {
#if defined(_MSC_VER)
        namespace
        {
            // Copies the error blob into the caller's fixed buffer (ASCII, truncated).
            void CaptureErrorText(ID3DBlob* errorBlob, char* destination, u32 capacity) noexcept
            {
                if (destination == nullptr || capacity == 0) return;
                destination[0] = '\0';

                if (errorBlob == nullptr) return;
                const char* text = static_cast<const char*>(errorBlob->GetBufferPointer());
                if (text == nullptr) return;

                u32 index = 0;
                while ((text[index] != '\0') && (index + 1u < capacity))
                {
                    destination[index] = text[index];
                    ++index;
                }
                destination[index] = '\0';
            }
        }
#endif

        bool RootSignature::Initialize(ID3D12Device* device,
                                       BindingMode mode,
                                       u32 rootConstantCount,
                                       bool withRootConstantBuffer,
                                       const wchar_t* debugName) noexcept
        {
            Shutdown();

            m_LastError[0] = '\0';
            m_LastResult = 0;

            if (device == nullptr) return false;
            if ((rootConstantCount == 0) || (rootConstantCount > kMaxRootConstants)) return false;

#if !defined(_MSC_VER)
            (void)mode;
            (void)withRootConstantBuffer;
            (void)debugName;
            return false;
#else
            const u32 parameterCount = withRootConstantBuffer
                                           ? ((mode == BindingMode::DescriptorTable) ? 3u : 2u)
                                           : ((mode == BindingMode::DescriptorTable) ? 2u : 1u);

            // ---- 1.1 description (used by the first attempt) --------------------
            D3D12_ROOT_PARAMETER1 parameters11[3] = {};
            D3D12_DESCRIPTOR_RANGE1 tableRange11{};

            u32 parameterIndex = 0;

            // [0] b0 - 32-bit root constants (per-draw scalars).
            parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameters11[parameterIndex].Constants.ShaderRegister = 0;
            parameters11[parameterIndex].Constants.RegisterSpace = 0;
            parameters11[parameterIndex].Constants.Num32BitValues = rootConstantCount;
            parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            ++parameterIndex;

            // [1] b1 - root CBV (per-frame matrices in the upload ring).
            if (withRootConstantBuffer)
            {
                parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
                parameters11[parameterIndex].Descriptor.ShaderRegister = 1;
                parameters11[parameterIndex].Descriptor.RegisterSpace = 0;
                parameters11[parameterIndex].Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE;
                parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            // [2] unbounded SRV table (descriptor-table mode only).
            if (mode == BindingMode::DescriptorTable)
            {
                tableRange11.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                tableRange11.NumDescriptors = UINT_MAX;      // unbounded
                tableRange11.BaseShaderRegister = 0;         // t0
                tableRange11.RegisterSpace = 0;
                tableRange11.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
                tableRange11.OffsetInDescriptorsFromTableStart = 0;

                parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters11[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters11[parameterIndex].DescriptorTable.pDescriptorRanges = &tableRange11;
                parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            // Root access is deliberately *not* denied to either stage: the vertex
            // shader reads b0 and b1, and DENY_VERTEX_SHADER_ROOT_ACCESS would make
            // the signature invalid for this pipeline.
            //
            // Only the CBV/SRV/UAV heap is directly indexed. The sampler flag belongs
            // to the same "everything is bindless" idea and used to be set here too,
            // but nothing in the tree declares a sampler: the shaders read raw
            // buffers and one depth texture, all through ResourceDescriptorHeap. A
            // signature with SAMPLER_HEAP_DIRECTLY_INDEXED obliges the command list
            // to have a sampler heap bound *before* SetGraphicsRootSignature, and
            // none is bound, so the debug layer flagged every single draw -
            //     EXECUTION ERROR #1419: SetDescriptorHeaps must be called to bind a
            //     sampler descriptor before setting a root signature with
            //     D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED.
            // If a sampled texture ever arrives, the sampler heap and this flag come
            // back together - one without the other is exactly the bug above.
            const D3D12_ROOT_SIGNATURE_FLAGS flags =
                (mode == BindingMode::DirectHeapIndexing)
                    ? static_cast<D3D12_ROOT_SIGNATURE_FLAGS>(
                          D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)
                    : D3D12_ROOT_SIGNATURE_FLAG_NONE;

            D3D12_VERSIONED_ROOT_SIGNATURE_DESC versionedDesc{};
            versionedDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            versionedDesc.Desc_1_1.NumParameters = parameterCount;
            versionedDesc.Desc_1_1.pParameters = parameters11;
            versionedDesc.Desc_1_1.NumStaticSamplers = 0;
            versionedDesc.Desc_1_1.pStaticSamplers = nullptr;
            versionedDesc.Desc_1_1.Flags = flags;

            // ---- 1.0 description (second attempt) -------------------------------
            // Same logical layout, expressed with the types version 1.0 knows: the
            // volatile flag is a 1.1 refinement (it only relaxes renaming rules for
            // the driver), so dropping it keeps the description valid.
            D3D12_ROOT_PARAMETER parameters10[3] = {};
            D3D12_DESCRIPTOR_RANGE tableRange10{};

            parameterIndex = 0;

            parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameters10[parameterIndex].Constants.ShaderRegister = 0;
            parameters10[parameterIndex].Constants.RegisterSpace = 0;
            parameters10[parameterIndex].Constants.Num32BitValues = rootConstantCount;
            parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            ++parameterIndex;

            if (withRootConstantBuffer)
            {
                parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
                parameters10[parameterIndex].Descriptor.ShaderRegister = 1;
                parameters10[parameterIndex].Descriptor.RegisterSpace = 0;
                parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            if (mode == BindingMode::DescriptorTable)
            {
                tableRange10.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                tableRange10.NumDescriptors = UINT_MAX;
                tableRange10.BaseShaderRegister = 0;
                tableRange10.RegisterSpace = 0;
                tableRange10.OffsetInDescriptorsFromTableStart = 0;

                parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters10[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters10[parameterIndex].DescriptorTable.pDescriptorRanges = &tableRange10;
                parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            D3D12_ROOT_SIGNATURE_DESC desc10{};
            desc10.NumParameters = parameterCount;
            desc10.pParameters = parameters10;
            desc10.NumStaticSamplers = 0;
            desc10.pStaticSamplers = nullptr;
            desc10.Flags = flags;

            // ---- serialize: 1.1 first, 1.0 second ------------------------------
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC legacyDesc{};
            legacyDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
            legacyDesc.Desc_1_0 = desc10;

            ID3DBlob* signatureBlob = nullptr;
            ID3DBlob* errorBlob = nullptr;

            HRESULT serializeResult = D3D12SerializeVersionedRootSignature(&versionedDesc,
                                                                          &signatureBlob,
                                                                          &errorBlob);

            if (FAILED(serializeResult) || (signatureBlob == nullptr))
            {
                // Keep the 1.1 complaint, then retry with the version every runtime
                // in the wild understands.
                CaptureErrorText(errorBlob, m_LastError, kMaxErrorText);
                if (errorBlob != nullptr)
                {
                    errorBlob->Release();
                    errorBlob = nullptr;
                }
                if (signatureBlob != nullptr)
                {
                    signatureBlob->Release();
                    signatureBlob = nullptr;
                }

                serializeResult = D3D12SerializeVersionedRootSignature(&legacyDesc,
                                                                      &signatureBlob,
                                                                      &errorBlob);
            }

            if (errorBlob != nullptr)
            {
                if (FAILED(serializeResult)) CaptureErrorText(errorBlob, m_LastError, kMaxErrorText);
                errorBlob->Release();
                errorBlob = nullptr;
            }

            m_LastResult = static_cast<long>(serializeResult);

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

            m_LastResult = static_cast<long>(createResult);

            if (FAILED(createResult))
            {
                m_RootSignature = nullptr;
                return false;
            }

            if (debugName != nullptr) (void)m_RootSignature->SetName(debugName);

            m_RootConstantCount = rootConstantCount;
            m_HasRootConstantBuffer = withRootConstantBuffer;
            m_Mode = mode;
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
