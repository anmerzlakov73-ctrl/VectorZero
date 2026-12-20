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
            return Create(device, mode, rootConstantCount, withRootConstantBuffer,
                          false, debugName);
        }

        bool RootSignature::InitializeWithTerrain(ID3D12Device* device,
                                                  BindingMode mode,
                                                  u32 rootConstantCount,
                                                  bool withRootConstantBuffer,
                                                  const wchar_t* debugName) noexcept
        {
            // The terrain's signature: everything the other passes have, plus the height
            // field's t1 table with its static linear sampler at s0, the albedo
            // array's t2 table, and the normal map array's t3 table - both sharing
            // the static anisotropic sampler at s1 (see the header). Create() starts
            // with Shutdown(), so the flag has to be set from its result, not before
            // it.
            const bool created = Create(device, mode, rootConstantCount, withRootConstantBuffer,
                                        true, debugName);
            m_HasTerrainTextures = created;
            return created;
        }

        bool RootSignature::Create(ID3D12Device* device,
                                   BindingMode mode,
                                   u32 rootConstantCount,
                                   bool withRootConstantBuffer,
                                   bool withTerrainTextures,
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
            (void)withTerrainTextures;
            (void)debugName;
            return false;
#else
            // The unbounded t0 table and the terrain's t1/t2 ranges are mutually
            // exclusive, and not for want of a slot: an unbounded range starting at t0
            // claims the rest of register space 0, so one-descriptor ranges at t1 and t2
            // in the same space *overlap* it. The serializer accepts that and the PSO
            // then fails with E_INVALIDARG (0x80070057) - measured, not guessed. The
            // terrain never reads t0, so its signature simply does not carry the
            // unbounded table.
            const bool unboundedTable =
                (mode == BindingMode::DescriptorTable) && !withTerrainTextures;
            const u32 parameterCount = 1u + (withRootConstantBuffer ? 1u : 0u) +
                                       (withTerrainTextures ? 3u : 0u) +
                                       (unboundedTable ? 1u : 0u);

            // ---- 1.1 description (used by the first attempt) --------------------
            // Six is the ceiling: b0, b1, t1, t2, t3, and - in a non-terrain
            // table-mode signature - the unbounded t0. Only five can ever be
            // present at once (the terrain signature never carries t0).
            D3D12_ROOT_PARAMETER1 parameters11[6] = {};
            D3D12_DESCRIPTOR_RANGE1 tableRange11{};
            D3D12_DESCRIPTOR_RANGE1 heightRange11{};
            D3D12_DESCRIPTOR_RANGE1 albedoRange11{};
            D3D12_DESCRIPTOR_RANGE1 normalsRange11{};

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

            // [2] the height field: one SRV at t1/space0 and its static sampler.
            //
            // [2] in *both* binding modes, and before the optional t0 table - so a draw
            // binds it at the same root index whichever mode the process is running in.
            // It is a separate range at t1 rather than a slot inside the unbounded t0
            // table because the terrain vertex shader is one vs_6_0 blob used by both
            // modes: it cannot index a heap directly, and a table it can name is the only
            // way one blob samples a texture in either mode.
            if (withTerrainTextures)
            {
                heightRange11.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                heightRange11.NumDescriptors = 1;
                heightRange11.BaseShaderRegister = 1;        // t1
                heightRange11.RegisterSpace = 0;
                heightRange11.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
                heightRange11.OffsetInDescriptorsFromTableStart = 0;

                parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters11[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters11[parameterIndex].DescriptorTable.pDescriptorRanges = &heightRange11;
                parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;

                // [3] the albedo array: one SRV at t2/space0 - a *range* descriptor, not
                // an unbounded one, because the terrain's pixel shader must reach it in
                // the portable mode too, and a root descriptor cannot describe a
                // Texture2DArray. In the direct-heap mode the same descriptor is also
                // what ResourceDescriptorHeap[AlbedoSlot] reads: one SRV write, both
                // paths.
                albedoRange11.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                albedoRange11.NumDescriptors = 1;
                albedoRange11.BaseShaderRegister = 2;        // t2
                albedoRange11.RegisterSpace = 0;
                albedoRange11.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
                albedoRange11.OffsetInDescriptorsFromTableStart = 0;

                parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters11[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters11[parameterIndex].DescriptorTable.pDescriptorRanges = &albedoRange11;
                parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;

                // [4] the normal map array: one SRV at t3/space0 - the same shape
                // as the albedo's t2, and the same dual life: the portable pixel
                // shader reaches it as a table, the direct-heap one through
                // ResourceDescriptorHeap[NormalSlot], from one SRV write.
                normalsRange11.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                normalsRange11.NumDescriptors = 1;
                normalsRange11.BaseShaderRegister = 3;        // t3
                normalsRange11.RegisterSpace = 0;
                normalsRange11.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
                normalsRange11.OffsetInDescriptorsFromTableStart = 0;

                parameters11[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters11[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters11[parameterIndex].DescriptorTable.pDescriptorRanges = &normalsRange11;
                parameters11[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            // The unbounded SRV table (descriptor-table mode, no sampled textures):
            // index 2 in that configuration - the terrain never takes this branch.
            if (unboundedTable)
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
            // A sampled texture has arrived (the terrain's height field) and the flag
            // still stays off: its sampler is *static* in the signature, which needs no
            // sampler heap and therefore cannot trip #1419. A sampler heap plus this flag
            // would come back together - one without the other is exactly the bug above.
            const D3D12_ROOT_SIGNATURE_FLAGS flags =
                (mode == BindingMode::DirectHeapIndexing)
                    ? static_cast<D3D12_ROOT_SIGNATURE_FLAGS>(
                          D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)
                    : D3D12_ROOT_SIGNATURE_FLAG_NONE;

            // The terrain's samplers, static in the signature (see the header for why
            // they are never a heap): s0 linear CLAMP for the height field, so a sample
            // outside it is the edge texel rather than a wrap into the far side of the
            // map; s1 ANISOTROPIC, wrap, 8x for the albedo array - the filter the triplanar
            // projection needs to hold up at grazing angles, capped at the level 1.1
            // static samplers allow (D3D12 caps MaxAnisotropy at 16; 8 is the classic
            // quality/perf line and what the texture pipeline asks for).
            D3D12_STATIC_SAMPLER_DESC heightSampler{};
            heightSampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            heightSampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            heightSampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            heightSampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            heightSampler.MipLODBias = 0.0f;
            heightSampler.MaxAnisotropy = 1u;
            heightSampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            heightSampler.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
            heightSampler.MinLOD = 0.0f;
            heightSampler.MaxLOD = D3D12_FLOAT32_MAX;
            heightSampler.ShaderRegister = 0;                    // s0
            heightSampler.RegisterSpace = 0;
            heightSampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

            D3D12_STATIC_SAMPLER_DESC albedoSampler{};
            albedoSampler.Filter = D3D12_FILTER_ANISOTROPIC;
            albedoSampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            albedoSampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            albedoSampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            albedoSampler.MipLODBias = 0.0f;
            albedoSampler.MaxAnisotropy = 8u;
            albedoSampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            albedoSampler.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
            albedoSampler.MinLOD = 0.0f;
            albedoSampler.MaxLOD = D3D12_FLOAT32_MAX;
            albedoSampler.ShaderRegister = 1;                    // s1
            albedoSampler.RegisterSpace = 0;
            albedoSampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

            const D3D12_STATIC_SAMPLER_DESC staticSamplers[2] = { heightSampler, albedoSampler };

            D3D12_VERSIONED_ROOT_SIGNATURE_DESC versionedDesc{};
            versionedDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            versionedDesc.Desc_1_1.NumParameters = parameterCount;
            versionedDesc.Desc_1_1.pParameters = parameters11;
            versionedDesc.Desc_1_1.NumStaticSamplers = withTerrainTextures ? 2u : 0u;
            versionedDesc.Desc_1_1.pStaticSamplers =
                withTerrainTextures ? staticSamplers : nullptr;
            versionedDesc.Desc_1_1.Flags = flags;

            // ---- 1.0 description (second attempt) -------------------------------
            // Same logical layout, expressed with the types version 1.0 knows: the
            // volatile flag is a 1.1 refinement (it only relaxes renaming rules for
            // the driver), so dropping it keeps the description valid.
            D3D12_ROOT_PARAMETER parameters10[6] = {};
            D3D12_DESCRIPTOR_RANGE tableRange10{};
            D3D12_DESCRIPTOR_RANGE heightRange10{};
            D3D12_DESCRIPTOR_RANGE albedoRange10{};
            D3D12_DESCRIPTOR_RANGE normalsRange10{};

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

            if (withTerrainTextures)
            {
                heightRange10.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                heightRange10.NumDescriptors = 1;
                heightRange10.BaseShaderRegister = 1;        // t1
                heightRange10.RegisterSpace = 0;
                heightRange10.OffsetInDescriptorsFromTableStart = 0;

                parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters10[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters10[parameterIndex].DescriptorTable.pDescriptorRanges = &heightRange10;
                parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;

                albedoRange10.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                albedoRange10.NumDescriptors = 1;
                albedoRange10.BaseShaderRegister = 2;        // t2
                albedoRange10.RegisterSpace = 0;
                albedoRange10.OffsetInDescriptorsFromTableStart = 0;

                parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters10[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters10[parameterIndex].DescriptorTable.pDescriptorRanges = &albedoRange10;
                parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;

                normalsRange10.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                normalsRange10.NumDescriptors = 1;
                normalsRange10.BaseShaderRegister = 3;        // t3
                normalsRange10.RegisterSpace = 0;
                normalsRange10.OffsetInDescriptorsFromTableStart = 0;

                parameters10[parameterIndex].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters10[parameterIndex].DescriptorTable.NumDescriptorRanges = 1;
                parameters10[parameterIndex].DescriptorTable.pDescriptorRanges = &normalsRange10;
                parameters10[parameterIndex].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                ++parameterIndex;
            }

            if (unboundedTable)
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
            desc10.NumStaticSamplers = withTerrainTextures ? 2u : 0u;
            desc10.pStaticSamplers = withTerrainTextures ? staticSamplers : nullptr;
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
            m_HasTerrainTextures = false;
        }
    }
}
