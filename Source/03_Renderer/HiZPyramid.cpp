#include "03_Renderer/HiZPyramid.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")

//
// HiZPyramid.cpp - the depth pyramid and its two compute passes.
//
// The build is one dispatch per mip level rather than a clever single-pass
// traversal: the levels are serial by definition (level n consumes level n-1), the
// count is 12, and a straight line of dispatches with a UAV barrier between them is
// the version that is impossible to get subtly wrong.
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

        u32 MipDimension(u32 base, u32 mip) noexcept
        {
            const u32 shifted = (mip < 32u) ? (base >> mip) : 1u;
            return (shifted != 0u) ? shifted : 1u;
        }

        u32 MipCountFor(u32 width, u32 height) noexcept
        {
            u32 extent = (width > height) ? width : height;
            u32 count = 1u;
            while (extent > 1u)
            {
                extent >>= 1u;
                ++count;
            }
            return count;
        }

        u32 GroupCount(u32 extent, u32 groupSize) noexcept
        {
            return (extent + groupSize - 1u) / groupSize;
        }
    }

    u32 HiZPyramid::MipWidth(u32 mip) const noexcept { return MipDimension(m_BaseWidth, mip); }
    u32 HiZPyramid::MipHeight(u32 mip) const noexcept { return MipDimension(m_BaseHeight, mip); }

    bool HiZPyramid::Initialize(ID3D12Device* device,
                                Rhi::BindlessHeap& bindless,
                                const void* copyDepthShader, u32 copyDepthShaderSize,
                                const void* downsampleShader, u32 downsampleShaderSize,
                                u32 baseWidth, u32 baseHeight,
                                const wchar_t* debugName) noexcept
    {
        Shutdown();

        if (device == nullptr) return false;
        if ((copyDepthShader == nullptr) || (copyDepthShaderSize == 0u)) return false;
        if ((downsampleShader == nullptr) || (downsampleShaderSize == 0u)) return false;
        if ((baseWidth == 0u) || (baseHeight == 0u)) return false;

        // The build reads the level below through a typed UAV load, which is an
        // optional D3D12 capability (WARP and every desktop part of the last decade
        // have it). Checking it here turns a device removal into one sentence.
        D3D12_FEATURE_DATA_FORMAT_SUPPORT formatInfo{};
        formatInfo.Format = DXGI_FORMAT_R32_FLOAT;
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &formatInfo,
                                                  sizeof(formatInfo))) &&
            ((formatInfo.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD) == 0u))
        {
            m_LastResult = static_cast<long>(E_INVALIDARG);
            AppendText(m_LastError, m_LastError + kMaxErrorText - 1,
                       "this device cannot read R32_FLOAT through a typed UAV load, which the "
                       "Hi-Z downsampler requires");
            return false;
        }

        m_Device = device;
        m_BaseWidth = baseWidth;
        m_BaseHeight = baseHeight;
        m_MipCount = MipCountFor(baseWidth, baseHeight);
        if (m_MipCount > kMaxMips) m_MipCount = kMaxMips;

        if (!CreateTexture(device, baseWidth, baseHeight)) return false;

        // The culler wants one SRV over the whole chain; the build wants a
        // single-mip UAV per level. Both are heap slots, because a texture cannot
        // be reached through a root descriptor.
        m_SrvSlot = bindless.CreateTextureSrv(m_Texture, DXGI_FORMAT_R32_FLOAT, 0u, m_MipCount);
        if (m_SrvSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            m_LastResult = static_cast<long>(E_OUTOFMEMORY);
            AppendText(m_LastError, m_LastError + kMaxErrorText - 1,
                       "the bindless heap has no slot for the pyramid SRV");
            return false;
        }

        for (u32 mip = 0; mip < m_MipCount; ++mip)
        {
            m_UavSlots[mip] = bindless.CreateTextureUav(m_Texture, DXGI_FORMAT_R32_FLOAT, mip);
            if (m_UavSlots[mip] == Rhi::BindlessHeap::kInvalidSlot)
            {
                m_LastResult = static_cast<long>(E_OUTOFMEMORY);
                AppendText(m_LastError, m_LastError + kMaxErrorText - 1,
                           "the bindless heap ran out of slots for the per-mip UAVs");
                return false;
            }
        }

        if (!CreateRootSignature(device, debugName)) return false;
        if (!CreatePipelines(device, copyDepthShader, copyDepthShaderSize,
                             downsampleShader, downsampleShaderSize))
        {
            return false;
        }

        return true;
    }

    bool HiZPyramid::CreateTexture(ID3D12Device* device, u32 baseWidth, u32 baseHeight) noexcept
    {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = baseWidth;
        desc.Height = baseHeight;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = static_cast<UINT16>(m_MipCount);
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        // COMMON, not UNORDERED_ACCESS: the first frame transitions it and every
        // later frame transitions it back, so the class never has to assume a state
        // it did not set itself.
        const HRESULT result = device->CreateCommittedResource(&heap,
                                                               D3D12_HEAP_FLAG_NONE,
                                                               &desc,
                                                               D3D12_RESOURCE_STATE_COMMON,
                                                               nullptr,
                                                               IID_PPV_ARGS(&m_Texture));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_Texture == nullptr))
        {
            m_Texture = nullptr;
            char* end = m_LastError + kMaxErrorText - 1;
            m_LastError[0] = '\0';
            AppendText(m_LastError, end,
                       "CreateCommittedResource(R32_FLOAT pyramid, ALLOW_UNORDERED_ACCESS) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }

        (void)m_Texture->SetName(L"VectorZero Hi-Z Pyramid");
        return true;
    }

    bool HiZPyramid::CreateRootSignature(ID3D12Device* device, const wchar_t* debugName) noexcept
    {
        (void)debugName;

        D3D12_DESCRIPTOR_RANGE depthRange{};
        depthRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        depthRange.NumDescriptors = 1;
        depthRange.BaseShaderRegister = 0;                   // t0
        depthRange.RegisterSpace = 0;
        depthRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_DESCRIPTOR_RANGE destinationRange{};
        destinationRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        destinationRange.NumDescriptors = 1;
        destinationRange.BaseShaderRegister = 0;             // u0
        destinationRange.RegisterSpace = 0;
        destinationRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_DESCRIPTOR_RANGE sourceRange{};
        sourceRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        sourceRange.NumDescriptors = 1;
        sourceRange.BaseShaderRegister = 1;                  // u1
        sourceRange.RegisterSpace = 0;
        sourceRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_ROOT_PARAMETER parameters[4] = {};

        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[0].Constants.ShaderRegister = 0;          // b0
        parameters[0].Constants.RegisterSpace = 0;
        parameters[0].Constants.Num32BitValues = kRootConstantCount;
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[1].DescriptorTable.NumDescriptorRanges = 1;
        parameters[1].DescriptorTable.pDescriptorRanges = &depthRange;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[2].DescriptorTable.NumDescriptorRanges = 1;
        parameters[2].DescriptorTable.pDescriptorRanges = &destinationRange;
        parameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[3].DescriptorTable.NumDescriptorRanges = 1;
        parameters[3].DescriptorTable.pDescriptorRanges = &sourceRange;
        parameters[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 4;
        desc.pParameters = parameters;
        desc.NumStaticSamplers = 0;
        desc.pStaticSamplers = nullptr;
        desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ID3DBlob* blob = nullptr;
        ID3DBlob* error = nullptr;

        // Version 1.0 is enough here: no unbounded ranges and no volatile flags, so
        // the plainest serialiser produces a signature every runtime accepts.
        HRESULT result = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
        m_LastResult = static_cast<long>(result);

        char* end = m_LastError + kMaxErrorText - 1;
        m_LastError[0] = '\0';

        if (FAILED(result) || (blob == nullptr))
        {
            AppendText(m_LastError, end, "D3D12SerializeRootSignature(Hi-Z build) failed, hresult=");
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
            AppendText(m_LastError, end, "CreateRootSignature(Hi-Z build) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }

        (void)m_RootSignature->SetName(L"VectorZero Hi-Z Root Signature");
        return true;
    }

    bool HiZPyramid::CreatePipelines(ID3D12Device* device,
                                     const void* copyDepthShader, u32 copyDepthShaderSize,
                                     const void* downsampleShader, u32 downsampleShaderSize) noexcept
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = m_RootSignature;
        desc.NodeMask = 0;
        desc.CachedPSO = {};
        desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

        desc.CS.pShaderBytecode = copyDepthShader;
        desc.CS.BytecodeLength = copyDepthShaderSize;

        HRESULT result = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&m_CopyPipeline));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_CopyPipeline == nullptr))
        {
            m_CopyPipeline = nullptr;
            char* end = m_LastError + kMaxErrorText - 1;
            m_LastError[0] = '\0';
            AppendText(m_LastError, end, "CreateComputePipelineState(BuildHiZ CopyDepth) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }
        (void)m_CopyPipeline->SetName(L"VectorZero HiZ CopyDepth PSO");

        desc.CS.pShaderBytecode = downsampleShader;
        desc.CS.BytecodeLength = downsampleShaderSize;

        result = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&m_DownsamplePipeline));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_DownsamplePipeline == nullptr))
        {
            m_DownsamplePipeline = nullptr;
            char* end = m_LastError + kMaxErrorText - 1;
            m_LastError[0] = '\0';
            AppendText(m_LastError, end, "CreateComputePipelineState(BuildHiZ DownsampleMip) failed, hresult=");
            AppendHex(m_LastError, end, static_cast<unsigned long>(result));
            return false;
        }
        (void)m_DownsamplePipeline->SetName(L"VectorZero HiZ Downsample PSO");

        return true;
    }

    bool HiZPyramid::PrepareDepthSource(ID3D12Resource* depth, u32 depthWidth, u32 depthHeight,
                                        Rhi::BindlessHeap& bindless) noexcept
    {
        if ((depth == nullptr) || (depthWidth == 0u) || (depthHeight == 0u)) return false;

        m_DepthWidth = depthWidth;
        m_DepthHeight = depthHeight;

        // The base must be able to cover the depth buffer with the shader's tap
        // budget, or a farther surface could slip between taps and an object would
        // be culled against a depth that is not there.
        if ((depthWidth > (m_BaseWidth * kMaxFootprintTaps)) ||
            (depthHeight > (m_BaseHeight * kMaxFootprintTaps)))
        {
            char* end = m_LastError + kMaxErrorText - 1;
            m_LastError[0] = '\0';
            AppendText(m_LastError, end,
                       "the client area is more than 4x wider than the Hi-Z base, so the pyramid "
                       "cannot be built conservatively");
            m_LastResult = static_cast<long>(E_INVALIDARG);
            return false;
        }

        if (m_DepthSrvSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            m_DepthSrvSlot = bindless.CreateTextureSrv(depth, DXGI_FORMAT_R32_FLOAT, 0u, 1u);
            if (m_DepthSrvSlot == Rhi::BindlessHeap::kInvalidSlot)
            {
                m_LastResult = static_cast<long>(E_OUTOFMEMORY);
                AppendText(m_LastError, m_LastError + kMaxErrorText - 1,
                           "the bindless heap has no slot for the depth SRV");
                return false;
            }
            m_DepthSource = depth;
            return true;
        }

        if (m_DepthSource != depth)
        {
            // The swap chain reallocates the depth buffer when the client area
            // changes; the descriptor is rewritten in place so every recorded
            // command list keeps working.
            bindless.UpdateTextureSrv(m_DepthSrvSlot, depth, DXGI_FORMAT_R32_FLOAT);
            m_DepthSource = depth;
        }

        return true;
    }

    void HiZPyramid::ReleaseDescriptors(Rhi::BindlessHeap& bindless) noexcept
    {
        if (m_SrvSlot != Rhi::BindlessHeap::kInvalidSlot) bindless.Release(m_SrvSlot);
        if (m_DepthSrvSlot != Rhi::BindlessHeap::kInvalidSlot) bindless.Release(m_DepthSrvSlot);
        for (u32 mip = 0; mip < m_MipCount; ++mip)
        {
            if (m_UavSlots[mip] != Rhi::BindlessHeap::kInvalidSlot) bindless.Release(m_UavSlots[mip]);
        }

        m_SrvSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_DepthSrvSlot = Rhi::BindlessHeap::kInvalidSlot;
        for (u32 mip = 0; mip < kMaxMips; ++mip) m_UavSlots[mip] = Rhi::BindlessHeap::kInvalidSlot;
    }

    void HiZPyramid::Shutdown() noexcept
    {
        // The descriptors live in the heap owned by SceneRenderer, which releases
        // the slots; nothing here owns them.
        m_SrvSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_DepthSrvSlot = Rhi::BindlessHeap::kInvalidSlot;
        for (u32 mip = 0; mip < kMaxMips; ++mip) m_UavSlots[mip] = Rhi::BindlessHeap::kInvalidSlot;

        if (m_DownsamplePipeline != nullptr)
        {
            m_DownsamplePipeline->Release();
            m_DownsamplePipeline = nullptr;
        }
        if (m_CopyPipeline != nullptr)
        {
            m_CopyPipeline->Release();
            m_CopyPipeline = nullptr;
        }
        if (m_RootSignature != nullptr)
        {
            m_RootSignature->Release();
            m_RootSignature = nullptr;
        }
        if (m_Texture != nullptr)
        {
            m_Texture->Release();
            m_Texture = nullptr;
        }

        m_Device = nullptr;
        m_BaseWidth = 0;
        m_BaseHeight = 0;
        m_MipCount = 0;
        m_DepthSource = nullptr;
        m_DepthWidth = 0;
        m_DepthHeight = 0;
        m_LastResult = 0;
        m_LastError[0] = '\0';
    }

    bool HiZPyramid::Build(ID3D12GraphicsCommandList* commandList, Rhi::BindlessHeap& bindless) noexcept
    {
        if ((commandList == nullptr) || !IsValid()) return false;
        if (!HasDepthSource()) return false;

        bindless.Bind(commandList);

        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.UAV.pResource = nullptr;        // every UAV write recorded so far

        for (u32 mip = 0; mip < m_MipCount; ++mip)
        {
            BuildConstants constants{};
            constants.DstWidth = MipWidth(mip);
            constants.DstHeight = MipHeight(mip);

            // Root signature immediately before the state, for every mip: this build
            // overwrites whatever signature the frame had left bound, and the debug
            // layer checks each Dispatch against the signature its PSO was made from
            // (EXECUTION ERROR #953 otherwise). Writing it inside the loop keeps the
            // pairing obvious no matter what runs between two Build() calls.
            commandList->SetComputeRootSignature(m_RootSignature);

            if (mip == 0u)
            {
                constants.SrcWidth = m_DepthWidth;
                constants.SrcHeight = m_DepthHeight;
                commandList->SetPipelineState(m_CopyPipeline);
            }
            else
            {
                constants.SrcWidth = MipWidth(mip - 1u);
                constants.SrcHeight = MipHeight(mip - 1u);
                commandList->SetPipelineState(m_DownsamplePipeline);
            }

            commandList->SetComputeRoot32BitConstants(0, kRootConstantCount, &constants, 0);

            // All three tables are bound every dispatch. The depth SRV is read only
            // by the copy pass, but leaving a root parameter unbound is exactly the
            // kind of thing the debug layer reports much later, at the wrong call.
            commandList->SetComputeRootDescriptorTable(1, bindless.GpuHandleFor(m_DepthSrvSlot));
            commandList->SetComputeRootDescriptorTable(2, bindless.GpuHandleFor(m_UavSlots[mip]));
            commandList->SetComputeRootDescriptorTable(
                3, bindless.GpuHandleFor((mip == 0u) ? m_UavSlots[0] : m_UavSlots[mip - 1u]));

            commandList->Dispatch(GroupCount(constants.DstWidth, kThreadGroupSize),
                                  GroupCount(constants.DstHeight, kThreadGroupSize), 1);

            if ((mip + 1u) < m_MipCount)
            {
                // The next level reads this one, and nothing else orders the two
                // dispatches: they touch different mips, so no state transition
                // applies and a UAV barrier is the only thing that does.
                commandList->ResourceBarrier(1, &barrier);
            }
        }

        return true;
    }
}
