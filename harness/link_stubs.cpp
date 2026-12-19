// Link-only stand-ins for the RHI/ShaderCache functions TerrainPass.cpp references.
// The harness never runs Initialize/Record, so these bodies never execute; they only
// satisfy the linker. Signatures mirror 02_RHI/*.h and 03_Renderer/ShaderCache.h.

#include "02_RHI/BindlessHeap.h"
#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "03_Renderer/ShaderCache.h"

namespace VZ
{
    namespace Rhi
    {
        void PipelineState::Shutdown() noexcept {}

        void RootSignature::Shutdown() noexcept {}

        bool RootSignature::InitializeWithHeightmap(ID3D12Device*, BindingMode, u32,
                                                    bool, const wchar_t*) noexcept
        {
            return false;
        }

        void BindlessHeap::Shutdown() noexcept {}

        void BindlessHeap::Release(u32) noexcept {}

        void BindlessHeap::Bind(ID3D12GraphicsCommandList*) const noexcept {}
    }

    const void* ShaderCache::Bytecode(Id) const noexcept { return nullptr; }
    u32 ShaderCache::Size(Id) const noexcept { return 0u; }
}
