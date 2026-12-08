#pragma once

#include <cstdint>
#include <cstddef>

//
// ShaderLibrary.h - access to the DXIL blobs that are compiled into the binary.
//
// The shaders are built offline by dxc (Tools/CompileShaders.cmd, hooked into
// 02_RHI.vcxproj as a CustomBuild step). dxc's -Fh switch emits a C header that
// holds the bytecode as a byte array, and ShaderLibrary.cpp includes those
// headers - so the pipeline state gets its bytes from static storage and the
// executable needs no .cso files beside it.
//
// Two variants of the same cube exist, because bindless has two implementations:
//
//   * Cube.hlsl        - ResourceDescriptorHeap[], Shader Model 6.6 (fxc cannot
//                        produce it, which is why the build step needs dxc);
//   * CubeTable.hlsl   - an unbounded SRV descriptor table, Shader Model 6.0, for
//                        devices and runtimes without SM 6.6 heap indexing.
//
// Both read the vertex buffer with the same slot number, so the choice is purely
// a device-capability decision made in DemoRenderer.
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    namespace Rhi
    {
        namespace ShaderLibrary
        {
            // Spinning cube pipeline (vertex pulling + bindless vertex buffer).
            const void* CubeVertexShader() noexcept;
            u32         CubeVertexShaderSize() noexcept;

            const void* CubePixelShader() noexcept;
            u32         CubePixelShaderSize() noexcept;

            // Portable variant: unbounded SRV descriptor table (SM 6.0).
            const void* CubeTableVertexShader() noexcept;
            u32         CubeTableVertexShaderSize() noexcept;

            const void* CubeTablePixelShader() noexcept;
            u32         CubeTablePixelShaderSize() noexcept;

            // True when both blobs of the direct-heap variant are present (they
            // always are once the build step ran; this exists so a broken step
            // fails loudly instead of handing a nullptr to CreateGraphicsPipelineState).
            bool IsValid() noexcept;

            // Same, for the descriptor-table variant.
            bool IsTableValid() noexcept;
        }
    }
}
