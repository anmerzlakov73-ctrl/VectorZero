#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// TriangleCullPipeline.h - the compute half of the two-level geometry culling.
//
// Three entry points, one root signature, three dispatches per phase:
//
//   ConeCull                one thread per (visible instance, meshlet)
//   TriangleCull            one thread per (surviving cluster, triangle)
//   BuildTriangleArguments  one thread, after the other two
//
// They cannot be merged: the cluster list must be complete before the triangle
// pass enumerates it, and the stream count must be complete before the argument
// builder turns it into a draw command. Same reason the instance culling has a
// separate argument builder.
//
// Every dispatch re-applies the root signature and all eleven root parameters.
// That is not belt-and-braces: the frame records the *instance* culling pass
// (Cull.hlsl's signature) and the Hi-Z build between these dispatches, and D3D12
// declares all root bindings undefined the moment the root signature changes -
// the debug layer's EXECUTION ERROR #953, which this codebase has already paid
// for once.
//
// Resources are root descriptors (CBV/SRV/UAV), not a descriptor table: the pass
// reads a handful of buffers by name and nothing here needs bindless, so cs_6_0
// is enough and the same blobs run on every D3D12 runtime.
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

    class TriangleCullPipeline
    {
    public:
        // [numthreads(64, 1, 1)] in TriangleCull.hlsl.
        static constexpr u32 kThreadGroupSize = 64;

        // b0: twelve 32-bit values. Mirrored by TriangleConstants in the shader.
        static constexpr u32 kRootConstantCount = 12;

        static constexpr u32 kMaxErrorText = 512;

        enum class Step : u32
        {
            None = 0,
            RootSignature,
            PipelineState,
            Ok
        };

        // b0 payload. Defaults are the ones that make an unbound pass do nothing
        // instead of something wrong.
        struct Constants
        {
            u32 VisibleCapacity = 0;
            u32 ClusterCapacity = 0;
            u32 MaxTrianglesPerCluster = 1;
            u32 StreamCapacity = 0;
            u32 MeshletCount = 1;
            u32 PhaseCountIndex = 0;
            u32 VertexShift = 8;
            u32 VertexStride = 8;
            // The append cursors are per phase: both phases build their own list,
            // and a shared cursor would let phase 2 append behind phase 1's back.
            u32 ClusterAppendIndex = 20;
            u32 StreamAppendIndex = 21;
            // Bounds the shaders validate their own lists against (see ConeCull and
            // TriangleCull): the object table and the index table they dereference.
            u32 ObjectCount = 1;
            u32 MeshTriangleCount = 1;
        };

        static_assert(sizeof(Constants) == (kRootConstantCount * 4u),
                      "Constants must stay one 32-bit value per root constant");

        // b1 payload: the matrix the triangles are tested with, and the viewport the
        // screen-space tests work in.
        struct FrameConstants
        {
            f32 ViewProjection[16];
            f32 Screen[4];          // width, height, 1/width, 1/height
        };

        // Everything a dispatch reads or writes, by GPU address. A struct rather
        // than ten arguments: the call sites bind two phases a frame and a missing
        // address would be a silent zero in the middle of an argument list.
        struct Resources
        {
            D3D12_GPU_VIRTUAL_ADDRESS FrameConstants = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Objects = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Visible = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Indices = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Vertices = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Meshlets = 0;
            D3D12_GPU_VIRTUAL_ADDRESS ClusterList = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Stream = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Counters = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Arguments = 0;
        };

        TriangleCullPipeline() noexcept = default;
        ~TriangleCullPipeline() noexcept { Shutdown(); }

        TriangleCullPipeline(const TriangleCullPipeline&) = delete;
        TriangleCullPipeline& operator=(const TriangleCullPipeline&) = delete;

        bool Initialize(ID3D12Device* device,
                        const void* coneShader, u32 coneSize,
                        const void* triangleShader, u32 triangleSize,
                        const void* argumentsShader, u32 argumentsSize,
                        const wchar_t* debugName = nullptr) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return (m_RootSignature != nullptr) && (m_ConePipelineState != nullptr) &&
                   (m_TrianglePipelineState != nullptr) && (m_ArgumentsPipelineState != nullptr);
        }

        // Remembers the constants and the ten addresses and applies them. Every
        // dispatch below re-applies them (see the header comment).
        void Bind(ID3D12GraphicsCommandList* commandList,
                  const Constants& constants,
                  const Resources& resources) noexcept;

        void DispatchCone(ID3D12GraphicsCommandList* commandList, u32 threadCount) noexcept;
        void DispatchTriangles(ID3D12GraphicsCommandList* commandList, u32 threadCount) noexcept;
        void DispatchArguments(ID3D12GraphicsCommandList* commandList) noexcept;

        // ceil(threadCount / kThreadGroupSize), never zero.
        static u32 GroupCount(u32 threadCount) noexcept;

        Step LastStep() const noexcept { return m_LastStep; }
        long LastResult() const noexcept { return m_LastResult; }
        const char* LastErrorText() const noexcept { return m_LastError; }

    private:
        void ApplyBindings(ID3D12GraphicsCommandList* commandList) const noexcept;

        ID3D12RootSignature* m_RootSignature = nullptr;
        ID3D12PipelineState* m_ConePipelineState = nullptr;
        ID3D12PipelineState* m_TrianglePipelineState = nullptr;
        ID3D12PipelineState* m_ArgumentsPipelineState = nullptr;

        Constants m_Constants{};
        Resources m_Resources{};
        bool      m_Bound = false;

        Step m_LastStep = Step::None;
        long m_LastResult = 0;
        char m_LastError[kMaxErrorText] = {};
    };
}
