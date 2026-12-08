#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// CullPipeline.h - the compute pass that decides what the frame draws.
//
// One dispatch tests all 10 000 object bounding spheres against the camera's six
// frustum planes (Assets/Shaders/Cull.hlsl, CSMain), and a single-thread dispatch
// turns the surviving count into D3D12_DRAW_ARGUMENTS (BuildArguments). The
// renderer then issues that buffer through ExecuteIndirect without ever reading it
// back, which is what "GPU-driven" means here: the visibility decision and the
// draw count both stay on the GPU.
//
// Binding model: root descriptors only. The culling pass needs no descriptor heap
// at all - the object array arrives as a root SRV, the visible list, the counter
// and the draw arguments as root UAVs. Root descriptors are legal from resource
// binding tier 1 upwards and need no shader model 6.6, so this pass behaves
// identically whether the mesh pass is running the direct-heap or the
// descriptor-table variant.
//
// The two entry points are compiled from one HLSL file by 05_AssetCooker
// (Cull.cs.dxil, CullArgs.cs.dxil), so a change to the culling rule cannot drift
// between them. Both are cs_6_0 on purpose: root descriptors need no shader model
// 6.6, and a lower target is accepted by more runtimes.
//
// Failure text is worth as much as the code here. CreateComputePipelineState
// returns E_INVALIDARG for an unsupported blob, a mismatched blob and a driver
// quirk alike, so Initialize() first reads the blob's own header (02_RHI/DxilInfo),
// compares it with the device's shader model, and on refusal appends the debug
// layer's explanation in a debug build.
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

    // b0 of the culling pass. Mirrored by CullConstants in Cull.hlsl; the
    // static_assert pins the size to the 28 DWORDs the shader expects.
    struct CullConstants
    {
        f32 Planes[24];          // six planes: xyz = inward normal, w = distance
        u32 ObjectCount = 0;
        u32 VertexCount = 36;
        u32 VisibleCapacity = 0;
        u32 Reserved = 0;
    };

    class CullPipeline
    {
    public:
        // Threads per group in Cull.hlsl ([numthreads(64, 1, 1)]).
        static constexpr u32 kThreadGroupSize = 64;

        // Two dispatches per frame: the cull itself, then the argument builder.
        static constexpr u32 kDispatchCount = 2;

        static constexpr u32 kRootConstantCount = 28;

        // 1 KiB: the failure text carries the HRESULT, the blob's shader model, the
        // device's shader model and, in a debug build, the debug layer's own words.
        static constexpr u32 kMaxErrorText = 1024;

        CullPipeline() noexcept = default;
        ~CullPipeline() noexcept { Shutdown(); }

        CullPipeline(const CullPipeline&) = delete;
        CullPipeline& operator=(const CullPipeline&) = delete;

        // `cullShader` / `argumentsShader` are the cooked DXIL blobs.
        // Returns true when both the root signature and the pipeline state were
        // created; Step() says which call refused otherwise.
        bool Initialize(ID3D12Device* device,
                        const void* cullShader,
                        u32 cullShaderSize,
                        const void* argumentsShader,
                        u32 argumentsShaderSize,
                        const wchar_t* debugName = nullptr) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return (m_RootSignature != nullptr) && (m_PipelineState != nullptr) &&
                   (m_ArgumentsPipelineState != nullptr);
        }

        enum class Step : u32
        {
            None = 0,
            RootSignature,
            PipelineState,
            Ok
        };

        Step LastStep() const noexcept { return m_LastStep; }
        long LastResult() const noexcept { return m_LastResult; }
        const char* LastErrorText() const noexcept { return m_LastError; }

        // Records both dispatches: cull over `objectCount`, then the single-thread
        // argument builder. Caller is responsible for the resource states
        // (UNORDERED_ACCESS for the three UAVs) and for the barriers around them.
        void Dispatch(ID3D12GraphicsCommandList* commandList,
                      const CullConstants& constants,
                      D3D12_GPU_VIRTUAL_ADDRESS objects,
                      D3D12_GPU_VIRTUAL_ADDRESS visible,
                      D3D12_GPU_VIRTUAL_ADDRESS counter,
                      D3D12_GPU_VIRTUAL_ADDRESS arguments) const noexcept;

        // ceil(objectCount / kThreadGroupSize), clamped to the D3D12 limit.
        static u32 GroupCount(u32 objectCount) noexcept;

    private:
        ID3D12RootSignature* m_RootSignature = nullptr;
        ID3D12PipelineState* m_PipelineState = nullptr;            // Cull.cs       (CSMain)
        ID3D12PipelineState* m_ArgumentsPipelineState = nullptr;    // CullArgs.cs   (BuildArguments)
        Step                 m_LastStep = Step::None;
        long                 m_LastResult = 0;
        char                 m_LastError[kMaxErrorText] = {};
    };

    static_assert(sizeof(CullConstants) == (CullPipeline::kRootConstantCount * 4u),
                  "CullConstants must be exactly the 28 DWORDs the root signature exposes");
}
