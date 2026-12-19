#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// CullPipeline.h - the compute pass that decides what the frame draws, in two phases.
//
// Phase 1 (CullPhase1) tests every object's bounding sphere against the six frustum
// planes and then, with the *previous* frame's depth pyramid and the previous
// frame's view-projection, decides which survivors are hidden behind geometry that
// is already on screen. Every centre arrives relative to *this* frame's eye -
// camera-relative rendering rebases the object array every frame - so phase 1
// first carries it back across the camera's motion with the CameraDelta root
// constant (this frame's eye minus the eye of the frame the pyramid was built
// under); without that correction a moving camera slides the reprojection
// sideways and the pyramid rejects objects that are on screen. Survivors go to
// the phase-1 visible list, provably hidden ones to a candidate list.
// BuildArgumentsPhase1 turns that count into D3D12_DRAW_ARGUMENTS, which the
// renderer hands straight to ExecuteIndirect.
//
// Phase 2 (CullPhase2) re-tests *only the candidates* against the pyramid rebuilt
// from this frame's own depth with this frame's matrix. Whatever opened up is
// appended to the phase-2 list and drawn by a second ExecuteIndirect in the same
// frame - which is what removes the one-frame pop that a single-phase Hi-Z cull is
// famous for.
//
// The CPU never reads any of these buffers to draw: every count is produced on the
// GPU and consumed by ExecuteIndirect. The only readback is the smoke test's
// telemetry, on request.
//
// Binding model: root constants (b0), one root CBV (b1) and root SRV/UAV
// descriptors for the buffers - plus exactly one one-descriptor table at t0,
// because the depth pyramid is a texture and no root descriptor can describe one.
// The table is bound from the renderer's bindless heap, which both mesh variants
// already use, so the pass needs no second heap and no changes when the mesh pass
// switches between direct heap indexing and the descriptor table.
//
// All four entry points are compiled from Assets/Shaders/Cull.hlsl by
// 05_AssetCooker as cs_6_0: nothing here needs wave intrinsics or heap indexing,
// and a lower target is accepted by more runtimes.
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
    // static_assert pins the size to the 36 DWORDs the root signature exposes.
    struct CullConstants
    {
        f32 Planes[24];              // six frustum planes: xyz = inward normal, w = distance
        u32 ObjectCount = 0;
        u32 VertexCount = 36;
        u32 Phase1Capacity = 0;      // size of the phase-1 visible list
        u32 Phase2Capacity = 0;      // size of the phase-2 visible list
        u32 CandidateCapacity = 0;   // size of the candidate list
        u32 Flags = 0;               // bit 0: occlusion culling enabled
        u32 Reserved0 = 0;
        u32 Reserved1 = 0;
        // eye(this frame) - eye(the frame the pyramid was built with), world
        // metres, narrowed to f32 once on the CPU. Phase 1 adds this to a
        // camera-relative centre before the previous matrix sees it; both eyes
        // are stored under one gate, so the delta always spans exactly the frame
        // the pyramid and m_PrevViewProjection describe.
        f32 CameraDelta[3] = {};
        // Pads the block to 144 bytes: the root signature exposes 36 DWORDs, and
        // a multiple of 16 is the size neither side can round away.
        f32 Reserved2 = 0;
    };

    // b1 of the culling pass: the two matrices and the pyramid's shape. A root CBV
    // rather than more constants, because the root-constant budget is 64 DWORDs and
    // two 4x4 matrices plus the six planes would leave nothing for the scalars.
    struct CullFrameConstants
    {
        f32 PrevViewProjection[16];  // the matrix the pyramid was rasterised with
        f32 ViewProjection[16];      // this frame's matrix
        f32 HiZWidth = 0.0f;         // pyramid base extent
        f32 HiZHeight = 0.0f;
        f32 HiZMipCount = 0.0f;
        f32 Reserved = 0.0f;
    };

    // Bit 0 of CullConstants::Flags.
    static constexpr u32 kCullFlagOcclusion = 1u;

    // Counter slots in the buffer the passes share (mirrored by the kCounter*
    // constants in Cull.hlsl and read back by SceneRenderer::ResolveStats).
    enum class CullCounter : u32
    {
        Visible = 0,        // phase 1 + phase 2: what the two draws cover
        AppendPhase1,       // phase-1 append index
        FrustumPassed,      // objects that survived the six planes
        OccludedPhase1,     // objects the pyramid rejected
        AppendCandidates,   // candidate append index
        AppendPhase2,       // phase-2 append index
        Phase1Count,        // resolved phase-1 count (written by the argument builder)
        HiZFarRects,        // diagnostic: footprints whose maximum is the far plane
        HiZBehind,          // diagnostic: objects deeper than their rect, slack excluded
        HiZNearestSum,      // diagnostic: sum of nearest depths, millionths
        HiZFarthestSum,     // diagnostic: sum of footprint maxima, millionths

        // ---- the triangle funnel (see TriangleCull.hlsl) ---------------------
        // Level 1, per phase: clusters tested and clusters rejected as a unit.
        ClustersTested,
        ClustersConeCulled,
        // Triangles owned by those clusters - the ones level 1 saved outright.
        TrianglesConeCulled,
        // Level 2: triangles tested, and the three ways to reject one. Together
        // with TrianglesEmitted they must add up to TrianglesTested exactly; the
        // CI gate checks that identity.
        TrianglesTested,
        TrianglesBackface,
        TrianglesFrustum,
        TrianglesSubpixel,
        TrianglesEmitted,
        TrianglesDrawn,
        // Append cursors, one pair per phase: the two phases build separate lists
        // and a shared cursor would let phase 2 append into phase 1's stream.
        ClusterAppend1,
        StreamAppend1,
        ClusterAppend2,
        StreamAppend2,

        Count = 32          // buffer size; the rest is reserved
    };

    class CullPipeline
    {
    public:
        // Threads per group in Cull.hlsl ([numthreads(64, 1, 1)]).
        static constexpr u32 kThreadGroupSize = 64;

        // Two dispatches per phase: the cull itself, then the argument builder.
        static constexpr u32 kDispatchCount = 4;

        static constexpr u32 kRootConstantCount = 36;

        // 1 KiB: the failure text carries the HRESULT, the blob's shader model, the
        // device's shader model and, in a debug build, the debug layer's words.
        static constexpr u32 kMaxErrorText = 1024;

        CullPipeline() noexcept = default;
        ~CullPipeline() noexcept { Shutdown(); }

        CullPipeline(const CullPipeline&) = delete;
        CullPipeline& operator=(const CullPipeline&) = delete;

        // The four cooked DXIL blobs, all from Assets/Shaders/Cull.hlsl.
        bool Initialize(ID3D12Device* device,
                        const void* cullPhase1Shader, u32 cullPhase1Size,
                        const void* argumentsPhase1Shader, u32 argumentsPhase1Size,
                        const void* cullPhase2Shader, u32 cullPhase2Size,
                        const void* argumentsPhase2Shader, u32 argumentsPhase2Size,
                        const wchar_t* debugName = nullptr) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return (m_RootSignature != nullptr) && (m_Phase1PipelineState != nullptr) &&
                   (m_Phase1ArgumentsPipelineState != nullptr) &&
                   (m_Phase2PipelineState != nullptr) &&
                   (m_Phase2ArgumentsPipelineState != nullptr);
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

        // Binds the whole culling state - root signature, constants, the CBV, the
        // pyramid table and every buffer - so the four dispatches below share one
        // binding path. `hiZTable` comes from HiZPyramid::SrvSlot()'s GPU handle.
        //
        // The state is *remembered*, not just written: every dispatch re-applies it,
        // because the frame records a different compute root signature in between (the
        // Hi-Z build) and D3D12 makes all root bindings undefined the moment the root
        // signature changes. Without that, phase 2 and the argument builders dispatch
        // against the Hi-Z signature, which the debug layer reports as
        //     EXECUTION ERROR #953: COMMAND_LIST_DISPATCH_ROOT_SIGNATURE_MISMATCH.
        void Bind(ID3D12GraphicsCommandList* commandList,
                  const CullConstants& constants,
                  D3D12_GPU_VIRTUAL_ADDRESS frameConstants,
                  D3D12_GPU_DESCRIPTOR_HANDLE hiZTable,
                  D3D12_GPU_VIRTUAL_ADDRESS objects,
                  D3D12_GPU_VIRTUAL_ADDRESS visiblePhase1,
                  D3D12_GPU_VIRTUAL_ADDRESS candidates,
                  D3D12_GPU_VIRTUAL_ADDRESS visiblePhase2,
                  D3D12_GPU_VIRTUAL_ADDRESS counters,
                  D3D12_GPU_VIRTUAL_ADDRESS argumentsPhase1,
                  D3D12_GPU_VIRTUAL_ADDRESS argumentsPhase2) noexcept;

        // Phase 1: the frustum + previous-frame occlusion test.
        void DispatchPhase1(ID3D12GraphicsCommandList* commandList, u32 objectCount) noexcept;

        // Writes the phase-1 draw arguments. A separate dispatch, so every culling
        // thread has finished before the count is turned into arguments.
        void BuildArgumentsPhase1(ID3D12GraphicsCommandList* commandList) noexcept;

        // Phase 2: re-tests the candidate list against this frame's pyramid.
        void DispatchPhase2(ID3D12GraphicsCommandList* commandList,
                            u32 candidateCapacity) noexcept;

        void BuildArgumentsPhase2(ID3D12GraphicsCommandList* commandList) noexcept;

        // ceil(objectCount / kThreadGroupSize), clamped to the D3D12 limit.
        static u32 GroupCount(u32 objectCount) noexcept;

    private:
        // Everything Bind() wrote, kept so each dispatch can restate it verbatim.
        struct Bindings
        {
            CullConstants             Constants{};
            D3D12_GPU_VIRTUAL_ADDRESS FrameConstants = 0;
            D3D12_GPU_DESCRIPTOR_HANDLE HiZTable{};
            D3D12_GPU_VIRTUAL_ADDRESS Objects = 0;
            D3D12_GPU_VIRTUAL_ADDRESS VisiblePhase1 = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Candidates = 0;
            D3D12_GPU_VIRTUAL_ADDRESS VisiblePhase2 = 0;
            D3D12_GPU_VIRTUAL_ADDRESS Counters = 0;
            D3D12_GPU_VIRTUAL_ADDRESS ArgumentsPhase1 = 0;
            D3D12_GPU_VIRTUAL_ADDRESS ArgumentsPhase2 = 0;
        };

        // Root signature + all ten root parameters, in one place: the only way any of
        // the four dispatches is ever recorded.
        void ApplyBindings(ID3D12GraphicsCommandList* commandList) const noexcept;

        Bindings m_Bindings{};
        bool     m_BindingsValid = false;

        ID3D12RootSignature* m_RootSignature = nullptr;

        ID3D12PipelineState* m_Phase1PipelineState = nullptr;            // Cull.hlsl: CullPhase1
        ID3D12PipelineState* m_Phase1ArgumentsPipelineState = nullptr;   // BuildArgumentsPhase1
        ID3D12PipelineState* m_Phase2PipelineState = nullptr;            // CullPhase2
        ID3D12PipelineState* m_Phase2ArgumentsPipelineState = nullptr;   // BuildArgumentsPhase2

        Step m_LastStep = Step::None;
        long m_LastResult = 0;
        char m_LastError[kMaxErrorText] = {};
    };

    static_assert(sizeof(CullConstants) == (CullPipeline::kRootConstantCount * 4u),
                  "CullConstants must be exactly the 36 DWORDs the root signature exposes");
    static_assert(offsetof(CullConstants, CameraDelta) == 128u,
                  "CameraDelta sits after six float4 planes and eight scalars: DWORD 32");
    static_assert((sizeof(CullFrameConstants) % 16u) == 0u,
                  "CullFrameConstants is a constant buffer: its size must be a multiple of 16");
}
