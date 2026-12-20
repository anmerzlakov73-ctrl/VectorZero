// -----------------------------------------------------------------------------
// Terrain.ps.hlsl - per-pixel normals, a sun, a sky, and a material grade.
//
// What was here before was a monochrome ramp by altitude: enough to read the shape of a
// coast, and nothing more - no light, so every slope was exactly as bright as the flat
// ground beside it, which is most of why the archipelago looked like a painted model
// rather than a place. This shader keeps the ramp as a *material* and lights it, and the
// material now answers to more than height:
//
//   normal      the height field's gradient, per pixel, from four taps one full texel out
//               (2 m - the data's own step) read off a Catmull-Rom bicubic of the field's
//               knots: the hardware's bilinear is only C0 - creased at every lattice line
//               - and differencing across those creases drew the ground at low sun as a
//               parquet of 2 m rectangles, while the bicubic is C1 and its slope is
//               continuous where the lattice is; past ~150 m the radius widens with
//               distance so the field's texel-scale content cannot alias into a
//               diamond pattern on far slopes. Plus the detail relief's analytic
//               micro-slope folded in through the tangent plane while the camera is close
//               enough to see it; past 200 m the relief fades and the macro gradient is
//               the normal. Nothing is interpolated from vertices and nothing is ddx of
//               position, so the 0.5 m clipmap triangles cannot facet the shading.
//   micro       procedural relief as three octaves of 3D gradient noise on the world
//               position - chips at 2.5 m, stones at 0.4 m, grain at 0.06 m - each
//               faded out with distance, in world space so the same patch of ground has
//               the same relief whichever ring drew it. 3D, not a height over xz: a
//               cliff face and the plateau above it sample the same isotropic field, so
//               nothing stretches down a wall and nothing bands along a contour. The
//               normal comes from the noise's own analytic derivative (quintic fade, the
//               full 3D gradient), not from finite differences - no staircases. This is
//               the answer to a 2 m height field under half-metre geometry: the
//               silhouette cannot carry detail finer than its texture, but the *shading*
//               can, and that is what the eye reads as roughness instead of clay.
//   cavity      the local curvature of the field, four taps four metres out - both ends
//               read off the same C1 surface as the normal, so the cavity carries no
//               lattice of its own either: a gully is darker than its walls, a ridge
//               crest lighter than its flanks. It is the term that makes the water's
//               channels read as channels from the air.
//   grade       wet dark sand at the waterline and light dry sand above it, dense
//               tropical green on the wet flat ground in 50..200 m patches that follow a
//               moisture noise and the slope's aspect, forest on the hills, and
//               ochre-grey rock blotched by a slow 3D noise - never layered by height,
//               because bands keyed to elevation are contour lines, and a close-up of a
//               buttress reads them as tree rings - with vertical runoff streaks where
//               the ground is steep enough to shed soil. A cliff is rock whatever height
//               it stands at, and the snow line only takes the peaks where it can lie.
//   albedo      when the user has dropped sand/grass/dirt/rock files into
//               Assets/Terrain/Textures, the cooker's BC1 array (root parameter [3] at
//               t2; ResourceDescriptorHeap[slot] on the direct-heap path) replaces the
//               grade's colours: triplanar projection so nothing stretches down a
//               cliff at a 10 m repeat, four layers blended by height and steepness,
//               each layer anti-tiled (straight tap plus a ~37 degree rotated,
//               golden-ratio-scaled tap cross-faded by a ~46 m smooth noise), sampled
//               through the static 8x anisotropic sampler at s1. With no files the
//               cooker writes a neutral stub and HasCustomTextures is 0; that branch
//               is [branch], so not one albedo fetch is issued - the procedural
//               grade *is* the shipped look, which is why CI's frames do not change
//               by a single pixel.
//   normals     when the user has dropped sand_normal/grass_normal/dirt_normal/
//               rock_normal files into Assets/Terrain/Textures, the cooker's BC5
//               array (root parameter [4] at t3; ResourceDescriptorHeap[NormalSlot]
//               on the direct-heap path) tilts the macro normal per pixel: RG comes
//               straight from the hardware (zero decode), z is rebuilt, and the
//               tilt meets the macro normal by Whiteout blending inside each
//               triplanar plane's frame - same layer weights and the albedo's
//               anti-tiling pattern (straight tap plus a ~37 degree rotated one,
//               cross-faded by the same ~46 m noise) so the bumps sit under the
//               colour, but on the normal's own scales: 3.5 m per repeat for the
//               near tap, 25 m for the macro one. With no files the cooker
//               writes a flat (128, 128) stub and
//               HasCustomNormals is 0; that branch is [branch] and adds no sun
//               lobe, which is why CI's frames still do not change.
//   air         one directional light from the frame block: N.L - no specular on
//               the macro path (the ground is rough everywhere), and with the
//               user's normal maps a faint, tight sun lobe on the perturbed
//               normal - plus a hemisphere ambient - sky above, warm bounce
//               below - and a bluish haze that thickens with distance and thins with the
//               pixel's own height, so valleys pool air and summits stand clear.
//
// Both terrain pipelines render through this shader, so the solid fill and the wireframe
// differ in exactly one place - D3D12_RASTERIZER_DESC.FillMode in the PSO - and the
// wireframe also differs *here*, deliberately: a wireframe drawn in the fill colours is
// unreadable against the ground behind it, so it keeps the one bright line colour from
// the frame constants. A picture that changes when 'G' is pressed is a picture of the same
// geometry either way.
//
// Everything below is a function of world position and the height field. Nothing reads the
// rectangle, the level or the ring - a band that followed the level would draw a line at
// every ring boundary, and the whole point of the geomorph is that there are no lines to
// draw.
// -----------------------------------------------------------------------------

// b0: the same sixteen values the vertex shader is handed, in the same order. All the
// pixel shader reads is the fill mode - the wireframe tint - and the two albedo words,
// but the block is kept field-for-field with TerrainConstants in Terrain.vs.hlsl, which
// is what TerrainPass::DrawConstants is static_asserted against. A block that disagreed
// here would not fail: it would silently read the wrong word, which is why the whole
// thing is copied rather than trimmed to the fields this file uses.
struct TerrainConstants
{
    uint  QuadsX;
    uint  QuadsZ;
    uint  VertexCount;
    uint  FillMode;         // 0 solid, 1 wireframe
    float CellSize;
    float OriginX;
    float OriginZ;
    uint  StitchMask;
    float CameraWorldX;     // the live camera: the vertex shader's ramp is measured from it
    float CameraWorldZ;
    float MorphStartMetres;
    float MorphEndMetres;
    int   CellOffsetX;      // where the rectangle's first vertex sits in the ring's grid
    int   CellOffsetZ;
    uint  AlbedoSlot;       // bindless heap slot of the BC1 albedo array (the direct-heap
                            // entry point reads ResourceDescriptorHeap[AlbedoSlot])
    uint  HasCustomTextures;// 0 = the cooked neutral stub, 1 = the user's texture files
    uint  NormalSlot;       // bindless heap slot of the BC5 normal array (the direct-
                            // heap entry point reads ResourceDescriptorHeap[NormalSlot])
    uint  HasCustomNormals; // 0 = the flat (128,128) stub, 1 = the user's *_normal maps
};

struct TerrainFrame
{
    row_major float4x4 ViewProjection;
    float4 CameraPosition;
    float4 BaseColor;       // the wireframe's one line colour
    float4 SunDirection;    // xyz towards the sun, normalised; w = 1
    float4 SunColour;       // linear rgb of the key light
    float4 AmbientSky;      // what the sky adds to an up-facing surface
    float4 AmbientGround;   // ...and what the ground bounces onto a down-facing one
    float4 HazeColour;      // rgb of the haze; w = density per metre
};

ConstantBuffer<TerrainConstants> g_Terrain : register(b0);
ConstantBuffer<TerrainFrame>     g_Frame   : register(b1);

// The height field, read by Load straight from texel memory: the pixel shader
// does not filter it itself - TerrainSmooth's bicubic does that arithmetically.
// (The static linear CLAMP sampler at s0 belongs to the vertex shader, which
// still samples the field for the mesh; this stage no longer declares it.)
Texture2D<float> g_Heightmap : register(t1);

// The cooked terrain albedo: four BC1 layers (sand, grass, dirt, rock) as one
// Texture2DArray. t2 is root parameter [3] - a single-descriptor table in BOTH binding
// modes, like the height field's t1; s1 is the static anisotropic sampler (8x) that
// sits beside the height map's linear one. The direct-heap entry point does not read
// t2 - it reaches the same descriptor through ResourceDescriptorHeap[g_Terrain.AlbedoSlot]
// - but the table exists in both signatures so Record() binds one handle without
// knowing which mode the process runs in.
Texture2DArray<float4> g_AlbedoArray : register(t2);

// The cooked normal map array: four BC5 layers (sand, grass, dirt, rock) as one
// Texture2DArray. t3 is root parameter [4] - the same single-descriptor table in
// BOTH binding modes as the albedo's t2, sampled through the same static aniso x8
// sampler at s1. The direct-heap entry point reaches the same descriptor through
// ResourceDescriptorHeap[g_Terrain.NormalSlot]. BC5 holds the tangent normal's xy;
// z is rebuilt on sample, so nothing here ever decodes a block on the CPU.
Texture2DArray<float4> g_NormalsArray : register(t3);
SamplerState           g_Aniso       : register(s1);

struct PsInput
{
    float4 Position : SV_Position;
    float3 World    : TEXCOORD0;    // absolute world position
};

// One texel of the field, in metres: 4 096 m over 2 048 texels. Mirrors HeightField.h,
// like the two constants beside it in Terrain.vs.hlsl.
static const float kTexelMetres = 2.0f;
static const float kHalfMetres = 2048.0f;
static const float kFieldMetres = 4096.0f;

// The radius the field's gradient is read at: one full texel - texelSize 1/2048 of the
// 4 096 m field, 2 m of world - the step at which the data itself resolves, up close.
// A radius keyed to the ring level would shade the same hill two ways either side of a
// ring boundary - the one thing this pass cannot afford now that nine rings draw the
// ground. Widening it with the distance is safe and is done in SurfaceNormal: distance
// is a function of the world position and the frame's camera, so every ring computes
// the same radius for the same pixel, and past a few hundred metres the wider stencil
// keeps the 2 m lattice from aliasing into a diamond pattern on far slopes.
//
// Nothing in this file reads the ring, the level or the frame time except the
// haze and the relief fade, both of which are functions of the world position (the camera's
// is a frame constant, so every ring computes the same value for the same pixel).
static const float kNormalRadiusMetres = kTexelMetres;    // 2 m: one full texel of the field

// The field as a surface instead of as a filter: a Catmull-Rom bicubic through the
// height map's knots - texel (i, j) sits at world (-kHalfMetres + (i + 0.5) * kTexelMetres,
// ...) - fetched by Load at the knot coordinates. The hardware's bilinear is only C0:
// continuous in value, creased at every one of the 2 m lattice lines, so any difference
// taken across the field inherited those creases, and at a low sun the crease lines lit
// up and the ground read as a parquet of texel-sized rectangles. A Sobel 3x3 over the
// same bilinear samples would not help - it is still a fixed stencil of the C0 surface
// and keeps the same creases; the fix has to be in the interpolant. Catmull-Rom is C1
// (value and slope continuous through every knot), so the four-tap central difference
// in SurfaceNormal is a difference of a smooth surface and carries no lattice of its
// own. The taps still stand one full texel out - the data's own step - so the estimate
// reads the slope at the resolution the field actually has, without the creases.
float TerrainSmooth(float2 xz)
{
    const float2 t = (xz + float2(kHalfMetres, kHalfMetres)) * (1.0f / kTexelMetres);
    const float2 knot = floor(t - 0.5f);    // the lower/left knot of the cell
    const float2 f = t - 0.5f - knot;       // fraction towards the next knot, [0, 1)

    // Catmull-Rom weights for the four knots {i-1, i, i+1, i+2}: interpolating (the
    // curve passes through every knot), C1 across the lattice, and local - four knots
    // of support each way, clamped to the field exactly like the old CLAMP sampler.
    const float fx = f.x;
    const float4 wx = float4(-0.5f * fx + (fx * fx) - (0.5f * fx * fx * fx),
                              1.0f - (2.5f * fx * fx) + (1.5f * fx * fx * fx),
                              0.5f * fx + (2.0f * fx * fx) - (1.5f * fx * fx * fx),
                              -(0.5f * fx * fx) + (0.5f * fx * fx * fx));
    const float fz = f.y;
    const float4 wz = float4(-0.5f * fz + (fz * fz) - (0.5f * fz * fz * fz),
                              1.0f - (2.5f * fz * fz) + (1.5f * fz * fz * fz),
                              0.5f * fz + (2.0f * fz * fz) - (1.5f * fz * fz * fz),
                              -(0.5f * fz * fz) + (0.5f * fz * fz * fz));

    float height = 0.0f;
    [unroll]
    for (int row = 0; row < 4; ++row)
    {
        [unroll]
        for (int col = 0; col < 4; ++col)
        {
            const int ix = clamp((int)knot.x + col - 1, 0, 2047);
            const int iz = clamp((int)knot.y + row - 1, 0, 2047);
            height += wx[col] * wz[row] * g_Heightmap.Load(int3(ix, iz, 0));
        }
    }
    return height;
}

// ---- noise ------------------------------------------------------------------------
//
// Two generators serve this file. The 2D value noise below is what the *grade* samples
// at its patch scales (moisture, the slope edge, mottle) - large, cheap, xz-based. The
// relief and the rock's blotching use the 3D gradient noise after it, because those are
// the terms a close-up of a cliff exposes: a 2D field stretched down a vertical face,
// and a height-keyed layer, are exactly what read as stretch marks and tree rings.

float Hash(float2 p)
{
    // The usual sin-free integer-ish hash, scaled into 0..1. Deterministic in xz, which is
    // what makes it stable across rings and across frames.
    float2 q = frac(p * float2(0.1031f, 0.1030f));
    q += dot(q, q.yx + 33.33f);
    return frac((q.x + q.y) * q.x);
}

float ValueNoise(float2 p)
{
    const float2 cell = floor(p);
    const float2 f = frac(p);
    const float2 s = f * f * (3.0f - 2.0f * f);          // smoothstep, so the relief is C1
    const float a = Hash(cell);
    const float b = Hash(cell + float2(1.0f, 0.0f));
    const float c = Hash(cell + float2(0.0f, 1.0f));
    const float d = Hash(cell + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, s.x), lerp(c, d, s.x), s.y);
}

// ---- 3D gradient noise, with its analytic derivative ------------------------------

// Lattice integer -> three decorrelated values in 0..1. Sin-free, and the components are
// decorrelated by the dot-product mix, which is what keeps the gradient directions from
// collapsing onto one diagonal.
float3 Hash33(float3 p)
{
    p = frac(p * float3(0.1031f, 0.1030f, 0.1029f));
    p += dot(p, p.yxz + 33.33f);
    return frac((p.xxy + p.yxx) * p.zyx);
}

// The unit gradient standing at a lattice corner. A degenerate hash (an all-half vector)
// gets a fixed direction rather than a NaN from normalize.
float3 CornerGradient(float3 cell)
{
    const float3 raw = Hash33(cell) * 2.0f - 1.0f;
    const float len2 = dot(raw, raw);
    return (len2 > 1e-6f) ? (raw * rsqrt(len2)) : float3(0.57735f, 0.57735f, 0.57735f);
}

// Classic Perlin 3D over the lattice: quintic fade, so the value is C2 and its
// derivative is C1 - the smoothness a detail normal needs. Returns the noise (about
// -0.7 .. 0.7) and its exact gradient with respect to p, in lattice units; the caller
// scales by amplitude / wavelength to get a slope. Finite differences would undersample
// the 0.06 m octave long before they undersampled the 2.5 m one, and their error is what
// draws angular staircases on a close-up.
float Noise3D(float3 p, out float3 grad)
{
    const float3 cell = floor(p);
    const float3 f = p - cell;

    // u = quintic(f), du/df = 30 f^2 (f - 1)^2.
    const float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    const float3 du = 30.0f * f * f * (f - 1.0f) * (f - 1.0f);

    const float3 g000 = CornerGradient(cell);
    const float3 g100 = CornerGradient(cell + float3(1.0f, 0.0f, 0.0f));
    const float3 g010 = CornerGradient(cell + float3(0.0f, 1.0f, 0.0f));
    const float3 g110 = CornerGradient(cell + float3(1.0f, 1.0f, 0.0f));
    const float3 g001 = CornerGradient(cell + float3(0.0f, 0.0f, 1.0f));
    const float3 g101 = CornerGradient(cell + float3(1.0f, 0.0f, 1.0f));
    const float3 g011 = CornerGradient(cell + float3(0.0f, 1.0f, 1.0f));
    const float3 g111 = CornerGradient(cell + float3(1.0f, 1.0f, 1.0f));

    const float k000 = dot(g000, f);
    const float k100 = dot(g100, f);
    const float k010 = dot(g010, f);
    const float k110 = dot(g110, f);
    const float k001 = dot(g001, f);
    const float k101 = dot(g101, f);
    const float k011 = dot(g011, f);
    const float k111 = dot(g111, f);

    const float k00 = k000 + u.x * (k100 - k000);
    const float k01 = k010 + u.x * (k110 - k010);
    const float k10 = k001 + u.x * (k101 - k001);
    const float k11 = k011 + u.x * (k111 - k011);
    const float n0 = k00 + u.y * (k01 - k00);
    const float n1 = k10 + u.y * (k11 - k10);
    const float value = n0 + u.z * (n1 - n0);

    // The derivative has two parts: the interpolation weights moving with f (through du),
    // and the corner dots themselves moving with f (each is dot(g, f)).
    const float dvDuX = (k100 - k000) * (1.0f - u.y) * (1.0f - u.z) +
                        (k110 - k010) * u.y * (1.0f - u.z) +
                        (k101 - k001) * (1.0f - u.y) * u.z +
                        (k111 - k011) * u.y * u.z;
    const float dvDuY = (k01 - k00) * (1.0f - u.z) + (k11 - k10) * u.z;
    const float dvDuZ = n1 - n0;

    const float w000 = (1.0f - u.x) * (1.0f - u.y) * (1.0f - u.z);
    const float w100 = u.x * (1.0f - u.y) * (1.0f - u.z);
    const float w010 = (1.0f - u.x) * u.y * (1.0f - u.z);
    const float w110 = u.x * u.y * (1.0f - u.z);
    const float w001 = (1.0f - u.x) * (1.0f - u.y) * u.z;
    const float w101 = u.x * (1.0f - u.y) * u.z;
    const float w011 = (1.0f - u.x) * u.y * u.z;
    const float w111 = u.x * u.y * u.z;

    grad = float3(du.x * dvDuX, du.y * dvDuY, du.z * dvDuZ) +
           (g000 * w000) + (g100 * w100) + (g010 * w010) + (g110 * w110) +
           (g001 * w001) + (g101 * w101) + (g011 * w011) + (g111 * w111);
    return value;
}

// The same field without the derivative - the grade's blotching needs the value only.
float Noise3DValue(float3 p)
{
    const float3 cell = floor(p);
    const float3 f = p - cell;
    const float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

    const float k000 = dot(CornerGradient(cell), f);
    const float k100 = dot(CornerGradient(cell + float3(1.0f, 0.0f, 0.0f)), f);
    const float k010 = dot(CornerGradient(cell + float3(0.0f, 1.0f, 0.0f)), f);
    const float k110 = dot(CornerGradient(cell + float3(1.0f, 1.0f, 0.0f)), f);
    const float k001 = dot(CornerGradient(cell + float3(0.0f, 0.0f, 1.0f)), f);
    const float k101 = dot(CornerGradient(cell + float3(1.0f, 0.0f, 1.0f)), f);
    const float k011 = dot(CornerGradient(cell + float3(0.0f, 1.0f, 1.0f)), f);
    const float k111 = dot(CornerGradient(cell + float3(1.0f, 1.0f, 1.0f)), f);

    const float k00 = k000 + u.x * (k100 - k000);
    const float k01 = k010 + u.x * (k110 - k010);
    const float k10 = k001 + u.x * (k101 - k001);
    const float k11 = k011 + u.x * (k111 - k011);
    const float n0 = k00 + u.y * (k01 - k00);
    const float n1 = k10 + u.y * (k11 - k10);
    return n0 + u.z * (n1 - n0);
}

// Three octaves of that field around the camera: medium chips at 2.5 m (the shape of
// broken rock), stones at 0.4 m, and grain at 0.06 m - the last one is what keeps a
// surface half a metre from the eye from reading as a blurred patch. Returns the slope
// the relief adds, as a 3D vector in metres-of-relief per metre-of-world (the octave's
// amplitude over its wavelength, times the field's gradient), and the octaves' values
// folded together for the grade's close-up grain. Each octave fades with its own
// distance: below a pixel a gradient is pure aliasing, and the finest grain goes first.
float3 DetailRelief(float3 worldPos, float distanceMetres, out float grain)
{
    float3 slope = 0.0f;
    grain = 0.0f;

    if (distanceMetres < 200.0f)
    {
        float3 grad = 0.0f;
        float value = Noise3D(worldPos * (1.0f / 2.5f), grad);
        float fade = saturate(1.0f - (distanceMetres * (1.0f / 200.0f)));
        slope += grad * (0.15f * fade);
        grain += value * (0.25f * fade);

        value = Noise3D(worldPos * (1.0f / 0.4f), grad);
        fade = saturate(1.0f - (distanceMetres * (1.0f / 120.0f)));
        slope += grad * (0.16f * fade);
        grain += value * (0.45f * fade);

        value = Noise3D(worldPos * (1.0f / 0.06f), grad);
        fade = saturate(1.0f - (distanceMetres * (1.0f / 30.0f)));
        slope += grad * (0.20f * fade);
        grain += value * (1.00f * fade);
    }
    return slope;
}


// Rock cracks: a ridged field - one minus the triangle wave of the noise - keeps only the
// thin lines where the noise crosses its middle, which is what a fracture network looks
// like at this scale. Sampled at 1.7 m and 0.8 m so the lines have a fine and a coarse
// set, and thresholded so most of the rock stays between them.
float RockCracks(float2 xz)
{
    const float coarse = 1.0f - abs((ValueNoise(xz * (1.0f / 1.7f)) * 2.0f) - 1.0f);
    const float fine = 1.0f - abs((ValueNoise(xz * (1.0f / 0.8f) + 41.0f) * 2.0f) - 1.0f);
    return saturate(((coarse * 0.65f) + (fine * 0.55f)) - 0.62f);
}


// ---- the surface normal ----------------------------------------------------------

// The field's normal at a point: the gradient by central differences one full texel out
// up close - the data's own step - widening with distance per the radius note above, so
// the pair straddles at least one texel and the difference is the slope of the surface
// the filter draws - a macro-normal that varies per pixel and has no knowledge of the
// mesh, which is what keeps the 0.5 m clipmap triangles out of the shading. The surface
// is TerrainSmooth's C1 bicubic, so the slope runs continuous across the lattice: no 2 m
// crease lines for a low sun to catch. It turns the ridge lines and the gully walls into
// slopes instead of flat colour. The detail relief arrives as a ready-made 3D slope
// from DetailRelief - the noise's analytic gradient, so nothing here is finite-differenced
// and no octave is undersampled - and is folded in through the surface's tangent plane:
// the component along the normal is dropped, which is what lets one isotropic field bump
// a cliff along its face and a plateau across it without either reading as stretched.
float3 SurfaceNormal(float2 xz, float3 reliefSlope, float distanceMetres)
{
    // One full texel up close - the data's own step - widening with distance so the
    // difference never reads structure finer than a pixel or two on screen: past a few
    // hundred metres a fixed 2 m stencil lands on sub-pixel texels, and the field's own
    // texel-scale content aliases into a diamond lattice on far slopes.
    const float e = max(kNormalRadiusMetres, distanceMetres * (1.0f / 75.0f));

    const float hl = TerrainSmooth(xz - float2(e, 0.0f));
    const float hr = TerrainSmooth(xz + float2(e, 0.0f));
    const float hb = TerrainSmooth(xz - float2(0.0f, e));
    const float hf = TerrainSmooth(xz + float2(0.0f, e));

    const float2 gradient = float2(hr - hl, hf - hb) * (1.0f / (2.0f * e));
    const float3 base = normalize(float3(-gradient.x, 1.0f, -gradient.y));

    const float3 tangential = reliefSlope - (base * dot(reliefSlope, base));
    return normalize(base - tangential);
}

// ---- cavity ------------------------------------------------------------------------
//
// The field's curvature, four taps four metres out: the average of the ring minus the
// centre, both ends read off TerrainSmooth's C1 surface so the cavity carries no
// lattice of its own. Positive in a gully (the walls stand above the floor), negative
// on a crest. Measured in metres and faded with the same distance curve as the relief,
// because past a few hundred metres a four-metre basin is under a pixel and the term
// would be noise.

float Curvature(float2 xz, float distanceMetres)
{
    const float e = kTexelMetres * 2.0f;
    const float centre = TerrainSmooth(xz);
    const float around = (TerrainSmooth(xz + float2(e, 0.0f)) +
                          TerrainSmooth(xz - float2(e, 0.0f)) +
                          TerrainSmooth(xz + float2(0.0f, e)) +
                          TerrainSmooth(xz - float2(0.0f, e))) * 0.25f;
    const float fade = saturate(1.0f - (distanceMetres * (1.0f / 900.0f)));
    return (around - centre) * fade;
}

// ---- the grade -------------------------------------------------------------------

float3 MixColour(float3 low, float3 high, float t)
{
    return low + (high - low) * saturate(t);
}

// Height bands, then moisture and aspect, then slope. The bands are the world's own:
// deep strait, shelf, lagoon, wet sand at the waterline, dry beach above it, the green
// lowlands in macro patches, the forest hills, the rock above them. Moisture comes from a
// 130 m / 55 m noise - the 50..200 m patches the design asks for - tilted by the slope's
// aspect: the face away from the sun holds water and goes greener, the face into it dries
// out. The slope term takes over where the ground is steeper than about 35 degrees - a
// cliff face is rock whatever height it is at - and the rock itself is grey-ochre,
// blotched by a slow 3D noise and cut by vertical runoff streaks down the fall line: no
// height-keyed layers anywhere, because those are contour lines and a close-up of a
// buttress reads them as tree rings. The `grain` argument is the detail relief's own
// value, so rock and soil carry the fine texture the eye uses to judge distance. The
// peaks get snow only where it can lie.
float3 SurfaceAlbedo(float3 worldPos, float3 normal, float curvature,
                     float distanceMetres, float grain)
{
    const float y = worldPos.y;
    const float2 xz = worldPos.xz;

    const float3 abyss   = float3(0.035f, 0.050f, 0.070f);  // -36 m and below
    const float3 shelf   = float3(0.085f, 0.115f, 0.150f);  // -22 .. -6 m
    const float3 lagoon  = float3(0.150f, 0.220f, 0.240f);  // -6 .. -1 m
    const float3 wetSand = float3(0.330f, 0.300f, 0.245f);  // the tide line, 0 .. 1 m
    const float3 sand    = float3(0.680f, 0.630f, 0.500f);  // dry beach, 1 .. 5 m
    const float3 grass   = float3(0.300f, 0.395f, 0.205f);  // the sunward green
    const float3 jungle  = float3(0.165f, 0.300f, 0.135f);  // the wet green
    const float3 forest  = float3(0.190f, 0.285f, 0.150f);  // the hills above them
    const float3 ochre   = float3(0.520f, 0.415f, 0.290f);  // the cliff's warm face
    const float3 grey    = float3(0.430f, 0.410f, 0.375f);  // ...and its cold one
    const float3 stone   = float3(0.720f, 0.715f, 0.690f);  // the peaks, above 300 m
    const float3 snow    = float3(0.880f, 0.900f, 0.930f);  // ...where it can lie

    float3 colour = abyss;
    colour = MixColour(colour, shelf,   (y + 22.0f) * (1.0f / 16.0f));
    colour = MixColour(colour, lagoon,  (y + 6.0f) * (1.0f / 5.0f));
    // The waterline is two beaches, not one: the sand the tide wets is dark and the sand
    // above it is light, and the line between them is the strongest horizontal on any
    // shore. One mix each, so the dark band is a band and not a gradient into the dry.
    colour = MixColour(colour, wetSand, (y + 1.0f) * (1.0f / 1.6f));
    colour = MixColour(colour, sand,    (y - 0.9f) * (1.0f / 1.4f));
    colour = MixColour(colour, grass,   (y - 4.0f) * (1.0f / 22.0f));

    // Moisture: a 130 m patch noise over a 55 m one, tilted by aspect - the slope's
    // horizontal points away from its normal, so dot with the sun's horizontal and the
    // shaded face comes out wetter - and biased up in the lowlands, where the water table
    // is close. Wet ground goes jungle-green in patches the size of a woodlot; dry ground
    // stays the paler sunward green. Both are the same greens everywhere, so a patch is a
    // change of moisture, not of material.
    const float macroPatch = (ValueNoise(xz * (1.0f / 130.0f)) * 0.62f) +
                             (ValueNoise(xz * (1.0f / 55.0f) + 23.0f) * 0.38f);
    const float sunward = dot(normalize(normal.xz + float2(1e-5f, 1e-5f)),
                              normalize(g_Frame.SunDirection.xz + float2(1e-5f, 1e-5f)));
    const float lowland = saturate(1.0f - (y * (1.0f / 45.0f)));
    const float slopeForAspect = saturate((1.0f - normal.y) * 3.0f);
    const float moisture = saturate((macroPatch - 0.5f) * 1.6f + 0.35f +
                                    (lowland * 0.30f) - (sunward * 0.22f * slopeForAspect));
    colour = MixColour(colour, jungle, moisture * saturate((y - 3.0f) * (1.0f / 6.0f)) *
                                     (1.0f - saturate((y - 60.0f) * (1.0f / 70.0f))));
    colour = MixColour(colour, forest, (y - 26.0f) * (1.0f / 70.0f) *
                                       saturate(0.45f + moisture * 0.55f));

    // Rock: grey and ochre, but never layered. The mix comes from one slow 3D noise on the
    // world position - isotropic, so a buttress gets blotches instead of rings, and keyed
    // to nothing the eye can trace around a contour - and down the fall line the face gets
    // vertical runoff streaks: noise stretched along the slope direction, which is the
    // normal's horizontal negated, so the streaks run downhill wherever the face points.
    const float blotch = Noise3DValue(worldPos * (1.0f / 7.0f)) * 0.5f + 0.5f;
    float3 rock = MixColour(grey, ochre, blotch);
    const float2 downhill = -normalize(normal.xz + float2(1e-5f, 1e-5f));
    const float across = dot(xz, float2(-downhill.y, downhill.x));
    const float along = dot(xz, downhill);
    const float streak = ValueNoise(float2(along * 0.14f, across * 1.9f));
    rock *= 1.0f - (saturate((streak - 0.55f) * 2.2f) * 0.28f);

    // Mid heights: the flanks between the shore and the rock line are where green and
    // grey used to alternate in hard bands. Pull the colour toward its own luminance over
    // that range - grass and rock then differ by tone instead of by hue, and a slope step
    // reads as one hillside rather than zebra stripes.
    const float midBand = saturate((y - 4.0f) * (1.0f / 26.0f)) *
                          (1.0f - saturate((y - 120.0f) * (1.0f / 60.0f)));
    const float greyLum = dot(colour, float3(0.2126f, 0.7152f, 0.0722f));
    colour = lerp(colour, float3(greyLum, greyLum, greyLum), midBand * 0.35f);

    // Slope: 0 on the flat, 1 on a wall. Rock from about 35 degrees, and it takes the
    // colour over completely by about 46 - soil does not stay on a cliff, and the
    // thermal erosion has already put every face in the field at or under the repose
    // angle, so this boundary is where the scree and the bedrock meet. The boundary is a
    // wide smoothstep rather than a narrow threshold, and it is broken up at three
    // scales: a slow world-space noise so no contour ever draws one hard edge across a
    // whole hillside, plus two high-frequency ones (9 m and 3.5 m) so the edge dithers
    // patch by patch. Without the fast pair the boundary still follows the height
    // contours closely enough that a flank reads as alternating green and grey tiger
    // stripes; with it, grass, soil and rock interlock instead of banding.
    const float steep = saturate((1.0f - saturate(normal.y)) * 3.2f);
    const float slopeEdge = steep +
                            ((ValueNoise(xz * (1.0f / 23.0f)) - 0.5f) * 0.14f) +
                            ((ValueNoise(xz * (1.0f / 9.0f) + 17.0f) - 0.5f) * 0.16f) +
                            ((ValueNoise(xz * (1.0f / 3.5f) + 53.0f) - 0.5f) * 0.12f);
    colour = lerp(colour, rock, smoothstep(0.40f, 0.92f, slopeEdge));

    // Cracks, near camera and on rock only: the ridged field darkens the stone between
    // its lines, which is what makes a cliff face read as fractured rather than painted.
    // (`nearField` rather than `near`: `near` and `far` are reserved words in the older
    // HLSL dialects and in windows.h on the C++ side, so one collision-proof spelling is
    // cheaper than finding out which compiler cares.)
    const float nearField = saturate(1.0f - (distanceMetres * (1.0f / 200.0f)));
    const float rockMask = smoothstep(0.35f, 0.75f, slopeEdge);
    colour *= 1.0f - (RockCracks(xz) * rockMask * nearField * 0.35f);

    // Cavity: a gully floor is in its own shadow and holds litter and damp, a crest is
    // scoured and catches the sky. The curvature arrives in metres; three quarters of a
    // metre of basin over four is already a channel.
    const float cavity = curvature * 1.4f;
    colour *= 1.0f + (saturate(-cavity) * 0.18f) - (saturate(cavity) * 0.34f);

    // Snow: only high and only where it is not too steep to lie, and only above 260 m.
    const float high = saturate((y - 260.0f) * (1.0f / 90.0f));
    colour = lerp(colour, snow, high * saturate(1.0f - (steep * 1.4f)));

    // A slow world-space mottle, so a hectare of grass is not one number. Cheap, and it is
    // the same mottle in every ring because it is a function of world position.
    const float mottle = (ValueNoise(xz * (1.0f / 9.0f)) - 0.5f) * 0.10f;

    // And the grain the camera is close enough to see: the same value the normal was
    // built from, folded into the albedo so a surface half a metre away reads as rough
    // rock and soil even where the lighting is flat. Kept to five percent - the normal
    // does the structural work, this only stops the shaded side from going smooth.
    colour *= 1.0f + (grain * 0.05f);

    return saturate(colour * (1.0f + mottle));
}

// ---- the textured path (HasCustomTextures != 0) -------------------------------
//
// Everything below runs only when the user's sand/grass/dirt/rock files made it
// into the cooked array; the flag is a root constant, so the branch is uniform and
// the stub configuration - CI, a fresh clone - never executes a single instruction
// of it and renders exactly the grade above. The CPU's side of the pipeline
// (decode, mips, BC1) happened in the cooker; the GPU's side is triplanar
// sampling and a weight blend. Lighting stays what the grade gets: one sun, one
// hemisphere, no PBR.

// DXGI_FORMAT_BC1_UNORM_SRGB hands every tap over in LINEAR light - the hardware
// decodes on sample, which is also what makes its mip filtering physically right.
// The grade's constants and the whole lighting path are display-space, so the
// texel is encoded back before it meets them; without this the texture would read
// a stop darker than the procedural sand beside it.
float SrgbEncode(float linearValue)
{
    const float value = saturate(linearValue);
    if (value <= 0.0031308f) return value * 12.92f;
    return (1.055f * pow(value, 1.0f / 2.4f)) - 0.055f;
}

float3 LinearToSrgb(float3 linearRgb)
{
    // `linear` itself is an HLSL interpolation-modifier keyword, so the parameter is
    // named linearRgb - a parameter called `linear` does not parse.
    return float3(SrgbEncode(linearRgb.r), SrgbEncode(linearRgb.g),
                  SrgbEncode(linearRgb.b));
}

// One texture repeat every 10 m of world space, on each of the three axis planes,
// weighted by |normal|^4: the plane facing the eye carries the sample, the other
// two close the seams around corners. A 2D projection stretched down a cliff is
// exactly the smear this exists to avoid - a 3D field of world positions has no
// stretching on any surface, whichever way it faces. The 8 .. 12 m band is the
// size where a tile's own detail still reads close up but the repeat count from
// altitude drops far enough that the eye stops resolving individual squares.
static const float kAlbedoTileMetres = 10.0f;

float2 RotateUv(float2 uv, float rotationCos, float rotationSin)
{
    return float2((uv.x * rotationCos) - (uv.y * rotationSin),
                  (uv.x * rotationSin) + (uv.y * rotationCos));
}

// One plane of the triplanar projection at an arbitrary rotation and repeat
// scale: the rotation is what makes the anti-tiling pair below incommensurable
// with the straight tap instead of a second copy of the same lattice.
// The triplanar plane blend: |n|^4 normalised - the plane facing the eye carries
// the sample, the other two close the seams around corners. Shared by the albedo
// and the normal map so both project the world the same way.
float3 TriplanarWeights(float3 normal)
{
    float3 weights = abs(normal);
    weights *= weights;
    weights *= weights;                     // |n|^4: a sharp but continuous blend
    const float total = weights.x + weights.y + weights.z;
    return (total > 1e-6f) ? (weights / total)
                           : float3(0.3333f, 0.3333f, 0.3333f);
}

float4 SampleTriplanar(Texture2DArray albedo, float3 worldPos, float3 normal, float layer,
                       float rotationCos, float rotationSin, float uvScale)
{
    const float3 weights = TriplanarWeights(normal);

    const float scale = uvScale / kAlbedoTileMetres;
    const float4 alongX = albedo.Sample(
        g_Aniso, float3(RotateUv(worldPos.zy * scale, rotationCos, rotationSin), layer));
    const float4 alongY = albedo.Sample(
        g_Aniso, float3(RotateUv(worldPos.xz * scale, rotationCos, rotationSin), layer));
    const float4 alongZ = albedo.Sample(
        g_Aniso, float3(RotateUv(worldPos.xy * scale, rotationCos, rotationSin), layer));
    return (alongX * weights.x) + (alongY * weights.y) + (alongZ * weights.z);
}

// Anti-tiling: the same layer fetched twice - straight, and rotated ~37 degrees
// with its repeat stretched by the golden ratio (0.618034, so the second lattice
// is 10 m x 16.18 m against the first's 10 m x 10 m) - cross-faded by a smooth
// low-frequency noise of the world position with a ~46 m period. The two lattices
// never line up, the crossfade itself moves, and neither tap repeats at the
// other's frequency, so from altitude the blend never resolves into a visible
// grid; on the ground the straight tap carries the detail wherever the noise
// sits low, and the rotated tap only takes over in slow patches.
float4 SampleLayerAntiTiled(Texture2DArray albedo, float3 worldPos, float3 normal, float layer)
{
    const float blend = ValueNoise(worldPos.xz * (1.0f / 46.0f));
    const float4 straight = SampleTriplanar(albedo, worldPos, normal, layer,
                                            1.0f, 0.0f, 1.0f);
    const float4 rotated = SampleTriplanar(albedo, worldPos, normal, layer,
                                           0.7986f, 0.6018f, 0.618034f);
    return lerp(straight, rotated, blend);
}

// Four layers, blended by height and steepness - the same geography the grade
// encodes by hand: sand at the waterline (0 .. ~3 m), grass over the wet
// lowlands, dirt on the dry slopes above them, rock on every face too steep to
// hold soil and on the high ground. Weights are normalised to one; a layer whose
// weight is negligible is not sampled at all, so a beach pixel pays the
// anti-tiled pair of taps on its dominant planes rather than every layer at once.
// Shared by the albedo and the normal map: both must pick their layers from the
// same geography or the bumps would sit where the colour does not.
float4 TerrainLayerWeights(float3 worldPos, float3 normal)
{
    const float height = worldPos.y;
    const float steep = saturate((1.0f - normal.y) * 2.2f);

    float sandWeight = 1.0f - saturate((height - 1.0f) * 0.45f);
    float grassWeight = saturate((height - 1.0f) * 0.45f) *
                        (1.0f - saturate((height - 45.0f) * (1.0f / 45.0f)));
    float dirtWeight = saturate((height - 25.0f) * (1.0f / 40.0f)) * (1.0f - (steep * 0.6f));
    float rockWeight = steep + saturate((height - 90.0f) * (1.0f / 70.0f));

    const float total = max(sandWeight + grassWeight + dirtWeight + rockWeight, 1e-4f);
    return float4(sandWeight, grassWeight, dirtWeight, rockWeight) * (1.0f / total);
}

float3 SampleTerrainAlbedo(Texture2DArray albedo, float3 worldPos, float3 normal)
{
    const float4 layerWeight = TerrainLayerWeights(worldPos, normal);

    float3 colour = float3(0.0f, 0.0f, 0.0f);
    if (layerWeight.x > 0.002f)
    {
        colour += SampleLayerAntiTiled(albedo, worldPos, normal, 0.0f).rgb * layerWeight.x;
    }
    if (layerWeight.y > 0.002f)
    {
        colour += SampleLayerAntiTiled(albedo, worldPos, normal, 1.0f).rgb * layerWeight.y;
    }
    if (layerWeight.z > 0.002f)
    {
        colour += SampleLayerAntiTiled(albedo, worldPos, normal, 2.0f).rgb * layerWeight.z;
    }
    if (layerWeight.w > 0.002f)
    {
        colour += SampleLayerAntiTiled(albedo, worldPos, normal, 3.0f).rgb * layerWeight.w;
    }
    return LinearToSrgb(colour);
}

// ---- the tangent normal path (HasCustomNormals != 0) -------------------------
//
// A BC5 layer stores the tangent normal's xy (the shader never decodes a block:
// the hardware hands RG straight over); z is rebuilt from them, since a unit
// sphere only needs two coordinates - xy = rg * 2 - 1, z = sqrt(1 - dot(xy, xy)).
// The tilt is combined with the macro normal by Whiteout blending - sum the xy
// lean, multiply the z lean - performed in the frame each triplanar plane
// defines (YZ, XZ, XY: each plane's own swizzle puts its normal on z), with that
// plane's swizzle carrying the result back to world space. The anti-tiling pair
// keeps the albedo's pattern - straight tap plus a ~37 degree rotated one,
// cross-faded by the same ~46 m noise, so the bumps sit under the colour
// wherever the crossfade sits - but on the normal's own scales: a 3.5 m repeat
// for the near tap (1024x1024 BC5 at ~3.4 mm a texel, grain the eye resolves
// from a metre away) and 25 m for the macro tap. The rotated tap's xy arrive in
// the rotated frame, so UnrotateTangentXy turns them back into the plane's own
// (u, v) axes before any blending - a gradient of h(R uv) is R-transposed times
// the image's - or the bumps would lean 37 degrees off the lattice they belong
// to. Every fetch is a hardware Sample through the anisotropic x8 wrap sampler,
// never SampleLevel: the baked mip chain is what keeps the repeat from
// shimmering when the camera pulls back.

// The normal map's own repeat sizes (the albedo keeps its 10 m band): 3.5 m near
// so a 1024x1024 layer resolves ~3.4 mm texels under the camera, 25 m for the
// anti-tiling partner so the two lattices sit far apart in scale.
static const float kNormalTileMetres = 3.5f;
static const float kNormalMacroTileMetres = 25.0f;

float3 ReconstructTangentZ(float2 xy)
{
    return float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
}

// The anti-tiling tap samples at a rotated UV, so its xy are slopes in the rotated
// frame: h(uv) = hImage(R uv) has gradient R-transposed times the image's. Turn
// them back into the plane's own (u, v) axes before the blend. Identity for the
// straight tap (cos = 1, sin = 0), so that path is untouched.
float3 UnrotateTangentXy(float3 tn, float rotationCos, float rotationSin)
{
    return float3((tn.x * rotationCos) + (tn.y * rotationSin),
                  -(tn.x * rotationSin) + (tn.y * rotationCos),
                  tn.z);
}

float3 WhiteoutBlend(float3 macroN, float3 tangentN)
{
    return normalize(float3(macroN.xy + tangentN.xy, macroN.z * tangentN.z));
}

float3 SampleNormalTriplanar(Texture2DArray normals, float3 worldPos, float3 macroN,
                             float layer, float rotationCos, float rotationSin,
                             float tileMetres)
{
    const float3 weights = TriplanarWeights(macroN);
    const float scale = 1.0f / tileMetres;

    // Hardware Sample through the anisotropic x8 wrap sampler (s1) - the filter
    // and addressing the triplanar projection needs at grazing angles; the mip
    // chain the cooker baked is what stops the repeat from shimmering.
    const float3 tX = UnrotateTangentXy(ReconstructTangentZ(normals.Sample(
        g_Aniso, float3(RotateUv(worldPos.zy * scale, rotationCos, rotationSin), layer)).rg),
        rotationCos, rotationSin);
    const float3 tY = UnrotateTangentXy(ReconstructTangentZ(normals.Sample(
        g_Aniso, float3(RotateUv(worldPos.xz * scale, rotationCos, rotationSin), layer)).rg),
        rotationCos, rotationSin);
    const float3 tZ = UnrotateTangentXy(ReconstructTangentZ(normals.Sample(
        g_Aniso, float3(RotateUv(worldPos.xy * scale, rotationCos, rotationSin), layer)).rg),
        rotationCos, rotationSin);

    // Each plane's swizzle maps its tangent frame onto the world axes (and back:
    // the swizzle is its own inverse), so the whiteout runs in the frame where
    // the plane's own normal is z: the YZ projection lives on x, the XZ on y,
    // the XY is already aligned.
    const float3 worldX = WhiteoutBlend(macroN.zyx, tX).zyx;
    const float3 worldY = WhiteoutBlend(macroN.xzy, tY).xzy;
    const float3 worldZ = WhiteoutBlend(macroN, tZ);
    return normalize((worldX * weights.x) + (worldY * weights.y) + (worldZ * weights.z));
}

float3 SampleTerrainTangentNormal(Texture2DArray normals, float3 worldPos, float3 macroN)
{
    const float4 layerWeight = TerrainLayerWeights(worldPos, macroN);
    const float blend = ValueNoise(worldPos.xz * (1.0f / 46.0f));

    float3 result = float3(0.0f, 0.0f, 0.0f);
    if (layerWeight.x > 0.002f)
    {
        const float3 straight = SampleNormalTriplanar(normals, worldPos, macroN, 0.0f,
                                                      1.0f, 0.0f, kNormalTileMetres);
        const float3 rotated = SampleNormalTriplanar(normals, worldPos, macroN, 0.0f,
                                                     0.7986f, 0.6018f, kNormalMacroTileMetres);
        result += layerWeight.x * lerp(straight, rotated, blend);
    }
    if (layerWeight.y > 0.002f)
    {
        const float3 straight = SampleNormalTriplanar(normals, worldPos, macroN, 1.0f,
                                                      1.0f, 0.0f, kNormalTileMetres);
        const float3 rotated = SampleNormalTriplanar(normals, worldPos, macroN, 1.0f,
                                                     0.7986f, 0.6018f, kNormalMacroTileMetres);
        result += layerWeight.y * lerp(straight, rotated, blend);
    }
    if (layerWeight.z > 0.002f)
    {
        const float3 straight = SampleNormalTriplanar(normals, worldPos, macroN, 2.0f,
                                                      1.0f, 0.0f, kNormalTileMetres);
        const float3 rotated = SampleNormalTriplanar(normals, worldPos, macroN, 2.0f,
                                                     0.7986f, 0.6018f, kNormalMacroTileMetres);
        result += layerWeight.z * lerp(straight, rotated, blend);
    }
    if (layerWeight.w > 0.002f)
    {
        const float3 straight = SampleNormalTriplanar(normals, worldPos, macroN, 3.0f,
                                                      1.0f, 0.0f, kNormalTileMetres);
        const float3 rotated = SampleNormalTriplanar(normals, worldPos, macroN, 3.0f,
                                                     0.7986f, 0.6018f, kNormalMacroTileMetres);
        result += layerWeight.w * lerp(straight, rotated, blend);
    }
    return normalize(result);
}

// One body, two entry points. The parameters are the two arrays either way; how
// they are reached - heap slot or root table - is the entry point's whole
// difference, and the #ifdef keeps the 6.0 compile from ever parsing
// ResourceDescriptorHeap[].
float4 ShadeTerrain(PsInput input, Texture2DArray albedoTexture,
                    Texture2DArray normalsTexture)
{
    // The wireframe keeps the one bright line colour: it is drawn to be followed, and a
    // 0.5 m cell on a 4 km field is thin enough already.
    if (g_Terrain.FillMode != 0u)
    {
        return float4(saturate(g_Frame.BaseColor.rgb * 1.6f), 1.0f);
    }

    const float3 toCamera = g_Frame.CameraPosition.xyz - input.World;
    const float distanceMetres = length(toCamera);

    // One relief evaluation feeds both the normal and the albedo's grain, so the bumps
    // the light breaks on are exactly the texture the colour carries.
    //
    // The lighting normal is this per-pixel pair and nothing else: the height map's own
    // gradient differenced at a full texel off the C1 bicubic (macro), plus DetailRelief's analytic
    // micro-slope folded in through the tangent plane. No vertex normal is interpolated
    // - VsOutput carries World only - and nothing here is ddx/ddy of the position, so
    // a 0.5 m triangle cannot put a facet into the shading: every pixel's normal is a
    // function of its world position alone.
    float grain = 0.0f;
    const float3 reliefSlope = DetailRelief(input.World, distanceMetres, grain);
    float3 normal = SurfaceNormal(input.World.xz, reliefSlope, distanceMetres);

    // The user's tangent normals, when they exist: the macro normal above,
    // whiteout-blended with the BC5 maps' triplanar tilt - one evaluation feeds
    // the lambert term, the ambient, the triplanar weights and the sun lobe, so
    // everything the light touches agrees on which way the ground faces. The flat
    // stub (HasCustomNormals == 0) takes no branch at all: CI's frames are the
    // macro normal alone, byte for byte what they were before.
    [branch]
    if (g_Terrain.HasCustomNormals != 0u)
    {
        normal = SampleTerrainTangentNormal(normalsTexture, input.World, normal);
    }

    const float curvature = Curvature(input.World.xz, distanceMetres);

    // The grade first: at HasCustomTextures == 0 it is the whole path. The textured
    // fetches sit behind [branch], so the uniform flag really is a branch and not a
    // flattenable select - the empty-folder configuration issues not one texture
    // fetch for the albedo array, whatever the compiler would have predicated.
    float3 albedo = SurfaceAlbedo(input.World, normal, curvature, distanceMetres, grain);

    [branch]
    if (g_Terrain.HasCustomTextures != 0u)
    {
        // The user's files: BC1 layers through triplanar projection with anti-tiling.
        albedo = SampleTerrainAlbedo(albedoTexture, input.World, normal);
    }

    // Direct light, wrapped a little so a slope facing away from the sun is shaded but not
    // black; ambient from the sky above and the ground below, by the normal's tilt.
    // The ambient thins with distance: a far flank lit only by the sky's hemisphere is
    // what washed the distant mountains into bright silhouettes, so past ~2.5 km it
    // gives up a third of its strength and the ridge keeps its own shading.
    const float3 sunDirection = normalize(g_Frame.SunDirection.xyz);
    const float lambert = saturate(dot(normal, sunDirection));
    const float distanceFade = saturate(distanceMetres * (1.0f / 2500.0f));
    const float3 ambient = lerp(g_Frame.AmbientGround.rgb, g_Frame.AmbientSky.rgb,
                                saturate((normal.y * 0.5f) + 0.5f)) *
                           (1.0f - (0.35f * distanceFade));

    float3 colour = albedo * ((g_Frame.SunColour.rgb * lambert) + ambient);

    // A tight sun lobe on the perturbed normal - the payoff of the normal maps.
    // The ground itself is rough (that is why the macro path has no specular at
    // all), so the highlight is faint and narrow, and it exists only when the
    // user's maps do: the stub configuration keeps the exact lighting CI pins.
    [branch]
    if (g_Terrain.HasCustomNormals != 0u)
    {
        const float3 viewDirection = normalize(toCamera);
        const float3 halfVector = normalize(sunDirection + viewDirection);
        const float lobe = pow(saturate(dot(normal, halfVector)), 48.0f);
        colour += g_Frame.SunColour.rgb * (lobe * 0.12f);
    }

    // Haze: what the air does at 200 m and at 4 km. Exponential on distance, linear in the
    // frame's density, so the far rings fade into one colour and the field's edge is the
    // horizon rather than a cut. The weight stops short of the full curve: the haze colour
    // is brighter than any ground it covers, and at full strength it overexposed the far
    // mountains instead of only pushing them back. On top of the distance curve, the
    // pixel's own height thins it - a valley pools air and a summit stands clear of it -
    // which is the height half of the aerial perspective.
    const float heightClear = lerp(1.15f, 0.45f,
                                   saturate(input.World.y * (1.0f / 260.0f)));
    const float haze = saturate(1.0f - exp(-distanceMetres * g_Frame.HazeColour.w)) *
                       0.85f * heightClear;
    colour = lerp(colour, g_Frame.HazeColour.rgb, haze);

    // A gentle vignette of contrast: the ramp was flat, and a lit surface wants a little
    // range. Kept near 1 so the grade still means what the numbers say.
    colour = saturate(colour * 1.06f);
    return float4(colour, 1.0f);
}

#if defined(VZ_TABLE_BINDING)

// The portable path (ps_6_0): the array through root parameter [3] at t2, the
// same single-descriptor table the height field uses at t1. One blob, no heap
// indexing, works on every binding tier the engine supports.
float4 PSMainTable(PsInput input) : SV_Target
{
    return ShadeTerrain(input, g_AlbedoArray, g_NormalsArray);
}

#else

// The direct-heap path (ps_6_6): the same descriptor by its BindlessHeap slot,
// read straight out of ResourceDescriptorHeap - no root table in the way, which
// is what the SM 6.6 binding model exists for.
float4 PSMain(PsInput input) : SV_Target
{
    return ShadeTerrain(input, ResourceDescriptorHeap[g_Terrain.AlbedoSlot],
                        ResourceDescriptorHeap[g_Terrain.NormalSlot]);
}

#endif
