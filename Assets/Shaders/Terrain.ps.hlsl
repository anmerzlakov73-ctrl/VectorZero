// -----------------------------------------------------------------------------
// Terrain.ps.hlsl - per-pixel normals, a sun, a sky, and a height/slope grade.
//
// What was here before was a monochrome ramp by altitude: enough to read the shape of a
// coast, and nothing more - no light, so every slope was exactly as bright as the flat
// ground beside it, which is most of why the archipelago looked like a painted model
// rather than a place. This shader keeps the ramp as a *material* and lights it:
//
//   normal      the height field's gradient, per pixel, from four taps half a texel out;
//               past 200 m the texel is smaller than a pixel, so the gradient stops being
//               worth four more taps and the normal is left to the geometry.
//   micro      procedural relief at 0.4 .. 3 m - erosion folds, beach ripple, loose rock -
//               faded in over the first 200 m and out again, in world space so the same
//               patch of ground has the same relief whichever ring drew it. This is the
//               answer to a 2 m height field under half-metre geometry: the silhouette
//               cannot carry detail finer than its texture, but the *shading* can, and
//               that is what the eye reads as roughness instead of clay.
//   sun        one directional light from the frame block: N.L, no specular (the ground is
//               rough everywhere), plus a hemisphere ambient - sky above, warm bounce
//               below - and a distance haze that meets the horizon at 37% of the way in.
//   grade      sand on the shore, grass on the gentle slopes, grey rock where the slope is
//               steep enough to shed soil, and pale snow/stone on the peaks, blended by
//               height and by slope so a cliff reads as a cliff from any distance.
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

// b0: the same fourteen values the vertex shader is handed, in the same order. All the
// pixel shader reads is the fill mode - the wireframe tint - but the block is kept
// field-for-field with TerrainConstants in Terrain.vs.hlsl, which is what
// TerrainPass::DrawConstants is static_asserted against. A block that disagreed here would
// not fail: it would silently read the wrong word, which is why the whole thing is copied
// rather than trimmed to the one field this file uses.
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

Texture2D<float> g_Heightmap : register(t1);
SamplerState     g_LinearClamp : register(s0);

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

// The radius the field's gradient is read at: half a texel, so the two samples either side
// of a pixel straddle exactly one texel centre and the difference *is* the slope of the
// surface the bilinear filter draws between them. A radius that changed with the ring, or
// with the distance, would shade the same hill two ways either side of a ring boundary -
// the one thing this pass cannot afford now that nine rings draw the same ground.
//
// Nothing in this file reads the ring, the level, the camera or the frame time except the
// haze and the relief fade, both of which are functions of the world position (the camera's
// is a frame constant, so every ring computes the same value for the same pixel).
static const float kNormalRadiusMetres = kTexelMetres * 0.5f;

float TerrainHeight(float2 xz)
{
    const float2 uv = (xz + float2(kHalfMetres, kHalfMetres)) * (1.0f / kFieldMetres);
    return g_Heightmap.SampleLevel(g_LinearClamp, uv, 0.0f);
}

// ---- micro-relief ----------------------------------------------------------------
//
// Three octaves of value noise, world-space, no texture: 3 m folds, 1.2 m gravel and
// 0.45 m ripple. Value noise rather than a gradient noise because the derivative is taken
// by finite difference anyway, and because four hashes and a smoothstep are all a pixel
// can afford at 1080p.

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

// Metres of relief at a world position, signed around zero. The amplitudes are small on
// purpose: this is a *shading* device, not a second height field, and a bump that moved
// the silhouette would have to be in the vertex shader and in the collision.
float MicroRelief(float2 xz)
{
    float metres = 0.55f * (ValueNoise(xz * (1.0f / 3.0f)) - 0.5f);
    metres += 0.25f * (ValueNoise(xz * (1.0f / 1.2f)) - 0.5f);
    metres += 0.10f * (ValueNoise(xz * (1.0f / 0.45f)) - 0.5f);
    return metres;
}

// ---- the surface normal ----------------------------------------------------------

// The field's normal at a point: the gradient by central differences half a texel out,
// which is the finest the data has, and is what turns the terraces and the ridge lines
// into slopes instead of flat colour. Then the micro-relief's gradient, at its own scale,
// added in the same plane.
float3 SurfaceNormal(float2 xz, float distanceMetres)
{
    const float e = kNormalRadiusMetres;

    const float hl = TerrainHeight(xz - float2(e, 0.0f));
    const float hr = TerrainHeight(xz + float2(e, 0.0f));
    const float hb = TerrainHeight(xz - float2(0.0f, e));
    const float hf = TerrainHeight(xz + float2(0.0f, e));

    float2 gradient = float2(hr - hl, hf - hb) * (1.0f / (2.0f * e));

    // Relief fades with distance: past 200 m a 0.45 m ripple is smaller than a pixel and
    // the gradient would be pure aliasing. Two bands so the transition is not a ring.
    // `near` and `far` are reserved words in the older HLSL dialects; DXC 2021 is not
    // required to accept them, and the C++ side has the same rule for windows.h. One
    // spelling that cannot collide is cheaper than finding out which compiler cares.
    const float nearField = saturate(1.0f - (distanceMetres * (1.0f / 200.0f)));
    if (nearField > 0.0f)
    {
        const float m = 0.35f;
        const float ml = MicroRelief(xz - float2(m, 0.0f));
        const float mr = MicroRelief(xz + float2(m, 0.0f));
        const float mb = MicroRelief(xz - float2(0.0f, m));
        const float mf = MicroRelief(xz + float2(0.0f, m));
        gradient += float2(mr - ml, mf - mb) * ((1.0f / (2.0f * m)) * nearField);
    }

    return normalize(float3(-gradient.x, 1.0f, -gradient.y));
}

// ---- the grade -------------------------------------------------------------------

float3 MixColour(float3 low, float3 high, float t)
{
    return low + (high - low) * saturate(t);
}

// Height bands, then slope. The bands are the world's own: deep strait, shelf, lagoon,
// the shore, the terraced plains, the wet green of the hills, the rock above 150 m. The
// slope term overrides them where the ground is steeper than about 40 degrees - a cliff
// face is rock whatever height it is at - and the peaks get snow only where it can lie.
float3 SurfaceAlbedo(float y, float3 normal, float2 xz)
{
    const float3 abyss  = float3(0.035f, 0.050f, 0.070f);   // -36 m and below
    const float3 shelf  = float3(0.085f, 0.115f, 0.150f);   // -22 .. -6 m
    const float3 lagoon = float3(0.150f, 0.220f, 0.240f);   // -6 .. -1 m
    const float3 sand   = float3(0.660f, 0.610f, 0.470f);   // the shore, 0 .. 4 m
    const float3 grass  = float3(0.300f, 0.395f, 0.205f);   // the terraced plains
    const float3 forest = float3(0.190f, 0.285f, 0.150f);   // the wet hills above them
    const float3 rock   = float3(0.430f, 0.410f, 0.375f);   // the volcanic flanks
    const float3 stone  = float3(0.720f, 0.715f, 0.690f);   // the peaks, above 300 m
    const float3 snow   = float3(0.880f, 0.900f, 0.930f);   // ...where it can lie

    float3 colour = abyss;
    colour = MixColour(colour, shelf,  (y + 22.0f) * (1.0f / 16.0f));
    colour = MixColour(colour, lagoon, (y + 6.0f) * (1.0f / 5.0f));
    colour = MixColour(colour, sand,   (y + 1.0f) * (1.0f / 5.0f));
    colour = MixColour(colour, grass,  (y - 4.0f) * (1.0f / 22.0f));
    colour = MixColour(colour, forest, (y - 26.0f) * (1.0f / 70.0f));
    colour = MixColour(colour, rock,   (y - 96.0f) * (1.0f / 54.0f));
    colour = MixColour(colour, stone,  (y - 300.0f) * (1.0f / 60.0f));

    // Mid heights: the terraced flanks between the shore and the rock line are where
    // green and grey used to alternate in hard bands. Pull the colour toward its own
    // luminance over that range - grass and rock then differ by tone instead of by
    // hue, and a terrace step reads as one hillside rather than zebra stripes.
    const float midBand = saturate((y - 4.0f) * (1.0f / 26.0f)) *
                          (1.0f - saturate((y - 120.0f) * (1.0f / 60.0f)));
    const float grey = dot(colour, float3(0.2126f, 0.7152f, 0.0722f));
    colour = lerp(colour, float3(grey, grey, grey), midBand * 0.35f);

    // Slope: 0 on the flat, 1 on a wall. Rock from about 40 degrees, and it takes the
    // colour over completely by 60 - soil does not stay on a cliff. The boundary is a
    // wide smoothstep rather than a narrow threshold, and it is broken up at three
    // scales: a slow world-space noise so no contour ever draws one hard edge across
    // a whole hillside, plus two high-frequency ones (9 m and 3.5 m) so the edge
    // dithers patch by patch. Without the fast pair the boundary still follows the
    // height contours closely enough that a flank reads as alternating green and grey
    // tiger stripes; with it, grass, soil and rock interlock instead of banding.
    const float steep = saturate((1.0f - saturate(normal.y)) * 3.2f);
    const float slopeEdge = steep +
                            ((ValueNoise(xz * (1.0f / 23.0f)) - 0.5f) * 0.14f) +
                            ((ValueNoise(xz * (1.0f / 9.0f) + 17.0f) - 0.5f) * 0.16f) +
                            ((ValueNoise(xz * (1.0f / 3.5f) + 53.0f) - 0.5f) * 0.12f);
    colour = lerp(colour, rock, smoothstep(0.14f, 0.78f, slopeEdge));

    // Snow: only high and only where it is not too steep to lie, and only above 260 m.
    const float high = saturate((y - 260.0f) * (1.0f / 90.0f));
    colour = lerp(colour, snow, high * saturate(1.0f - (steep * 1.4f)));

    // A slow world-space mottle, so a hectare of grass is not one number. Cheap, and it is
    // the same mottle in every ring because it is a function of world position.
    const float mottle = (ValueNoise(xz * (1.0f / 9.0f)) - 0.5f) * 0.10f;
    return saturate(colour * (1.0f + mottle));
}

float4 PSMain(PsInput input) : SV_Target
{
    // The wireframe keeps the one bright line colour: it is drawn to be followed, and a
    // 0.5 m cell on a 4 km field is thin enough already.
    if (g_Terrain.FillMode != 0u)
    {
        return float4(saturate(g_Frame.BaseColor.rgb * 1.6f), 1.0f);
    }

    const float3 toCamera = g_Frame.CameraPosition.xyz - input.World;
    const float distanceMetres = length(toCamera);

    const float3 normal = SurfaceNormal(input.World.xz, distanceMetres);
    const float3 albedo = SurfaceAlbedo(input.World.y, normal, input.World.xz);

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

    // Haze: what the air does at 200 m and at 4 km. Exponential on distance, linear in the
    // frame's density, so the far rings fade into one colour and the field's edge is the
    // horizon rather than a cut. The weight stops short of the full curve: the haze colour
    // is brighter than any ground it covers, and at full strength it overexposed the far
    // mountains instead of only pushing them back.
    const float haze = saturate(1.0f - exp(-distanceMetres * g_Frame.HazeColour.w)) * 0.85f;
    colour = lerp(colour, g_Frame.HazeColour.rgb, haze);

    // A gentle vignette of contrast: the ramp was flat, and a lit surface wants a little
    // range. Kept near 1 so the grade still means what the numbers say.
    colour = saturate(colour * 1.06f);
    return float4(colour, 1.0f);
}
