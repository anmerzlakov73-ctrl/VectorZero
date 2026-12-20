// -----------------------------------------------------------------------------
// Terrain.ps.hlsl - per-pixel normals, a sun, a sky, and a material grade.
//
// What was here before was a monochrome ramp by altitude: enough to read the shape of a
// coast, and nothing more - no light, so every slope was exactly as bright as the flat
// ground beside it, which is most of why the archipelago looked like a painted model
// rather than a place. This shader keeps the ramp as a *material* and lights it, and the
// material now answers to more than height:
//
//   normal      the height field's gradient, per pixel, from four taps half a texel out;
//               past 200 m the texel is smaller than a pixel, so the gradient stops being
//               worth four more taps and the normal is left to the geometry.
//   micro       procedural relief at 0.18 .. 3 m - erosion folds, beach ripple, gravel
//               grain - and a ridged crack field on top, both faded in over the first
//               200 m and out again, in world space so the same patch of ground has the
//               same relief whichever ring drew it. This is the answer to a 2 m height
//               field under half-metre geometry: the silhouette cannot carry detail
//               finer than its texture, but the *shading* can, and that is what the eye
//               reads as roughness instead of clay.
//   cavity      the local curvature of the field, four taps four metres out: a gully is
//               darker than its walls, a ridge crest lighter than its flanks. It is the
//               term that makes the water's channels read as channels from the air.
//   grade       wet dark sand at the waterline and light dry sand above it, dense
//               tropical green on the wet flat ground in 50..200 m patches that follow a
//               moisture noise and the slope's aspect, forest on the hills, and layered
//               ochre-grey rock with vertical runoff streaks where the ground is steep
//               enough to shed soil - a cliff is rock whatever height it stands at, and
//               the snow line only takes the peaks where it can lie.
//   air         one directional light from the frame block: N.L, no specular (the ground
//               is rough everywhere), plus a hemisphere ambient - sky above, warm bounce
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
// Four octaves of value noise, world-space, no texture: 3 m folds, 1.2 m gravel,
// 0.45 m ripple and 0.18 m grain. Value noise rather than a gradient noise because the
// derivative is taken by finite difference anyway, and because four hashes and a
// smoothstep are all a pixel can afford at 1080p.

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
    metres += 0.05f * (ValueNoise(xz * (1.0f / 0.18f) + 7.0f) - 0.5f);
    return metres;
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

// The field's normal at a point: the gradient by central differences half a texel out,
// which is the finest the data has, and is what turns the ridge lines and the gully walls
// into slopes instead of flat colour. Then the micro-relief's gradient, at its own scale,
// added in the same plane, and with it the crack field's - a fracture is a shading line,
// and a line in the normal is what makes it catch the light.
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

        const float c = 0.55f;
        const float cl = RockCracks(xz - float2(c, 0.0f));
        const float cr = RockCracks(xz + float2(c, 0.0f));
        const float cb = RockCracks(xz - float2(0.0f, c));
        const float cf = RockCracks(xz + float2(0.0f, c));
        gradient += float2(cr - cl, cf - cb) * ((1.0f / (2.0f * c)) * nearField * 0.6f);
    }

    return normalize(float3(-gradient.x, 1.0f, -gradient.y));
}

// ---- cavity ------------------------------------------------------------------------
//
// The field's curvature, four taps four metres out: the average of the ring minus the
// centre. Positive in a gully (the walls stand above the floor), negative on a crest.
// Measured in metres and faded with the same distance curve as the relief, because past a
// few hundred metres a four-metre basin is under a pixel and the term would be noise.

float Curvature(float2 xz, float distanceMetres)
{
    const float e = kTexelMetres * 2.0f;
    const float centre = TerrainHeight(xz);
    const float around = (TerrainHeight(xz + float2(e, 0.0f)) +
                          TerrainHeight(xz - float2(e, 0.0f)) +
                          TerrainHeight(xz + float2(0.0f, e)) +
                          TerrainHeight(xz - float2(0.0f, e))) * 0.25f;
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
// cliff face is rock whatever height it is at - and the rock itself is layered ochre and
// grey with vertical runoff streaks down the fall line. The peaks get snow only where it
// can lie.
float3 SurfaceAlbedo(float y, float3 normal, float2 xz, float curvature,
                     float distanceMetres)
{
    const float3 abyss   = float3(0.035f, 0.050f, 0.070f);  // -36 m and below
    const float3 shelf   = float3(0.085f, 0.115f, 0.150f);  // -22 .. -6 m
    const float3 lagoon  = float3(0.150f, 0.220f, 0.240f);  // -6 .. -1 m
    const float3 wetSand = float3(0.330f, 0.300f, 0.245f);  // the tide line, 0 .. 1 m
    const float3 sand    = float3(0.680f, 0.630f, 0.500f);  // dry beach, 1 .. 5 m
    const float3 grass   = float3(0.300f, 0.395f, 0.205f);  // the sunward green
    const float3 jungle  = float3(0.165f, 0.300f, 0.135f);  // the wet green
    const float3 forest  = float3(0.190f, 0.285f, 0.150f);  // the hills above them
    const float3 ochre   = float3(0.520f, 0.415f, 0.290f);  // the cliff's warm layer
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

    // Rock: layered ochre and grey. The layers follow elevation - sediment does - wobbled
    // by a slow noise so no band is a contour line, and down the fall line the face gets
    // vertical runoff streaks: noise stretched along the slope direction, which is the
    // normal's horizontal negated, so the streaks run downhill wherever the face points.
    const float strata = ValueNoise(float2((y + (xz.x + xz.y) * 0.05f) * 0.45f,
                                           (xz.x - xz.y) * 0.03f));
    float3 rock = MixColour(grey, ochre, strata);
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
    const float curvature = Curvature(input.World.xz, distanceMetres);
    const float3 albedo = SurfaceAlbedo(input.World.y, normal, input.World.xz,
                                        curvature, distanceMetres);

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
