// Billboards (src/billboards.rs): every instance is a textured rectangle of six
// vertices around its position, parallel to the view plane, with the camera's
// right and up as its axes.
//
// The texture is filtered here and not by a sampler: only the texels of the
// billboard's region count, so that neighbors in an atlas do not bleed in, and
// each counts by its alpha, so that the color of a clear texel does not show at
// the edge of an opaque one.

struct CameraUniform {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var billboard_texture: texture_2d<f32>;

// The frame size in pixels in x and y
@group(2) @binding(0)
var<uniform> viewport: vec4<f32>;

struct Billboard {
    @location(0) position: vec3<f32>,
    // 1 when the size is in pixels, 0 when it is in meters
    @location(1) in_pixels: f32,
    @location(2) size: vec2<f32>,
    // u0 v0 u1 v1: (u0, v0) is the top left corner
    @location(3) uv_rect: vec4<f32>,
    // Linear color and opacity
    @location(4) color_opacity: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) uv_rect: vec4<f32>,
    @location(2) @interpolate(flat) color_opacity: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, billboard: Billboard) -> VertexOutput {
    // (0, 0) is the top left corner, (1, 1) the bottom right one
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vertex];
    // From the middle, to the right and up
    let offset = vec2<f32>(corner.x - 0.5, 0.5 - corner.y) * billboard.size;

    var out: VertexOutput;
    let view_proj = camera.view_proj;
    if (billboard.in_pixels != 0.0) {
        let center = view_proj * vec4<f32>(billboard.position, 1.0);
        // A pixel is 2 / size in normalized device coordinates, which are
        // clip coordinates over w
        out.clip_position = vec4<f32>(
            center.xy + offset * 2.0 / viewport.xy * center.w,
            center.zw,
        );
    } else {
        // The x and y of clip space grow along the camera's right and up: the
        // first two rows of the matrix point that way
        let right = normalize(vec3<f32>(view_proj[0].x, view_proj[1].x, view_proj[2].x));
        let up = normalize(vec3<f32>(view_proj[0].y, view_proj[1].y, view_proj[2].y));
        let position = billboard.position + right * offset.x + up * offset.y;
        out.clip_position = view_proj * vec4<f32>(position, 1.0);
    }
    out.uv = mix(billboard.uv_rect.xy, billboard.uv_rect.zw, corner);
    out.uv_rect = billboard.uv_rect;
    out.color_opacity = billboard.color_opacity;
    return out;
}

// The texture at `uv`, filtered linearly within the texels of `rect` and
// repeating outside 0..1. The color is weighted by the alpha.
fn region_color(uv: vec2<f32>, rect: vec4<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(billboard_texture));
    // Between the centers of the outermost texels of the region, or its
    // middle when it is narrower than a texel
    let half_texel = 0.5 / size;
    let middle = 0.5 * (rect.xy + rect.zw);
    let low = min(min(rect.xy, rect.zw) + half_texel, middle);
    let high = max(max(rect.xy, rect.zw) - half_texel, middle);
    // In texels from the center of the first one
    let at = clamp(uv, low, high) * size - 0.5;
    let first = vec2<i32>(floor(at));
    let share = at - floor(at);

    let texels = vec2<i32>(size);
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let step = vec2<i32>(k % 2, k / 2);
        let wrapped = ((first + step) % texels + texels) % texels;
        let texel = textureLoad(billboard_texture, wrapped, 0);
        let weight = select(1.0 - share, share, step == vec2<i32>(1));
        sum += weight.x * weight.y * vec4<f32>(texel.rgb * texel.a, texel.a);
    }
    if (sum.a <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(sum.rgb / sum.a, sum.a);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color_opacity * region_color(in.uv, in.uv_rect);
}
