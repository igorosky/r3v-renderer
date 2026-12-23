// Line strips as camera facing quads: every segment is an instance of six
// vertices, expanded to a width in pixels around the segment as it is
// projected to the screen. The segment's end points come from two vertex
// buffers on the same points, one point apart.
//
// Consecutive segments overlap, many times over where the points are less than
// a line width apart. A transparent strip should blend once per pixel, so its
// fragments work out which pixels are the segment's, and leave out those the
// segment before covers. Only that one segment is looked at: this blends once
// along a smooth path, but not where a strip crosses itself or turns back, nor
// along noisy points less than about a pixel apart, which turn blotchy and
// nearly opaque.

struct CameraUniform {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

// The frame size in pixels in x and y
@group(1) @binding(0)
var<uniform> viewport: vec4<f32>;

// The width of the strip in pixels in x and its opacity in y
@group(1) @binding(1)
var<uniform> style: vec4<f32>;

struct Segment {
    @location(0) start_position: vec3<f32>,
    @location(1) start_color: vec3<f32>,
    @location(2) end_position: vec3<f32>,
    @location(3) end_color: vec3<f32>,
};

// A segment in clip space, cut at the near plane
struct Projected {
    // False when it is all behind the near plane
    visible: bool,
    start: vec4<f32>,
    end: vec4<f32>,
    // How much of the segment is cut off at either end
    start_cut: f32,
    end_cut: f32,
};

fn project(start_position: vec3<f32>, end_position: vec3<f32>) -> Projected {
    var out: Projected;
    out.start = camera.view_proj * vec4<f32>(start_position, 1.0);
    out.end = camera.view_proj * vec4<f32>(end_position, 1.0);
    // Clip the segment at the near plane (z = 0 in clip space) before
    // dividing by w, which is not positive behind the camera
    out.visible = !(out.start.z < 0.0 && out.end.z < 0.0);
    if (!out.visible) {
        return out;
    }
    if (out.start.z < 0.0) {
        out.start_cut = out.start.z / (out.start.z - out.end.z);
        out.start = mix(out.start, out.end, out.start_cut);
    } else if (out.end.z < 0.0) {
        out.end_cut = out.end.z / (out.end.z - out.start.z);
        out.end = mix(out.end, out.start, out.end_cut);
    }
    return out;
}

// The ends of a segment on the screen in pixels from its center, y up: the
// start in xy and the end in zw
fn ends_on_screen(segment: Projected) -> vec4<f32> {
    let half_size = 0.5 * viewport.xy;
    return vec4<f32>(
        segment.start.xy / segment.start.w * half_size,
        segment.end.xy / segment.end.w * half_size,
    );
}

// The direction of a segment on the screen, to the right for a point
fn direction_on_screen(ends: vec4<f32>) -> vec2<f32> {
    let along = ends.zw - ends.xy;
    let length_px = length(along);
    if (length_px > 1.0e-6) {
        return along / length_px;
    }
    return vec2<f32>(1.0, 0.0);
}

struct Corner {
    clip_position: vec4<f32>,
    color: vec3<f32>,
};

// The corner `vertex` of the quad `half_width` pixels around a segment
fn expand(
    vertex: u32,
    projected: Projected,
    ends: vec4<f32>,
    segment: Segment,
    half_width: f32,
) -> Corner {
    let direction = direction_on_screen(ends);
    let normal = vec2<f32>(-direction.y, direction.x);

    // Which end of the segment (0 or 1) and which side of it (-1 or 1)
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vertex];
    // Past the end by half the width, so that consecutive segments overlap
    let along = (2.0 * corner.x - 1.0) * half_width;
    let offset_px = direction * along + normal * (corner.y * half_width);

    let clip = mix(projected.start, projected.end, corner.x);
    let start_color = mix(segment.start_color, segment.end_color, projected.start_cut);
    let end_color = mix(segment.end_color, segment.start_color, projected.end_cut);
    var out: Corner;
    // A pixel is 2 / size in normalized device coordinates, which are
    // clip coordinates over w
    out.clip_position = vec4<f32>(
        clip.xy + offset_px / (0.5 * viewport.xy) * clip.w,
        clip.z,
        clip.w,
    );
    out.color = mix(start_color, end_color, corner.x);
    return out;
}

const outside_the_frame = vec4<f32>(2.0, 2.0, 2.0, 1.0);

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, segment: Segment) -> VertexOutput {
    var out: VertexOutput;
    let projected = project(segment.start_position, segment.end_position);
    if (!projected.visible) {
        out.clip_position = outside_the_frame;
        out.color = segment.start_color;
        return out;
    }
    let ends = ends_on_screen(projected);
    let corner = expand(vertex, projected, ends, segment, 0.5 * style.x);
    out.clip_position = corner.clip_position;
    out.color = corner.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

struct TransparentVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    // As of ends_on_screen, of the segment and of the one before it
    @location(1) @interpolate(flat) ends: vec4<f32>,
    @location(2) @interpolate(flat) previous_ends: vec4<f32>,
    // 1 when there is a segment before it, else 0
    @location(3) @interpolate(flat) has_previous: u32,
};

// The segment before starts at previous_position and ends where this one
// starts. The first segment of a strip, which has none, is drawn with the
// vertices 6 to 11 instead of 0 to 5.
@vertex
fn vs_transparent(
    @builtin(vertex_index) vertex: u32,
    segment: Segment,
    @location(4) previous_position: vec3<f32>,
) -> TransparentVertexOutput {
    var out: TransparentVertexOutput;
    let projected = project(segment.start_position, segment.end_position);
    if (!projected.visible) {
        out.clip_position = outside_the_frame;
        return out;
    }
    out.ends = ends_on_screen(projected);
    if (vertex < 6u) {
        let previous = project(previous_position, segment.start_position);
        if (previous.visible) {
            out.previous_ends = ends_on_screen(previous);
            out.has_previous = 1u;
        }
    }
    // A pixel wider all around: which pixels are drawn is up to the fragments
    let corner = expand(vertex % 6u, projected, out.ends, segment, 0.5 * style.x + 1.0);
    out.clip_position = corner.clip_position;
    out.color = corner.color;
    return out;
}

// Whether a segment covers a point of the screen
fn covers(ends: vec4<f32>, point: vec2<f32>) -> bool {
    let half_width = 0.5 * style.x;
    let direction = direction_on_screen(ends);
    let from_start = point - ends.xy;
    let along = dot(from_start, direction);
    let across = dot(from_start, vec2<f32>(-direction.y, direction.x));
    let end = length(ends.zw - ends.xy) + half_width;
    return along >= -half_width && along < end && across >= -half_width && across < half_width;
}

@fragment
fn fs_transparent(in: TransparentVertexOutput) -> @location(0) vec4<f32> {
    let half_size = 0.5 * viewport.xy;
    let point = vec2<f32>(in.clip_position.x - half_size.x, half_size.y - in.clip_position.y);
    if (!covers(in.ends, point) || (in.has_previous != 0u && covers(in.previous_ends, point))) {
        discard;
    }
    return vec4<f32>(in.color, style.y);
}
