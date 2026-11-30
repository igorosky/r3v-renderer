// Line strips as camera facing quads: every segment is an instance of six
// vertices, expanded to a width in pixels around the segment as it is
// projected to the screen. The segment's end points come from two vertex
// buffers on the same points, one point apart.

struct CameraUniform {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

// The frame size in pixels in x and y
@group(1) @binding(0)
var<uniform> viewport: vec4<f32>;

// The width of the strip in pixels in x
@group(1) @binding(1)
var<uniform> style: vec4<f32>;

struct Segment {
    @location(0) start_position: vec3<f32>,
    @location(1) start_color: vec3<f32>,
    @location(2) end_position: vec3<f32>,
    @location(3) end_color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, segment: Segment) -> VertexOutput {
    var out: VertexOutput;
    var start = camera.view_proj * vec4<f32>(segment.start_position, 1.0);
    var end = camera.view_proj * vec4<f32>(segment.end_position, 1.0);
    var start_color = segment.start_color;
    var end_color = segment.end_color;

    // Clip the segment at the near plane (z = 0 in clip space) before
    // dividing by w, which is not positive behind the camera
    if (start.z < 0.0 && end.z < 0.0) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = start_color;
        return out;
    }
    if (start.z < 0.0) {
        let t = start.z / (start.z - end.z);
        start = mix(start, end, t);
        start_color = mix(start_color, end_color, t);
    } else if (end.z < 0.0) {
        let t = end.z / (end.z - start.z);
        end = mix(end, start, t);
        end_color = mix(end_color, start_color, t);
    }

    // The segment on the screen in pixels from its center, y up
    let half_size = 0.5 * viewport.xy;
    let start_px = start.xy / start.w * half_size;
    let end_px = end.xy / end.w * half_size;
    var direction = vec2<f32>(1.0, 0.0);
    let length_px = length(end_px - start_px);
    if (length_px > 1.0e-6) {
        direction = (end_px - start_px) / length_px;
    }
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
    let half_width = 0.5 * style.x;
    // Past the end by half the width, so that consecutive segments overlap
    let along = (2.0 * corner.x - 1.0) * half_width;
    let offset_px = direction * along + normal * (corner.y * half_width);

    let clip = mix(start, end, corner.x);
    // A pixel is 2 / size in normalized device coordinates, which are
    // clip coordinates over w
    out.clip_position = vec4<f32>(
        clip.xy + offset_px / half_size * clip.w,
        clip.z,
        clip.w,
    );
    out.color = mix(start_color, end_color, corner.x);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
