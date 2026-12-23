const light_direction = vec3<f32>(-0.25, 1.0, -0.25);
const minimum_light_intensity = 0.25;

struct CameraUniform {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@group(1) @binding(0)
var asset_texture: texture_2d<f32>;
@group(1) @binding(1)
var asset_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct InstanceInput {
    @location(3) translation: vec3<f32>,
    @location(4) rotation: vec4<f32>,
    @location(5) color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // For the transparent entry points only
    @location(3) @interpolate(flat) opacity: f32,
};

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn asset_vertex(model: VertexInput, instance: InstanceInput, opacity: f32) -> VertexOutput {
    var out: VertexOutput;
    out.color = instance.color;
    let world_position = rotate(instance.rotation, model.position) + instance.translation;
    out.clip_position = camera.view_proj * vec4<f32>(world_position, 1.0);
    out.normal = rotate(instance.rotation, model.normal);
    out.uv = model.uv;
    out.opacity = opacity;
    return out;
}

@vertex
fn vs_main(
    model: VertexInput,
    instance: InstanceInput,
) -> VertexOutput {
    return asset_vertex(model, instance, 1.0);
}

@vertex
fn vs_transparent(
    model: VertexInput,
    instance: InstanceInput,
    @location(6) opacity: f32,
) -> VertexOutput {
    return asset_vertex(model, instance, opacity);
}

// Markers (src/markers.rs): the unit mesh of a shape, scaled, turned and moved
// by the instance. They have no texture.

struct MarkerVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct MarkerInput {
    @location(2) translation_scale: vec4<f32>,
    @location(3) rotation: vec4<f32>,
    @location(4) color_opacity: vec4<f32>,
};

@vertex
fn vs_marker(
    model: MarkerVertexInput,
    marker: MarkerInput,
) -> VertexOutput {
    var out: VertexOutput;
    out.color = marker.color_opacity.rgb;
    out.opacity = marker.color_opacity.a;
    let scaled = model.position * marker.translation_scale.w;
    let world_position = rotate(marker.rotation, scaled) + marker.translation_scale.xyz;
    out.clip_position = camera.view_proj * vec4<f32>(world_position, 1.0);
    out.normal = rotate(marker.rotation, model.normal);
    out.uv = vec2<f32>(0.0);
    return out;
}

fn light_intensity(normal: vec3<f32>) -> f32 {
    let intensity = max(dot(normalize(normal), normalize(light_direction)), minimum_light_intensity);
    return smoothstep(0.2, 1.0, intensity);
}

fn asset_color(in: VertexOutput) -> vec3<f32> {
    let texel = textureSample(asset_texture, asset_sampler, in.uv).rgb;
    return in.color * texel * light_intensity(in.normal);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(asset_color(in), 1.0);
}

@fragment
fn fs_transparent(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(asset_color(in), in.opacity);
}

@fragment
fn fs_marker(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color * light_intensity(in.normal), 1.0);
}

@fragment
fn fs_transparent_marker(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color * light_intensity(in.normal), in.opacity);
}
