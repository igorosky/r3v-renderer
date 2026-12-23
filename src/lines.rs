//! Line strips in the rendered world: a polyline with a color per point and a
//! width in pixels, for a driven path, a planned path or the outline of a box.
//!
//! GPU lines are one pixel wide, so a strip is drawn as camera facing quads,
//! one per segment, which the vertex shader expands to the width. Segments are
//! not joined and not anti-aliased (the renderer has no anti-aliasing): each
//! one sticks out half the width past its ends, so that consecutive segments
//! overlap and leave no gap at a bend.

use std::collections::BTreeMap;

use wgpu::util::DeviceExt;

use crate::{
    transparency::{center, check_opacity, is_transparent},
    wgpu_utils::{color_target, depth_state, destroy_buffer, srgb_to_linear},
};

/// Most points one strip can have. A strip with more is rejected.
pub const MAX_LINE_POINTS: usize = 1 << 20;
/// Widest a strip can be, in pixels.
pub const MAX_LINE_WIDTH_PX: f32 = 32.0;
/// Narrowest a strip can be, in pixels.
pub const MIN_LINE_WIDTH_PX: f32 = 1.0;

/// A line strip: the points are joined in order.
#[derive(Clone, Debug, PartialEq)]
pub struct LineDescription {
    /// World coordinates, Y up. Each one finite. Fewer than 2 points draw
    /// nothing, which is not an error. At most `MAX_LINE_POINTS`.
    pub points: Vec<[f32; 3]>,
    /// sRGB, each component in 0..1: one per point, or exactly one for the
    /// whole strip. A color between two points is interpolated in linear
    /// space.
    pub colors: Vec<[f32; 3]>,
    /// Width on the screen, from `MIN_LINE_WIDTH_PX` to `MAX_LINE_WIDTH_PX`,
    /// the same at any distance from the camera.
    pub width_px: f32,
    /// True: the voxels and the meshes in front of the strip hide it (and
    /// strips hide each other by depth). False: it is drawn over everything
    /// drawn before it, in the order the strips were created. That includes
    /// everything transparent.
    pub depth_test: bool,
    /// How much the strip covers what is behind it: 1 is opaque, 0 draws
    /// nothing. Below 1 it is blended. A pixel is left out only when the
    /// segment directly before the one drawing it covers it too: a smooth path
    /// blends once, also with close points, but where a strip crosses itself or
    /// turns back it blends again, and one of noisy points less than about a
    /// pixel apart turns blotchy and nearly opaque.
    pub opacity: f32,
}

impl LineDescription {
    /// Why the renderer would refuse this description, if it would.
    pub fn validate(&self) -> Result<(), String> {
        if self.points.len() > MAX_LINE_POINTS {
            return Err(format!(
                "line strip has {} points, at most {MAX_LINE_POINTS} fit",
                self.points.len()
            ));
        }
        if let Some((k, point)) = self
            .points
            .iter()
            .enumerate()
            .find(|(_, point)| !point.iter().all(|coordinate| coordinate.is_finite()))
        {
            return Err(format!("line point {k} is not finite, got {point:?}"));
        }
        if self.colors.len() != 1 && self.colors.len() != self.points.len() {
            return Err(format!(
                "line strip needs one color or one per point ({}), got {} colors",
                self.points.len(),
                self.colors.len()
            ));
        }
        if let Some((k, color)) = self
            .colors
            .iter()
            .enumerate()
            .find(|(_, color)| !color.iter().all(|channel| (0.0..=1.0).contains(channel)))
        {
            return Err(format!(
                "line color {k} needs components between 0 and 1, got {color:?}"
            ));
        }
        if !(MIN_LINE_WIDTH_PX..=MAX_LINE_WIDTH_PX).contains(&self.width_px) {
            return Err(format!(
                "line width must be between {MIN_LINE_WIDTH_PX} and {MAX_LINE_WIDTH_PX} pixels, got {}",
                self.width_px
            ));
        }
        check_opacity(self.opacity)
    }
}

/// A point as the shader reads it: where, and the linear color there.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct LinePoint {
    position: [f32; 3],
    color: [f32; 3],
}

const POINT_STRIDE: wgpu::BufferAddress = std::mem::size_of::<LinePoint>() as wgpu::BufferAddress;
/// Bytes of a uniform the shader reads as a `vec4<f32>`.
const UNIFORM_SIZE: wgpu::BufferAddress = std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress;
/// Room a strip's buffer keeps beyond its points, as a share of them, so that
/// a path growing by a point at a time does not get a new buffer each time.
const GROWTH_DIVISOR: usize = 2;
const MIN_CAPACITY: usize = 16;

/// The points of `description` as the shader reads them, colors in linear.
fn encode(description: &LineDescription) -> Vec<LinePoint> {
    let linear = |color: &[f32; 3]| color.map(|channel| srgb_to_linear(channel) as f32);
    match description.colors.as_slice() {
        [color] => {
            let color = linear(color);
            description
                .points
                .iter()
                .map(|&position| LinePoint { position, color })
                .collect()
        }
        colors => description
            .points
            .iter()
            .zip(colors)
            .map(|(&position, color)| LinePoint {
                position,
                color: linear(color),
            })
            .collect(),
    }
}

struct Strip {
    /// The points, `capacity` of them fit. `None` while the strip has fewer
    /// than 2 points.
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    points: usize,
    width_px: f32,
    depth_test: bool,
    opacity: f32,
    /// The middle of the box around the points, which a transparent strip is
    /// sorted by
    center: [f32; 3],
    /// `[width_px, opacity, 0, 0]`
    style_buffer: wgpu::Buffer,
    /// The frame size and `style_buffer`
    bind_group: wgpu::BindGroup,
}

impl Strip {
    fn is_transparent(&self) -> bool {
        is_transparent(self.opacity)
    }

    fn style(&self) -> [f32; 4] {
        [self.width_px, self.opacity, 0.0, 0.0]
    }
}

/// The line strips of a renderer.
pub(crate) struct LineBatch {
    depth_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    transparent_depth_pipeline: wgpu::RenderPipeline,
    transparent_overlay_pipeline: wgpu::RenderPipeline,
    style_layout: wgpu::BindGroupLayout,
    /// The frame size in pixels, as `[width, height, 0, 0]`
    viewport_buffer: wgpu::Buffer,
    viewport: [u32; 2],
    strips: BTreeMap<u64, Strip>,
    next_id: u64,
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    depth_test: bool,
    transparent: bool,
) -> wgpu::RenderPipeline {
    // A segment is an instance: its start from the points of the buffer and
    // its end from the same buffer one point on
    let attributes = |first_location: u32| {
        [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: first_location,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: std::mem::offset_of!(LinePoint, color) as wgpu::BufferAddress,
                shader_location: first_location + 1,
            },
        ]
    };
    let start = attributes(0);
    let end = attributes(2);
    // A transparent segment also needs the start of the one before it
    let previous = wgpu::vertex_attr_array![4 => Float32x3];
    let buffer = |attributes| wgpu::VertexBufferLayout {
        array_stride: POINT_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes,
    };
    let mut buffers = vec![Some(buffer(&start)), Some(buffer(&end))];
    if transparent {
        buffers.push(Some(buffer(&previous)));
    }
    let mut depth_stencil = depth_state(transparent);
    if !depth_test && let Some(state) = &mut depth_stencil {
        state.depth_write_enabled = Some(false);
        state.depth_compare = Some(wgpu::CompareFunction::Always);
    }
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(match (depth_test, transparent) {
            (true, false) => "Line Depth Render Pipeline",
            (false, false) => "Line Overlay Render Pipeline",
            (true, true) => "Transparent Line Depth Render Pipeline",
            (false, true) => "Transparent Line Overlay Render Pipeline",
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(if transparent {
                "vs_transparent"
            } else {
                "vs_main"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(if transparent {
                "fs_transparent"
            } else {
                "fs_main"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[color_target(color_format, transparent)],
        }),
        // Quads face the camera whichever way their corners wind
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE),
        },
        count: None,
    }
}

impl LineBatch {
    /// Strips drawn into `color_format`, the format of the renderer's other
    /// pipelines.
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let style_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Line Style Bind Group Layout"),
            entries: &[uniform_entry(0), uniform_entry(1)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Line Pipeline Layout"),
            bind_group_layouts: &[Some(camera_layout), Some(&style_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Line Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/line.wgsl").into()),
        });
        let viewport_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Line Viewport Buffer"),
            size: UNIFORM_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipeline = |depth_test, transparent| {
            pipeline(
                device,
                &layout,
                &shader,
                color_format,
                depth_test,
                transparent,
            )
        };
        Self {
            depth_pipeline: pipeline(true, false),
            overlay_pipeline: pipeline(false, false),
            transparent_depth_pipeline: pipeline(true, true),
            transparent_overlay_pipeline: pipeline(false, true),
            style_layout,
            viewport_buffer,
            viewport: [0; 2],
            strips: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Tells the shader the frame size. Writes to the queue only when it
    /// changed; the caller submits.
    pub(crate) fn set_viewport(&mut self, queue: &wgpu::Queue, width: u32, height: u32) {
        if self.viewport == [width, height] {
            return;
        }
        self.viewport = [width, height];
        queue.write_buffer(
            &self.viewport_buffer,
            0,
            bytemuck::bytes_of(&[width as f32, height as f32, 0.0, 0.0]),
        );
    }

    /// The buffer with the frame size in pixels, for other pipelines that
    /// size things in pixels.
    pub(crate) fn viewport_buffer(&self) -> &wgpu::Buffer {
        &self.viewport_buffer
    }

    /// A buffer with the `style` of a strip, and the bind group with it.
    fn bind_style(
        &self,
        device: &wgpu::Device,
        style: [f32; 4],
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let style_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Line Style Buffer"),
            contents: bytemuck::bytes_of(&style),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Line Style Bind Group"),
            layout: &self.style_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.viewport_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: style_buffer.as_entire_binding(),
                },
            ],
        });
        (style_buffer, bind_group)
    }

    /// Adds a strip. The caller has validated `description`, and submits the
    /// queue writes.
    pub(crate) fn create(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        description: &LineDescription,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let (style_buffer, bind_group) = self.bind_style(
            device,
            [description.width_px, description.opacity, 0.0, 0.0],
        );
        let mut strip = Strip {
            buffer: None,
            capacity: 0,
            points: 0,
            width_px: description.width_px,
            depth_test: description.depth_test,
            opacity: description.opacity,
            center: center(&description.points),
            style_buffer,
            bind_group,
        };
        Self::upload(device, queue, &mut strip, &encode(description));
        self.strips.insert(id, strip);
        id
    }

    /// Replaces a strip. The caller has validated `id` and `description`, and
    /// submits the queue writes.
    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u64,
        description: &LineDescription,
    ) {
        let strip = self.strips.get_mut(&id).expect("the caller checked the id");
        let style = strip.style();
        strip.width_px = description.width_px;
        strip.opacity = description.opacity;
        if strip.style() != style {
            queue.write_buffer(&strip.style_buffer, 0, bytemuck::bytes_of(&strip.style()));
        }
        strip.depth_test = description.depth_test;
        strip.center = center(&description.points);
        Self::upload(device, queue, strip, &encode(description));
    }

    /// Writes `points` into the buffer of `strip`, which gets a new one when
    /// they do not fit (or fill a small part of it, so that a strip that
    /// shrank gives its memory back).
    fn upload(device: &wgpu::Device, queue: &wgpu::Queue, strip: &mut Strip, points: &[LinePoint]) {
        strip.points = if points.len() < 2 { 0 } else { points.len() };
        if strip.points == 0 {
            if let Some(buffer) = strip.buffer.take() {
                destroy_buffer(queue, buffer);
            }
            strip.capacity = 0;
            return;
        }
        let fits =
            points.len() <= strip.capacity && strip.capacity <= 4 * points.len().max(MIN_CAPACITY);
        if !fits || strip.buffer.is_none() {
            let capacity = (points.len() + (points.len() / GROWTH_DIVISOR).max(MIN_CAPACITY))
                .min(MAX_LINE_POINTS);
            let new_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Line Strip Buffer"),
                size: capacity as wgpu::BufferAddress * POINT_STRIDE,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(old) = strip.buffer.replace(new_buffer) {
                destroy_buffer(queue, old);
            }
            strip.capacity = capacity;
        }
        queue.write_buffer(
            strip.buffer.as_ref().expect("made above"),
            0,
            bytemuck::cast_slice(points),
        );
    }

    pub(crate) fn remove(&mut self, queue: &wgpu::Queue, id: u64) {
        let strip = self
            .strips
            .remove(&id)
            .unwrap_or_else(|| panic!("line strip {id} does not exist"));
        if let Some(buffer) = strip.buffer {
            destroy_buffer(queue, buffer);
        }
        destroy_buffer(queue, strip.style_buffer);
    }

    pub(crate) fn contains(&self, id: u64) -> bool {
        self.strips.contains_key(&id)
    }

    /// The strips that are sorted with everything else transparent: their ids
    /// and centers.
    pub(crate) fn transparent_strips(&self) -> impl Iterator<Item = (u64, [f32; 3])> {
        self.strips
            .iter()
            .filter(|(_, strip)| strip.depth_test && strip.is_transparent() && strip.points > 0)
            .map(|(&id, strip)| (id, strip.center))
    }

    /// Whether a strip without a depth test is transparent.
    pub(crate) fn has_transparent_overlay(&self) -> bool {
        self.strips
            .values()
            .any(|strip| !strip.depth_test && strip.is_transparent() && strip.points > 0)
    }

    /// Draws the opaque strips, those without a depth test only when
    /// `overlays` says so.
    pub(crate) fn draw_opaque(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
        overlays: bool,
    ) {
        let strips = self
            .strips
            .values()
            .filter(|strip| strip.opacity >= 1.0 && (strip.depth_test || overlays));
        self.draw(pass, camera_bind_group, strips);
    }

    /// Draws the strips without a depth test, opaque and transparent ones.
    pub(crate) fn draw_overlays(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
    ) {
        let strips = self
            .strips
            .values()
            .filter(|strip| strip.opacity > 0.0 && !strip.depth_test);
        self.draw(pass, camera_bind_group, strips);
    }

    /// Draws the strip `id` of `transparent_strips`.
    pub(crate) fn draw_strip(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
        id: u64,
    ) {
        self.draw(pass, camera_bind_group, self.strips.get(&id));
    }

    /// Draws those of `strips` with 2 points or more, in that order.
    fn draw<'a>(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
        strips: impl IntoIterator<Item = &'a Strip>,
    ) {
        let mut pipeline = None;
        for strip in strips {
            let Some(buffer) = &strip.buffer else {
                continue;
            };
            let transparent = strip.is_transparent();
            if pipeline != Some((strip.depth_test, transparent)) {
                pass.set_pipeline(match (strip.depth_test, transparent) {
                    (true, false) => &self.depth_pipeline,
                    (false, false) => &self.overlay_pipeline,
                    (true, true) => &self.transparent_depth_pipeline,
                    (false, true) => &self.transparent_overlay_pipeline,
                });
                pass.set_bind_group(0, camera_bind_group, &[]);
                pipeline = Some((strip.depth_test, transparent));
            }
            pass.set_bind_group(1, &strip.bind_group, &[]);
            // The points from the one numbered `first` on
            let points = |first: wgpu::BufferAddress| {
                buffer
                    .slice(first * POINT_STRIDE..strip.points as wgpu::BufferAddress * POINT_STRIDE)
            };
            let segments = strip.points as u32 - 1;
            pass.set_vertex_buffer(0, points(0));
            pass.set_vertex_buffer(1, points(1));
            if !transparent {
                // Two triangles of a quad for each of the segments
                pass.draw(0..6, 0..segments);
                continue;
            }
            // The first segment has none before it, which its vertices tell
            pass.set_vertex_buffer(2, points(0));
            pass.draw(6..12, 0..1);
            if segments > 1 {
                pass.set_vertex_buffer(0, points(1));
                pass.set_vertex_buffer(1, points(2));
                pass.draw(0..6, 0..segments - 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description() -> LineDescription {
        LineDescription {
            points: vec![[0.0; 3], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            colors: vec![[0.0; 3]],
            width_px: 2.0,
            depth_test: true,
            opacity: 1.0,
        }
    }

    #[track_caller]
    fn refused(description: LineDescription, reason: &str) {
        let message = description.validate().expect_err("accepted");
        assert!(message.contains(reason), "{message:?} lacks {reason:?}");
    }

    #[test]
    fn valid_descriptions_pass() {
        assert_eq!(description().validate(), Ok(()));
        let one_per_point = LineDescription {
            colors: vec![[0.0; 3], [0.5; 3], [1.0; 3]],
            ..description()
        };
        assert_eq!(one_per_point.validate(), Ok(()));
        // Nothing to draw is not an error
        for points in [vec![], vec![[1.0; 3]]] {
            let few = LineDescription {
                points,
                ..description()
            };
            assert_eq!(few.validate(), Ok(()));
        }
        for width_px in [MIN_LINE_WIDTH_PX, MAX_LINE_WIDTH_PX] {
            let width = LineDescription {
                width_px,
                ..description()
            };
            assert_eq!(width.validate(), Ok(()));
        }
    }

    #[test]
    fn points_must_be_finite() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_point = description();
            bad_point.points[1][2] = bad;
            refused(bad_point, "line point 1 is not finite");
        }
    }

    #[test]
    fn colors_are_one_or_one_per_point() {
        for colors in [vec![], vec![[0.0; 3]; 2], vec![[0.0; 3]; 4]] {
            refused(
                LineDescription {
                    colors,
                    ..description()
                },
                "one color or one per point (3)",
            );
        }
        // With no points, no colors is one per point
        let none = LineDescription {
            points: vec![],
            colors: vec![],
            ..description()
        };
        assert_eq!(none.validate(), Ok(()));
    }

    #[test]
    fn colors_are_srgb_components() {
        for bad in [-0.1, 1.1, f32::NAN] {
            let mut bad_color = description();
            bad_color.colors[0][1] = bad;
            refused(bad_color, "between 0 and 1");
        }
    }

    #[test]
    fn width_is_limited() {
        for width_px in [0.0, 0.99, 32.01, f32::NAN, f32::INFINITY, -1.0] {
            refused(
                LineDescription {
                    width_px,
                    ..description()
                },
                "line width must be between 1 and 32 pixels",
            );
        }
    }

    #[test]
    fn line_opacity_is_checked() {
        for opacity in [-0.1, 1.1, f32::NAN] {
            refused(
                LineDescription {
                    opacity,
                    ..description()
                },
                "opacity must be between 0 and 1",
            );
        }
    }

    #[test]
    fn points_are_limited() {
        let fits = LineDescription {
            points: vec![[0.0; 3]; MAX_LINE_POINTS],
            ..description()
        };
        assert_eq!(fits.validate(), Ok(()));
        refused(
            LineDescription {
                points: vec![[0.0; 3]; MAX_LINE_POINTS + 1],
                ..description()
            },
            "at most 1048576",
        );
    }

    #[test]
    fn colors_become_linear_and_one_color_covers_the_strip() {
        let points = encode(&description());
        assert_eq!(points.len(), 3);
        assert!(points.iter().all(|point| point.color == [0.0; 3]));
        assert_eq!(points[1].position, [1.0, 2.0, 3.0]);

        let mid_gray = encode(&LineDescription {
            colors: vec![[0.5, 0.0, 1.0]; 3],
            ..description()
        });
        let [r, g, b] = mid_gray[2].color;
        // 0.5 in sRGB is about 0.214 in linear
        assert!((r - 0.214).abs() < 1.0e-3 && g == 0.0 && (b - 1.0).abs() < 1.0e-6);
        assert_eq!(
            encode(&LineDescription {
                colors: vec![[0.5, 0.0, 1.0]],
                ..description()
            }),
            mid_gray
        );
    }
}
