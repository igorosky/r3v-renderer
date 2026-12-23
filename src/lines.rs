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

use crate::wgpu_utils::{destroy_buffer, srgb_to_linear};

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
    /// drawn before it, in the order the strips were created.
    pub depth_test: bool,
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
        Ok(())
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
    /// `[width_px, 0, 0, 0]`
    style_buffer: wgpu::Buffer,
    /// The frame size and `style_buffer`
    bind_group: wgpu::BindGroup,
}

/// The line strips of a renderer.
pub(crate) struct LineBatch {
    depth_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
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
    let buffer = |attributes| wgpu::VertexBufferLayout {
        array_stride: POINT_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if depth_test {
            "Line Depth Render Pipeline"
        } else {
            "Line Overlay Render Pipeline"
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(buffer(&start)), Some(buffer(&end))],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        // Quads face the camera whichever way their corners wind
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(depth_test),
            depth_compare: Some(if depth_test {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::Always
            }),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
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
        Self {
            depth_pipeline: pipeline(device, &layout, &shader, color_format, true),
            overlay_pipeline: pipeline(device, &layout, &shader, color_format, false),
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

    /// The style buffer of a strip of `width_px`, and the bind group with it.
    fn style(&self, device: &wgpu::Device, width_px: f32) -> (wgpu::Buffer, wgpu::BindGroup) {
        let style_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Line Style Buffer"),
            contents: bytemuck::bytes_of(&[width_px, 0.0, 0.0, 0.0]),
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
        let (style_buffer, bind_group) = self.style(device, description.width_px);
        let mut strip = Strip {
            buffer: None,
            capacity: 0,
            points: 0,
            width_px: description.width_px,
            depth_test: description.depth_test,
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
        if strip.width_px != description.width_px {
            queue.write_buffer(
                &strip.style_buffer,
                0,
                bytemuck::bytes_of(&[description.width_px, 0.0, 0.0, 0.0]),
            );
            strip.width_px = description.width_px;
        }
        strip.depth_test = description.depth_test;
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

    /// Draws every strip with 2 points or more, in the order they were made.
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
    ) {
        let mut pipeline = None;
        for strip in self.strips.values() {
            let Some(buffer) = &strip.buffer else {
                continue;
            };
            if pipeline != Some(strip.depth_test) {
                pass.set_pipeline(if strip.depth_test {
                    &self.depth_pipeline
                } else {
                    &self.overlay_pipeline
                });
                pass.set_bind_group(0, camera_bind_group, &[]);
                pipeline = Some(strip.depth_test);
            }
            pass.set_bind_group(1, &strip.bind_group, &[]);
            let used = strip.points as wgpu::BufferAddress * POINT_STRIDE;
            pass.set_vertex_buffer(0, buffer.slice(..used));
            pass.set_vertex_buffer(1, buffer.slice(POINT_STRIDE..used));
            // Two triangles of a quad for each of the segments
            pass.draw(0..6, 0..strip.points as u32 - 1);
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
