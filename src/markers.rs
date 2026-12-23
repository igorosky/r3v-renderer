//! Batched markers: many instances of one shape, such as goals, samples or
//! waypoints, set in one call.
//!
//! A set of markers is one instance buffer, written as a whole, and drawn
//! with one draw call from the unit mesh of its shape. Sets have ids of their
//! own, apart from those of assets.

use std::{collections::BTreeMap, ops::Range};

use wgpu::util::DeviceExt;

use crate::{
    geometry::{RealTriangle, Vertex},
    renderer::MAX_TRANSPARENT_INSTANCES,
    shapes,
    transparency::{TransparentPass, center, check_opacity, is_transparent},
    wgpu_utils::{
        BASIC_VERTEX_BUFFER_LAYOUT, color_target, depth_state, destroy_buffer, srgb_to_linear,
    },
};

/// Most markers one set can have. A set with more is rejected.
pub const MAX_MARKERS: usize = 1 << 20;

/// Radius of the head of the arrow marker of scale 1, half its width.
const ARROW_MARKER_RADIUS: f32 = 0.2;

/// What every marker of a set looks like. All are centered on the position of
/// the marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerShape {
    /// A sphere, its scale is the diameter
    Sphere,
    /// A cube, its scale is the edge
    Cube,
    /// A cone pointing along +X of its own frame, its scale is both the
    /// diameter of the base and the length
    Cone,
    /// An arrow pointing along +X of its own frame, its scale is the length.
    /// The head is 0.4 of that across.
    Arrow,
}

impl MarkerShape {
    const ALL: [Self; 4] = [Self::Sphere, Self::Cube, Self::Cone, Self::Arrow];

    /// The triangles of a marker of scale 1 and no rotation.
    fn unit_mesh(self) -> Vec<RealTriangle> {
        match self {
            Self::Sphere => shapes::capsule(0.5, 0.0),
            Self::Cube => shapes::cuboid([1.0; 3]),
            Self::Cone => along_x(shapes::cone(0.5, 1.0)),
            Self::Arrow => along_x(shapes::arrow(ARROW_MARKER_RADIUS, 1.0)),
        }
    }
}

/// Turns a shape with its axis along Z into one with its axis along X. The
/// axes change places in a cycle, which keeps the triangles facing outward.
fn along_x(triangles: Vec<RealTriangle>) -> Vec<RealTriangle> {
    let turn = |[x, y, z]: [f32; 3]| [z, x, y];
    triangles
        .into_iter()
        .map(|triangle| RealTriangle {
            v0: turn(triangle.v0),
            v1: turn(triangle.v1),
            v2: turn(triangle.v2),
        })
        .collect()
}

/// A set of markers: one of `shape` at each of the `positions`.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkersDescription {
    /// What the markers look like
    pub shape: MarkerShape,
    /// Where the markers are: world coordinates, Y up, each one finite. At
    /// most `MAX_MARKERS`, none draws nothing.
    pub positions: Vec<[f32; 3]>,
    /// Edge or diameter in meters (the length of an arrow): one value for all
    /// markers or one per marker. Finite and at least 0.
    pub scales: Vec<f32>,
    /// sRGB, each component in 0..1: one color for all markers or one per
    /// marker.
    pub colors: Vec<[f32; 3]>,
    /// The rotation of each marker as a quaternion x, y, z, w, which is
    /// normalized. Finite and not all zeros. `None` turns none.
    pub orientations: Option<Vec<[f32; 4]>>,
    /// How much the markers cover what is behind them: 1 is opaque, 0 draws
    /// nothing. Below 1 they are blended, the farthest from the camera first.
    pub opacity: f32,
}

impl MarkersDescription {
    /// Why the renderer would refuse this description, if it would.
    pub fn validate(&self) -> Result<(), String> {
        check_opacity(self.opacity)?;
        let count = self.positions.len();
        if count > MAX_MARKERS {
            return Err(format!(
                "markers have {count} positions, at most {MAX_MARKERS} fit"
            ));
        }
        if let Some((k, position)) = self
            .positions
            .iter()
            .enumerate()
            .find(|(_, position)| !position.iter().all(|c| c.is_finite()))
        {
            return Err(format!(
                "marker position {k} is not finite, got {position:?}"
            ));
        }
        if self.scales.len() != 1 && self.scales.len() != count {
            return Err(format!(
                "markers need one scale or one per marker ({count}), got {} scales",
                self.scales.len()
            ));
        }
        if let Some((k, scale)) = self
            .scales
            .iter()
            .enumerate()
            .find(|(_, scale)| !(scale.is_finite() && **scale >= 0.0))
        {
            return Err(format!(
                "marker scale {k} must be finite and at least 0, got {scale}"
            ));
        }
        if self.colors.len() != 1 && self.colors.len() != count {
            return Err(format!(
                "markers need one color or one per marker ({count}), got {} colors",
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
                "marker color {k} needs components between 0 and 1, got {color:?}"
            ));
        }
        let Some(orientations) = &self.orientations else {
            return Ok(());
        };
        if orientations.len() != count {
            return Err(format!(
                "markers need one orientation per marker ({count}), got {} orientations",
                orientations.len()
            ));
        }
        if let Some((k, orientation)) = orientations
            .iter()
            .enumerate()
            .find(|(_, q)| !q.iter().all(|c| c.is_finite()) || q.iter().all(|&c| c == 0.0))
        {
            return Err(format!(
                "marker orientation {k} must be a finite quaternion other than zero, got {orientation:?}"
            ));
        }
        Ok(())
    }
}

/// A marker as the shader reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MarkerInstance {
    pub position: [f32; 3],
    scale: f32,
    /// Unit quaternion
    rotation: [f32; 4],
    /// Linear
    color: [f32; 3],
    opacity: f32,
}

const INSTANCE_STRIDE: wgpu::BufferAddress =
    std::mem::size_of::<MarkerInstance>() as wgpu::BufferAddress;
/// Room a set's buffer keeps beyond its markers, as a share of them, so that
/// a set growing by a marker at a time does not get a new buffer each time.
const GROWTH_DIVISOR: usize = 2;
const MIN_CAPACITY: usize = 16;

/// In `f64`, where the square of any `f32` fits.
fn normalized(quaternion: [f32; 4]) -> [f32; 4] {
    let length = quaternion
        .iter()
        .map(|&c| f64::from(c) * f64::from(c))
        .sum::<f64>()
        .sqrt();
    quaternion.map(|c| (f64::from(c) / length) as f32)
}

/// The markers of a valid `description` as the shader reads them.
fn encode(description: &MarkersDescription) -> Vec<MarkerInstance> {
    let colors: Vec<[f32; 3]> = description
        .colors
        .iter()
        .map(|color| color.map(|channel| srgb_to_linear(channel) as f32))
        .collect();
    let scales = &description.scales;
    description
        .positions
        .iter()
        .enumerate()
        .map(|(k, &position)| MarkerInstance {
            position,
            // One value for all, or the marker's own
            scale: scales[k.min(scales.len() - 1)],
            rotation: description
                .orientations
                .as_ref()
                .map_or([0.0, 0.0, 0.0, 1.0], |all| normalized(all[k])),
            color: colors[k.min(colors.len() - 1)],
            opacity: description.opacity,
        })
        .collect()
}

struct Markers {
    shape: MarkerShape,
    /// The markers, `capacity` of them fit. `None` while there are none.
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    count: usize,
    opacity: f32,
    /// The middle of the box around the positions, which a transparent set
    /// drawn as a whole is sorted by
    center: [f32; 3],
    /// The markers once more when they may have to be sorted one by one: the
    /// set is transparent and not too large for that
    sortable: Vec<MarkerInstance>,
}

/// The marker sets of a renderer.
pub(crate) struct MarkerBatch {
    pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    /// The unit meshes of all shapes, in the order of `MarkerShape::ALL`
    shape_buffer: wgpu::Buffer,
    shape_vertices: [Range<u32>; MarkerShape::ALL.len()],
    sets: BTreeMap<u64, Markers>,
    next_id: u64,
}

impl MarkerBatch {
    /// Markers drawn into `color_format`, the format of the renderer's other
    /// pipelines, and lit like the assets.
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Marker Pipeline Layout"),
            bind_group_layouts: &[Some(camera_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Marker Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/model.wgsl").into()),
        });
        let pipeline = |transparent| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if transparent {
                    "Transparent Marker Render Pipeline"
                } else {
                    "Marker Render Pipeline"
                }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_marker"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[
                        Some(BASIC_VERTEX_BUFFER_LAYOUT),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: INSTANCE_STRIDE,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &wgpu::vertex_attr_array![
                                2 => Float32x4, // position, scale
                                3 => Float32x4, // rotation
                                4 => Float32x4, // color, opacity
                            ],
                        }),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if transparent {
                        "fs_transparent_marker"
                    } else {
                        "fs_marker"
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[color_target(color_format, transparent)],
                }),
                primitive: wgpu::PrimitiveState {
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: depth_state(transparent),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mut vertices: Vec<Vertex> = Vec::new();
        let shape_vertices = MarkerShape::ALL.map(|shape| {
            let start = vertices.len() as u32;
            vertices.extend(
                shape
                    .unit_mesh()
                    .iter()
                    .flat_map(|triangle| triangle.to_vertices()),
            );
            start..vertices.len() as u32
        });
        let shape_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Marker Shape Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self {
            pipeline: pipeline(false),
            transparent_pipeline: pipeline(true),
            shape_buffer,
            shape_vertices,
            sets: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Adds a set. The caller has validated `description`, and submits the
    /// queue writes.
    pub(crate) fn create(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        description: &MarkersDescription,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let mut set = Markers {
            shape: description.shape,
            buffer: None,
            capacity: 0,
            count: 0,
            opacity: description.opacity,
            center: [0.0; 3],
            sortable: Vec::new(),
        };
        Self::replace(device, queue, &mut set, description);
        self.sets.insert(id, set);
        id
    }

    /// Replaces a set. The caller has validated `id` and `description`, and
    /// submits the queue writes.
    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u64,
        description: &MarkersDescription,
    ) {
        let set = self.sets.get_mut(&id).expect("the caller checked the id");
        Self::replace(device, queue, set, description);
    }

    fn replace(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        set: &mut Markers,
        description: &MarkersDescription,
    ) {
        let markers = encode(description);
        Self::upload(device, queue, set, &markers);
        set.shape = description.shape;
        set.opacity = description.opacity;
        set.center = center(&description.positions);
        let sortable = is_transparent(set.opacity) && set.count <= MAX_TRANSPARENT_INSTANCES;
        set.sortable = if sortable { markers } else { Vec::new() };
    }

    /// Writes `markers` into the buffer of `set`, which gets a new one when
    /// they do not fit (or fill a small part of it, so that a set that shrank
    /// gives its memory back).
    fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        set: &mut Markers,
        markers: &[MarkerInstance],
    ) {
        let count = markers.len();
        set.count = count;
        let fits = count <= set.capacity && set.capacity <= 4 * count.max(MIN_CAPACITY);
        if count == 0 || !fits {
            if let Some(buffer) = set.buffer.take() {
                destroy_buffer(queue, buffer);
            }
            set.capacity = 0;
        }
        if count == 0 {
            return;
        }
        let buffer = set.buffer.get_or_insert_with(|| {
            set.capacity = (count + (count / GROWTH_DIVISOR).max(MIN_CAPACITY)).min(MAX_MARKERS);
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Marker Instance Buffer"),
                size: set.capacity as wgpu::BufferAddress * INSTANCE_STRIDE,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(markers));
    }

    pub(crate) fn remove(&mut self, queue: &wgpu::Queue, id: u64) {
        let set = self
            .sets
            .remove(&id)
            .unwrap_or_else(|| panic!("markers {id} do not exist"));
        if let Some(buffer) = set.buffer {
            destroy_buffer(queue, buffer);
        }
    }

    pub(crate) fn contains(&self, id: u64) -> bool {
        self.sets.contains_key(&id)
    }

    /// Adds the transparent markers to `pass`: one by one, or whole sets when
    /// there are more than `MAX_TRANSPARENT_INSTANCES`, so that what sorting
    /// them costs a frame is limited.
    pub(crate) fn add_transparent(&self, pass: &mut TransparentPass) {
        let transparent = || {
            self.sets
                .iter()
                .filter(|(_, set)| set.count > 0 && is_transparent(set.opacity))
        };
        let count: usize = transparent().map(|(_, set)| set.count).sum();
        for (&id, set) in transparent() {
            if count > MAX_TRANSPARENT_INSTANCES {
                pass.add_marker_set(set.center, id);
                continue;
            }
            for &marker in &set.sortable {
                pass.add_marker(set.shape, marker);
            }
        }
    }

    /// Draws every opaque set that has markers, in the order they were made.
    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
    ) {
        if self.sets.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, camera_bind_group, &[]);
        pass.set_vertex_buffer(0, self.shape_buffer.slice(..));
        for set in self.sets.values().filter(|set| set.opacity >= 1.0) {
            self.draw_set(pass, set);
        }
    }

    /// Prepares `pass` for `draw_transparent_set` and
    /// `draw_transparent_markers`.
    pub(crate) fn begin_transparent(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
    ) {
        pass.set_pipeline(&self.transparent_pipeline);
        pass.set_bind_group(0, camera_bind_group, &[]);
        pass.set_vertex_buffer(0, self.shape_buffer.slice(..));
    }

    /// Draws the set `id` as a whole.
    pub(crate) fn draw_transparent_set(&self, pass: &mut wgpu::RenderPass<'_>, id: u64) {
        if let Some(set) = self.sets.get(&id) {
            self.draw_set(pass, set);
        }
    }

    /// Draws markers of `shape`: the `instances` of `buffer`.
    pub(crate) fn draw_transparent_markers(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        buffer: &wgpu::Buffer,
        shape: MarkerShape,
        instances: Range<u32>,
    ) {
        pass.set_vertex_buffer(1, buffer.slice(..));
        pass.draw(self.shape_vertices[shape as usize].clone(), instances);
    }

    fn draw_set(&self, pass: &mut wgpu::RenderPass<'_>, set: &Markers) {
        let Some(buffer) = &set.buffer else {
            return;
        };
        let used = set.count as wgpu::BufferAddress * INSTANCE_STRIDE;
        pass.set_vertex_buffer(1, buffer.slice(..used));
        pass.draw(
            self.shape_vertices[set.shape as usize].clone(),
            0..set.count as u32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description() -> MarkersDescription {
        MarkersDescription {
            shape: MarkerShape::Sphere,
            positions: vec![[0.0; 3], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            scales: vec![1.0],
            colors: vec![[0.0; 3]],
            orientations: None,
            opacity: 1.0,
        }
    }

    #[track_caller]
    fn refused(description: MarkersDescription, reason: &str) {
        let message = description.validate().expect_err("accepted");
        assert!(message.contains(reason), "{message:?} lacks {reason:?}");
    }

    #[test]
    fn valid_marker_descriptions_pass() {
        assert_eq!(description().validate(), Ok(()));
        let one_per_marker = MarkersDescription {
            scales: vec![0.0, 1.0, 2.0],
            colors: vec![[0.0; 3], [0.5; 3], [1.0; 3]],
            orientations: Some(vec![[0.0, 0.0, 0.0, 1.0]; 3]),
            ..description()
        };
        assert_eq!(one_per_marker.validate(), Ok(()));
        // No markers, with one value or none
        for (scales, colors) in [(vec![], vec![]), (vec![1.0], vec![[0.0; 3]])] {
            let none = MarkersDescription {
                positions: vec![],
                scales,
                colors,
                orientations: Some(vec![]),
                ..description()
            };
            assert_eq!(none.validate(), Ok(()));
        }
    }

    #[test]
    fn marker_counts_have_to_match() {
        for scales in [vec![], vec![1.0; 2], vec![1.0; 4]] {
            let scales = MarkersDescription {
                scales,
                ..description()
            };
            refused(scales, "one scale or one per marker (3)");
        }
        for colors in [vec![], vec![[0.0; 3]; 2], vec![[0.0; 3]; 4]] {
            let colors = MarkersDescription {
                colors,
                ..description()
            };
            refused(colors, "one color or one per marker (3)");
        }
        // Not one for all: there is no default to leave the others at
        for count in [0, 1, 4] {
            let orientations = MarkersDescription {
                orientations: Some(vec![[0.0, 0.0, 0.0, 1.0]; count]),
                ..description()
            };
            refused(orientations, "one orientation per marker (3)");
        }
    }

    #[test]
    fn marker_values_have_to_be_finite_and_in_range() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut position = description();
            position.positions[1][2] = bad;
            refused(position, "marker position 1 is not finite");
            let mut scale = description();
            scale.scales[0] = bad;
            refused(scale, "marker scale 0");
            let mut color = description();
            color.colors[0][1] = bad;
            refused(color, "marker color 0");
            let mut orientations = vec![[0.0, 0.0, 0.0, 1.0]; 3];
            orientations[2][0] = bad;
            let orientation = MarkersDescription {
                orientations: Some(orientations),
                ..description()
            };
            refused(orientation, "marker orientation 2");
        }
        let negative = MarkersDescription {
            scales: vec![-0.5],
            ..description()
        };
        refused(negative, "marker scale 0");
        for bad in [-0.1, 1.1] {
            let mut color = description();
            color.colors[0][0] = bad;
            refused(color, "between 0 and 1");
        }
        let zero = MarkersDescription {
            orientations: Some(vec![[0.0; 4]; 3]),
            ..description()
        };
        refused(zero, "marker orientation 0");
    }

    #[test]
    fn marker_opacity_is_checked() {
        for opacity in [-0.1, 1.1, f32::NAN] {
            let markers = MarkersDescription {
                opacity,
                ..description()
            };
            refused(markers, "opacity must be between 0 and 1");
        }
    }

    #[test]
    fn markers_are_limited() {
        let fits = MarkersDescription {
            positions: vec![[0.0; 3]; MAX_MARKERS],
            ..description()
        };
        assert_eq!(fits.validate(), Ok(()));
        let over = MarkersDescription {
            positions: vec![[0.0; 3]; MAX_MARKERS + 1],
            ..description()
        };
        refused(over, "at most 1048576");
    }

    #[test]
    fn marker_values_reach_their_instance() {
        let instances = encode(&MarkersDescription {
            scales: vec![1.0, 2.0, 3.0],
            colors: vec![[0.5, 0.0, 1.0]],
            // Lengths that do not fit in f32 when squared
            orientations: Some(vec![
                [0.0, 0.0, 0.0, 2.0],
                [0.0, 3.0e38, 0.0, 0.0],
                [1.0e-45, 0.0, 0.0, 0.0],
            ]),
            ..description()
        });
        assert_eq!(instances.len(), 3);
        assert_eq!(instances[1].position, [1.0, 2.0, 3.0]);
        assert_eq!(instances[2].scale, 3.0);
        assert_eq!(instances[0].rotation, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(instances[1].rotation, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(instances[2].rotation, [1.0, 0.0, 0.0, 0.0]);
        let [r, g, b] = instances[2].color;
        // 0.5 in sRGB is about 0.214 in linear
        assert!((r - 0.214).abs() < 1.0e-3 && g == 0.0 && (b - 1.0).abs() < 1.0e-6);
    }
}
