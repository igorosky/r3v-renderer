//! Rendering on the GPU, and its settings.
//!
//! See the [crate docs](crate) for an example.

use std::{collections::BTreeMap, ops::Range};

use crate::wgpu_utils::*;
use crate::{
    Renderer,
    billboards::{self, BillboardBatch},
    camera, geometry, grid, lines, markers, mesh,
    range_allocator::RangeAllocator,
    textures::{self, Textures},
    transparency::{
        AssetInstance, TransparentDraw, TransparentPass, check_opacity, is_transparent,
    },
    vertex_arena::VertexArena,
};

/// Black
pub const DEFAULT_BACKGROUND_COLOR: [f32; 3] = [0.0; 3];
/// Usual [`WgpuAcceleratedConfiguration::color_depth_range`]
pub const DEFAULT_COLOR_DEPTH_RANGE: f32 = 50.0;
/// Usual [`TerrainColoring::height_knee`]
pub const DEFAULT_HEIGHT_KNEE: f32 = 0.5;
/// Usual [`TerrainColoring::height_gain`]
pub const DEFAULT_HEIGHT_GAIN: f32 = 0.35;

/// Number of geometry layers: they are numbered `0..MAX_GEOMETRY_LAYERS`.
/// Layer 0 is the one `Renderer::update_geometry` fills. The limit lets the
/// layers shown be one bit each of a mask, and the tints one small uniform
/// buffer.
pub const MAX_GEOMETRY_LAYERS: u32 = 64;
const _: () = assert!(MAX_GEOMETRY_LAYERS == u64::BITS);

/// Most transparent things (asset instances, markers, voxel chunks and line
/// strips of an opacity below 1, and billboards) that are sorted by distance
/// for a frame.
/// Above this, the farthest are drawn unsorted, behind the others. More
/// transparent markers than this are not sorted one by one but set by set.
pub const MAX_TRANSPARENT_INSTANCES: usize = 65536;

/// Bytes between the styles of two layers in the uniform buffer they share:
/// the style of a layer is bound at an offset, which has to be a multiple of
/// at most 256 (`min_uniform_buffer_offset_alignment`, 256 in the default
/// limits).
const LAYER_STYLE_STRIDE: wgpu::BufferAddress = 256;
/// Where in the style of a layer its opacity is, behind the tint, a
/// `vec4<f32>`.
const LAYER_OPACITY_OFFSET: wgpu::BufferAddress =
    std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress;
/// Bytes of the style of one layer: the tint and the opacity, padded to whole
/// `vec4<f32>`s.
const LAYER_STYLE_SIZE: wgpu::BufferAddress = 2 * LAYER_OPACITY_OFFSET;

/// Format of the frames `render` returns: BGRA, 8 bit sRGB.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

/// The format a surface is configured with, out of the ones it takes:
/// 8 bit RGBA, else 8 bit BGRA, else none. The shaders write linear colors
/// and are drawn through an sRGB view, which the web only allows of these
/// plain formats. RGBA comes first although Firefox prefers BGRA for a
/// canvas: Firefox 159 (Zen) shows a BGRA canvas with red and blue swapped
/// whenever the page is repainted between two frames, and every WebGPU
/// canvas takes RGBA.
fn surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    let find = |wanted: wgpu::TextureFormat| {
        formats
            .iter()
            .copied()
            .find(|format| format.remove_srgb_suffix() == wanted)
    };
    find(wgpu::TextureFormat::Rgba8Unorm).or_else(|| find(wgpu::TextureFormat::Bgra8Unorm))
}

/// Settings of [`WgpuAccelerated`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WgpuAcceleratedConfiguration {
    /// Width of the frame in pixels
    pub width: u32,
    /// Height of the frame in pixels
    pub height: u32,
    /// sRGB, each component in 0..1. The background is opaque.
    pub background_color: [f32; 3],
    /// Distance along the camera's forward axis over which the colormap runs once.
    pub color_depth_range: f32,
    /// Coloring of the voxels by height instead of distance, off by default
    pub terrain_coloring: TerrainColoring,
}

/// Coloring of the voxels by their height (Y coordinate).
///
/// Voxels at the neutral height are light green, lower ones go to blue and
/// higher ones through green, yellow and brown to white. Without it voxels are
/// colored by their distance from the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainColoring {
    /// Color by height instead of distance
    pub height_coloring_enabled: bool,
    /// The neutral height is `robot_height` rather than 0
    pub relative_to_robot: bool,
    /// Height of the robot, used with `relative_to_robot`
    pub robot_height: f32,
    /// Added to the neutral height
    pub height_offset: f32,
    /// Distance from the neutral height from which on the colors change slower.
    /// Has to be positive.
    pub height_knee: f32,
    /// How quickly the colors reach the ends of the colormap. Has to be positive.
    pub height_gain: f32,
    /// Count of flat color bands, 0 for a continuous colormap
    pub height_bands: u32,
}

/// Coloring by distance.
impl Default for TerrainColoring {
    fn default() -> Self {
        Self {
            height_coloring_enabled: false,
            relative_to_robot: false,
            robot_height: 0.0,
            height_offset: 0.0,
            height_knee: DEFAULT_HEIGHT_KNEE,
            height_gain: DEFAULT_HEIGHT_GAIN,
            height_bands: 0,
        }
    }
}

fn assert_layer(layer: u32) {
    assert!(
        layer < MAX_GEOMETRY_LAYERS,
        "geometry layer {layer} is not below {MAX_GEOMETRY_LAYERS}"
    );
}

fn assert_opacity(opacity: f32) {
    if let Err(message) = check_opacity(opacity) {
        panic!("{message}");
    }
}

fn assert_valid_line(description: &lines::LineDescription) {
    if let Err(message) = description.validate() {
        panic!("{message}");
    }
}

fn assert_valid_markers(description: &markers::MarkersDescription) {
    if let Err(message) = description.validate() {
        panic!("{message}");
    }
}

fn assert_valid_billboards(description: &billboards::BillboardsDescription, textures: &Textures) {
    if let Err(message) = description.validate() {
        panic!("{message}");
    }
    if let Some(texture) = description.texture {
        assert!(textures.contains(texture), "unknown texture {texture}");
    }
}

/// The entry point of the voxel and the asset shader for a pipeline.
fn fragment_entry_point(transparent: bool) -> &'static str {
    if transparent {
        "fs_transparent"
    } else {
        "fs_main"
    }
}

fn colormap_params(configuration: &WgpuAcceleratedConfiguration) -> ColormapParams {
    let coloring = &configuration.terrain_coloring;
    let origin = if coloring.relative_to_robot {
        coloring.robot_height
    } else {
        0.0
    };
    ColormapParams {
        depth_range: configuration.color_depth_range,
        color_by_height: coloring.height_coloring_enabled as u32,
        neutral_height: origin + coloring.height_offset,
        height_knee: coloring.height_knee,
        height_gain: coloring.height_gain,
        height_bands: coloring.height_bands,
        _pad: [0.0; 2],
    }
}

struct WgpuAcceleratedState {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub environment_pipeline: wgpu::RenderPipeline,
    pub transparent_environment_pipeline: wgpu::RenderPipeline,
    pub asset_pipeline: wgpu::RenderPipeline,
    pub transparent_asset_pipeline: wgpu::RenderPipeline,
    pub pixel_size: u32,
    pub camera_uniform_buffer: wgpu::Buffer,
    pub camera_bind_group: wgpu::BindGroup,
    pub colormap_buffer: wgpu::Buffer,
    pub colormap_bind_group: wgpu::BindGroup,
    /// The style of every geometry layer, `LAYER_STYLE_STRIDE` apart
    pub layer_style_buffer: wgpu::Buffer,
    pub layer_style_bind_group: wgpu::BindGroup,
    /// What every pipeline draws into: `OFFSCREEN_FORMAT` for `render`, the
    /// surface's sRGB view format for `present`
    pub color_format: wgpu::TextureFormat,
}

struct RenderTargets {
    width: u32,
    height: u32,
    render_texture: wgpu::Texture,
    render_texture_view: wgpu::TextureView,
    depth_texture: wgpu::Texture,
    depth_texture_view: wgpu::TextureView,
    output_buffers: [wgpu::Buffer; 2],
    padded_bytes_per_row: u32,
    unpadded_bytes_per_row: u32,
}

/// What `present` draws into: a surface such as a canvas, configured at the
/// frame size once the renderer is configured, and a depth buffer as large.
struct SurfaceTargets {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// sRGB view of the surface textures, the pipelines' color format
    view_format: wgpu::TextureFormat,
    depth: Option<(wgpu::Texture, wgpu::TextureView)>,
}

fn create_depth_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Depth Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

const INITIAL_ASSET_VERTEX_CAPACITY: usize = 1 << 20;
const INITIAL_ASSET_INSTANCE_CAPACITY: usize = 1024;
const DEFAULT_ASSET_COLOR: [f32; 3] = [1.0, 1.0, 1.0];

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AssetVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

const ASSET_VERTEX_STRIDE: wgpu::BufferAddress =
    std::mem::size_of::<AssetVertex>() as wgpu::BufferAddress;

struct Asset {
    vertex_offset: u32,
    vertex_count: u32,
    first_instance: u32,
    instance_count: u32,
}

struct InstanceData<T> {
    label: &'static str,
    buffer: wgpu::Buffer,
    capacity: usize,
    values: Vec<T>,
    dirty: bool,
}

impl<T: bytemuck::Pod + PartialEq> InstanceData<T> {
    const STRIDE: wgpu::BufferAddress = std::mem::size_of::<T>() as wgpu::BufferAddress;

    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self {
            label,
            buffer: create_instance_buffer::<T>(device, label, INITIAL_ASSET_INSTANCE_CAPACITY),
            capacity: INITIAL_ASSET_INSTANCE_CAPACITY,
            values: Vec::new(),
            dirty: false,
        }
    }

    /// Sets the instances in `slots` to `value`, making room for them.
    fn fill(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, slots: Range<usize>, value: T) {
        if slots.end > self.capacity {
            let room = buffer_room(device.limits().max_buffer_size, Self::STRIDE);
            self.capacity = grown_capacity(self.capacity, slots.end, room);
            let new_buffer = create_instance_buffer::<T>(device, self.label, self.capacity);
            replace_buffer(queue, &mut self.buffer, new_buffer);
        }
        if slots.end > self.values.len() {
            self.values.resize(slots.end, value);
        }
        self.values[slots].fill(value);
        self.dirty = true;
    }

    /// Keeps the slots in `kept` only, moved together in that order.
    fn compact(&mut self, kept: &[Range<usize>]) {
        self.values = gather(&self.values, kept);
        self.dirty = true;
    }

    fn set(&mut self, instance: usize, value: T) {
        let current = &mut self.values[instance];
        if *current == value {
            return;
        }
        *current = value;
        self.dirty = true;
    }

    fn flush(&mut self, queue: &wgpu::Queue) {
        if !self.dirty {
            return;
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.values));
        self.dirty = false;
    }
}

/// The values in `slots`, one range after the other.
fn gather<T: Copy>(values: &[T], slots: &[Range<usize>]) -> Vec<T> {
    slots
        .iter()
        .flat_map(|slots| &values[slots.clone()])
        .copied()
        .collect()
}

impl Asset {
    fn slots(&self) -> Range<usize> {
        self.first_instance as usize..(self.first_instance + self.instance_count) as usize
    }

    fn vertices(&self) -> Range<u32> {
        self.vertex_offset..self.vertex_offset + self.vertex_count
    }
}

/// The meshes and their instances. An instance id is never used again, the
/// room in the buffers is: a removed asset's vertex range and instance slots
/// go to later ones.
struct Assets {
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    vertex_ranges: RangeAllocator,
    instance_slots: RangeAllocator,
    // By instance slot
    transforms: InstanceData<geometry::RealTwist>,
    colors: InstanceData<[f32; 3]>,
    visible: Vec<bool>,
    opacities: Vec<f32>,
    textures: Vec<usize>,
    /// The textures `textures` names
    texture_store: Textures,
    /// By the id of the first instance, the others follow it
    assets: BTreeMap<u64, Asset>,
    /// The id of the first instance of the next upload
    next_id: u64,
}

/// The opaque instances that are visible, numbered from `first` on, as ranges
/// of the same texture.
fn draw_runs(
    visible: &[bool],
    opacities: &[f32],
    textures: &[usize],
    first: u32,
) -> Vec<(Range<u32>, usize)> {
    let mut runs: Vec<(Range<u32>, usize)> = Vec::new();
    let shown = visible
        .iter()
        .zip(opacities)
        .map(|(&visible, &opacity)| visible && opacity >= 1.0);
    for (instance, (shown, &texture)) in (first..).zip(shown.zip(textures)) {
        if !shown {
            continue;
        }
        match runs.last_mut() {
            Some((range, last)) if range.end == instance && *last == texture => range.end += 1,
            _ => runs.push((instance..instance + 1, texture)),
        }
    }
    runs
}

fn vertex_bounds(vertices: &[geometry::Vertex]) -> [[f32; 3]; 2] {
    vertices
        .iter()
        .fold([[f32::MAX; 3], [f32::MIN; 3]], |[min, max], vertex| {
            [
                std::array::from_fn(|axis| min[axis].min(vertex.position[axis])),
                std::array::from_fn(|axis| max[axis].max(vertex.position[axis])),
            ]
        })
}

fn box_uv(vertex: &geometry::Vertex, [min, max]: [[f32; 3]; 2]) -> [f32; 2] {
    let p: [f32; 3] = std::array::from_fn(|axis| {
        (vertex.position[axis] - min[axis]) / (max[axis] - min[axis]).max(1e-6)
    });
    let n = vertex.normal.map(f32::abs);
    let [u, v] = if n[0] >= n[1] && n[0] >= n[2] {
        [p[1], p[2]]
    } else if n[1] >= n[2] {
        [p[0], p[2]]
    } else {
        [p[0], p[1]]
    };
    [u, 1.0 - v]
}

fn asset_vertices(mesh: &mesh::Mesh) -> Vec<AssetVertex> {
    let vertices = mesh
        .triangles
        .iter()
        .flat_map(|triangle| triangle.to_vertices())
        .collect::<Vec<geometry::Vertex>>();
    let uvs = match &mesh.uvs {
        Some(uvs) => {
            assert_eq!(
                uvs.len(),
                mesh.triangles.len(),
                "mesh has UVs for {} of its {} triangles",
                uvs.len(),
                mesh.triangles.len()
            );
            uvs.iter().flatten().copied().collect()
        }
        None => {
            let bounds = vertex_bounds(&vertices);
            vertices
                .iter()
                .map(|vertex| box_uv(vertex, bounds))
                .collect::<Vec<_>>()
        }
    };
    vertices
        .into_iter()
        .zip(uvs)
        .map(|(vertex, uv)| AssetVertex {
            position: vertex.position,
            normal: vertex.normal,
            uv,
        })
        .collect()
}

fn create_asset_vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Asset Vertex Buffer"),
        size: capacity as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn create_instance_buffer<T>(
    device: &wgpu::Device,
    label: &'static str,
    capacity: usize,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: capacity as wgpu::BufferAddress * std::mem::size_of::<T>() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// What more meshes or instances do not fit into.
#[cfg(any(
    test,
    feature = "c",
    feature = "cpp",
    feature = "python",
    feature = "js"
))]
#[derive(Debug, PartialEq)]
pub(crate) enum NoRoom {
    Vertices,
    Instances,
}

impl Assets {
    #[cfg(any(
        test,
        feature = "c",
        feature = "cpp",
        feature = "python",
        feature = "js"
    ))]
    fn check_room(
        &self,
        replaced: Option<u64>,
        vertices: u64,
        instances: u64,
        max_bytes: u64,
    ) -> Result<(), NoRoom> {
        let fits = |ranges: &RangeAllocator, released, more: u64, stride| {
            // Offsets are kept in u32
            let room = buffer_room(max_bytes, stride).min(u32::MAX as usize);
            u32::try_from(more).is_ok_and(|more| ranges.end_after(released, more) <= room as u64)
        };
        let released = replaced.map_or((0, 0), |id| {
            let (_, asset) = self.expect(id);
            (asset.vertex_offset, asset.vertex_count)
        });
        // An upload without instances keeps nothing, its mesh needs no room
        let kept = replaced.is_some() || instances > 0;
        if kept && !fits(&self.vertex_ranges, released, vertices, ASSET_VERTEX_STRIDE) {
            return Err(NoRoom::Vertices);
        }
        // The widest of the instance buffers
        let stride = InstanceData::<geometry::RealTwist>::STRIDE;
        if !fits(&self.instance_slots, (0, 0), instances, stride) {
            return Err(NoRoom::Instances);
        }
        Ok(())
    }

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            vertex_buffer: create_asset_vertex_buffer(device, INITIAL_ASSET_VERTEX_CAPACITY),
            vertex_capacity: INITIAL_ASSET_VERTEX_CAPACITY,
            vertex_ranges: RangeAllocator::default(),
            instance_slots: RangeAllocator::default(),
            transforms: InstanceData::new(device, "Asset Transform Buffer"),
            colors: InstanceData::new(device, "Asset Color Buffer"),
            visible: Vec::new(),
            opacities: Vec::new(),
            textures: Vec::new(),
            texture_store: Textures::new(device, queue),
            assets: BTreeMap::new(),
            next_id: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Takes room for `vertices` and writes them there. Returns where.
    fn write_vertices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[AssetVertex],
    ) -> u32 {
        let used = self.vertex_ranges.end();
        let offset = self.vertex_ranges.allocate(vertices.len() as u32);
        self.reserve_vertices(device, queue, used);
        queue.write_buffer(
            &self.vertex_buffer,
            offset as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
            bytemuck::cast_slice(vertices),
        );
        offset
    }

    /// Returns the id of the first instance. Without instances nothing is
    /// kept: there would be no id to remove the mesh with.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vertices: &[AssetVertex],
        instances: usize,
    ) -> u64 {
        let first_id = self.next_id;
        if instances == 0 {
            return first_id;
        }
        self.next_id += instances as u64;
        let vertex_offset = self.write_vertices(device, queue, vertices);
        let first_instance = self.instance_slots.allocate(instances as u32);
        let asset = Asset {
            vertex_offset,
            vertex_count: vertices.len() as u32,
            first_instance,
            instance_count: instances as u32,
        };
        let slots = asset.slots();
        self.transforms.fill(
            device,
            queue,
            slots.clone(),
            geometry::RealTwist::identity(),
        );
        self.colors
            .fill(device, queue, slots.clone(), DEFAULT_ASSET_COLOR);
        if slots.end > self.visible.len() {
            self.visible.resize(slots.end, true);
            self.opacities.resize(slots.end, 1.0);
            self.textures.resize(slots.end, textures::NO_TEXTURE);
        }
        self.visible[slots.clone()].fill(true);
        self.opacities[slots.clone()].fill(1.0);
        self.textures[slots].fill(textures::NO_TEXTURE);
        self.assets.insert(first_id, asset);
        first_id
    }

    /// The asset of the instance `id`, and the id of its first instance.
    fn find(&self, id: u64) -> Option<(u64, &Asset)> {
        self.assets
            .range(..=id)
            .next_back()
            .filter(|&(&first_id, asset)| id - first_id < u64::from(asset.instance_count))
            .map(|(&first_id, asset)| (first_id, asset))
    }

    /// As `find`, for an instance that has to exist.
    fn expect(&self, id: u64) -> (u64, &Asset) {
        self.find(id)
            .unwrap_or_else(|| panic!("asset instance {id} does not exist"))
    }

    /// Where the instance `id` is in the instance buffers.
    fn slot(&self, id: u64) -> usize {
        let (first_id, asset) = self.expect(id);
        asset.first_instance as usize + (id - first_id) as usize
    }

    fn remove(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, id: u64) {
        let (first_id, _) = self.expect(id);
        let asset = self.assets.remove(&first_id).expect("found above");
        self.vertex_ranges
            .release(asset.vertex_offset, asset.vertex_count);
        self.instance_slots
            .release(asset.first_instance, asset.instance_count);
        self.compact_fragmented(device, queue);
    }

    /// Replaces the vertices of the asset of the instance `id`.
    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u64,
        vertices: &[AssetVertex],
    ) {
        let (first_id, asset) = self.expect(id);
        let (old_offset, old_count) = (asset.vertex_offset, asset.vertex_count);
        self.vertex_ranges.release(old_offset, old_count);
        let vertex_offset = self.write_vertices(device, queue, vertices);
        let asset = self.assets.get_mut(&first_id).expect("found above");
        asset.vertex_offset = vertex_offset;
        asset.vertex_count = vertices.len() as u32;
        self.compact_fragmented(device, queue);
    }

    /// Moves the vertices or the instances together once more than half of the
    /// room they are spread over is free.
    fn compact_fragmented(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.vertex_ranges.is_fragmented() {
            self.compact_vertices(device, queue);
        }
        if self.instance_slots.is_fragmented() {
            self.compact_instances();
        }
    }

    fn compact_vertices(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let new_buffer = create_asset_vertex_buffer(device, self.vertex_capacity);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Asset Vertex Buffer Compact Encoder"),
        });
        let mut used = 0;
        for asset in self.assets.values_mut() {
            encoder.copy_buffer_to_buffer(
                &self.vertex_buffer,
                asset.vertex_offset as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
                &new_buffer,
                used as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
                asset.vertex_count as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
            );
            asset.vertex_offset = used;
            used += asset.vertex_count;
        }
        queue.submit(Some(encoder.finish()));
        replace_buffer(queue, &mut self.vertex_buffer, new_buffer);
        self.vertex_ranges.reset(used);
    }

    fn compact_instances(&mut self) {
        let kept: Vec<Range<usize>> = self.assets.values().map(Asset::slots).collect();
        self.transforms.compact(&kept);
        self.colors.compact(&kept);
        self.visible = gather(&self.visible, &kept);
        self.opacities = gather(&self.opacities, &kept);
        self.textures = gather(&self.textures, &kept);
        let mut used = 0;
        for asset in self.assets.values_mut() {
            asset.first_instance = used;
            used += asset.instance_count;
        }
        self.instance_slots.reset(used);
    }

    fn set_transform(&mut self, id: u64, transform: geometry::RealTwist) {
        let slot = self.slot(id);
        self.transforms.set(slot, transform);
    }

    fn set_color(&mut self, id: u64, color: [f32; 3]) {
        let slot = self.slot(id);
        self.colors.set(slot, color);
    }

    fn set_visible(&mut self, id: u64, visible: bool) {
        let slot = self.slot(id);
        self.visible[slot] = visible;
    }

    fn set_opacity(&mut self, id: u64, opacity: f32) {
        let slot = self.slot(id);
        self.opacities[slot] = opacity;
    }

    fn set_texture(&mut self, id: u64, texture: Option<usize>) {
        let slot = self.slot(id);
        if let Some(texture) = texture {
            assert!(
                self.texture_store.contains(texture),
                "unknown texture {texture}"
            );
        }
        self.textures[slot] = texture.unwrap_or(textures::NO_TEXTURE);
    }

    /// Frees a texture, the instances that have it are left without one.
    fn remove_texture(&mut self, queue: &wgpu::Queue, texture: usize) {
        self.texture_store.remove(queue, texture);
        for of_instance in &mut self.textures {
            if *of_instance == texture {
                *of_instance = textures::NO_TEXTURE;
            }
        }
    }

    fn draw_runs(&self, asset: &Asset) -> Vec<(Range<u32>, usize)> {
        draw_runs(
            &self.visible[asset.slots()],
            &self.opacities[asset.slots()],
            &self.textures[asset.slots()],
            asset.first_instance,
        )
    }

    /// The assets that have triangles to draw.
    fn drawable(&self) -> impl Iterator<Item = &Asset> {
        self.assets.values().filter(|asset| asset.vertex_count > 0)
    }

    /// Adds the visible transparent instances to `pass`.
    fn add_transparent(&self, pass: &mut TransparentPass) {
        for asset in self.drawable() {
            for slot in asset.slots() {
                if !self.visible[slot] || !is_transparent(self.opacities[slot]) {
                    continue;
                }
                let instance = AssetInstance {
                    transform: self.transforms.values[slot],
                    color: self.colors.values[slot],
                    opacity: self.opacities[slot],
                };
                pass.add_asset(asset.vertices(), self.textures[slot], instance);
            }
        }
    }

    fn flush_instances(&mut self, queue: &wgpu::Queue) {
        self.transforms.flush(queue);
        self.colors.flush(queue);
    }

    /// Grows the vertex buffer to hold everything taken, keeping the first
    /// `used` vertices.
    fn reserve_vertices(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, used: u32) {
        let required = self.vertex_ranges.end() as usize;
        if required <= self.vertex_capacity {
            return;
        }
        let room = buffer_room(device.limits().max_buffer_size, ASSET_VERTEX_STRIDE);
        let new_capacity = grown_capacity(self.vertex_capacity, required, room);
        let new_buffer = create_asset_vertex_buffer(device, new_capacity);
        if used > 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Asset Vertex Buffer Grow Encoder"),
            });
            encoder.copy_buffer_to_buffer(
                &self.vertex_buffer,
                0,
                &new_buffer,
                0,
                used as wgpu::BufferAddress * ASSET_VERTEX_STRIDE,
            );
            queue.submit(Some(encoder.finish()));
        }
        replace_buffer(queue, &mut self.vertex_buffer, new_buffer);
        self.vertex_capacity = new_capacity;
    }
}

/// The vertices each chunk of `delta` has, as `(index, count)`.
fn vertex_counts(delta: &[geometry::TriangleChunk]) -> Vec<(geometry::DiscretePoint, usize)> {
    delta
        .iter()
        .map(|chunk| (chunk.index, 3 * chunk.triangles.len()))
        .collect()
}

/// Renderer running on the GPU through wgpu.
///
/// There are two kinds. [`WgpuAccelerated::new`] makes one that returns frames
/// from [`Renderer::render`]. [`WgpuAccelerated::new_for_surface_async`] makes
/// one that draws into a window or a canvas with [`WgpuAccelerated::present`].
///
/// The scene can change any number of times between frames, also while none
/// is rendered.
pub struct WgpuAccelerated {
    state: WgpuAcceleratedState,
    active_configuration: Option<WgpuAcceleratedConfiguration>,
    render_targets: Option<RenderTargets>,
    surface: Option<SurfaceTargets>,
    vertex_arena: VertexArena,
    assets: Assets,
    grids: grid::Grids,
    lines: lines::LineBatch,
    markers: markers::MarkerBatch,
    billboards: BillboardBatch,
    /// What the frame draws blended, set by `prepare_frame`
    transparent: TransparentPass,
    frame_index: usize,
    frustum_culling: bool,
    drawn_chunks: u32,
    environment_visible: bool,
    /// The geometry layers shown, a bit each
    visible_layers: u64,
    layer_opacities: [f32; MAX_GEOMETRY_LAYERS as usize],
}

impl WgpuAccelerated {
    /// Turns skipping the voxel chunks outside the camera view on or off. It is
    /// on at the start and does not change the picture.
    pub fn set_frustum_culling(&mut self, enabled: bool) {
        self.frustum_culling = enabled;
    }

    /// Whether chunks outside the camera view are skipped.
    pub fn frustum_culling(&self) -> bool {
        self.frustum_culling
    }

    /// `(drawn, total)` of the last frame: the chunks of the visible geometry
    /// layers that were in view, and all of them. The chunks of hidden layers
    /// and of layers of opacity 0 count in neither.
    pub fn drawn_chunks(&self) -> (u32, u32) {
        (
            self.drawn_chunks,
            self.vertex_arena
                .chunk_count(self.layers_shown(|opacity| opacity > 0.0)),
        )
    }

    /// The layers that are not hidden and of an opacity `wanted` takes, a bit
    /// each.
    fn layers_shown(&self, wanted: impl Fn(f32) -> bool) -> u64 {
        self.layer_opacities
            .iter()
            .enumerate()
            .filter(|&(_, &opacity)| wanted(opacity))
            .fold(0, |layers, (layer, _)| layers | 1 << layer)
            & self.visible_layers
    }

    /// Whether `grid_id` was returned by `create_grid` and not removed since.
    pub fn has_grid(&self, grid_id: u64) -> bool {
        self.grids.contains(grid_id)
    }

    /// Whether `line_id` was returned by `create_line_strip` and not removed
    /// since.
    pub fn has_line_strip(&self, line_id: u64) -> bool {
        self.lines.contains(line_id)
    }

    /// Whether `markers_id` was returned by `create_markers` and not removed
    /// since.
    pub fn has_markers(&self, markers_id: u64) -> bool {
        self.markers.contains(markers_id)
    }

    /// Whether `billboards_id` was returned by `create_billboards` and not
    /// removed since.
    pub fn has_billboards(&self, billboards_id: u64) -> bool {
        self.billboards.contains(billboards_id)
    }

    /// Whether `texture_id` was returned by `upload_texture` and not removed
    /// since.
    pub fn has_texture(&self, texture_id: usize) -> bool {
        self.assets.texture_store.contains(texture_id)
    }

    /// Width and height of a texture there is.
    #[cfg(feature = "js")]
    pub(crate) fn texture_size(&self, texture_id: usize) -> Option<(u32, u32)> {
        self.assets.texture_store.size(texture_id)
    }

    /// The longest side of a texture the device takes.
    #[cfg(feature = "js")]
    pub(crate) fn max_texture_side(&self) -> u32 {
        self.state.device.limits().max_texture_dimension_2d
    }

    /// Whether `instance_id` was returned by `upload_asset` and its asset not
    /// removed since.
    pub fn has_asset_instance(&self, instance_id: u64) -> bool {
        self.assets.find(instance_id).is_some()
    }

    /// Instances of all assets, removed ones not counted.
    pub fn asset_instance_count(&self) -> u64 {
        u64::from(self.assets.instance_slots.taken())
    }

    #[cfg(all(test, any(feature = "c", feature = "cpp", feature = "python")))]
    pub(crate) fn max_buffer_size(&self) -> u64 {
        self.state.device.limits().max_buffer_size
    }

    /// Whether `vertices` more vertices, in place of those of the asset of
    /// `replaced`, and `instances` more instances fit into the largest buffer
    /// of the device.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python", feature = "js"))]
    pub(crate) fn check_asset_room(
        &self,
        replaced: Option<u64>,
        vertices: u64,
        instances: u64,
    ) -> Result<(), NoRoom> {
        let max_bytes = self.state.device.limits().max_buffer_size;
        self.assets
            .check_room(replaced, vertices, instances, max_bytes)
    }

    /// Whether the chunks of `delta` fit into `layer`, next to the chunks of
    /// all layers, into the largest buffer of the device.
    #[cfg(any(feature = "c", feature = "cpp", feature = "python", feature = "js"))]
    pub(crate) fn check_geometry_room(
        &self,
        layer: u32,
        delta: &[geometry::TriangleChunk],
    ) -> Result<(), NoRoom> {
        let counts = vertex_counts(delta);
        if self.vertex_arena.fits(&self.state.device, layer, &counts) {
            Ok(())
        } else {
            Err(NoRoom::Vertices)
        }
    }

    /// Hides or shows the voxel geometry. It is kept while hidden, and
    /// updates still apply to it.
    pub fn set_environment_visible(&mut self, visible: bool) {
        self.environment_visible = visible;
    }

    /// Whether the voxel geometry is drawn.
    pub fn environment_visible(&self) -> bool {
        self.environment_visible
    }

    /// Whether the renderer draws into a surface (`present`) rather than
    /// returning frames (`render`).
    pub fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// [`WgpuAccelerated::new_async`] for code that is not async. Does not work on
    /// the web, where nothing may block.
    pub fn new() -> Option<Self> {
        pollster::block_on(Self::new_async())
    }

    /// A renderer returning frames. `None` when there is no GPU adapter or it gives
    /// no device.
    pub async fn new_async() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .ok()?;
        let max_buffer_size = adapter.limits().max_buffer_size;
        Self::from_adapter(&adapter, OFFSCREEN_FORMAT, max_buffer_size).await
    }

    /// A renderer whose largest buffer is `max_bytes`, to test what does not
    /// fit.
    #[cfg(test)]
    pub(crate) fn with_max_buffer_size(max_bytes: u64) -> Self {
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("no wgpu adapter available");
        pollster::block_on(Self::from_adapter(&adapter, OFFSCREEN_FORMAT, max_bytes))
            .expect("no GPU device")
    }

    /// A renderer drawing into `target` (e.g. a canvas on the web) with
    /// `present`, on an adapter that can. `render` does not work on it.
    ///
    /// # Errors
    ///
    /// Without such an adapter or device, or when the surface takes no 8 bit
    /// RGBA or BGRA format.
    pub async fn new_for_surface_async(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
    ) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(target)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await?;
        let capabilities = surface.get_capabilities(&adapter);
        let format = surface_format(&capabilities.formats).ok_or_else(|| {
            anyhow::anyhow!(
                "the surface takes no 8 bit RGBA or BGRA format, only {:?}",
                capabilities.formats
            )
        })?;
        let view_format = format.add_srgb_suffix();
        let alpha_mode = if capabilities
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Opaque)
        {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            capabilities.alpha_modes[0]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            // Set by configure
            width: 0,
            height: 0,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: if view_format == format {
                Vec::new()
            } else {
                vec![view_format]
            },
        };
        let max_buffer_size = adapter.limits().max_buffer_size;
        let mut renderer = Self::from_adapter(&adapter, view_format, max_buffer_size)
            .await
            .ok_or_else(|| anyhow::anyhow!("no GPU device is available for the surface"))?;
        renderer.surface = Some(SurfaceTargets {
            surface,
            config,
            view_format,
            depth: None,
        });
        Ok(renderer)
    }

    /// A renderer on a device of `adapter` with buffers of up to
    /// `max_buffer_size` bytes, drawing in `color_format`.
    async fn from_adapter(
        adapter: &wgpu::Adapter,
        color_format: wgpu::TextureFormat,
        max_buffer_size: u64,
    ) -> Option<Self> {
        let required_limits = wgpu::Limits {
            max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits,
                ..Default::default()
            })
            .await
            .ok()?;

        // Camera
        let camera_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Buffer"),
            size: std::mem::size_of::<camera::CameraUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Camera Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform_buffer.as_entire_binding(),
            }],
        });

        // Colormap
        let colormap_buffer = create_colormap_buffer(&device);
        let colormap_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Colormap Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let colormap_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Colormap Bind Group"),
            layout: &colormap_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: colormap_buffer.as_entire_binding(),
            }],
        });

        // Geometry layer styles
        let layer_style_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Layer Style Buffer"),
            size: LAYER_STYLE_STRIDE * MAX_GEOMETRY_LAYERS as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            // Zeroed: every layer uses the colormap. The opacities are read
            // only of transparent layers, after they were written.
            mapped_at_creation: false,
        });
        let layer_style_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Layer Style Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(LAYER_STYLE_SIZE),
                    },
                    count: None,
                }],
            });
        let layer_style_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Layer Style Bind Group"),
            layout: &layer_style_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &layer_style_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(LAYER_STYLE_SIZE),
                }),
            }],
        });

        let environment_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Environment Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&camera_bind_group_layout),
                    Some(&colormap_bind_group_layout),
                    Some(&layer_style_bind_group_layout),
                ],
                immediate_size: 0,
            });

        // Environment shader
        let environment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geometry Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/voxel.wgsl").into()),
        });

        // Environment pipeline
        let environment_pipeline = |transparent| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if transparent {
                    "Transparent Environment Render Pipeline"
                } else {
                    "Environment Render Pipeline"
                }),
                layout: Some(&environment_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &environment_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(BASIC_VERTEX_BUFFER_LAYOUT)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &environment_shader,
                    entry_point: Some(fragment_entry_point(transparent)),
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
        let vertex_arena = VertexArena::new(&device);
        let assets = Assets::new(&device, &queue);
        let grids = grid::Grids::new(&device, &camera_bind_group_layout, color_format);
        let lines = lines::LineBatch::new(&device, &camera_bind_group_layout, color_format);
        let markers = markers::MarkerBatch::new(&device, &camera_bind_group_layout, color_format);
        let billboards = BillboardBatch::new(
            &device,
            &camera_bind_group_layout,
            assets.texture_store.layout(),
            lines.viewport_buffer(),
            color_format,
        );
        let transparent = TransparentPass::new(device.limits().max_buffer_size);
        let asset_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Asset Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&camera_bind_group_layout),
                    Some(assets.texture_store.layout()),
                ],
                immediate_size: 0,
            });

        // Asset shader
        let asset_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Asset Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/model.wgsl").into()),
        });

        // Asset pipelines
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: ASSET_VERTEX_STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x2,
            ],
        };
        let opaque_buffers = [
            Some(vertex_layout.clone()),
            Some(wgpu::VertexBufferLayout {
                array_stride: InstanceData::<geometry::RealTwist>::STRIDE,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    3 => Float32x3, // linear.x, linear.y, linear.z
                    4 => Float32x4, // rotational.x, rotational.y, rotational.z, rotational.w
                ],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: InstanceData::<[f32; 3]>::STRIDE,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![5 => Float32x3],
            }),
        ];
        // The same in one buffer, in the order they are drawn
        let transparent_buffers = [
            Some(vertex_layout),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<AssetInstance>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    3 => Float32x3,
                    4 => Float32x4,
                    5 => Float32x3,
                    6 => Float32, // opacity
                ],
            }),
        ];
        let asset_pipeline = |transparent| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if transparent {
                    "Transparent Asset Render Pipeline"
                } else {
                    "Asset Render Pipeline"
                }),
                layout: Some(&asset_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &asset_shader,
                    entry_point: Some(if transparent {
                        "vs_transparent"
                    } else {
                        "vs_main"
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: if transparent {
                        &transparent_buffers
                    } else {
                        &opaque_buffers
                    },
                },
                fragment: Some(wgpu::FragmentState {
                    module: &asset_shader,
                    entry_point: Some(fragment_entry_point(transparent)),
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

        let state = WgpuAcceleratedState {
            environment_pipeline: environment_pipeline(false),
            transparent_environment_pipeline: environment_pipeline(true),
            asset_pipeline: asset_pipeline(false),
            transparent_asset_pipeline: asset_pipeline(true),
            device,
            queue,
            pixel_size: std::mem::size_of::<[u8; 4]>() as u32,
            camera_uniform_buffer,
            camera_bind_group,
            colormap_buffer,
            colormap_bind_group,
            layer_style_buffer,
            layer_style_bind_group,
            color_format,
        };

        Some(Self {
            state,
            active_configuration: None,
            render_targets: None,
            surface: None,
            vertex_arena,
            assets,
            grids,
            lines,
            markers,
            billboards,
            transparent,
            frame_index: 0,
            frustum_culling: true,
            drawn_chunks: 0,
            environment_visible: true,
            visible_layers: u64::MAX,
            layer_opacities: [1.0; MAX_GEOMETRY_LAYERS as usize],
        })
    }

    /// Hands the queue writes made since the last submission to the GPU.
    /// wgpu keeps the staging copy of every `write_buffer` until the next
    /// submission and only then frees it, once the GPU is done with it.
    /// Frames submit, but geometry and settings also change while no frame
    /// is rendered (a lazy renderer nobody watches, a hidden browser tab),
    /// and without this the copies would pile up for as long as that lasts.
    fn submit_writes(&self) {
        self.state.queue.submit([]);
    }

    fn rebuild_targets(&mut self) {
        assert!(
            self.active_configuration.is_some(),
            "Renderer is not configured. Call configure() before render()."
        );
        let config = self.active_configuration.as_ref().unwrap();
        let unpadded_bytes_per_row = config.width * self.state.pixel_size;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) & !(align - 1);

        let texture_descriptor = wgpu::TextureDescriptor {
            label: Some("Render Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.state.color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let texture = self.state.device.create_texture(&texture_descriptor);
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (depth_texture, depth_texture_view) =
            create_depth_texture(&self.state.device, config.width, config.height);
        let create_output_buffer = || {
            self.state.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Output Buffer"),
                size: (padded_bytes_per_row * config.height) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let old_targets = self.render_targets.replace(RenderTargets {
            width: config.width,
            height: config.height,
            render_texture: texture,
            render_texture_view: texture_view,
            depth_texture,
            depth_texture_view,
            output_buffers: [create_output_buffer(), create_output_buffer()],
            padded_bytes_per_row,
            unpadded_bytes_per_row,
        });
        if let Some(old) = old_targets {
            for buffer in old.output_buffers {
                destroy_buffer(&self.state.queue, buffer);
            }
            destroy_texture(&self.state.queue, old.render_texture);
            destroy_texture(&self.state.queue, old.depth_texture);
        }
        self.frame_index = 0;
    }

    /// Flushes what changed since the last frame, culls the voxel geometry
    /// for `camera_state` and sorts what is transparent, before a frame is
    /// drawn.
    fn prepare_frame(&mut self, camera_state: &camera::CameraState) {
        self.assets.flush_instances(&self.state.queue);
        self.grids.prepare(&self.state.device, &self.state.queue);
        let frustum = self.frustum_culling.then(|| camera_state.frustum());
        self.drawn_chunks = self.vertex_arena.cull(
            &self.state.device,
            &self.state.queue,
            frustum.as_ref(),
            self.layers_shown(|opacity| opacity >= 1.0),
        );
        self.transparent.begin(camera_state.position.into());
        let layers = self.layers_shown(is_transparent);
        for &(layer, ref vertices, center) in
            self.vertex_arena.chunks_in_view(frustum.as_ref(), layers)
        {
            self.drawn_chunks += 1;
            if self.environment_visible {
                self.transparent.add_chunk(center, layer, vertices.clone());
            }
        }
        self.assets.add_transparent(&mut self.transparent);
        self.markers.add_transparent(&mut self.transparent);
        for (id, center) in self.lines.transparent_strips() {
            self.transparent.add_line_strip(center, id);
        }
        self.billboards.add_transparent(&mut self.transparent);
        self.transparent
            .finish(&self.state.device, &self.state.queue);
        self.state.queue.write_buffer(
            &self.state.camera_uniform_buffer,
            0,
            bytemuck::bytes_of::<camera::CameraUniform>(&camera_state.into()),
        );
    }

    /// Records drawing the scene into `color_view` and `depth_view`, both
    /// cleared first: everything opaque, then what is transparent from the
    /// farthest to the nearest, then the line strips that are over everything
    /// and last the billboards that are.
    fn encode_scene(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        background_color: [f32; 3],
    ) {
        let [r, g, b] = background_color.map(srgb_to_linear);
        let background = wgpu::Color { r, g, b, a: 1.0 };
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(background),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if !self.vertex_arena.layer_ranges().is_empty() && self.environment_visible {
            render_pass.set_pipeline(&self.state.environment_pipeline);
            render_pass.set_bind_group(0, &self.state.camera_bind_group, &[]);
            render_pass.set_bind_group(1, &self.state.colormap_bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_arena.vertex_buffer().slice(..));
            // One draw per layer, each with the style of the layer
            for (layer, draws) in self.vertex_arena.layer_ranges() {
                render_pass.set_bind_group(
                    2,
                    &self.state.layer_style_bind_group,
                    &[*layer * LAYER_STYLE_STRIDE as u32],
                );
                render_pass.multi_draw_indirect(
                    self.vertex_arena.visible_buffer(),
                    draws.start as wgpu::BufferAddress * DRAW_ARGS_STRIDE,
                    draws.len() as u32,
                );
            }
        }
        if !self.assets.is_empty() {
            render_pass.set_pipeline(&self.state.asset_pipeline);
            render_pass.set_bind_group(0, &self.state.camera_bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.assets.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.assets.transforms.buffer.slice(..));
            render_pass.set_vertex_buffer(2, self.assets.colors.buffer.slice(..));
            for asset in self.assets.drawable() {
                for (instances, texture) in self.assets.draw_runs(asset) {
                    let texture = self.assets.texture_store.bind_group(texture);
                    render_pass.set_bind_group(1, texture, &[]);
                    render_pass.draw(asset.vertices(), instances);
                }
            }
        }
        self.markers
            .draw(&mut render_pass, &self.state.camera_bind_group);
        self.grids
            .draw(&mut render_pass, &self.state.camera_bind_group);
        let camera = &self.state.camera_bind_group;
        self.lines.draw_opaque(&mut render_pass, camera);
        self.encode_transparent(&mut render_pass);
        self.lines.draw_overlays(&mut render_pass, camera);
        self.encode_overlay_billboards(&mut render_pass);
    }

    /// Records the draw calls of the billboards without a depth test.
    fn encode_overlay_billboards(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        let draws = self.transparent.overlay_draws();
        let Some(buffer) = self.transparent.billboard_buffer() else {
            return;
        };
        if draws.is_empty() {
            return;
        }
        let camera = &self.state.camera_bind_group;
        self.billboards.begin(render_pass, camera, buffer, false);
        for draw in draws {
            if let TransparentDraw::Billboards { texture, instances } = draw {
                let texture = self.assets.texture_store.bind_group(*texture);
                BillboardBatch::draw(render_pass, texture, instances.clone());
            }
        }
    }

    /// Records the draw calls of the transparent pass.
    fn encode_transparent(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        let camera = &self.state.camera_bind_group;
        let mut last = None;
        // The layer whose style is bound, among neighboring chunks
        let mut bound_layer = None;
        for draw in self.transparent.draws() {
            // What the draws of a kind share is set for the first of them
            let kind = std::mem::discriminant(draw);
            let first = last.replace(kind) != Some(kind);
            match draw {
                TransparentDraw::Chunk { layer, vertices } => {
                    if first {
                        render_pass.set_pipeline(&self.state.transparent_environment_pipeline);
                        render_pass.set_bind_group(0, camera, &[]);
                        render_pass.set_bind_group(1, &self.state.colormap_bind_group, &[]);
                        render_pass
                            .set_vertex_buffer(0, self.vertex_arena.vertex_buffer().slice(..));
                        bound_layer = None;
                    }
                    if bound_layer.replace(*layer) != Some(*layer) {
                        render_pass.set_bind_group(
                            2,
                            &self.state.layer_style_bind_group,
                            &[*layer * LAYER_STYLE_STRIDE as u32],
                        );
                    }
                    render_pass.draw(vertices.clone(), 0..1);
                }
                TransparentDraw::Assets {
                    vertices,
                    texture,
                    instances,
                } => {
                    let Some(buffer) = self.transparent.asset_buffer() else {
                        continue;
                    };
                    if first {
                        render_pass.set_pipeline(&self.state.transparent_asset_pipeline);
                        render_pass.set_bind_group(0, camera, &[]);
                        render_pass.set_vertex_buffer(0, self.assets.vertex_buffer.slice(..));
                        render_pass.set_vertex_buffer(1, buffer.slice(..));
                    }
                    let texture = self.assets.texture_store.bind_group(*texture);
                    render_pass.set_bind_group(1, texture, &[]);
                    render_pass.draw(vertices.clone(), instances.clone());
                }
                TransparentDraw::Markers { shape, instances } => {
                    let Some(buffer) = self.transparent.marker_buffer() else {
                        continue;
                    };
                    if first {
                        self.markers.begin_transparent(render_pass, camera);
                    }
                    self.markers.draw_transparent_markers(
                        render_pass,
                        buffer,
                        *shape,
                        instances.clone(),
                    );
                }
                TransparentDraw::MarkerSet(id) => {
                    if first {
                        self.markers.begin_transparent(render_pass, camera);
                    }
                    self.markers.draw_transparent_set(render_pass, *id);
                }
                TransparentDraw::LineStrip(id) => {
                    self.lines.draw_strip(render_pass, camera, *id);
                }
                TransparentDraw::Billboards { texture, instances } => {
                    let Some(buffer) = self.transparent.billboard_buffer() else {
                        continue;
                    };
                    if first {
                        self.billboards.begin(render_pass, camera, buffer, true);
                    }
                    let texture = self.assets.texture_store.bind_group(*texture);
                    BillboardBatch::draw(render_pass, texture, instances.clone());
                }
            }
        }
    }

    /// Configures the surface and its depth buffer at the configured frame
    /// size, unless they have it already.
    fn configure_surface(&mut self, force: bool) {
        let (Some(configuration), Some(targets)) =
            (self.active_configuration, self.surface.as_mut())
        else {
            return;
        };
        let resized = targets.config.width != configuration.width
            || targets.config.height != configuration.height;
        if !resized && !force && targets.depth.is_some() {
            return;
        }
        targets.config.width = configuration.width;
        targets.config.height = configuration.height;
        targets
            .surface
            .configure(&self.state.device, &targets.config);
        let depth = create_depth_texture(
            &self.state.device,
            configuration.width,
            configuration.height,
        );
        if let Some((old, _)) = targets.depth.replace(depth) {
            destroy_texture(&self.state.queue, old);
        }
    }

    /// Draws a frame seen by `camera_state` into the surface of a renderer
    /// made by `new_for_surface_async` and presents it. False when the
    /// surface had no texture to draw into (e.g. it is hidden or was
    /// resized meanwhile): the frame is skipped, the next one may work.
    ///
    /// # Panics
    ///
    /// Before [`Renderer::configure`], and on a renderer without a surface.
    pub fn present(&mut self, camera_state: &camera::CameraState) -> bool {
        let config = self
            .active_configuration
            .expect("Renderer is not configured.");
        assert!(
            self.surface.is_some(),
            "The renderer has no surface, use render()."
        );
        self.configure_surface(false);
        let texture = match self.surface.as_ref().unwrap().surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.configure_surface(true);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return false,
        };
        self.prepare_frame(camera_state);
        let targets = self.surface.as_ref().unwrap();
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(targets.view_format),
            ..Default::default()
        });
        let depth_view = &targets.depth.as_ref().unwrap().1;
        let mut encoder =
            self.state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Present Encoder"),
                });
        self.encode_scene(&mut encoder, &view, depth_view, config.background_color);
        self.state.queue.submit(std::iter::once(encoder.finish()));
        self.state.queue.present(texture);
        true
    }

    /// A future that resolves once the GPU has finished all work submitted
    /// before this call. It does not borrow the renderer.
    #[cfg(feature = "js")]
    pub(crate) fn submitted_work_done(&self) -> impl Future<Output = ()> + use<> {
        let (done, wait) = futures_channel::oneshot::channel();
        self.state.queue.on_submitted_work_done(move || {
            // The future may be dropped by then
            let _ = done.send(());
        });
        async move {
            // The sender is dropped without a message only with the device
            let _ = wait.await;
        }
    }

    /// `Renderer::render` for callers that can not block: waiting for the
    /// previous frame to be read back is awaited instead. The web has to
    /// render this way, blocking there never lets the read back finish.
    ///
    /// # Panics
    ///
    /// As [`Renderer::render`] does.
    pub async fn render_async(&mut self, camera_state: &camera::CameraState, output: &mut [u8]) {
        let config = self
            .active_configuration
            .expect("Renderer is not configured.");
        assert!(
            self.surface.is_none(),
            "The renderer draws into a surface, use present()."
        );
        assert!(
            output.len() >= (config.width * config.height * self.state.pixel_size) as usize,
            "Output buffer is too small."
        );

        let needs_rebuild = match &self.render_targets {
            Some(targets) => targets.width != config.width || targets.height != config.height,
            None => true,
        };
        if needs_rebuild {
            self.rebuild_targets();
        }
        self.prepare_frame(camera_state);

        let targets = self.render_targets.as_ref().unwrap();
        if self.frame_index > 0 {
            let read_index = (self.frame_index + 1) % 2;
            let read_buffer = &targets.output_buffers[read_index];
            let buffer_slice = read_buffer.slice(..);

            let (sender, receiver) = futures_channel::oneshot::channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            // Native backends map (and call back) while polling, the web maps
            // on its own and polling does nothing there
            let _ = self.state.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            receiver
                .await
                .expect("the GPU dropped the mapping callback")
                .expect("mapping the frame buffer failed");

            {
                let padded_data = buffer_slice.get_mapped_range().unwrap();
                // The CPU may still hold lines of this buffer from two frames ago
                invalidate_cpu_cache(&padded_data);
                let mut offset = 0;
                for chunk in padded_data.chunks(targets.padded_bytes_per_row as usize) {
                    let unpadded_chunk = &chunk[..targets.unpadded_bytes_per_row as usize];
                    output[offset..offset + unpadded_chunk.len()].copy_from_slice(unpadded_chunk);
                    offset += unpadded_chunk.len();
                }
            }
            read_buffer.unmap();
        } else {
            output.fill(0);
        }
        let mut encoder =
            self.state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Render Encoder"),
                });
        self.encode_scene(
            &mut encoder,
            &targets.render_texture_view,
            &targets.depth_texture_view,
            config.background_color,
        );
        let write_index = self.frame_index % 2;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.render_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.output_buffers[write_index],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.padded_bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: targets.width,
                height: targets.height,
                depth_or_array_layers: 1,
            },
        );
        self.state
            .queue
            .submit(std::iter::once(encoder.finish()).chain(host_read_barrier(
                &self.state.device,
                &targets.output_buffers[write_index],
            )));
        self.frame_index += 1;
    }
}

impl Renderer for WgpuAccelerated {
    type Configuration = WgpuAcceleratedConfiguration;
    type GeometryDelta = Vec<geometry::TriangleChunk>;

    type AssetInstanceId = u64;
    type AssetDescription = mesh::Mesh;
    type AssetTransform = geometry::RealTwist;
    type TextureId = usize;

    type GridId = u64;
    type GridDescription = grid::GridDescription;

    type LineId = u64;
    type LineDescription = lines::LineDescription;

    type MarkersId = u64;
    type MarkersDescription = markers::MarkersDescription;

    type BillboardsId = u64;
    type BillboardsDescription = billboards::BillboardsDescription;

    type CameraState = camera::CameraState;

    /// Takes effect with the next frame. After a change of the size the next
    /// [`Renderer::render`] gives zeros, like the first one.
    fn configure(&mut self, configuration: Self::Configuration) {
        self.state.queue.write_buffer(
            &self.state.colormap_buffer,
            COLORMAP_PARAMS_OFFSET,
            bytemuck::bytes_of(&colormap_params(&configuration)),
        );
        self.lines
            .set_viewport(&self.state.queue, configuration.width, configuration.height);
        self.active_configuration = Some(configuration);
        self.configure_surface(false);
        self.submit_writes();
    }

    /// Writes `width * height * 4` bytes: BGRA, 8 bit sRGB, rows from the top, no
    /// padding.
    ///
    /// Frames come back **one call late**: a call starts drawing its frame and
    /// returns the one of the previous call. The first call, and the first one
    /// after a change of the size, gives zeros. Call it twice to get a single
    /// image.
    ///
    /// It blocks until the previous frame is done, so it does not work on the
    /// web. Use [`WgpuAccelerated::render_async`] there.
    ///
    /// # Panics
    ///
    /// Before [`Renderer::configure`], when `output` is too small, when the
    /// GPU can not take a frame of the configured size, and on a renderer made
    /// for a surface.
    fn render(&mut self, camera_state: &Self::CameraState, output: &mut [u8]) {
        pollster::block_on(self.render_async(camera_state, output))
    }

    fn update_geometry(&mut self, geometry_delta: Self::GeometryDelta) {
        self.update_geometry_layer(0, geometry_delta);
    }

    /// # Panics
    ///
    /// For a layer of `MAX_GEOMETRY_LAYERS` or more, and, with nothing changed,
    /// when the chunks of all layers would not fit into the largest buffer of
    /// the GPU.
    fn update_geometry_layer(&mut self, layer: u32, geometry_delta: Self::GeometryDelta) {
        assert_layer(layer);
        let device = &self.state.device;
        let counts = vertex_counts(&geometry_delta);
        assert!(
            self.vertex_arena.reserve(device, layer, &counts),
            "the chunks do not fit into the largest buffer of the GPU"
        );
        let queue = &self.state.queue;
        let mut vertices = Vec::new();
        for geometry::TriangleChunk {
            index,
            triangles: quads,
        } in geometry_delta
        {
            vertices.clear();
            vertices.extend(quads.iter().flat_map(|triangle| triangle.to_vertices()));
            self.vertex_arena
                .set_chunk(device, queue, layer, index, &vertices);
        }
        self.vertex_arena.finish_update(device, queue);
        self.submit_writes();
    }

    fn clear_geometry_layer(&mut self, layer: u32) {
        assert_layer(layer);
        self.vertex_arena.clear_layer(layer);
        self.vertex_arena
            .finish_update(&self.state.device, &self.state.queue);
        self.submit_writes();
    }

    fn set_geometry_layer_visible(&mut self, layer: u32, visible: bool) {
        assert_layer(layer);
        if visible {
            self.visible_layers |= 1 << layer;
        } else {
            self.visible_layers &= !(1 << layer);
        }
    }

    fn set_geometry_layer_color(&mut self, layer: u32, color: Option<[f32; 3]>) {
        assert_layer(layer);
        let [r, g, b] = color.unwrap_or([0.0; 3]).map(|c| srgb_to_linear(c) as f32);
        let style = [r, g, b, if color.is_some() { 1.0 } else { 0.0 }];
        self.state.queue.write_buffer(
            &self.state.layer_style_buffer,
            layer as wgpu::BufferAddress * LAYER_STYLE_STRIDE,
            bytemuck::bytes_of(&style),
        );
        self.submit_writes();
    }

    fn set_geometry_layer_opacity(&mut self, layer: u32, opacity: f32) {
        assert_layer(layer);
        assert_opacity(opacity);
        if self.layer_opacities[layer as usize] == opacity {
            return;
        }
        self.layer_opacities[layer as usize] = opacity;
        self.state.queue.write_buffer(
            &self.state.layer_style_buffer,
            layer as wgpu::BufferAddress * LAYER_STYLE_STRIDE + LAYER_OPACITY_OFFSET,
            bytemuck::bytes_of(&opacity),
        );
        self.submit_writes();
    }

    /// # Panics
    ///
    /// When the mesh has texture coordinates for another count of triangles than
    /// it has.
    fn upload_asset(
        &mut self,
        description: Self::AssetDescription,
        instances: usize,
    ) -> Vec<Self::AssetInstanceId> {
        let vertices = asset_vertices(&description);
        let first_id =
            self.assets
                .upload(&self.state.device, &self.state.queue, &vertices, instances);
        self.submit_writes();
        (first_id..first_id + instances as u64).collect()
    }

    /// # Panics
    ///
    /// When there is no such instance.
    fn remove_asset(&mut self, instance_id: Self::AssetInstanceId) {
        self.assets
            .remove(&self.state.device, &self.state.queue, instance_id);
        self.submit_writes();
    }

    /// # Panics
    ///
    /// When there is no such instance, and as `upload_asset` does.
    fn update_asset(
        &mut self,
        instance_id: Self::AssetInstanceId,
        description: Self::AssetDescription,
    ) {
        let vertices = asset_vertices(&description);
        self.assets.update(
            &self.state.device,
            &self.state.queue,
            instance_id,
            &vertices,
        );
        self.submit_writes();
    }

    /// # Panics
    ///
    /// When there is no such instance.
    fn set_asset_transform(
        &mut self,
        instance_id: Self::AssetInstanceId,
        transform: Self::AssetTransform,
    ) {
        self.assets.set_transform(instance_id, transform);
    }

    /// # Panics
    ///
    /// When there is no such instance.
    fn set_asset_visibility(&mut self, instance_id: Self::AssetInstanceId, visible: bool) {
        self.assets.set_visible(instance_id, visible);
    }

    /// # Panics
    ///
    /// When there is no such instance.
    fn set_asset_color(&mut self, instance_id: Self::AssetInstanceId, color: [f32; 3]) {
        self.assets.set_color(instance_id, color);
    }

    /// # Panics
    ///
    /// When there is no such instance, and for an opacity outside 0..=1.
    fn set_asset_opacity(&mut self, instance_id: Self::AssetInstanceId, opacity: f32) {
        assert_opacity(opacity);
        self.assets.set_opacity(instance_id, opacity);
    }

    /// # Panics
    ///
    /// When a side is 0 or longer than the device's
    /// `max_texture_dimension_2d`, and when `rgba` does not hold
    /// `width * height * 4` bytes.
    fn upload_texture(&mut self, width: u32, height: u32, rgba: &[u8]) -> Self::TextureId {
        let texture = self.assets.texture_store.upload(
            &self.state.device,
            &self.state.queue,
            width,
            height,
            rgba,
        );
        self.submit_writes();
        texture
    }

    /// # Panics
    ///
    /// When there is no such texture, and when `rgba` does not hold as many
    /// bytes as it was uploaded with.
    fn update_texture(&mut self, texture: Self::TextureId, rgba: &[u8]) {
        self.assets
            .texture_store
            .update(&self.state.queue, texture, rgba);
        self.submit_writes();
    }

    /// # Panics
    ///
    /// When there is no such texture.
    fn remove_texture(&mut self, texture: Self::TextureId) {
        self.assets.remove_texture(&self.state.queue, texture);
        self.billboards.forget_texture(texture);
    }

    /// # Panics
    ///
    /// When there is no such instance or texture.
    fn set_asset_texture(
        &mut self,
        instance_id: Self::AssetInstanceId,
        texture: Option<Self::TextureId>,
    ) {
        self.assets.set_texture(instance_id, texture);
    }

    /// # Panics
    ///
    /// When a size is negative, a resolution is not positive, either is not
    /// finite, or the grid has more than [`MAX_GRID_LINES`](grid::MAX_GRID_LINES)
    /// lines.
    fn create_grid(&mut self, description: Self::GridDescription) -> Self::GridId {
        self.grids.create(&self.state.device, description)
    }

    /// # Panics
    ///
    /// When there is no such grid, and as [`Renderer::create_grid`] does.
    fn update_grid(&mut self, grid_id: Self::GridId, description: Self::GridDescription) {
        self.grids
            .update(&self.state.device, &self.state.queue, grid_id, description);
    }

    /// # Panics
    ///
    /// When there is no such grid.
    fn remove_grid(&mut self, grid_id: Self::GridId) {
        self.grids.remove(&self.state.queue, grid_id);
    }

    fn create_line_strip(&mut self, description: Self::LineDescription) -> Self::LineId {
        assert_valid_line(&description);
        let id = self
            .lines
            .create(&self.state.device, &self.state.queue, &description);
        self.submit_writes();
        id
    }

    fn update_line_strip(&mut self, id: Self::LineId, description: Self::LineDescription) {
        assert!(self.lines.contains(id), "line strip {id} does not exist");
        assert_valid_line(&description);
        self.lines
            .update(&self.state.device, &self.state.queue, id, &description);
        self.submit_writes();
    }

    fn remove_line_strip(&mut self, id: Self::LineId) {
        self.lines.remove(&self.state.queue, id);
    }

    fn create_markers(&mut self, description: Self::MarkersDescription) -> Self::MarkersId {
        assert_valid_markers(&description);
        let id = self
            .markers
            .create(&self.state.device, &self.state.queue, &description);
        self.submit_writes();
        id
    }

    fn update_markers(&mut self, id: Self::MarkersId, description: Self::MarkersDescription) {
        assert!(self.markers.contains(id), "markers {id} do not exist");
        assert_valid_markers(&description);
        self.markers
            .update(&self.state.device, &self.state.queue, id, &description);
        self.submit_writes();
    }

    fn remove_markers(&mut self, id: Self::MarkersId) {
        self.markers.remove(&self.state.queue, id);
    }

    /// # Panics
    ///
    /// For a description that `BillboardsDescription::validate` refuses, and
    /// when its texture does not exist.
    fn create_billboards(
        &mut self,
        description: Self::BillboardsDescription,
    ) -> Self::BillboardsId {
        assert_valid_billboards(&description, &self.assets.texture_store);
        self.billboards.create(&description)
    }

    /// # Panics
    ///
    /// When there is no such set, and as `create_billboards` does.
    fn update_billboards(
        &mut self,
        id: Self::BillboardsId,
        description: Self::BillboardsDescription,
    ) {
        assert!(self.billboards.contains(id), "billboards {id} do not exist");
        assert_valid_billboards(&description, &self.assets.texture_store);
        self.billboards.update(id, &description);
    }

    /// # Panics
    ///
    /// When there is no such set.
    fn remove_billboards(&mut self, id: Self::BillboardsId) {
        self.billboards.remove(id);
    }

    fn set_frame_transform(&mut self, frame: &str, transform: Self::AssetTransform) {
        self.grids.set_frame(frame, transform);
    }

    fn remove_frame(&mut self, frame: &str) {
        self.grids.remove_frame(frame);
    }
}

#[cfg(test)]
mod tests {
    use super::{draw_runs, surface_format};

    #[test]
    fn meshes_and_instances_have_to_fit_the_largest_buffer() {
        use super::{ASSET_VERTEX_STRIDE, AssetVertex, Assets, NoRoom};
        use crate::wgpu_utils::test_support::TestGpu;

        let gpu = TestGpu::new();
        let mut assets = Assets::new(&gpu.device, &gpu.queue);
        let vertices = |count| vec![<AssetVertex as bytemuck::Zeroable>::zeroed(); count];
        // Room for 100 vertices, or 114 instances of 28 bytes
        let limit = 100 * ASSET_VERTEX_STRIDE;
        assert_eq!(assets.check_room(None, 100, 114, limit), Ok(()));
        assert_eq!(
            assets.check_room(None, 101, 1, limit),
            Err(NoRoom::Vertices)
        );
        assert_eq!(
            assets.check_room(None, 1, 115, limit),
            Err(NoRoom::Instances)
        );
        assert_eq!(
            assets.check_room(None, u64::MAX, 1, limit),
            Err(NoRoom::Vertices)
        );
        assert_eq!(
            assets.check_room(None, 1, u64::MAX, limit),
            Err(NoRoom::Instances)
        );

        let first = assets.upload(&gpu.device, &gpu.queue, &vertices(30), 10);
        let second = assets.upload(&gpu.device, &gpu.queue, &vertices(60), 100);
        assert_eq!(assets.check_room(None, 10, 4, limit), Ok(()));
        assert_eq!(assets.check_room(None, 11, 1, limit), Err(NoRoom::Vertices));
        assert_eq!(assets.check_room(None, 1, 5, limit), Err(NoRoom::Instances));
        // A replaced mesh gives its room back first
        assert_eq!(assets.check_room(Some(second), 70, 0, limit), Ok(()));
        assert_eq!(
            assets.check_room(Some(second), 71, 0, limit),
            Err(NoRoom::Vertices)
        );
        // The room of a removed one is used again, in one piece
        assets.remove(&gpu.device, &gpu.queue, first);
        assert_eq!(assets.check_room(None, 30, 10, limit), Ok(()));
        assert_eq!(assets.check_room(None, 31, 1, limit), Err(NoRoom::Vertices));
        // Without instances an upload keeps nothing, its mesh needs no room
        assert_eq!(assets.check_room(None, 31, 0, limit), Ok(()));
    }

    #[test]
    fn surfaces_take_rgba_before_bgra() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8Unorm, Rgba16Float};
        // A canvas in Firefox: its preferred format first
        assert_eq!(
            surface_format(&[Bgra8Unorm, Rgba8Unorm, Rgba16Float]),
            Some(Rgba8Unorm)
        );
        assert_eq!(
            surface_format(&[Bgra8UnormSrgb, Bgra8Unorm]),
            Some(Bgra8UnormSrgb)
        );
        assert_eq!(surface_format(&[Rgba16Float]), None);
    }

    fn runs(visible: &[bool], first: u32) -> Vec<(u32, u32)> {
        draw_runs(
            visible,
            &vec![1.0; visible.len()],
            &vec![0; visible.len()],
            first,
        )
        .into_iter()
        .map(|(range, _)| (range.start, range.end))
        .collect()
    }

    #[test]
    fn texture_changes_split_runs() {
        assert_eq!(
            draw_runs(
                &[true, true, true, false, true],
                &[1.0; 5],
                &[0, 1, 1, 1, 1],
                4
            ),
            [(4..5, 0), (5..7, 1), (8..9, 1)]
        );
    }

    #[test]
    fn transparent_instances_split_runs() {
        assert_eq!(
            draw_runs(&[true; 5], &[1.0, 0.5, 1.0, 1.0, 0.0], &[0; 5], 4),
            [(4..5, 0), (6..8, 0)]
        );
    }

    #[test]
    fn all_visible_is_one_run() {
        assert_eq!(runs(&[true; 5], 10), [(10, 15)]);
    }

    #[test]
    fn all_hidden_or_empty_draws_nothing() {
        assert!(runs(&[false; 5], 10).is_empty());
        assert!(runs(&[], 10).is_empty());
    }

    #[test]
    fn hidden_instances_split_runs() {
        assert_eq!(
            runs(&[true, false, false, true, true, false, true], 3),
            [(3, 4), (6, 8), (9, 10)]
        );
        assert_eq!(runs(&[false, true, true], 0), [(1, 3)]);
        assert_eq!(runs(&[true, true, false], 0), [(0, 2)]);
    }

    #[test]
    fn asset_color_tints_only_its_instance() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{RealTriangle, RealTwist, Vector3D},
            mesh::Mesh,
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 32;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let [a, b, c, d] = [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ];
        let triangles = [[a, b, c], [a, c, d], [a, c, b], [a, d, c]]
            .map(|[v0, v1, v2]| RealTriangle { v0, v1, v2 })
            .to_vec();
        let ids = renderer.upload_asset(
            Mesh {
                triangles,
                uvs: None,
            },
            2,
        );
        for (id, x) in ids.iter().zip([-0.6, 0.6]) {
            let mut transform = RealTwist::identity();
            transform.linear = Vector3D { x, y: 0.0, z: 0.0 };
            renderer.set_asset_transform(*id, transform);
        }

        let camera = OrbitCamera::default().get_state(1.0);
        let frame = |renderer: &mut WgpuAccelerated| {
            let mut output = vec![0; (size * size * 4) as usize];
            renderer.render(&camera, &mut output);
            renderer.render(&camera, &mut output);
            let pixel = |x: u32| {
                let offset = ((size / 2 * size + x) * 4) as usize;
                let [b, g, r, _] = output[offset..offset + 4] else {
                    unreachable!()
                };
                [r, g, b]
            };
            (pixel(size * 3 / 8), pixel(size * 5 / 8))
        };
        let (left, right) = frame(&mut renderer);
        assert!(left[0] > 0 && left == right, "{left:?} and {right:?}");
        let white = left;

        renderer.set_asset_color(ids[0], [1.0, 0.0, 0.0]);
        let (left, right) = frame(&mut renderer);
        assert_eq!(left, [white[0], 0, 0]);
        assert_eq!(right, white);
    }

    #[test]
    fn asset_texture_shows_only_on_its_instance() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{RealTriangle, RealTwist, Vector3D},
            mesh::Mesh,
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 64;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let [a, b, c, d] = [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ];
        let triangles = [[a, b, c], [a, c, d], [a, c, b], [a, d, c]]
            .map(|[v0, v1, v2]| RealTriangle { v0, v1, v2 })
            .to_vec();
        let ids = renderer.upload_asset(
            Mesh {
                triangles,
                uvs: None,
            },
            2,
        );
        for (id, x) in ids.iter().zip([-0.6, 0.6]) {
            let mut transform = RealTwist::identity();
            transform.linear = Vector3D { x, y: 0.0, z: 0.0 };
            renderer.set_asset_transform(*id, transform);
        }
        let red_green = renderer.upload_texture(2, 1, &[255, 0, 0, 255, 0, 255, 0, 255]);
        renderer.set_asset_texture(ids[0], Some(red_green));

        let camera = OrbitCamera::default().get_state(1.0);
        let mut output = vec![0; (size * size * 4) as usize];
        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        let row = (0..size).map(|x| {
            let offset = ((size / 2 * size + x) * 4) as usize;
            let [b, g, r, _] = output[offset..offset + 4] else {
                unreachable!()
            };
            [r as u32, g as u32, b as u32]
        });
        let (left, right): (Vec<_>, Vec<_>) = row
            .enumerate()
            .filter(|(_, pixel)| pixel.iter().any(|&channel| channel > 0))
            .partition(|(x, _)| *x < size as usize / 2);
        let reddish = |[r, g, _]: [u32; 3]| r > 3 * g;
        let greenish = |[r, g, _]: [u32; 3]| g > 3 * r;
        assert!(left.iter().any(|&(_, pixel)| reddish(pixel)), "{left:?}");
        assert!(left.iter().any(|&(_, pixel)| greenish(pixel)), "{left:?}");
        assert!(
            right.iter().all(|&(_, [r, g, b])| r == g && g == b),
            "{right:?}"
        );

        renderer.set_asset_texture(ids[0], None);
        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        let [b, g, r, _] = output[((size / 2 * size + size * 3 / 8) * 4) as usize..][..4] else {
            unreachable!()
        };
        assert!(r > 0 && r == g && g == b, "{:?}", [r, g, b]);
    }

    #[test]
    fn mesh_uvs_replace_box_projection() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{RealTriangle, RealTwist},
            mesh::Mesh,
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 64;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let [a, b, c, d] = [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ];
        let triangles = [[a, b, c], [a, c, d], [a, c, b], [a, d, c]]
            .map(|[v0, v1, v2]| RealTriangle { v0, v1, v2 })
            .to_vec();
        let uvs = vec![[[0.75, 0.5]; 3]; triangles.len()];
        let ids = renderer.upload_asset(
            Mesh {
                triangles,
                uvs: Some(uvs),
            },
            1,
        );
        renderer.set_asset_transform(ids[0], RealTwist::identity());
        let red_green = renderer.upload_texture(2, 1, &[255, 0, 0, 255, 0, 255, 0, 255]);
        renderer.set_asset_texture(ids[0], Some(red_green));

        let camera = OrbitCamera::default().get_state(1.0);
        let mut output = vec![0; (size * size * 4) as usize];
        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        let lit = (0..size)
            .map(|x| {
                let offset = ((size / 2 * size + x) * 4) as usize;
                let [b, g, r, _] = output[offset..offset + 4] else {
                    unreachable!()
                };
                [r, g, b]
            })
            .filter(|pixel| pixel.iter().any(|&channel| channel > 0))
            .collect::<Vec<_>>();
        assert!(!lit.is_empty(), "the asset is not in view");
        assert!(
            lit.iter().all(|&[r, g, b]| g > 0 && r == 0 && b == 0),
            "{lit:?}"
        );
    }

    #[test]
    fn culling_does_not_change_the_image() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{DiscretePoint, RealTriangle, TriangleChunk},
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 64;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let square = |x: f32, z: f32| {
            let [a, b, c, d] = [
                [x - 1.0, -1.0, z],
                [x + 1.0, -1.0, z],
                [x + 1.0, 1.0, z],
                [x - 1.0, 1.0, z],
            ];
            [[a, b, c], [a, c, d], [a, c, b], [a, d, c]]
                .map(|[v0, v1, v2]| RealTriangle { v0, v1, v2 })
                .to_vec()
        };
        let chunks = (-8..=8)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| TriangleChunk {
                index: DiscretePoint {
                    x: i * 16,
                    y: 0,
                    z: j * 16,
                },
                triangles: square(i as f32 * 3.0, j as f32 * -3.0),
            })
            .collect();
        renderer.update_geometry(chunks);

        let camera = OrbitCamera::default().get_state(1.0);
        let mut frame = |culling| {
            renderer.set_frustum_culling(culling);
            let mut output = vec![0; (size * size * 4) as usize];
            renderer.render(&camera, &mut output);
            renderer.render(&camera, &mut output);
            (output, renderer.drawn_chunks())
        };
        let (culled, (drawn, total)) = frame(true);
        let (all, (drawn_unculled, _)) = frame(false);
        assert_eq!(total, 17 * 4);
        assert_eq!(drawn_unculled, total);
        assert!(0 < drawn && drawn < total / 2, "{drawn} of {total} drawn");
        assert!(culled.iter().any(|&byte| byte != 0), "nothing was drawn");
        assert!(culled == all, "culling changed the image");
    }

    /// Geometry keeps changing while no frame is rendered (r3v_ros renders
    /// only while someone watches): the memory each update stages has to be
    /// freed all the same, or it piles up for good.
    #[test]
    fn geometry_updates_without_frames_free_their_staging() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Renderer,
            geometry::{DiscretePoint, RealTriangle, TriangleChunk},
            wgpu_utils::{VERTEX_STRIDE, test_support::TestGpu},
        };

        const CHUNKS: i32 = 64;
        const TRIANGLES: usize = 1000;
        const UPDATES: usize = 40;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        // Every chunk with the same number of triangles each time, so the
        // updates overwrite their vertices in place
        let update = |version: usize| -> Vec<TriangleChunk> {
            (0..CHUNKS)
                .map(|i| TriangleChunk {
                    index: DiscretePoint {
                        x: i * 16,
                        y: 0,
                        z: 0,
                    },
                    triangles: (0..TRIANGLES)
                        .map(|t| {
                            let x = i as f32 + t as f32 * 1.0e-3;
                            let y = version as f32;
                            RealTriangle {
                                v0: [x, y, 0.0],
                                v1: [x + 1.0, y, 0.0],
                                v2: [x, y + 1.0, 0.0],
                            }
                        })
                        .collect(),
                })
                .collect()
        };
        let update_bytes = (CHUNKS as usize * TRIANGLES * 3) as isize * VERTEX_STRIDE as isize;
        let device = renderer.state.device.clone();
        // Buffer memory once the GPU is done with everything submitted
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        renderer.update_geometry(update(0));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for version in 1..=UPDATES {
            renderer.update_geometry(update(version));
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < update_bytes,
            "{UPDATES} updates of {update_bytes} bytes without a frame left {grown} bytes behind"
        );
    }

    /// Layers are another upload path: what they stage is freed without a
    /// frame too, and clearing a layer gives its buffer space back.
    #[test]
    fn layer_uploads_without_frames_do_not_pile_up() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Renderer,
            geometry::{DiscretePoint, RealTriangle, TriangleChunk},
            wgpu_utils::{VERTEX_STRIDE, test_support::TestGpu},
        };

        const LAYER: u32 = 3;
        const CHUNKS: i32 = 64;
        const TRIANGLES: usize = 1000;
        const UPDATES: usize = 50;
        const CYCLES: usize = 200;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let update = |version: usize| -> Vec<TriangleChunk> {
            (0..CHUNKS)
                .map(|i| TriangleChunk {
                    index: DiscretePoint {
                        x: i * 16,
                        y: 0,
                        z: 0,
                    },
                    triangles: (0..TRIANGLES)
                        .map(|t| {
                            let x = i as f32 + t as f32 * 1.0e-3;
                            let y = version as f32;
                            RealTriangle {
                                v0: [x, y, 0.0],
                                v1: [x + 1.0, y, 0.0],
                                v2: [x, y + 1.0, 0.0],
                            }
                        })
                        .collect(),
                })
                .collect()
        };
        let update_bytes = (CHUNKS as usize * TRIANGLES * 3) as isize * VERTEX_STRIDE as isize;
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        renderer.update_geometry_layer(LAYER, update(0));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for version in 1..=UPDATES {
            renderer.update_geometry_layer(LAYER, update(version));
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < update_bytes,
            "{UPDATES} updates of {update_bytes} bytes without a frame left {grown} bytes behind"
        );

        // Filling and clearing over and over neither stages nor allocates for good
        renderer.clear_geometry_layer(LAYER);
        let start = buffer_memory();
        for version in 0..CYCLES {
            renderer.update_geometry_layer(LAYER, update(version));
            renderer.clear_geometry_layer(LAYER);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() <= update_bytes,
            "{CYCLES} fills and clears of {update_bytes} bytes moved the buffer memory by {drift} bytes"
        );
    }

    /// Tinting a layer is a queue write of its own: the staging copy of each
    /// one has to be freed without a frame, like those of geometry.
    #[test]
    fn layer_tints_without_frames_do_not_pile_up() {
        use super::{MAX_GEOMETRY_LAYERS, WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const CALLS: u32 = 20_000;
        // What each call writes, at least: the tint of a layer
        const BYTES_PER_CALL: isize = std::mem::size_of::<[f32; 4]>() as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        renderer.set_geometry_layer_color(0, Some([1.0, 0.0, 0.0]));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for call in 0..CALLS {
            let layer = call % MAX_GEOMETRY_LAYERS;
            let tint = (call % 2 == 0).then_some([0.25, 0.5, call as f32 / CALLS as f32]);
            renderer.set_geometry_layer_color(layer, tint);
        }
        let grown = buffer_memory() - before;
        let staged = CALLS as isize * BYTES_PER_CALL;
        assert!(
            grown < staged / 10,
            "{CALLS} tints without a frame left {grown} bytes behind of the {staged} they wrote"
        );
    }

    /// So is the opacity of a layer.
    #[test]
    fn layer_opacities_without_frames_do_not_pile_up() {
        use super::{MAX_GEOMETRY_LAYERS, WgpuAccelerated};
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const CALLS: u32 = 20_000;
        // What each call writes, at least: the opacity of a layer
        const BYTES_PER_CALL: isize = std::mem::size_of::<f32>() as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        renderer.set_geometry_layer_opacity(0, 0.5);
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for call in 0..CALLS {
            renderer.set_geometry_layer_opacity(
                call % MAX_GEOMETRY_LAYERS,
                (call + 1) as f32 / CALLS as f32,
            );
        }
        let grown = buffer_memory() - before;
        let staged = CALLS as isize * BYTES_PER_CALL;
        assert!(
            grown < staged / 10,
            "{CALLS} opacities without a frame left {grown} bytes behind of the {staged} they wrote"
        );
    }

    /// Transparent things are sorted and uploaded again for every frame: the
    /// memory for that stays what the most of them needed.
    #[test]
    fn transparent_frames_do_not_grow_gpu_memory() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            markers::{MarkerShape, MarkersDescription},
            wgpu_utils::test_support::TestGpu,
        };

        const COUNT: usize = 5000;
        const FRAMES: usize = 200;
        // A pose, a color and an opacity for each instance and marker
        const FRAME_BYTES: isize = (2 * COUNT * std::mem::size_of::<[f32; 11]>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 16;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };
        let camera = OrbitCamera::default().get_state(1.0);
        let mut output = vec![0; (size * size * 4) as usize];

        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        let empty = buffer_memory();
        let ids = renderer.upload_asset(flat_mesh(1), COUNT);
        for &id in &ids {
            renderer.set_asset_opacity(id, 0.5);
        }
        renderer.create_markers(MarkersDescription {
            shape: MarkerShape::Cube,
            positions: vec![[0.0; 3]; COUNT],
            scales: vec![0.1],
            colors: vec![[1.0; 3]],
            orientations: None,
            opacity: 0.5,
        });
        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        let start = buffer_memory();
        assert!(
            start - empty >= FRAME_BYTES,
            "transparent things take {} bytes",
            start - empty
        );
        for frame in 0..FRAMES {
            // Fewer and more of them
            renderer.set_asset_opacity(ids[frame % COUNT], (frame % 2) as f32);
            renderer.render(&camera, &mut output);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() < FRAME_BYTES,
            "{FRAMES} frames of {FRAME_BYTES} bytes moved the buffer memory by {drift} bytes"
        );
    }

    /// Line strips are upload paths of their own: creating one, replacing its
    /// points and dropping it all stage queue writes, whose copies have to be
    /// freed without a frame.
    #[test]
    fn line_uploads_without_frames_do_not_pile_up() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{Renderer, lines::LineDescription, wgpu_utils::test_support::TestGpu};

        const POINTS: usize = 10_000;
        const UPDATES: usize = 100;
        const CYCLES: usize = 100;
        // A point is a position and a color
        const UPDATE_BYTES: isize = (POINTS * std::mem::size_of::<[f32; 6]>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let strip = |version: usize| LineDescription {
            points: (0..POINTS)
                .map(|k| [k as f32 * 1.0e-3, version as f32, 0.0])
                .collect(),
            colors: vec![[0.25, 0.5, 0.75]; POINTS],
            width_px: 2.0,
            depth_test: true,
            opacity: 1.0,
        };
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let id = renderer.create_line_strip(strip(0));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for version in 1..=UPDATES {
            renderer.update_line_strip(id, strip(version));
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < UPDATE_BYTES,
            "{UPDATES} updates of {UPDATE_BYTES} bytes without a frame left {grown} bytes behind"
        );

        // Creating and removing strips over and over neither stages nor allocates for good
        renderer.remove_line_strip(id);
        let start = buffer_memory();
        for version in 0..CYCLES {
            let id = renderer.create_line_strip(strip(version));
            renderer.remove_line_strip(id);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() < UPDATE_BYTES,
            "{CYCLES} creations and removals of {UPDATE_BYTES} bytes moved the buffer memory by {drift} bytes"
        );
    }

    /// A strip that goes behind the camera is cut at the near plane: it looks
    /// like the strip that ends there.
    #[test]
    fn line_strip_behind_the_camera_is_cut_at_the_near_plane() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer, camera::OrbitCamera, lines::LineDescription,
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 32;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        // The camera is at z = 5 looking down the z axis, its near plane at
        // z = 4.9. The strip starts below the axis in view and ends 45 units
        // behind the camera.
        let strip = |end: [f32; 3]| LineDescription {
            points: vec![[0.0, -1.0, 0.0], end],
            colors: vec![[1.0, 1.0, 1.0]],
            width_px: 3.0,
            depth_test: true,
            opacity: 1.0,
        };
        let camera = OrbitCamera::default().get_state(1.0);
        let frame = |renderer: &mut WgpuAccelerated| {
            let mut output = vec![0; (size * size * 4) as usize];
            renderer.render(&camera, &mut output);
            renderer.render(&camera, &mut output);
            output
        };
        let behind = renderer.create_line_strip(strip([-4.0, -1.0, 50.0]));
        let uncut = frame(&mut renderer);
        // Just short of where the strip crosses the near plane
        let at_the_plane = 4.89 / 50.0;
        renderer.update_line_strip(behind, strip([-4.0 * at_the_plane, -1.0, 4.89]));
        let cut = frame(&mut renderer);

        let lit = |output: &[u8]| {
            output
                .chunks(4)
                .filter(|pixel| pixel[..3] != [0; 3])
                .count()
        };
        assert!(lit(&cut) > 10, "{} pixels drawn", lit(&cut));
        let different = uncut
            .chunks(4)
            .zip(cut.chunks(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            different <= 2,
            "{different} pixels differ from the strip cut by hand"
        );
    }

    /// The frame size, which the line shader needs to give lines a width in
    /// pixels, is written by `configure`: those writes are freed without a
    /// frame too.
    #[test]
    fn line_viewport_writes_without_frames_do_not_pile_up() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const CALLS: u32 = 20_000;
        // What each call writes, at least: the frame size, as the shader reads it
        const BYTES_PER_CALL: isize = std::mem::size_of::<[f32; 4]>() as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let configuration = |size: u32| WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        };
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        renderer.configure(configuration(16));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for call in 0..CALLS {
            renderer.configure(configuration(16 + call % 2));
        }
        let grown = buffer_memory() - before;
        let staged = CALLS as isize * BYTES_PER_CALL;
        assert!(
            grown < staged / 10,
            "{CALLS} resizes without a frame left {grown} bytes behind of the {staged} they wrote"
        );
    }

    /// A live marker is a new asset every time: uploading and removing one over
    /// and over, without a frame, neither stages nor allocates for good.
    #[test]
    fn asset_churn_does_not_grow_gpu_memory() {
        use super::{AssetVertex, WgpuAccelerated};
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const TRIANGLES: usize = 10_000;
        const CYCLES: usize = 1000;
        const ASSET_BYTES: isize = (TRIANGLES * 3 * std::mem::size_of::<AssetVertex>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let start = buffer_memory();
        assert!(start > 0, "wgpu counts no buffer memory");
        for _ in 0..CYCLES {
            let ids = renderer.upload_asset(flat_mesh(TRIANGLES), 1);
            renderer.remove_asset(ids[0]);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() <= ASSET_BYTES,
            "{CYCLES} uploads and removals of {ASSET_BYTES} bytes moved the buffer memory by {drift} bytes"
        );
    }

    /// Replacing the geometry is an upload path of its own.
    #[test]
    fn asset_updates_without_frames_do_not_pile_up() {
        use super::{AssetVertex, WgpuAccelerated};
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const TRIANGLES: usize = 10_000;
        const UPDATES: usize = 1000;
        const ASSET_BYTES: isize = (TRIANGLES * 3 * std::mem::size_of::<AssetVertex>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let ids = renderer.upload_asset(flat_mesh(TRIANGLES), 1);
        let start = buffer_memory();
        assert!(start > 0, "wgpu counts no buffer memory");
        for version in 0..UPDATES {
            renderer.update_asset(ids[0], flat_mesh(TRIANGLES - version % 100));
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() <= ASSET_BYTES,
            "{UPDATES} updates of {ASSET_BYTES} bytes without a frame moved the buffer memory by {drift} bytes"
        );
    }

    /// Assets of different sizes, removed and replaced out of order, leave
    /// holes. Closing them moves the others, which have to look as before, and
    /// keeps the room taken within twice what is in use.
    #[test]
    fn assets_survive_the_others_being_removed() {
        use super::{INITIAL_ASSET_VERTEX_CAPACITY, WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{RealTwist, Vector3D},
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let size = 32;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let camera = OrbitCamera::default().get_state(1.0);
        let frame = |renderer: &mut WgpuAccelerated| {
            let mut output = vec![0; (size * size * 4) as usize];
            renderer.render(&camera, &mut output);
            renderer.render(&camera, &mut output);
            output
        };
        let at = |x: f32| {
            let mut transform = RealTwist::identity();
            transform.linear = Vector3D { x, y: 0.0, z: 0.0 };
            transform
        };

        // A mesh without triangles is moved along with the others
        let empty = renderer.upload_asset(flat_mesh(0), 1);
        // A big asset with many instances in front of the two that stay
        let removed = renderer.upload_asset(flat_mesh(3000), 10);
        for &id in &removed {
            renderer.set_asset_visibility(id, false);
        }
        let green = renderer.upload_asset(flat_mesh(2), 2);
        renderer.set_asset_color(green[1], [0.0, 1.0, 0.0]);
        renderer.set_asset_transform(green[1], at(-0.8));
        renderer.set_asset_visibility(green[0], false);
        let red = renderer.upload_asset(flat_mesh(1), 1);
        renderer.set_asset_color(red[0], [1.0, 0.0, 0.0]);
        renderer.set_asset_transform(red[0], at(0.8));
        // Red moves down when the asset before it goes, its texture with it
        let gray = renderer.upload_texture(1, 1, &[128, 128, 128, 255]);
        renderer.set_asset_texture(red[0], Some(gray));
        let before = frame(&mut renderer);
        let has = |frame: &[u8], bgr: [bool; 3]| {
            frame
                .chunks(4)
                .any(|pixel| (0..3).all(|k| (pixel[k] > 0) == bgr[k]))
        };
        assert!(has(&before, [false, true, false]), "no green");
        assert!(has(&before, [false, false, true]), "no red");

        renderer.remove_asset(removed[3]);
        assert_eq!(renderer.assets.vertex_ranges.end(), 9);
        assert_eq!(renderer.assets.instance_slots.end(), 4);
        assert_eq!(renderer.asset_instance_count(), 4);
        assert_eq!(frame(&mut renderer), before);

        // Growing past the initial buffer moves what is in it
        let big = renderer.upload_asset(flat_mesh(3), 1);
        renderer.set_asset_visibility(big[0], false);
        renderer.update_asset(big[0], flat_mesh(INITIAL_ASSET_VERTEX_CAPACITY / 3 + 1));
        assert_eq!(frame(&mut renderer), before);
        renderer.remove_asset(big[0]);

        // Uploads, updates and removals out of order stay within bounds
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };
        let start = buffer_memory();
        let mut live = Vec::new();
        for cycle in 0..500 {
            let ids = renderer.upload_asset(flat_mesh(1 + cycle * 7 % 90), 1 + cycle % 4);
            for &id in &ids {
                renderer.set_asset_visibility(id, false);
            }
            live.push((ids[0], 1 + cycle * 7 % 90, 1 + cycle % 4));
            if cycle % 3 == 0 {
                let k = cycle * 5 % live.len();
                live[k].1 = 1 + cycle * 11 % 150;
                renderer.update_asset(live[k].0, flat_mesh(live[k].1));
            }
            if live.len() > 8 {
                renderer.remove_asset(live.remove(cycle * 13 % live.len()).0);
            }
            let vertices = 9 + live.iter().map(|asset| asset.1 * 3).sum::<usize>();
            let instances = 4 + live.iter().map(|asset| asset.2).sum::<usize>();
            let ranges = &renderer.assets.vertex_ranges;
            let slots = &renderer.assets.instance_slots;
            assert!(ranges.end() as usize <= 2 * vertices, "cycle {cycle}");
            assert!(slots.end() as usize <= 2 * instances, "cycle {cycle}");
        }
        // The buffers that closing the holes replaced are gone
        let drift = buffer_memory() - start;
        assert!(drift.abs() < 1 << 20, "{drift} bytes");
        assert_eq!(frame(&mut renderer), before);
        renderer.remove_asset(empty[0]);
    }

    /// Textures are another upload path: what an upload or an update stages is
    /// freed without a frame.
    #[test]
    fn texture_uploads_without_frames_do_not_pile_up() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const SIDE: u32 = 2048;
        const UPDATES: usize = 50;
        const TEXTURE_BYTES: isize = (SIDE * SIDE * 4) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let rgba = vec![128; TEXTURE_BYTES as usize];
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        let texture = renderer.upload_texture(SIDE, SIDE, &rgba);
        let uploaded = buffer_memory() - before;
        assert!(uploaded < TEXTURE_BYTES, "an upload left {uploaded} bytes");

        for _ in 0..UPDATES {
            renderer.update_texture(texture, &rgba);
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < TEXTURE_BYTES,
            "{UPDATES} updates of {TEXTURE_BYTES} bytes without a frame left {grown} bytes behind"
        );
    }

    /// Uploading and removing textures over and over, without a frame, neither
    /// stages nor allocates for good.
    #[test]
    fn texture_churn_does_not_grow_gpu_memory() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        const SIDE: u32 = 512;
        const CYCLES: usize = 200;
        const TEXTURE_BYTES: isize = (SIDE * SIDE * 4) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let device = renderer.state.device.clone();
        let memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            let counters = device.get_internal_counters().hal;
            (
                counters.buffer_memory.read(),
                counters.texture_memory.read(),
            )
        };

        let rgba = vec![128; TEXTURE_BYTES as usize];
        let (buffers, textures) = memory();
        let kept = renderer.upload_texture(SIDE, SIDE, &rgba);
        assert!(memory().1 > textures, "wgpu counts no texture memory");
        renderer.remove_texture(kept);
        for _ in 0..CYCLES {
            let texture = renderer.upload_texture(SIDE, SIDE, &rgba);
            renderer.remove_texture(texture);
        }
        let drift = (memory().0 - buffers, memory().1 - textures);
        assert!(
            drift.0.abs() < TEXTURE_BYTES && drift.1.abs() < TEXTURE_BYTES,
            "{CYCLES} uploads and removals of {TEXTURE_BYTES} bytes moved the buffer and \
             texture memory by {drift:?} bytes"
        );
    }

    /// Markers are an upload path of their own: setting them again and again
    /// without a frame neither stages nor allocates for good.
    #[test]
    fn marker_updates_without_frames_do_not_pile_up() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Renderer,
            markers::{MarkerShape, MarkersDescription},
            wgpu_utils::test_support::TestGpu,
        };

        const MARKERS: usize = 100_000;
        const UPDATES: usize = 100;
        const CYCLES: usize = 100;
        // A marker is a position, a scale, a rotation and a color
        const UPDATE_BYTES: isize = (MARKERS * std::mem::size_of::<[f32; 11]>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let markers = |version: usize| MarkersDescription {
            shape: MarkerShape::Sphere,
            positions: (0..MARKERS)
                .map(|k| [k as f32 * 1.0e-3, version as f32, 0.0])
                .collect(),
            scales: vec![0.1],
            colors: vec![[0.25, 0.5, 0.75]],
            orientations: None,
            opacity: 1.0,
        };
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let id = renderer.create_markers(markers(0));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for version in 1..=UPDATES {
            renderer.update_markers(id, markers(version));
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < UPDATE_BYTES,
            "{UPDATES} updates of {UPDATE_BYTES} bytes without a frame left {grown} bytes behind"
        );

        // Creating and removing sets over and over neither stages nor allocates for good
        renderer.remove_markers(id);
        let start = buffer_memory();
        for version in 0..CYCLES {
            let id = renderer.create_markers(markers(version));
            renderer.remove_markers(id);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() < UPDATE_BYTES,
            "{CYCLES} creations and removals of {UPDATE_BYTES} bytes moved the buffer memory by {drift} bytes"
        );
    }

    /// Billboards are uploaded by the frames alone: changing them without one
    /// stages nothing, and frames of changing sets do not grow the GPU memory.
    #[test]
    fn billboard_updates_without_frames_do_not_pile_up() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer, billboards::BillboardsDescription, camera::OrbitCamera,
            wgpu_utils::test_support::TestGpu,
        };

        const BILLBOARDS: usize = 20_000;
        const UPDATES: usize = 100;
        const CYCLES: usize = 30;
        // A billboard is 14 numbers
        const UPDATE_BYTES: isize = (BILLBOARDS * std::mem::size_of::<[f32; 14]>()) as isize;

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let billboards = |version: usize| BillboardsDescription {
            texture: None,
            positions: (0..BILLBOARDS)
                .map(|k| [k as f32 * 1.0e-4, version as f32 * 1.0e-3, 0.0])
                .collect(),
            sizes: vec![[1.0, 1.0]],
            size_in_pixels: true,
            uv_rects: vec![],
            colors: vec![[0.25, 0.5, 0.75]],
            opacity: 1.0,
            depth_test: !version.is_multiple_of(2),
        };
        let device = renderer.state.device.clone();
        let buffer_memory = || {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("waiting for the GPU failed");
            device.get_internal_counters().hal.buffer_memory.read()
        };

        let id = renderer.create_billboards(billboards(0));
        let before = buffer_memory();
        assert!(before > 0, "wgpu counts no buffer memory");
        for version in 1..=UPDATES {
            renderer.update_billboards(id, billboards(version));
        }
        let grown = buffer_memory() - before;
        assert!(
            grown < UPDATE_BYTES,
            "{UPDATES} updates of {UPDATE_BYTES} bytes without a frame left {grown} bytes behind"
        );

        // With frames, the first of which make the buffers
        let camera = OrbitCamera::default().get_state(1.0);
        let mut output = vec![0; 16 * 16 * 4];
        let mut id = id;
        let mut cycle = |renderer: &mut WgpuAccelerated, version| {
            renderer.remove_billboards(id);
            id = renderer.create_billboards(billboards(version));
            renderer.render(&camera, &mut output);
        };
        for version in 0..3 {
            cycle(&mut renderer, version);
        }
        let start = buffer_memory();
        for version in 0..CYCLES {
            cycle(&mut renderer, version);
        }
        let drift = buffer_memory() - start;
        assert!(
            drift.abs() < UPDATE_BYTES,
            "{CYCLES} frames of {UPDATE_BYTES} bytes moved the buffer memory by {drift} bytes"
        );
    }

    #[test]
    #[should_panic(expected = "billboards 0 do not exist")]
    fn removed_billboards_can_not_be_updated() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let id = renderer.create_billboards(no_billboards(None));
        renderer.remove_billboards(id);
        renderer.update_billboards(id, no_billboards(None));
    }

    #[test]
    #[should_panic(expected = "unknown texture 1")]
    fn billboards_need_a_texture_that_exists() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let texture = renderer.upload_texture(1, 1, &[255; 4]);
        renderer.remove_texture(texture);
        renderer.create_billboards(no_billboards(Some(texture)));
    }

    fn no_billboards(texture: Option<usize>) -> crate::billboards::BillboardsDescription {
        crate::billboards::BillboardsDescription {
            texture,
            positions: vec![],
            sizes: vec![],
            size_in_pixels: false,
            uv_rects: vec![],
            colors: vec![],
            opacity: 1.0,
            depth_test: true,
        }
    }

    #[test]
    #[should_panic(expected = "markers 0 do not exist")]
    fn removed_markers_can_not_be_updated() {
        use super::WgpuAccelerated;
        use crate::{
            Renderer,
            markers::{MarkerShape, MarkersDescription},
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let markers = MarkersDescription {
            shape: MarkerShape::Cube,
            positions: vec![[0.0; 3]],
            scales: vec![1.0],
            colors: vec![[1.0; 3]],
            orientations: None,
            opacity: 1.0,
        };
        let id = renderer.create_markers(markers.clone());
        renderer.remove_markers(id);
        renderer.create_markers(markers.clone());
        renderer.update_markers(id, markers);
    }

    #[test]
    #[should_panic(expected = "asset instance 0 does not exist")]
    fn removed_instances_can_not_be_changed() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        let ids = renderer.upload_asset(flat_mesh(1), 1);
        renderer.remove_asset(ids[0]);
        renderer.upload_asset(flat_mesh(1), 1);
        renderer.set_asset_color(ids[0], [1.0, 0.0, 0.0]);
    }

    /// `triangles` times the same small triangle facing +Z at the origin.
    fn flat_mesh(triangles: usize) -> crate::mesh::Mesh {
        let triangle = crate::geometry::RealTriangle {
            v0: [-0.3, -0.3, 0.0],
            v1: [0.3, -0.3, 0.0],
            v2: [0.0, 0.3, 0.0],
        };
        crate::mesh::Mesh {
            triangles: vec![triangle; triangles],
            uvs: None,
        }
    }

    #[test]
    #[should_panic(expected = "layer")]
    fn layers_are_numbered_below_the_maximum() {
        use super::WgpuAccelerated;
        use crate::{Renderer, wgpu_utils::test_support::TestGpu};

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.update_geometry_layer(super::MAX_GEOMETRY_LAYERS, Vec::new());
    }

    /// A canvas can take an RGBA format rather than the offscreen BGRA one:
    /// every pipeline, grids included, has to draw into it.
    #[test]
    fn grid_draws_into_an_rgba_target() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer, camera::OrbitCamera, grid::GridDescription,
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("no wgpu adapter available");
        let mut renderer = pollster::block_on(WgpuAccelerated::from_adapter(
            &adapter,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            adapter.limits().max_buffer_size,
        ))
        .expect("no GPU device");
        let size = 32;
        renderer.configure(WgpuAcceleratedConfiguration {
            width: size,
            height: size,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        renderer.create_grid(GridDescription {
            size: [4.0, 0.0, 4.0],
            resolution: [1.0; 3],
            color: [1.0, 0.5, 0.0],
            ..GridDescription::default()
        });

        let camera =
            OrbitCamera::new(cgmath::Point3::new(0.0, 0.0, 0.0), 10.0, 0.0, 89.0).get_state(1.0);
        let mut output = vec![0; (size * size * 4) as usize];
        renderer.render(&camera, &mut output);
        renderer.render(&camera, &mut output);
        // RGBA order this time: sRGB orange is [255, 128, 0]
        let orange = output
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&[r, g, b, _]| r == 255 && g.abs_diff(128) <= 1 && b == 0)
            .count();
        assert!(orange > 10, "{orange} grid pixels");
    }

    /// Voxel geometry that does not fit into the largest buffer is refused
    /// before anything changes, and the renderer goes on working.
    #[test]
    fn geometry_beyond_the_largest_buffer_is_refused() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer,
            camera::OrbitCamera,
            geometry::{DiscretePoint, RealTriangle, TriangleChunk},
            wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        // Room for 1398101 vertices of voxel geometry (the smallest limit the
        // renderer starts with)
        let mut renderer = WgpuAccelerated::with_max_buffer_size(32 << 20);
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let chunk = |i: i32, triangles: usize| TriangleChunk {
            index: DiscretePoint {
                x: i * 16,
                y: 0,
                z: 0,
            },
            triangles: vec![
                RealTriangle {
                    v0: [-1.0, -1.0, 0.0],
                    v1: [1.0, -1.0, 0.0],
                    v2: [0.0, 1.0, 0.0],
                };
                triangles
            ],
        };
        // Each of these takes a size class of 262144 vertices
        const BIG: usize = 80_000;
        renderer.update_geometry_layer(0, (0..3).map(|i| chunk(i, BIG)).collect());
        renderer.update_geometry_layer(1, (0..2).map(|i| chunk(i, BIG)).collect());
        let camera = OrbitCamera::default().get_state(1.0);
        let frame = |renderer: &mut WgpuAccelerated| {
            let mut output = vec![0; 16 * 16 * 4];
            renderer.render(&camera, &mut output);
            renderer.render(&camera, &mut output);
            (output, renderer.drawn_chunks())
        };
        let before = frame(&mut renderer);
        assert_eq!(before.1.1, 5);

        // The layers share the buffer. A removal, a chunk that fits and two
        // that do not: none of it happens.
        let delta = vec![
            chunk(0, 0),
            chunk(8, 1),
            chunk(9, BIG),
            chunk(10, BIG),
            chunk(11, BIG),
        ];
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer.update_geometry_layer(0, delta);
        }))
        .expect_err("accepted");
        let message = refused.downcast_ref::<String>().map(String::as_str);
        let message = message.or_else(|| refused.downcast_ref::<&str>().copied());
        assert!(
            message.is_some_and(|message| message.contains("do not fit")),
            "{message:?}"
        );
        assert!(frame(&mut renderer) == before, "the scene changed");

        // What fits still goes in
        renderer.update_geometry_layer(0, vec![chunk(8, 1)]);
        assert_eq!(frame(&mut renderer).1.1, 6);
    }

    /// An asset without triangles has no part in the transparent pass, where it
    /// would count against `MAX_TRANSPARENT_INSTANCES`.
    #[test]
    fn empty_assets_are_not_blended() {
        use super::{WgpuAccelerated, WgpuAcceleratedConfiguration};
        use crate::{
            Camera, Renderer, camera::OrbitCamera, mesh::Mesh, wgpu_utils::test_support::TestGpu,
        };

        let _lock = TestGpu::new();
        let mut renderer = WgpuAccelerated::new().expect("no wgpu adapter available");
        renderer.configure(WgpuAcceleratedConfiguration {
            width: 16,
            height: 16,
            background_color: super::DEFAULT_BACKGROUND_COLOR,
            color_depth_range: super::DEFAULT_COLOR_DEPTH_RANGE,
            terrain_coloring: super::TerrainColoring::default(),
        });
        let empty = Mesh {
            triangles: Vec::new(),
            uvs: None,
        };
        let id = renderer.upload_asset(empty, 1)[0];
        renderer.set_asset_opacity(id, 0.5);
        let mut output = vec![0; 16 * 16 * 4];
        renderer.render(&OrbitCamera::default().get_state(1.0), &mut output);
        assert!(renderer.transparent.draws().is_empty());
    }
}
