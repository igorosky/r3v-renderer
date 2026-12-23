//! Headless GPU renderer for voxel maps and URDF robots.
//!
//! It draws a voxel map together with robot models into an image buffer,
//! without a window. The frames are ready to be sent as a video stream or saved
//! to a file. It runs on everything [wgpu] supports: Vulkan, Metal, DX12 and
//! WebGPU, and on the CPU with a software Vulkan driver such as lavapipe.
//!
//! [wgpu]: https://docs.rs/wgpu
//!
//! # How it works
//!
//! | Trait | Implementation | Job |
//! |---|---|---|
//! | [`Tesselator`] | [`CpuTesselator`](tesselator::CpuTesselator) | Turns voxels into triangles |
//! | [`Renderer`] | [`WgpuAccelerated`](renderer::WgpuAccelerated) | Holds the scene on the GPU and renders frames |
//! | [`Camera`] | [`OrbitCamera`](camera::OrbitCamera) | Orbits around a target point |
//! | [`Robot`] | [`UrdfRobot`](robot::UrdfRobot) | Computes link poses from joint values |
//!
//! Voxels go into the tesselator, which returns the triangles of the parts that
//! changed. These go to the renderer, which draws them with the uploaded meshes
//! and grids as seen by a camera:
//!
//! ```
//! use cgmath::Point3;
//! use r3v_renderer::camera::OrbitCamera;
//! use r3v_renderer::geometry::PointI;
//! use r3v_renderer::renderer::{
//!     DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, TerrainColoring, WgpuAccelerated,
//!     WgpuAcceleratedConfiguration,
//! };
//! use r3v_renderer::tesselator::{
//!     CpuTesselator, CpuTesselatorConfiguration, CpuTesselatorContext,
//! };
//! use r3v_renderer::{Camera, Renderer, Tesselator};
//!
//! let (width, height) = (320, 240);
//! let mut renderer = WgpuAccelerated::new().expect("no GPU adapter");
//! renderer.configure(WgpuAcceleratedConfiguration {
//!     width,
//!     height,
//!     background_color: DEFAULT_BACKGROUND_COLOR,
//!     color_depth_range: DEFAULT_COLOR_DEPTH_RANGE,
//!     terrain_coloring: TerrainColoring::default(),
//! });
//!
//! let mut tesselator = CpuTesselator::new();
//! tesselator.configure(CpuTesselatorConfiguration {
//!     voxel_size: 0.25,
//!     marching_cubes_enabled: false,
//! });
//! // One full block of 4x4x2 voxels
//! tesselator.update_input_geometry(&vec![PointI { x: 0, y: 0, z: 0, i: u32::MAX }]);
//! let context = CpuTesselatorContext { camera_frustum: None };
//! if let Some(delta) = tesselator.get_output_geometry_delta(&context) {
//!     renderer.update_geometry(delta);
//! }
//!
//! let camera = OrbitCamera::new(Point3::new(0.5, 0.5, 0.25), 4.0, 30.0, 25.0);
//! let state = camera.get_state(width as f32 / height as f32);
//! let mut frame = vec![0; (width * height * 4) as usize];
//! renderer.render(&state, &mut frame);
//! renderer.render(&state, &mut frame); // frames come back one call late
//! assert!(frame.chunks(4).any(|bgra| bgra[..3] != [0, 0, 0]));
//! ```
//!
//! The world is Y up. URDF is Z up, so robots need a rotation.
//!
//! # Voxel input
//!
//! The tesselator takes what [r3v-voxelizer] returns with `compress` on:
//! changes as blocks of 4x4x2 voxels ([`PointI`](geometry::PointI)) and whole
//! maps as groups of 64x64x64 voxels ([`VoxelGroup`](geometry::VoxelGroup)).
//!
//! [r3v-voxelizer]: https://docs.rs/r3v-voxelizer
//!
//! # Cargo features
//!
//! None is on by default.
//!
//! | Feature | What it does |
//! |---|---|
//! | `multi-threaded` | The tesselator uses rayon |
//! | `demo` | Builds the interactive demo, the `r3v-renderer` binary |
//! | `c`, `cpp`, `python`, `js` | Bindings for other languages, they add nothing to the Rust API |
//!
//! `c` and `cpp` can be used together, other combinations of the bindings do
//! not compile, and neither does `js` with `multi-threaded`. The
//! [repository](https://github.com/igorosky/r3v-renderer) describes how to use
//! them.

#![warn(missing_docs)]

pub mod billboards;
pub mod camera;
pub mod geometry;
pub mod grid;
pub mod lines;
pub mod markers;
pub mod mesh;
pub mod obj;
pub mod renderer;
pub mod robot;
pub mod shapes;
pub mod stl;
pub mod tesselator;
pub mod urdf;

// Compiles and runs the example in the README
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod bindings;
mod hypsometric_colormap;
mod range_allocator;
mod textures;
mod transparency;
mod turbo_colormap;
mod vertex_arena;
mod wgpu_utils;

/// A camera: where the scene is seen from.
pub trait Camera {
    /// Looks at `target` from `distance`. `yaw_deg` turns around the Y axis, at 0
    /// the camera is on the +Z side of the target. `pitch_deg` raises the camera
    /// above it. Both are in degrees.
    fn look_at(
        &mut self,
        target: geometry::Point<f32>,
        distance: f32,
        yaw_deg: f32,
        pitch_deg: f32,
    );
    /// Turns the camera around its target, by angles in **radians**.
    fn rotate(&mut self, delta_yaw: f32, delta_pitch: f32);
    /// Adds `delta_distance` to the distance from the target, negative moves
    /// closer.
    fn zoom(&mut self, delta_distance: f32);
    /// Moves the target, and the camera with it, to the right and up as seen by
    /// the camera, in world units.
    fn pan(&mut self, delta_x: f32, delta_y: f32);

    /// What rendering needs to know about the camera. `aspect_ratio` is the
    /// width of the frame divided by its height.
    fn get_state(&self, aspect_ratio: f32) -> camera::CameraState;
}

/// A robot whose link poses follow from its sensor readings.
pub trait Robot {
    /// What the robot is built from
    type RobotDescription;
    /// Readings the poses are computed from
    type SensorInput;
    /// Computed poses
    type Transform;

    /// Builds the robot.
    fn from_description(description: Self::RobotDescription) -> Self;
    /// Computes the poses for `input`.
    fn feed_sensor_input(&mut self, input: &Self::SensorInput) -> Self::Transform;
    /// Poses computed by the last [`Robot::feed_sensor_input`], `None` before the
    /// first one.
    fn last_transform(&self) -> Option<&Self::Transform>;
}

/// Turns voxels into triangles, only where something changed.
pub trait Tesselator {
    /// Settings, see [`Tesselator::configure`]
    type Configuration;
    /// A change of the voxels
    type InputGeometryDelta;
    /// A change of the triangles, for [`Renderer::update_geometry`]
    type OutputGeometryDelta;
    /// What decides which changes to tessellate now
    type TesselationContext;

    /// Applies the settings. Has to be called before anything else.
    fn configure(&mut self, configuration: Self::Configuration);
    /// Applies a change of the voxels.
    fn update_input_geometry(&mut self, geometry_delta: &Self::InputGeometryDelta);
    /// Triangles that changed since the previous call, `None` when there are
    /// none.
    fn get_output_geometry_delta(
        &mut self,
        context: &Self::TesselationContext,
    ) -> Option<Self::OutputGeometryDelta>;
}

/// Renders voxel geometry, meshes (assets) and line grids.
///
/// An asset is a mesh uploaded once and drawn any number of times: every
/// instance has its own id, pose, color, texture and visibility.
pub trait Renderer {
    /// Settings, see [`Renderer::configure`]
    type Configuration;
    /// A change of the voxel geometry, from
    /// [`Tesselator::get_output_geometry_delta`]
    type GeometryDelta;

    /// Identifies one instance of an asset. It belongs to the upload that
    /// returned it and is never used again.
    type AssetInstanceId;
    /// A mesh to upload
    type AssetDescription;
    /// A pose in the world
    type AssetTransform;
    /// Identifies an uploaded texture
    type TextureId;

    /// Identifies a grid
    type GridId;
    /// What a grid looks like and where it is
    type GridDescription;

    /// Identifies a line strip
    type LineId;
    /// A line strip to draw
    type LineDescription;

    /// Identifies a set of markers
    type MarkersId;
    /// Many markers of one shape to draw
    type MarkersDescription;

    /// Identifies a set of billboards
    type BillboardsId;
    /// Textured rectangles facing the camera to draw
    type BillboardsDescription;

    /// Where the scene is seen from, see [`Camera::get_state`]
    type CameraState;

    /// Applies the settings, such as the frame size. Has to be called before the
    /// first frame and can be called again at any time.
    fn configure(&mut self, configuration: Self::Configuration);
    /// Applies a change of the voxel geometry.
    ///
    /// Same as `update_geometry_layer(0, geometry_delta)`.
    fn update_geometry(&mut self, geometry_delta: Self::GeometryDelta);
    /// Like `update_geometry` for geometry layer `layer`, which has chunks
    /// of its own: the same chunk index in two layers makes two chunks.
    /// Layers are numbered `0..renderer::MAX_GEOMETRY_LAYERS` and start
    /// empty, visible and drawn by the colormap. Panics for a layer beyond,
    /// and, with nothing changed, when the chunks of all layers would not fit
    /// into the largest buffer of the GPU.
    fn update_geometry_layer(&mut self, layer: u32, geometry_delta: Self::GeometryDelta);
    /// Drops every chunk of `layer`. Its visibility, color and opacity stay.
    fn clear_geometry_layer(&mut self, layer: u32);
    /// Shows or hides `layer` (shown by default). Its chunks are kept and
    /// updates still apply while it is hidden.
    fn set_geometry_layer_visible(&mut self, layer: u32, visible: bool);
    /// Draws `layer` in one flat color, sRGB with components in 0..1, still
    /// lit, instead of by the colormap. `None` goes back to the colormap.
    fn set_geometry_layer_color(&mut self, layer: u32, color: Option<[f32; 3]>);
    /// Sets how much `layer` covers what is behind it, from 0 (not drawn) to 1
    /// (opaque, the default). Below 1 it is drawn after everything opaque and
    /// blended, see `renderer::MAX_TRANSPARENT_INSTANCES`. Panics for a layer
    /// beyond the maximum and for an opacity outside 0..=1.
    fn set_geometry_layer_opacity(&mut self, layer: u32, opacity: f32);
    /// Uploads a mesh and returns the ids of its `instances` instances. They are
    /// visible and placed at the origin of the world.
    fn upload_asset(
        &mut self,
        description: Self::AssetDescription,
        instances: usize,
    ) -> Vec<Self::AssetInstanceId>;
    /// Removes the asset `instance_id` belongs to, with all its instances. Ids
    /// are never reused. Panics for an id that was removed or never made.
    fn remove_asset(&mut self, instance_id: Self::AssetInstanceId);
    /// Replaces the geometry of the asset `instance_id` belongs to. Instance
    /// ids, transforms, colors, opacity, visibility and textures stay. Panics
    /// for an id that was removed or never made.
    fn update_asset(
        &mut self,
        instance_id: Self::AssetInstanceId,
        description: Self::AssetDescription,
    );
    /// Moves an instance.
    fn set_asset_transform(
        &mut self,
        instance_id: Self::AssetInstanceId,
        transform: Self::AssetTransform,
    );
    /// Shows or hides an instance.
    fn set_asset_visibility(&mut self, instance_id: Self::AssetInstanceId, visible: bool);
    /// Sets the color of an instance, linear RGB with each component in 0..1. It
    /// is multiplied with the texture. Instances start white.
    fn set_asset_color(&mut self, instance_id: Self::AssetInstanceId, color: [f32; 3]);
    /// Sets how much an instance covers what is behind it, from 0 (not drawn)
    /// to 1 (opaque, as instances start). Below 1 it is drawn after everything
    /// opaque and blended, the farthest from the camera first, by the origin
    /// of the instance. Panics for an id that was removed or never made and
    /// for an opacity outside 0..=1.
    fn set_asset_opacity(&mut self, instance_id: Self::AssetInstanceId, opacity: f32);
    /// Uploads a texture of 8 bit sRGB RGBA pixels, rows from the top. `rgba`
    /// holds `width * height * 4` bytes, and each side is from 1 to the longest
    /// the device takes. Anything else panics. Ids are never reused.
    fn upload_texture(&mut self, width: u32, height: u32, rgba: &[u8]) -> Self::TextureId;
    /// Replaces the pixels of a texture, `rgba` as large as it was uploaded
    /// with. Panics for a texture that was removed or never made.
    fn update_texture(&mut self, texture: Self::TextureId, rgba: &[u8]);
    /// Removes a texture. The instances and billboards that have it are left
    /// without one, so white times their color. Panics for a texture that was
    /// removed or never made.
    fn remove_texture(&mut self, texture: Self::TextureId);
    /// Puts a texture on an instance, `None` takes it off. The color of the
    /// instance multiplies it, its alpha is ignored.
    fn set_asset_texture(
        &mut self,
        instance_id: Self::AssetInstanceId,
        texture: Option<Self::TextureId>,
    );
    /// Adds a grid.
    fn create_grid(&mut self, description: Self::GridDescription) -> Self::GridId;
    /// Replaces the description of a grid made by `create_grid`.
    fn update_grid(&mut self, grid_id: Self::GridId, description: Self::GridDescription);
    /// Removes a grid.
    fn remove_grid(&mut self, grid_id: Self::GridId);
    /// Adds a line strip, a polyline with a color per point and a width in
    /// pixels, drawn after the voxels, the meshes and the grids. Ids count up
    /// from 0 and are never reused. Panics for a description that
    /// `LineDescription::validate` refuses. Fewer than 2 points draw nothing.
    fn create_line_strip(&mut self, description: Self::LineDescription) -> Self::LineId;
    /// Replaces the description of a strip made by `create_line_strip`.
    /// Panics for an id that was removed or never made, and for a
    /// description that `LineDescription::validate` refuses.
    fn update_line_strip(&mut self, id: Self::LineId, description: Self::LineDescription);
    /// Removes a strip. Panics for an id that was removed or never made.
    fn remove_line_strip(&mut self, id: Self::LineId);
    /// Adds a set of markers: many instances of one shape, each with its own
    /// position, scale, color and orientation, set in one call. Ids count up
    /// from 0, apart from all other ids, and are never reused. Panics for a
    /// description that `MarkersDescription::validate` refuses.
    fn create_markers(&mut self, description: Self::MarkersDescription) -> Self::MarkersId;
    /// Replaces the description of a set made by `create_markers`, with any
    /// number of markers. Panics for an id that was removed or never made,
    /// and for a description that `MarkersDescription::validate` refuses.
    fn update_markers(&mut self, id: Self::MarkersId, description: Self::MarkersDescription);
    /// Removes a set of markers. Panics for an id that was removed or never
    /// made.
    fn remove_markers(&mut self, id: Self::MarkersId);
    /// Adds a set of billboards: textured rectangles facing the camera, set in
    /// one call. They are blended by the alpha of their texture. Ids count up
    /// from 0, apart from all other ids, and are never reused. Panics for a
    /// description that `BillboardsDescription::validate` refuses and for one
    /// with a texture that was removed or never made.
    fn create_billboards(&mut self, description: Self::BillboardsDescription)
    -> Self::BillboardsId;
    /// Replaces the description of a set made by `create_billboards`, with any
    /// number of billboards. Panics for an id that was removed or never made,
    /// and as `create_billboards` does.
    fn update_billboards(
        &mut self,
        id: Self::BillboardsId,
        description: Self::BillboardsDescription,
    );
    /// Removes a set of billboards. Panics for an id that was removed or never
    /// made.
    fn remove_billboards(&mut self, id: Self::BillboardsId);
    /// Sets the pose in the world of a named frame, such as a robot link,
    /// for the grids placed relative to it.
    fn set_frame_transform(&mut self, frame: &str, transform: Self::AssetTransform);
    /// Forgets a frame: its grids are not drawn until it is set again.
    fn remove_frame(&mut self, frame: &str);
    /// Draws the scene seen by `camera_state` and writes a frame to `output`.
    fn render(&mut self, camera_state: &Self::CameraState, output: &mut [u8]);
}
