//! The components as the language bindings use them: what a component would
//! panic on (or silently get wrong) is checked first and returned as an
//! [`Error`], so every binding reports the same failures.

use crate::{
    Camera, Renderer, Tesselator,
    camera::{CameraState, OrbitCamera},
    geometry::{
        PointI, RealTwist, TriangleChunk, VOXEL_GROUP_PAGES, VOXEL_GROUP_SHIFT, group_blocks,
    },
    grid::{GridDescription, MAX_GRID_LINES, line_count},
    mesh::Mesh,
    renderer::{NoRoom, TerrainColoring, WgpuAccelerated, WgpuAcceleratedConfiguration},
    tesselator::{CpuTesselator, CpuTesselatorConfiguration, CpuTesselatorContext, SUBCHUNK_SIZE},
};

#[cfg(feature = "js")]
use crate::{
    billboards::BillboardsDescription, lines::LineDescription, markers::MarkersDescription,
    renderer::MAX_GEOMETRY_LAYERS, textures, transparency::check_opacity,
};

/// Bytes per pixel of a rendered frame.
const PIXEL_SIZE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorKind {
    /// Nothing was changed.
    InvalidArgument,
    NotConfigured,
    OutOfRange,
    /// E.g. reading a file or getting a GPU.
    Failed,
}

#[derive(Debug)]
pub(crate) struct Error {
    pub(crate) kind: ErrorKind,
    pub(crate) message: String,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }

    pub(crate) fn out_of_range(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::OutOfRange, message)
    }

    pub(crate) fn failed(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Failed, message)
    }
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

/// `Camera::get_state`, which asserts on these.
pub(crate) fn camera_state(camera: &OrbitCamera, aspect_ratio: f32) -> Result<CameraState> {
    let positive = |value: f32| value.is_finite() && value > 0.0;
    if !positive(aspect_ratio) {
        return Err(Error::invalid_argument(format!(
            "aspect ratio must be positive, got {aspect_ratio}"
        )));
    }
    if !positive(camera.near) || !camera.far.is_finite() || camera.far <= camera.near {
        return Err(Error::invalid_argument(format!(
            "clip planes need 0 < near < far, got near {} and far {}",
            camera.near, camera.far
        )));
    }
    Ok(camera.get_state(aspect_ratio))
}

fn check_terrain_coloring(coloring: &TerrainColoring) -> Result<()> {
    let positive = |value: f32| value.is_finite() && value > 0.0;
    if !positive(coloring.height_knee) {
        return Err(Error::invalid_argument(format!(
            "height knee must be positive and finite, got {}",
            coloring.height_knee
        )));
    }
    if !positive(coloring.height_gain) {
        return Err(Error::invalid_argument(format!(
            "height gain must be positive and finite, got {}",
            coloring.height_gain
        )));
    }
    if !coloring.height_offset.is_finite() {
        return Err(Error::invalid_argument(format!(
            "height offset must be finite, got {}",
            coloring.height_offset
        )));
    }
    if !coloring.robot_height.is_finite() {
        return Err(Error::invalid_argument(format!(
            "robot height must be finite, got {}",
            coloring.robot_height
        )));
    }
    Ok(())
}

fn check_frame(frame: &str) -> Result<()> {
    if frame.is_empty() {
        return Err(Error::invalid_argument(
            "frame name must not be empty, a grid without a frame is in the world",
        ));
    }
    Ok(())
}

fn check_grid(description: &GridDescription) -> Result<()> {
    let GridDescription {
        size,
        resolution,
        color,
        frame,
        ..
    } = description;
    if !size.iter().all(|size| size.is_finite() && *size >= 0.0) {
        return Err(Error::invalid_argument(format!(
            "grid size must be finite and at least 0, got {size:?}"
        )));
    }
    if !resolution
        .iter()
        .all(|resolution| resolution.is_finite() && *resolution > 0.0)
    {
        return Err(Error::invalid_argument(format!(
            "grid resolution must be positive and finite, got {resolution:?}"
        )));
    }
    if !color.iter().all(|channel| (0.0..=1.0).contains(channel)) {
        return Err(Error::invalid_argument(format!(
            "grid color channels must be between 0 and 1, got {color:?}"
        )));
    }
    if let Some(frame) = frame {
        check_frame(frame)?;
    }
    let lines = line_count(*size, *resolution);
    if lines > MAX_GRID_LINES {
        return Err(Error::invalid_argument(format!(
            "grid has {lines} lines, at most {MAX_GRID_LINES} fit: make it smaller or coarser"
        )));
    }
    Ok(())
}

/// `CpuTesselator`, which asserts it is configured.
pub(crate) struct CheckedTesselator {
    tesselator: CpuTesselator,
    configured: bool,
}

impl CheckedTesselator {
    pub(crate) fn new() -> Self {
        Self {
            tesselator: CpuTesselator::new(),
            configured: false,
        }
    }

    fn check_configured(&self) -> Result<()> {
        if self.configured {
            Ok(())
        } else {
            Err(Error::new(
                ErrorKind::NotConfigured,
                "configure the tesselator before passing geometry through it",
            ))
        }
    }

    pub(crate) fn configure(
        &mut self,
        voxel_size: f32,
        marching_cubes_enabled: bool,
    ) -> Result<()> {
        if !(voxel_size.is_finite() && voxel_size > 0.0) {
            return Err(Error::invalid_argument(format!(
                "voxel size must be positive, got {voxel_size}"
            )));
        }
        self.tesselator.configure(CpuTesselatorConfiguration {
            voxel_size,
            marching_cubes_enabled,
        });
        self.configured = true;
        Ok(())
    }

    pub(crate) fn marching_cubes_enabled(&self) -> bool {
        self.tesselator.marching_cubes_enabled()
    }

    pub(crate) fn set_marching_cubes_enabled(&mut self, enabled: bool) {
        self.tesselator.set_marching_cubes_enabled(enabled);
    }

    /// Applies none of the blocks when one is not aligned to the block grid,
    /// which the tesselator only checks in debug builds.
    pub(crate) fn update_input_geometry(&mut self, blocks: Vec<PointI>) -> Result<()> {
        self.check_configured()?;
        let size = SUBCHUNK_SIZE.map(|size| size as i32);
        if let Some((k, block)) = blocks.iter().enumerate().find(|(_, block)| {
            block.x.rem_euclid(size.x) != 0
                || block.y.rem_euclid(size.y) != 0
                || block.z.rem_euclid(size.z) != 0
        }) {
            return Err(Error::invalid_argument(format!(
                "blocks[{k}] at ({}, {}, {}) is not aligned to the {}x{}x{} block grid",
                block.x, block.y, block.z, size.x, size.y, size.z
            )));
        }
        self.tesselator.update_input_geometry(&blocks);
        Ok(())
    }

    /// `CpuTesselator::replace_input_geometry` with groups as their key and
    /// words. Applies none of them when the key of one does not fit the voxel
    /// coordinates, where the tesselator would wrap it.
    pub(crate) fn replace_input_geometry<'a>(
        &mut self,
        groups: impl Iterator<Item = (PointI, &'a [u64; VOXEL_GROUP_PAGES])> + Clone,
    ) -> Result<()> {
        self.check_configured()?;
        let keys = (i32::MIN >> VOXEL_GROUP_SHIFT)..=(i32::MAX >> VOXEL_GROUP_SHIFT);
        if let Some((k, (key, _))) = groups
            .clone()
            .enumerate()
            .find(|(_, (key, _))| ![key.x, key.y, key.z].iter().all(|c| keys.contains(c)))
        {
            return Err(Error::invalid_argument(format!(
                "groups[{k}] has key ({}, {}, {}), key coordinates must be between {} and {}",
                key.x,
                key.y,
                key.z,
                keys.start(),
                keys.end()
            )));
        }
        self.tesselator
            .replace_input_blocks(groups.flat_map(|(key, values)| group_blocks(&key, values)));
        Ok(())
    }

    /// Only the chunks in view of `camera_state` when there is one.
    pub(crate) fn get_output_geometry_delta(
        &mut self,
        camera_state: Option<&CameraState>,
    ) -> Result<Option<Vec<TriangleChunk>>> {
        self.check_configured()?;
        let context = CpuTesselatorContext {
            camera_frustum: camera_state.map(CameraState::frustum),
        };
        Ok(self.tesselator.get_output_geometry_delta(&context))
    }
}

/// `WgpuAccelerated`, which panics on a frame size the GPU cannot take, on
/// rendering before it is configured, on a too small frame buffer, on
/// unknown or removed instances and grids and on grids it can not draw.
pub(crate) struct CheckedRenderer {
    renderer: WgpuAccelerated,
    configuration: Option<WgpuAcceleratedConfiguration>,
}

impl CheckedRenderer {
    #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
    pub(crate) fn new() -> Result<Self> {
        Self::from_renderer(WgpuAccelerated::new())
    }

    #[cfg(feature = "js")]
    pub(crate) async fn new_async() -> Result<Self> {
        Self::from_renderer(WgpuAccelerated::new_async().await)
    }

    /// A renderer drawing into `target` with `present`.
    #[cfg(feature = "js")]
    pub(crate) async fn new_for_surface_async(
        target: wgpu::SurfaceTarget<'static>,
    ) -> Result<Self> {
        let renderer = WgpuAccelerated::new_for_surface_async(target)
            .await
            .map_err(|e| Error::failed(format!("cannot render into the surface: {e:#}")))?;
        Self::from_renderer(Some(renderer))
    }

    fn from_renderer(renderer: Option<WgpuAccelerated>) -> Result<Self> {
        let renderer =
            renderer.ok_or_else(|| Error::failed("no GPU adapter or device is available"))?;
        Ok(Self {
            renderer,
            configuration: None,
        })
    }

    pub(crate) fn configure(
        &mut self,
        width: u32,
        height: u32,
        background_color: [f32; 3],
        color_depth_range: f32,
        terrain_coloring: TerrainColoring,
    ) -> Result<()> {
        // The renderer asks for a device with the default limits
        let max = wgpu::Limits::default().max_texture_dimension_2d;
        if !(1..=max).contains(&width) || !(1..=max).contains(&height) {
            return Err(Error::invalid_argument(format!(
                "frame size must be between 1x1 and {max}x{max}, got {width}x{height}"
            )));
        }
        if !background_color
            .iter()
            .all(|component| (0.0..=1.0).contains(component))
        {
            return Err(Error::invalid_argument(format!(
                "background color components must be between 0 and 1, got {background_color:?}"
            )));
        }
        if !(color_depth_range.is_finite() && color_depth_range > 0.0) {
            return Err(Error::invalid_argument(format!(
                "color depth range must be positive and finite, got {color_depth_range}"
            )));
        }
        check_terrain_coloring(&terrain_coloring)?;
        let configuration = WgpuAcceleratedConfiguration {
            width,
            height,
            background_color,
            color_depth_range,
            terrain_coloring,
        };
        self.renderer.configure(configuration);
        self.configuration = Some(configuration);
        Ok(())
    }

    /// Checks that the chunks of `delta` fit into layer `layer`.
    pub(crate) fn check_geometry(&self, layer: u32, delta: &[TriangleChunk]) -> Result<()> {
        self.renderer
            .check_geometry_room(layer, delta)
            .map_err(|_| {
                let triangles: usize = delta.iter().map(|chunk| chunk.triangles.len()).sum();
                Error::invalid_argument(format!(
                    "the geometry delta has {triangles} triangles, too many for the largest \
                 buffer of the GPU next to the chunks there are"
                ))
            })
    }

    pub(crate) fn update_geometry(&mut self, delta: Vec<TriangleChunk>) -> Result<()> {
        self.check_geometry(0, &delta)?;
        self.renderer.update_geometry(delta);
        Ok(())
    }

    /// `layer` as a geometry layer number, which the renderer asserts on.
    #[cfg(feature = "js")]
    pub(crate) fn check_layer(layer: u64) -> Result<u32> {
        if layer < u64::from(MAX_GEOMETRY_LAYERS) {
            Ok(layer as u32)
        } else {
            Err(Error::invalid_argument(format!(
                "layer must be below {MAX_GEOMETRY_LAYERS}, got {layer}"
            )))
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_geometry_layer(
        &mut self,
        layer: u64,
        delta: Vec<TriangleChunk>,
    ) -> Result<()> {
        let layer = Self::check_layer(layer)?;
        self.check_geometry(layer, &delta)?;
        self.renderer.update_geometry_layer(layer, delta);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn clear_geometry_layer(&mut self, layer: u64) -> Result<()> {
        self.renderer
            .clear_geometry_layer(Self::check_layer(layer)?);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_geometry_layer_visible(&mut self, layer: u64, visible: bool) -> Result<()> {
        self.renderer
            .set_geometry_layer_visible(Self::check_layer(layer)?, visible);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_geometry_layer_color(
        &mut self,
        layer: u64,
        color: Option<[f32; 3]>,
    ) -> Result<()> {
        let layer = Self::check_layer(layer)?;
        if let Some(color) = color
            && !color.iter().all(|channel| (0.0..=1.0).contains(channel))
        {
            return Err(Error::invalid_argument(format!(
                "layer color components must be between 0 and 1, got {color:?}"
            )));
        }
        self.renderer.set_geometry_layer_color(layer, color);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_geometry_layer_opacity(&mut self, layer: u64, opacity: f32) -> Result<()> {
        let layer = Self::check_layer(layer)?;
        check_opacity(opacity).map_err(Error::invalid_argument)?;
        self.renderer.set_geometry_layer_opacity(layer, opacity);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_environment_visible(&mut self, visible: bool) {
        self.renderer.set_environment_visible(visible);
    }

    #[cfg(feature = "js")]
    pub(crate) fn environment_visible(&self) -> bool {
        self.renderer.environment_visible()
    }

    /// Checks that `instances` more instances of `mesh` fit, before anything
    /// is uploaded.
    pub(crate) fn check_upload(&self, mesh: &Mesh, instances: u64) -> Result<()> {
        // The renderer keeps vertex and instance offsets in u32
        let count = self.renderer.asset_instance_count();
        let fits = count
            .checked_add(instances)
            .is_some_and(|count| count <= u64::from(u32::MAX));
        if !fits {
            return Err(Error::invalid_argument(format!(
                "{instances} more instances do not fit next to the {count} there are"
            )));
        }
        self.check_mesh(mesh, None, instances)
    }

    /// Checks that `mesh`, in place of that of the asset of `replaced`, and
    /// `instances` more instances fit, on the GPU too.
    fn check_mesh(&self, mesh: &Mesh, replaced: Option<u64>, instances: u64) -> Result<()> {
        let triangles = mesh.triangles.len();
        if triangles > (u32::MAX / 3) as usize {
            return Err(Error::invalid_argument(format!(
                "mesh has {triangles} triangles, too many for one asset"
            )));
        }
        self.renderer
            .check_asset_room(replaced, 3 * triangles as u64, instances)
            .map_err(|full| match full {
                NoRoom::Vertices => Error::invalid_argument(format!(
                    "mesh has {triangles} triangles, too many for the largest buffer of the \
                     GPU next to the meshes there are"
                )),
                NoRoom::Instances => Error::invalid_argument(format!(
                    "{instances} more instances do not fit next to the {} there are",
                    self.renderer.asset_instance_count()
                )),
            })
    }

    pub(crate) fn upload_asset(&mut self, mesh: Mesh, instances: u64) -> Result<Vec<u64>> {
        self.check_upload(&mesh, instances)?;
        // Checked to fit in u32
        Ok(self.renderer.upload_asset(mesh, instances as usize))
    }

    fn check_instance(&self, instance_id: u64) -> Result<()> {
        if self.renderer.has_asset_instance(instance_id) {
            Ok(())
        } else {
            Err(Error::out_of_range(format!(
                "instance {instance_id} does not exist or was removed"
            )))
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_asset(&mut self, instance_id: u64) -> Result<()> {
        self.check_instance(instance_id)?;
        self.renderer.remove_asset(instance_id);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_asset(&mut self, instance_id: u64, mesh: Mesh) -> Result<()> {
        self.check_instance(instance_id)?;
        self.check_mesh(&mesh, Some(instance_id), 0)?;
        self.renderer.update_asset(instance_id, mesh);
        Ok(())
    }

    pub(crate) fn set_asset_transform(
        &mut self,
        instance_id: u64,
        transform: RealTwist,
    ) -> Result<()> {
        self.check_instance(instance_id)?;
        self.renderer.set_asset_transform(instance_id, transform);
        Ok(())
    }

    pub(crate) fn set_asset_visibility(&mut self, instance_id: u64, visible: bool) -> Result<()> {
        self.check_instance(instance_id)?;
        self.renderer.set_asset_visibility(instance_id, visible);
        Ok(())
    }

    pub(crate) fn set_asset_color(&mut self, instance_id: u64, color: [f32; 3]) -> Result<()> {
        self.check_instance(instance_id)?;
        if !color.iter().all(|channel| (0.0..=1.0).contains(channel)) {
            return Err(Error::invalid_argument(format!(
                "color channels must be between 0 and 1, got {color:?}"
            )));
        }
        self.renderer.set_asset_color(instance_id, color);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_asset_opacity(&mut self, instance_id: u64, opacity: f32) -> Result<()> {
        self.check_instance(instance_id)?;
        check_opacity(opacity).map_err(Error::invalid_argument)?;
        self.renderer.set_asset_opacity(instance_id, opacity);
        Ok(())
    }

    /// Checks that a texture can have this size and that `len` bytes are its
    /// pixels, which the renderer asserts on.
    #[cfg(feature = "js")]
    pub(crate) fn check_texture(&self, width: u32, height: u32, len: usize) -> Result<()> {
        textures::check_size(width, height, self.renderer.max_texture_side())
            .and_then(|()| textures::check_data(width, height, len))
            .map_err(Error::invalid_argument)
    }

    #[cfg(feature = "js")]
    pub(crate) fn upload_texture(&mut self, width: u32, height: u32, rgba: &[u8]) -> Result<usize> {
        self.check_texture(width, height, rgba.len())?;
        Ok(self.renderer.upload_texture(width, height, rgba))
    }

    /// `texture_id` as the renderer takes it, and the size of that texture.
    #[cfg(feature = "js")]
    fn check_texture_id(&self, texture_id: u64) -> Result<(usize, (u32, u32))> {
        usize::try_from(texture_id)
            .ok()
            .and_then(|id| Some((id, self.renderer.texture_size(id)?)))
            .ok_or_else(|| {
                Error::out_of_range(format!(
                    "texture {texture_id} does not exist or was removed"
                ))
            })
    }

    /// Checks that `len` bytes are new pixels for the texture `texture_id`.
    #[cfg(feature = "js")]
    pub(crate) fn check_texture_update(&self, texture_id: u64, len: usize) -> Result<usize> {
        let (texture, (width, height)) = self.check_texture_id(texture_id)?;
        textures::check_data(width, height, len).map_err(Error::invalid_argument)?;
        Ok(texture)
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_texture(&mut self, texture_id: u64, rgba: &[u8]) -> Result<()> {
        let texture = self.check_texture_update(texture_id, rgba.len())?;
        self.renderer.update_texture(texture, rgba);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_texture(&mut self, texture_id: u64) -> Result<()> {
        let (texture, _) = self.check_texture_id(texture_id)?;
        self.renderer.remove_texture(texture);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_asset_texture(
        &mut self,
        instance_id: u64,
        texture_id: Option<u64>,
    ) -> Result<()> {
        self.check_instance(instance_id)?;
        let texture = texture_id
            .map(|id| self.check_texture_id(id).map(|(texture, _)| texture))
            .transpose()?;
        self.renderer.set_asset_texture(instance_id, texture);
        Ok(())
    }

    pub(crate) fn create_grid(&mut self, description: GridDescription) -> Result<u64> {
        check_grid(&description)?;
        Ok(self.renderer.create_grid(description))
    }

    fn check_grid_id(&self, grid_id: u64) -> Result<()> {
        if self.renderer.has_grid(grid_id) {
            Ok(())
        } else {
            Err(Error::out_of_range(format!(
                "grid {grid_id} does not exist or was removed"
            )))
        }
    }

    pub(crate) fn update_grid(&mut self, grid_id: u64, description: GridDescription) -> Result<()> {
        self.check_grid_id(grid_id)?;
        check_grid(&description)?;
        self.renderer.update_grid(grid_id, description);
        Ok(())
    }

    pub(crate) fn remove_grid(&mut self, grid_id: u64) -> Result<()> {
        self.check_grid_id(grid_id)?;
        self.renderer.remove_grid(grid_id);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn create_line_strip(&mut self, description: LineDescription) -> Result<u64> {
        description.validate().map_err(Error::invalid_argument)?;
        Ok(self.renderer.create_line_strip(description))
    }

    #[cfg(feature = "js")]
    fn check_line_id(&self, line_id: u64) -> Result<()> {
        if self.renderer.has_line_strip(line_id) {
            Ok(())
        } else {
            Err(Error::out_of_range(format!(
                "line strip {line_id} does not exist or was removed"
            )))
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_line_strip(
        &mut self,
        line_id: u64,
        description: LineDescription,
    ) -> Result<()> {
        self.check_line_id(line_id)?;
        description.validate().map_err(Error::invalid_argument)?;
        self.renderer.update_line_strip(line_id, description);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_line_strip(&mut self, line_id: u64) -> Result<()> {
        self.check_line_id(line_id)?;
        self.renderer.remove_line_strip(line_id);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn create_markers(&mut self, description: MarkersDescription) -> Result<u64> {
        description.validate().map_err(Error::invalid_argument)?;
        Ok(self.renderer.create_markers(description))
    }

    #[cfg(feature = "js")]
    fn check_markers_id(&self, markers_id: u64) -> Result<()> {
        if self.renderer.has_markers(markers_id) {
            Ok(())
        } else {
            Err(Error::out_of_range(format!(
                "markers {markers_id} do not exist or were removed"
            )))
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_markers(
        &mut self,
        markers_id: u64,
        description: MarkersDescription,
    ) -> Result<()> {
        self.check_markers_id(markers_id)?;
        description.validate().map_err(Error::invalid_argument)?;
        self.renderer.update_markers(markers_id, description);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_markers(&mut self, markers_id: u64) -> Result<()> {
        self.check_markers_id(markers_id)?;
        self.renderer.remove_markers(markers_id);
        Ok(())
    }

    /// `description` with the texture `texture_id`, which has to exist, once it
    /// is found valid.
    #[cfg(feature = "js")]
    fn check_billboards(
        &self,
        mut description: BillboardsDescription,
        texture_id: Option<u64>,
    ) -> Result<BillboardsDescription> {
        description.texture = texture_id
            .map(|id| self.check_texture_id(id).map(|(texture, _)| texture))
            .transpose()?;
        description.validate().map_err(Error::invalid_argument)?;
        Ok(description)
    }

    #[cfg(feature = "js")]
    pub(crate) fn create_billboards(
        &mut self,
        description: BillboardsDescription,
        texture_id: Option<u64>,
    ) -> Result<u64> {
        let description = self.check_billboards(description, texture_id)?;
        Ok(self.renderer.create_billboards(description))
    }

    #[cfg(feature = "js")]
    fn check_billboards_id(&self, billboards_id: u64) -> Result<()> {
        if self.renderer.has_billboards(billboards_id) {
            Ok(())
        } else {
            Err(Error::out_of_range(format!(
                "billboards {billboards_id} do not exist or were removed"
            )))
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn update_billboards(
        &mut self,
        billboards_id: u64,
        description: BillboardsDescription,
        texture_id: Option<u64>,
    ) -> Result<()> {
        self.check_billboards_id(billboards_id)?;
        let description = self.check_billboards(description, texture_id)?;
        self.renderer.update_billboards(billboards_id, description);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_billboards(&mut self, billboards_id: u64) -> Result<()> {
        self.check_billboards_id(billboards_id)?;
        self.renderer.remove_billboards(billboards_id);
        Ok(())
    }

    pub(crate) fn set_frame_transform(&mut self, frame: &str, transform: RealTwist) -> Result<()> {
        check_frame(frame)?;
        self.renderer.set_frame_transform(frame, transform);
        Ok(())
    }

    pub(crate) fn remove_frame(&mut self, frame: &str) -> Result<()> {
        check_frame(frame)?;
        self.renderer.remove_frame(frame);
        Ok(())
    }

    /// Bytes of a frame at the configured size.
    pub(crate) fn frame_len(&self) -> Result<usize> {
        let WgpuAcceleratedConfiguration { width, height, .. } =
            self.configuration.ok_or_else(|| {
                Error::new(
                    ErrorKind::NotConfigured,
                    "configure the renderer before rendering",
                )
            })?;
        Ok(width as usize * height as usize * PIXEL_SIZE)
    }

    fn check_frame_buffer(&self, out: &[u8]) -> Result<()> {
        let frame_len = self.frame_len()?;
        if out.len() < frame_len {
            return Err(Error::invalid_argument(format!(
                "a frame needs {frame_len} bytes, the buffer has {}",
                out.len()
            )));
        }
        Ok(())
    }

    #[cfg(any(feature = "c", feature = "cpp", feature = "python"))]
    pub(crate) fn render(&mut self, camera_state: &CameraState, out: &mut [u8]) -> Result<()> {
        self.check_frame_buffer(out)?;
        self.renderer.render(camera_state, out);
        Ok(())
    }

    #[cfg(feature = "js")]
    pub(crate) async fn render_async(
        &mut self,
        camera_state: &CameraState,
        out: &mut [u8],
    ) -> Result<()> {
        if self.renderer.has_surface() {
            return Err(Error::failed(
                "the renderer draws into a canvas, use present instead",
            ));
        }
        self.check_frame_buffer(out)?;
        self.renderer.render_async(camera_state, out).await;
        Ok(())
    }

    /// `WgpuAccelerated::submitted_work_done`.
    #[cfg(feature = "js")]
    pub(crate) fn submitted_work_done(&self) -> impl Future<Output = ()> + use<> {
        self.renderer.submitted_work_done()
    }

    /// `WgpuAccelerated::present`: false when the frame was skipped.
    #[cfg(feature = "js")]
    pub(crate) fn present(&mut self, camera_state: &CameraState) -> Result<bool> {
        if !self.renderer.has_surface() {
            return Err(Error::failed(
                "the renderer has no canvas, use render instead",
            ));
        }
        self.frame_len()?;
        Ok(self.renderer.present(camera_state))
    }
}

#[cfg(all(test, any(feature = "c", feature = "cpp", feature = "python")))]
mod tests {
    use super::*;
    use crate::{geometry::RealTriangle, wgpu_utils::test_support::TestGpu};

    /// Instance counts whose buffers no GPU can make are refused, not tried.
    #[test]
    fn instances_that_no_buffer_holds_are_refused() {
        let _lock = TestGpu::new();
        let mut renderer = CheckedRenderer::new().expect("no GPU");
        let mesh = Mesh {
            triangles: vec![RealTriangle {
                v0: [0.0; 3],
                v1: [1.0, 0.0, 0.0],
                v2: [0.0, 1.0, 0.0],
            }],
            uvs: None,
        };
        let max = renderer.renderer.max_buffer_size();
        // A buffer holds at most max / 28 of the 28 byte transforms
        assert!(max / 28 < u64::from(u32::MAX), "nothing to try: {max}");
        for instances in [max / 28 + 1, u64::from(u32::MAX)] {
            let error = renderer
                .check_upload(&mesh, instances)
                .expect_err("accepted");
            assert_eq!(error.kind, ErrorKind::InvalidArgument, "{}", error.message);
        }
        assert_eq!(renderer.upload_asset(mesh, 1).expect("fits"), [0]);
    }

    /// Voxel geometry that does not fit into the largest buffer is an error,
    /// not the panic of the renderer.
    #[test]
    fn geometry_that_no_buffer_holds_is_refused() {
        let _lock = TestGpu::new();
        let mut renderer = CheckedRenderer::new().expect("no GPU");
        renderer.renderer = WgpuAccelerated::with_max_buffer_size(32 << 20);
        // Five of these chunks fit, six do not
        let delta = |chunks: i32| -> Vec<TriangleChunk> {
            (0..chunks)
                .map(|i| TriangleChunk {
                    index: crate::geometry::DiscretePoint {
                        x: i * 16,
                        y: 0,
                        z: 0,
                    },
                    triangles: vec![
                        RealTriangle {
                            v0: [0.0; 3],
                            v1: [1.0, 0.0, 0.0],
                            v2: [0.0, 1.0, 0.0],
                        };
                        80_000
                    ],
                })
                .collect()
        };
        let error = renderer.update_geometry(delta(6)).expect_err("accepted");
        assert_eq!(error.kind, ErrorKind::InvalidArgument, "{}", error.message);
        assert!(
            error.message.contains("480000 triangles"),
            "{}",
            error.message
        );
        renderer.update_geometry(delta(5)).expect("fits");
    }
}
