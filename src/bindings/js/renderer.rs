//! `renderer::WgpuAccelerated` (trait `Renderer`).

use std::{cell::Cell, rc::Rc};

use js_sys::{Array, Float32Array, Promise, Uint8Array, Uint8ClampedArray};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

use crate::{
    billboards::{BillboardsDescription, MAX_BILLBOARDS},
    bindings::checked::CheckedRenderer,
    camera::CameraState,
    grid::GridDescription,
    lines::{LineDescription, MAX_LINE_POINTS},
    markers::{MAX_MARKERS, MarkerShape, MarkersDescription},
    renderer::{DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, TerrainColoring},
};

use super::{
    Result, U32_MAX, What, boolean_property, describe, error, f32_property, flag_property, index,
    integer, integer_property, mesh::JsMesh, number, numbers, object, property, range_error,
    string, tesselator::JsGeometryDelta, twist, type_error, vector, vector_property,
};

fn terrain_coloring(value: &JsValue, what: What) -> Result<TerrainColoring> {
    let default = TerrainColoring::default();
    let number_or = |key: &str, default: f32| {
        if property(value, key, what)?.is_undefined() {
            Ok(default)
        } else {
            f32_property(value, key, what)
        }
    };
    Ok(TerrainColoring {
        height_coloring_enabled: flag_property(value, "height_coloring_enabled", what)?,
        relative_to_robot: flag_property(value, "relative_to_robot", what)?,
        robot_height: number_or("robot_height", default.robot_height)?,
        height_offset: number_or("height_offset", default.height_offset)?,
        height_knee: number_or("height_knee", default.height_knee)?,
        height_gain: number_or("height_gain", default.height_gain)?,
        height_bands: if property(value, "height_bands", what)?.is_undefined() {
            default.height_bands
        } else {
            integer_property(value, "height_bands", 0.0, U32_MAX, what)? as u32
        },
    })
}

/// A `GridDescription`, with the defaults for what is left out.
fn grid_description(value: &JsValue, what: What) -> Result<GridDescription> {
    let default = GridDescription::default();
    let vector_or = |key: &str, default: [f32; 3]| {
        if property(value, key, what)?.is_undefined() {
            Ok(default)
        } else {
            vector_property(value, key, what)
        }
    };
    let frame = property(value, "frame", what)?;
    let pose = property(value, "pose", what)?;
    Ok(GridDescription {
        size: vector_or("size", default.size)?,
        resolution: vector_or("resolution", default.resolution)?,
        color: vector_or("color", default.color)?,
        frame: if frame.is_undefined() || frame.is_null() {
            None
        } else {
            Some(string(&frame, &|| format!("{}.frame", what()))?)
        },
        pose: if pose.is_undefined() {
            default.pose
        } else {
            twist(&pose, &|| format!("{}.pose", what()))?
        },
    })
}

/// `RangeError` for a list of more than `max` entries.
fn check_entries(entries: usize, max: usize, what: What) -> Result<()> {
    if entries > max {
        return Err(range_error(format!(
            "{} has {entries} entries, at most {max} fit",
            what()
        )));
    }
    Ok(())
}

/// The `N` component vectors of `value`: a `Float32Array` of `N * n` numbers
/// (the fast path, copied in one go) or an array of `n` arrays of `N` numbers.
/// More than `max` vectors are refused before any is read.
fn vectors<const N: usize>(value: &JsValue, max: usize, what: What) -> Result<Vec<[f32; N]>> {
    if let Some(flat) = value.dyn_ref::<Float32Array>() {
        let len = flat.length() as usize;
        if !len.is_multiple_of(N) {
            return Err(range_error(format!(
                "{} holds {len} numbers, {N} per entry are needed",
                what()
            )));
        }
        check_entries(len / N, max, what)?;
        let mut vectors = vec![[0.0; N]; len / N];
        flat.copy_to(bytemuck::cast_slice_mut(&mut vectors));
        return Ok(vectors);
    }
    let Some(entries) = value.dyn_ref::<Array>() else {
        return Err(type_error(format!(
            "{} must be a Float32Array or an array of {N} numbers each (got {})",
            what(),
            describe(value)
        )));
    };
    check_entries(entries.length() as usize, max, what)?;
    entries
        .iter()
        .enumerate()
        .map(|(k, entry)| vector(&entry, &|| format!("{}[{k}]", what())))
        .collect()
}

/// The `opacity` of a description, 1 when it is left out.
fn opacity_property(value: &JsValue, what: What) -> Result<f32> {
    if property(value, "opacity", what)?.is_undefined() {
        Ok(1.0)
    } else {
        f32_property(value, "opacity", what)
    }
}

/// A `LineDescription`: every field but `opacity` is required. Whether the
/// values are valid is for `LineDescription::validate`.
fn line_description(value: &JsValue, what: What) -> Result<LineDescription> {
    let points = property(value, "points", what)?;
    let colors = property(value, "colors", what)?;
    Ok(LineDescription {
        points: vectors(&points, MAX_LINE_POINTS, &|| format!("{}.points", what()))?,
        // At most one color per point
        colors: vectors(&colors, MAX_LINE_POINTS, &|| format!("{}.colors", what()))?,
        width_px: f32_property(value, "width_px", what)?,
        depth_test: boolean_property(value, "depth_test", what)?,
        opacity: opacity_property(value, what)?,
    })
}

/// The numbers of `value`: a `Float32Array` or an array of numbers. More than
/// `max` are refused before any is read.
fn scalars(value: &JsValue, max: usize, what: What) -> Result<Vec<f32>> {
    if let Some(flat) = value.dyn_ref::<Float32Array>() {
        check_entries(flat.length() as usize, max, what)?;
        return Ok(flat.to_vec());
    }
    let Some(entries) = value.dyn_ref::<Array>() else {
        return Err(type_error(format!(
            "{} must be a Float32Array or an array of numbers (got {})",
            what(),
            describe(value)
        )));
    };
    check_entries(entries.length() as usize, max, what)?;
    entries
        .iter()
        .enumerate()
        .map(|(k, entry)| Ok(number(&entry, &|| format!("{}[{k}]", what()))? as f32))
        .collect()
}

fn marker_shape(value: &JsValue, what: What) -> Result<MarkerShape> {
    Ok(match string(value, what)?.as_str() {
        "sphere" => MarkerShape::Sphere,
        "cube" => MarkerShape::Cube,
        "cone" => MarkerShape::Cone,
        "arrow" => MarkerShape::Arrow,
        other => {
            return Err(range_error(format!(
                "{} must be \"sphere\", \"cube\", \"cone\" or \"arrow\", got {other:?}",
                what()
            )));
        }
    })
}

/// A `MarkersDescription`: every field but `orientations` and `opacity` is
/// required. Whether the values are valid is for `MarkersDescription::validate`.
fn markers_description(value: &JsValue, what: What) -> Result<MarkersDescription> {
    let shape = property(value, "shape", what)?;
    let positions = property(value, "positions", what)?;
    let scales = property(value, "scales", what)?;
    let colors = property(value, "colors", what)?;
    let orientations = property(value, "orientations", what)?;
    Ok(MarkersDescription {
        shape: marker_shape(&shape, &|| format!("{}.shape", what()))?,
        positions: vectors(&positions, MAX_MARKERS, &|| format!("{}.positions", what()))?,
        // At most one value per marker
        scales: scalars(&scales, MAX_MARKERS, &|| format!("{}.scales", what()))?,
        colors: vectors(&colors, MAX_MARKERS, &|| format!("{}.colors", what()))?,
        orientations: if orientations.is_undefined() || orientations.is_null() {
            None
        } else {
            Some(vectors(&orientations, MAX_MARKERS, &|| {
                format!("{}.orientations", what())
            })?)
        },
        opacity: opacity_property(value, what)?,
    })
}

/// A `BillboardsDescription` and the id of its texture, which the renderer
/// has yet to look up: `texture`, `uv_rects` and `opacity` may be left out.
/// Whether the values are valid is for `BillboardsDescription::validate`.
fn billboards_description(
    value: &JsValue,
    what: What,
) -> Result<(BillboardsDescription, Option<u64>)> {
    let texture = property(value, "texture", what)?;
    let positions = property(value, "positions", what)?;
    let sizes = property(value, "sizes", what)?;
    let uv_rects = property(value, "uv_rects", what)?;
    let colors = property(value, "colors", what)?;
    let texture = if texture.is_undefined() || texture.is_null() {
        None
    } else {
        Some(index(&texture, &|| format!("{}.texture", what()))?)
    };
    let description = BillboardsDescription {
        texture: None,
        positions: vectors(&positions, MAX_BILLBOARDS, &|| {
            format!("{}.positions", what())
        })?,
        // At most one value per billboard
        sizes: vectors(&sizes, MAX_BILLBOARDS, &|| format!("{}.sizes", what()))?,
        size_in_pixels: boolean_property(value, "size_in_pixels", what)?,
        uv_rects: if uv_rects.is_undefined() || uv_rects.is_null() {
            Vec::new()
        } else {
            vectors(&uv_rects, MAX_BILLBOARDS, &|| {
                format!("{}.uv_rects", what())
            })?
        },
        colors: vectors(&colors, MAX_BILLBOARDS, &|| format!("{}.colors", what()))?,
        opacity: opacity_property(value, what)?,
        depth_test: boolean_property(value, "depth_test", what)?,
    };
    Ok((description, texture))
}

/// `renderer::WgpuAcceleratedConfiguration`: the frame size in pixels, the
/// opaque sRGB background color (components between 0 and 1), the distance
/// along the camera's forward axis over which the voxel colormap runs once
/// and the terrain's coloring.
#[wasm_bindgen(js_name = WgpuRendererConfiguration)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JsWgpuRendererConfiguration {
    pub width: u32,
    pub height: u32,
    background_color: [f32; 3],
    pub color_depth_range: f32,
    terrain_coloring: TerrainColoring,
}

#[wasm_bindgen(js_class = WgpuRendererConfiguration)]
impl JsWgpuRendererConfiguration {
    /// Without them the background is black, the depth range 50 and the
    /// terrain colored by depth.
    #[wasm_bindgen(constructor)]
    pub fn new(
        width: u32,
        height: u32,
        #[wasm_bindgen(unchecked_optional_param_type = "Vec3")] background_color: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] color_depth_range: Option<
            JsValue,
        >,
        #[wasm_bindgen(unchecked_optional_param_type = "TerrainColoring")] terrain_coloring: Option<
            JsValue,
        >,
    ) -> Result<JsWgpuRendererConfiguration> {
        Ok(Self {
            width,
            height,
            background_color: match background_color {
                Some(color) => vector(&color, &|| "background_color".to_owned())?,
                None => DEFAULT_BACKGROUND_COLOR,
            },
            color_depth_range: match color_depth_range {
                Some(range) => number(&range, &|| "color_depth_range".to_owned())? as f32,
                None => DEFAULT_COLOR_DEPTH_RANGE,
            },
            terrain_coloring: match terrain_coloring {
                Some(coloring) => {
                    self::terrain_coloring(&coloring, &|| "terrain_coloring".to_owned())?
                }
                None => TerrainColoring::default(),
            },
        })
    }

    #[wasm_bindgen(getter, unchecked_return_type = "Vec3")]
    pub fn background_color(&self) -> Array {
        numbers(&self.background_color)
    }

    #[wasm_bindgen(setter)]
    pub fn set_background_color(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Vec3")] background_color: JsValue,
    ) -> Result<()> {
        self.background_color = vector(&background_color, &|| "background_color".to_owned())?;
        Ok(())
    }

    #[wasm_bindgen(getter, unchecked_return_type = "Required<TerrainColoring>")]
    pub fn terrain_coloring(&self) -> JsValue {
        let coloring = &self.terrain_coloring;
        object(&[
            (
                "height_coloring_enabled",
                coloring.height_coloring_enabled.into(),
            ),
            ("relative_to_robot", coloring.relative_to_robot.into()),
            ("robot_height", coloring.robot_height.into()),
            ("height_offset", coloring.height_offset.into()),
            ("height_knee", coloring.height_knee.into()),
            ("height_gain", coloring.height_gain.into()),
            ("height_bands", coloring.height_bands.into()),
        ])
        .into()
    }

    #[wasm_bindgen(setter)]
    pub fn set_terrain_coloring(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "TerrainColoring")] coloring: JsValue,
    ) -> Result<()> {
        self.terrain_coloring = terrain_coloring(&coloring, &|| "terrain_coloring".to_owned())?;
        Ok(())
    }
}

struct Rendering {
    renderer: CheckedRenderer,
    // Rendered into, then copied to the caller's array
    frame: Vec<u8>,
}

/// `out` of `render` as bytes: a `Uint8Array`, or a view on the memory of a
/// `Uint8ClampedArray`.
fn bytes_of(out: &JsValue, frame_len: usize) -> Result<Uint8Array> {
    let (bytes, len) = if let Some(bytes) = out.dyn_ref::<Uint8Array>() {
        (Some(bytes), bytes.length())
    } else if let Some(clamped) = out.dyn_ref::<Uint8ClampedArray>() {
        (None, clamped.length())
    } else {
        return Err(type_error(
            "`out` must be a Uint8Array or a Uint8ClampedArray",
        ));
    };
    // Also before a view is made: a detached array has no memory to view
    if (len as usize) < frame_len {
        return Err(range_error(format!(
            "a frame needs {frame_len} bytes, `out` has {len}"
        )));
    }
    Ok(match bytes {
        Some(bytes) => bytes.clone(),
        None => {
            let clamped = out.unchecked_ref::<Uint8ClampedArray>();
            Uint8Array::new_with_byte_offset_and_length(
                &clamped.buffer(),
                clamped.byte_offset(),
                len,
            )
        }
    })
}

/// A copy of `rgba`, a `Uint8Array` or a `Uint8ClampedArray` (the data of an
/// `ImageData`). `check` takes its length before anything is copied.
fn pixels(rgba: &JsValue, check: impl FnOnce(usize) -> Result<()>) -> Result<Vec<u8>> {
    if let Some(bytes) = rgba.dyn_ref::<Uint8Array>() {
        check(bytes.length() as usize)?;
        Ok(bytes.to_vec())
    } else if let Some(clamped) = rgba.dyn_ref::<Uint8ClampedArray>() {
        check(clamped.length() as usize)?;
        Ok(clamped.to_vec())
    } else {
        Err(type_error(format!(
            "rgba must be a Uint8Array or a Uint8ClampedArray (got {})",
            describe(rgba)
        )))
    }
}

impl Rendering {
    /// Renders into `out`, which is checked to be large enough.
    async fn render(
        &mut self,
        camera_state: &CameraState,
        out: &Uint8Array,
        rgba: bool,
    ) -> Result<()> {
        let frame_len = self.renderer.frame_len()?;
        self.frame.resize(frame_len, 0);
        self.renderer
            .render_async(camera_state, &mut self.frame)
            .await?;
        if rgba {
            let (pixels, _) = self.frame.as_chunks_mut::<4>();
            for pixel in pixels {
                pixel.swap(0, 2);
            }
        }
        // JS ran meanwhile, it may have detached (e.g. transferred) the array
        if (out.length() as usize) < frame_len {
            return Err(error("`out` was detached or shrunk while rendering"));
        }
        out.subarray(0, frame_len as u32).copy_from(&self.frame);
        Ok(())
    }
}

/// `canvas` as the surface a renderer draws into.
#[cfg(target_arch = "wasm32")]
fn canvas_target(canvas: JsValue) -> Result<wgpu::SurfaceTarget<'static>> {
    // HTMLCanvasElement does not exist in workers, where OffscreenCanvas is
    // the usual one
    if canvas.is_instance_of::<web_sys::OffscreenCanvas>() {
        Ok(wgpu::SurfaceTarget::OffscreenCanvas(
            canvas.unchecked_into(),
        ))
    } else if canvas.is_instance_of::<web_sys::HtmlCanvasElement>() {
        Ok(wgpu::SurfaceTarget::Canvas(canvas.unchecked_into()))
    } else {
        Err(type_error(format!(
            "canvas must be an OffscreenCanvas or an HTMLCanvasElement (got {})",
            super::describe(&canvas)
        )))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn canvas_target(_canvas: JsValue) -> Result<wgpu::SurfaceTarget<'static>> {
    Err(error("canvases exist only in a browser build (wasm32)"))
}

/// Renders voxel geometry and mesh instances on WebGPU
/// (`renderer::WgpuAccelerated`). Created with the async `create`, which
/// renders frames into arrays (`render`), or `create_for_canvas`, which draws
/// them on a canvas (`present`). Configure it before rendering.
///
/// `render` returns a Promise. Until it settles the renderer is busy: every
/// other call throws, or rejects for `render`.
#[wasm_bindgen(js_name = WgpuRenderer)]
pub struct JsWgpuRenderer(Rc<Cell<Option<Rendering>>>);

impl JsWgpuRenderer {
    /// The renderer, taken out until it is put back. `render` keeps it until
    /// its Promise settles, so that calls made meanwhile find none.
    fn take(&self) -> Result<Rendering> {
        self.0.take().ok_or_else(|| {
            error("WgpuRenderer.render is still running, await it before using the renderer")
        })
    }

    fn with<T>(&self, f: impl FnOnce(&mut CheckedRenderer) -> Result<T>) -> Result<T> {
        let mut rendering = self.take()?;
        let result = f(&mut rendering.renderer);
        self.0.set(Some(rendering));
        result
    }

    /// Checks the arguments and takes the renderer before it returns, renders
    /// in the Promise. Errors are rejections either way.
    fn render_frame(&self, camera_state: &JsValue, out: &JsValue, rgba: bool) -> Promise {
        let start = || -> Result<_> {
            let camera_state = super::camera_state(camera_state, &|| "camera_state".to_owned())?;
            let out = self.with(|renderer| bytes_of(out, renderer.frame_len()?))?;
            Ok((camera_state, out, self.take()?))
        };
        let (camera_state, out, mut rendering) = match start() {
            Ok(started) => started,
            Err(error) => return Promise::reject(&error),
        };
        let slot = self.0.clone();
        future_to_promise(async move {
            let result = rendering.render(&camera_state, &out, rgba).await;
            slot.set(Some(rendering));
            result.map(|()| JsValue::UNDEFINED)
        })
    }
}

#[wasm_bindgen(js_class = WgpuRenderer)]
impl JsWgpuRenderer {
    /// `WgpuAccelerated::new_async`: a renderer on a device of the default
    /// WebGPU adapter. Rejects when there is no adapter or no device.
    pub async fn create() -> Result<JsWgpuRenderer> {
        let renderer = CheckedRenderer::new_async().await?;
        Ok(Self(Rc::new(Cell::new(Some(Rendering {
            renderer,
            frame: Vec::new(),
        })))))
    }

    /// `WgpuAccelerated::new_for_surface_async`: a renderer drawing into
    /// `canvas` (an `OffscreenCanvas`, e.g. in a worker, or an
    /// `HTMLCanvasElement`) on a device of a WebGPU adapter that can. Its
    /// frames go to the canvas with `present`; `render` and `render_rgba`
    /// reject. `configure` sets the canvas size too. The canvas is
    /// configured `rgba8unorm`, not the browser's preferred format (Firefox
    /// swaps red and blue of a `bgra8unorm` one). Rejects with a
    /// `TypeError` for anything else than a canvas, with an `Error` when there
    /// is no such adapter or device.
    pub async fn create_for_canvas(
        #[wasm_bindgen(unchecked_param_type = "OffscreenCanvas | HTMLCanvasElement")]
        canvas: JsValue,
    ) -> Result<JsWgpuRenderer> {
        let renderer = CheckedRenderer::new_for_surface_async(canvas_target(canvas)?).await?;
        Ok(Self(Rc::new(Cell::new(Some(Rendering {
            renderer,
            frame: Vec::new(),
        })))))
    }

    /// `Renderer::configure`: sets the frame size, the background color, the
    /// colormap depth range and the terrain's coloring (black, 50 and by
    /// depth when left out). At an unchanged frame size only the settings
    /// change, from the next frame on. `RangeError` unless both sides are
    /// between 1 and 8192, the color components between 0 and 1, the depth
    /// range, `height_knee` and `height_gain` positive and `height_offset` and
    /// `robot_height` finite.
    pub fn configure(
        &self,
        #[wasm_bindgen(
            unchecked_param_type = "{ width: number; height: number; background_color?: Vec3; color_depth_range?: number; terrain_coloring?: TerrainColoring }"
        )]
        configuration: JsValue,
    ) -> Result<()> {
        let what = || "configuration".to_owned();
        let width = integer_property(&configuration, "width", 0.0, U32_MAX, &what)? as u32;
        let height = integer_property(&configuration, "height", 0.0, U32_MAX, &what)? as u32;
        let background_color =
            if property(&configuration, "background_color", &what)?.is_undefined() {
                DEFAULT_BACKGROUND_COLOR
            } else {
                vector_property(&configuration, "background_color", &what)?
            };
        let color_depth_range =
            if property(&configuration, "color_depth_range", &what)?.is_undefined() {
                DEFAULT_COLOR_DEPTH_RANGE
            } else {
                f32_property(&configuration, "color_depth_range", &what)?
            };
        let coloring = property(&configuration, "terrain_coloring", &what)?;
        let terrain_coloring = if coloring.is_undefined() {
            TerrainColoring::default()
        } else {
            terrain_coloring(&coloring, &|| "configuration.terrain_coloring".to_owned())?
        };
        self.with(|renderer| {
            Ok(renderer.configure(
                width,
                height,
                background_color,
                color_depth_range,
                terrain_coloring,
            )?)
        })
    }

    /// `Renderer::update_geometry`: replaces the triangles of every chunk in
    /// `delta`, which can not be used afterwards. `RangeError`, with nothing
    /// changed and the delta not taken, when the chunks would not fit into the
    /// largest buffer of the GPU.
    pub fn update_geometry(&self, delta: &mut JsGeometryDelta) -> Result<()> {
        self.with(|renderer| {
            renderer.check_geometry(0, delta.chunks()?)?;
            renderer.update_geometry(delta.take()?)?;
            Ok(())
        })
    }

    /// `Renderer::update_geometry_layer`: like `update_geometry` for geometry
    /// layer `layer`, which keeps chunks of its own. Layers are numbered 0 to
    /// 63, `RangeError` beyond and, as `update_geometry`, when the chunks do
    /// not fit (the delta is not taken then).
    pub fn update_geometry_layer(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: JsValue,
        delta: &mut JsGeometryDelta,
    ) -> Result<()> {
        let layer = index(&layer, &|| "layer".to_owned())?;
        let checked_layer = CheckedRenderer::check_layer(layer)?;
        self.with(|renderer| {
            renderer.check_geometry(checked_layer, delta.chunks()?)?;
            renderer.update_geometry_layer(layer, delta.take()?)?;
            Ok(())
        })
    }

    /// `Renderer::clear_geometry_layer`: drops every chunk of layer `layer`.
    /// Its visibility, color and opacity stay. `RangeError` unless it is 0 to
    /// 63.
    pub fn clear_geometry_layer(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: JsValue,
    ) -> Result<()> {
        let layer = index(&layer, &|| "layer".to_owned())?;
        self.with(|renderer| Ok(renderer.clear_geometry_layer(layer)?))
    }

    /// `Renderer::set_geometry_layer_visible`: shows or hides layer `layer`
    /// (shown by default). Its chunks are kept and updated while it is hidden.
    /// `RangeError` unless it is 0 to 63.
    pub fn set_geometry_layer_visible(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: JsValue,
        visible: bool,
    ) -> Result<()> {
        let layer = index(&layer, &|| "layer".to_owned())?;
        self.with(|renderer| Ok(renderer.set_geometry_layer_visible(layer, visible)?))
    }

    /// `Renderer::set_geometry_layer_color`: draws layer `layer` in one flat
    /// sRGB color, still lit, instead of by the colormap; `null` goes back to
    /// the colormap. `RangeError` unless the layer is 0 to 63 and the color
    /// components are between 0 and 1.
    pub fn set_geometry_layer_color(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "[number, number, number] | null")] color: JsValue,
    ) -> Result<()> {
        let layer = index(&layer, &|| "layer".to_owned())?;
        let color = if color.is_null() {
            None
        } else {
            Some(vector(&color, &|| "color".to_owned())?)
        };
        self.with(|renderer| Ok(renderer.set_geometry_layer_color(layer, color)?))
    }

    /// `Renderer::set_geometry_layer_opacity`: how much layer `layer` covers
    /// what is behind it, from 0 (not drawn) to 1 (opaque, the default). Below
    /// 1 it is drawn blended, after everything opaque. `RangeError` unless the
    /// layer is 0 to 63 and the opacity between 0 and 1.
    pub fn set_geometry_layer_opacity(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] layer: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] opacity: JsValue,
    ) -> Result<()> {
        let layer = index(&layer, &|| "layer".to_owned())?;
        let opacity = number(&opacity, &|| "opacity".to_owned())? as f32;
        self.with(|renderer| Ok(renderer.set_geometry_layer_opacity(layer, opacity)?))
    }

    /// `WgpuAccelerated::set_environment_visible`: hides or shows the voxel
    /// geometry, which is kept and updated while hidden.
    pub fn set_environment_visible(&self, visible: bool) -> Result<()> {
        self.with(|renderer| {
            renderer.set_environment_visible(visible);
            Ok(())
        })
    }

    /// Whether the voxel geometry is drawn.
    pub fn environment_visible(&self) -> Result<bool> {
        self.with(|renderer| Ok(renderer.environment_visible()))
    }

    /// `Renderer::upload_asset`: uploads a copy of `mesh` with `instances`
    /// instances and returns their ids. Instances start visible, with the
    /// identity transform. Ids count up from 0 over all uploads and are never
    /// reused. `RangeError` for more triangles or instances than fit into the
    /// largest buffer of the GPU.
    #[wasm_bindgen(unchecked_return_type = "number[]")]
    pub fn upload_asset(
        &self,
        mesh: &JsMesh,
        #[wasm_bindgen(unchecked_param_type = "number")] instances: JsValue,
    ) -> Result<Array> {
        let instances = index(&instances, &|| "instances".to_owned())?;
        let ids = self.with(|renderer| Ok(renderer.upload_asset(mesh.0.clone(), instances)?))?;
        Ok(ids
            .into_iter()
            .map(|id| JsValue::from_f64(id as f64))
            .collect())
    }

    /// `Renderer::remove_asset`: removes the asset `instance_id` belongs to,
    /// with all its instances. `RangeError` for an id that was never returned
    /// by `upload_asset` or whose asset was removed.
    pub fn remove_asset(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_asset(instance_id)?))
    }

    /// `Renderer::update_asset`: replaces the geometry of the asset
    /// `instance_id` belongs to with a copy of `mesh`. Instance ids,
    /// transforms, colors, opacity, visibility and textures stay. `RangeError`
    /// for an id that was never returned by `upload_asset` or whose asset was
    /// removed, and for a mesh that does not fit into the largest buffer of the
    /// GPU.
    pub fn update_asset(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        mesh: &JsMesh,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        self.with(|renderer| Ok(renderer.update_asset(instance_id, mesh.0.clone())?))
    }

    /// `Renderer::set_asset_transform`. `RangeError` for an id that was never
    /// returned by `upload_asset` or whose asset was removed.
    pub fn set_asset_transform(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "TwistLike")] transform: JsValue,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        let transform = twist(&transform, &|| "transform".to_owned())?;
        self.with(|renderer| Ok(renderer.set_asset_transform(instance_id, transform)?))
    }

    /// `Renderer::set_asset_visibility`. `RangeError` for an id that was never
    /// returned by `upload_asset` or whose asset was removed.
    pub fn set_asset_visibility(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        visible: bool,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        self.with(|renderer| Ok(renderer.set_asset_visibility(instance_id, visible)?))
    }

    /// `Renderer::set_asset_color`: the color of an instance, multiplied with
    /// its texture. It is linear RGB with components in 0..1, unlike the colors
    /// of layers, line strips, markers and billboards, which are sRGB.
    /// `RangeError` for a component outside that range and for an id that was
    /// never returned by `upload_asset` or whose asset was removed.
    pub fn set_asset_color(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "[number, number, number]")] color: JsValue,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        let color = vector(&color, &|| "color".to_owned())?;
        self.with(|renderer| Ok(renderer.set_asset_color(instance_id, color)?))
    }

    /// `Renderer::set_asset_opacity`: how much an instance covers what is
    /// behind it, from 0 (not drawn) to 1 (opaque, as instances start). Below
    /// 1 it is drawn blended, after everything opaque, the farthest from the
    /// camera first. `RangeError` for an opacity outside 0..1 and for an id
    /// that was never returned by `upload_asset` or whose asset was removed.
    pub fn set_asset_opacity(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] opacity: JsValue,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        let opacity = number(&opacity, &|| "opacity".to_owned())? as f32;
        self.with(|renderer| Ok(renderer.set_asset_opacity(instance_id, opacity)?))
    }

    /// `Renderer::upload_texture`: uploads a texture of `width` by `height`
    /// pixels of 8 bit sRGB RGBA, rows from the top, and returns its id. `rgba`
    /// is a `Uint8Array` or a `Uint8ClampedArray` (the data of an `ImageData`)
    /// of `width * height * 4` bytes. Ids count up from 1 and are not reused.
    /// `RangeError` (and nothing is uploaded) for a side that is 0 or longer
    /// than the device takes (8192) and for another number of bytes.
    pub fn upload_texture(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] width: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] height: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] rgba: JsValue,
    ) -> Result<f64> {
        let width = integer(&width, 0.0, U32_MAX, &|| "width".to_owned())? as u32;
        let height = integer(&height, 0.0, U32_MAX, &|| "height".to_owned())? as u32;
        let id = self.with(|renderer| {
            let rgba = pixels(&rgba, |len| Ok(renderer.check_texture(width, height, len)?))?;
            Ok(renderer.upload_texture(width, height, &rgba)?)
        })?;
        Ok(id as f64)
    }

    /// `Renderer::set_asset_texture`: puts a texture on an instance, `null`
    /// takes it off. The color of the instance multiplies the texture, whose
    /// alpha is ignored. `RangeError` for an instance or a texture that does
    /// not exist or was removed.
    pub fn set_asset_texture(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] instance_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | null")] texture_id: JsValue,
    ) -> Result<()> {
        let instance_id = index(&instance_id, &|| "instance_id".to_owned())?;
        let texture_id = if texture_id.is_null() {
            None
        } else {
            Some(index(&texture_id, &|| "texture_id".to_owned())?)
        };
        self.with(|renderer| Ok(renderer.set_asset_texture(instance_id, texture_id)?))
    }

    /// `Renderer::update_texture`: replaces the pixels of a texture, `rgba` as
    /// for `upload_texture` and as large. `RangeError` for another number of
    /// bytes and for a texture that does not exist or was removed.
    pub fn update_texture(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] texture_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] rgba: JsValue,
    ) -> Result<()> {
        let texture_id = index(&texture_id, &|| "texture_id".to_owned())?;
        self.with(|renderer| {
            let rgba = pixels(&rgba, |len| {
                renderer.check_texture_update(texture_id, len)?;
                Ok(())
            })?;
            Ok(renderer.update_texture(texture_id, &rgba)?)
        })
    }

    /// `Renderer::remove_texture`: removes a texture, the instances and
    /// billboards that have it are left without one. `RangeError` for a texture
    /// that does not exist or was removed.
    pub fn remove_texture(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] texture_id: JsValue,
    ) -> Result<()> {
        let texture_id = index(&texture_id, &|| "texture_id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_texture(texture_id)?))
    }

    /// `Renderer::create_grid`: adds a grid and returns its id. Ids count up
    /// from 0 and are not reused. `RangeError` for a negative or non finite
    /// size, a resolution that is not positive, color components outside
    /// 0..1, an empty frame name or more than 2**20 lines.
    pub fn create_grid(
        &self,
        #[wasm_bindgen(unchecked_param_type = "GridDescription")] description: JsValue,
    ) -> Result<f64> {
        let description = grid_description(&description, &|| "description".to_owned())?;
        let id = self.with(|renderer| Ok(renderer.create_grid(description)?))?;
        Ok(id as f64)
    }

    /// `Renderer::update_grid`: replaces the description of a grid, checked
    /// as by `create_grid`. `RangeError` for an id that is not a grid (any
    /// more) too.
    pub fn update_grid(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] grid_id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "GridDescription")] description: JsValue,
    ) -> Result<()> {
        let grid_id = index(&grid_id, &|| "grid_id".to_owned())?;
        let description = grid_description(&description, &|| "description".to_owned())?;
        self.with(|renderer| Ok(renderer.update_grid(grid_id, description)?))
    }

    /// `Renderer::remove_grid`. `RangeError` for an id that is not a grid
    /// (any more).
    pub fn remove_grid(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] grid_id: JsValue,
    ) -> Result<()> {
        let grid_id = index(&grid_id, &|| "grid_id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_grid(grid_id)?))
    }

    /// `Renderer::create_line_strip`: adds a polyline of `points` (a flat
    /// `Float32Array` of `3 * n` coordinates, which is the fast path, or `n`
    /// arrays of 3 numbers, in the world, Y up) with `colors` (sRGB between 0
    /// and 1: one color for the whole strip or one per point, in either
    /// form), `width_px` wide on the screen (1 to 32) and hidden by what is
    /// in front of it when `depth_test` is true. `opacity`, 1 when left out, is
    /// between 0 (not drawn) and 1 (opaque). Returns its id; ids count up
    /// from 0 and are not reused. Fewer than 2 points draw nothing.
    /// `RangeError` (and nothing is changed) for a coordinate that is not
    /// finite, a number of colors that is neither 1 nor the number of points,
    /// a color component or opacity outside 0..1, a width outside 1..32 or more than
    /// 2**20 points; `TypeError` for fields of the wrong type or missing.
    pub fn create_line_strip(
        &self,
        #[wasm_bindgen(unchecked_param_type = "LineDescription")] description: JsValue,
    ) -> Result<f64> {
        let description = line_description(&description, &|| "description".to_owned())?;
        let id = self.with(|renderer| Ok(renderer.create_line_strip(description)?))?;
        Ok(id as f64)
    }

    /// `Renderer::update_line_strip`: replaces the description of a strip,
    /// checked as by `create_line_strip`. `RangeError` for an id that is not
    /// a strip (any more) too.
    pub fn update_line_strip(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "LineDescription")] description: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        let description = line_description(&description, &|| "description".to_owned())?;
        self.with(|renderer| Ok(renderer.update_line_strip(id, description)?))
    }

    /// `Renderer::remove_line_strip`. `RangeError` for an id that is not a
    /// strip (any more).
    pub fn remove_line_strip(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_line_strip(id)?))
    }

    /// `Renderer::create_markers`: adds a set of markers, one `shape`
    /// (`"sphere"`, `"cube"`, `"cone"` or `"arrow"`, the last two pointing
    /// along +X) at each of the `positions` (a flat `Float32Array` of `3 * n`
    /// coordinates, in the world, Y up). `scales` is the edge, diameter or
    /// arrow length in meters and `colors` are sRGB between 0 and 1, both one
    /// for all markers or one per marker; `orientations`, which may be left
    /// out, a quaternion x, y, z, w per marker, and `opacity`, 1 when left out,
    /// is between 0 (not drawn) and 1 (opaque). Returns its id; ids count up
    /// from 0, apart from the ids of assets and other things, and are not
    /// reused. `RangeError` (and nothing is changed) for an unknown shape, a
    /// length that does not fit, a value that is not finite or out of range or
    /// more than 2**20 markers; `TypeError` for fields of the wrong type or
    /// missing.
    pub fn create_markers(
        &self,
        #[wasm_bindgen(unchecked_param_type = "MarkersDescription")] description: JsValue,
    ) -> Result<f64> {
        let description = markers_description(&description, &|| "description".to_owned())?;
        let id = self.with(|renderer| Ok(renderer.create_markers(description)?))?;
        Ok(id as f64)
    }

    /// `Renderer::update_markers`: replaces the description of a set, with any
    /// number of markers, checked as by `create_markers`. `RangeError` for an
    /// id that is not a set of markers (any more) too.
    pub fn update_markers(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "MarkersDescription")] description: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        let description = markers_description(&description, &|| "description".to_owned())?;
        self.with(|renderer| Ok(renderer.update_markers(id, description)?))
    }

    /// `Renderer::remove_markers`. `RangeError` for an id that is not a set of
    /// markers (any more).
    pub fn remove_markers(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_markers(id)?))
    }

    /// `Renderer::create_billboards`: adds a set of billboards, textured
    /// rectangles facing the camera, one at each of the `positions` (a flat
    /// `Float32Array` of `3 * n` coordinates, in the world, Y up). `sizes` are
    /// width and height, in pixels when `size_in_pixels` is true and else in
    /// meters. `texture`, which may be left out, is an id of `upload_texture`,
    /// and `uv_rects`, which may be left out too, the regions of it they show
    /// (u0 v0 u1 v1). `colors` are sRGB between 0 and 1 and multiply the
    /// texture; `sizes`, `uv_rects` and `colors` are one for all billboards or
    /// one per billboard. `opacity`, 1 when left out, is between 0 and 1, and
    /// without `depth_test` they are drawn over everything. Returns its id;
    /// ids count up from 0, apart from all other ids, and are not reused.
    /// `RangeError` (and nothing is changed) for a length that does not fit, a
    /// value that is not finite or out of range, more than 2**16 billboards
    /// and a texture that does not exist or was removed; `TypeError` for
    /// fields of the wrong type or missing.
    pub fn create_billboards(
        &self,
        #[wasm_bindgen(unchecked_param_type = "BillboardsDescription")] description: JsValue,
    ) -> Result<f64> {
        let (description, texture) =
            billboards_description(&description, &|| "description".to_owned())?;
        let id = self.with(|renderer| Ok(renderer.create_billboards(description, texture)?))?;
        Ok(id as f64)
    }

    /// `Renderer::update_billboards`: replaces the description of a set, with
    /// any number of billboards, checked as by `create_billboards`.
    /// `RangeError` for an id that is not a set of billboards (any more) too.
    pub fn update_billboards(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
        #[wasm_bindgen(unchecked_param_type = "BillboardsDescription")] description: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        let (description, texture) =
            billboards_description(&description, &|| "description".to_owned())?;
        self.with(|renderer| Ok(renderer.update_billboards(id, description, texture)?))
    }

    /// `Renderer::remove_billboards`. `RangeError` for an id that is not a set
    /// of billboards (any more).
    pub fn remove_billboards(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] id: JsValue,
    ) -> Result<()> {
        let id = index(&id, &|| "id".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_billboards(id)?))
    }

    /// `Renderer::set_frame_transform`: sets the world pose of the frame
    /// named `frame` (e.g. a robot link), which the grids placed relative to
    /// it follow. `RangeError` for an empty name.
    pub fn set_frame_transform(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] frame: JsValue,
        #[wasm_bindgen(unchecked_param_type = "TwistLike")] transform: JsValue,
    ) -> Result<()> {
        let frame = string(&frame, &|| "frame".to_owned())?;
        let transform = twist(&transform, &|| "transform".to_owned())?;
        self.with(|renderer| Ok(renderer.set_frame_transform(&frame, transform)?))
    }

    /// `Renderer::remove_frame`: forgets a frame, its grids are not drawn
    /// until it is set again. Nothing happens for an unknown frame.
    pub fn remove_frame(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] frame: JsValue,
    ) -> Result<()> {
        let frame = string(&frame, &|| "frame".to_owned())?;
        self.with(|renderer| Ok(renderer.remove_frame(&frame)?))
    }

    /// `WgpuAccelerated::render_async`: renders a frame seen by
    /// `camera_state` and writes the previous one to `out` (frames are read
    /// back one call late). After `configure` changed the frame size, and on
    /// the first call, `out` is filled with zeros instead.
    ///
    /// Pixels are BGRA, 8 bit sRGB, rows top to bottom without padding, as in
    /// the other bindings; `render_rgba` gives RGBA. `out` is a `Uint8Array`
    /// or a `Uint8ClampedArray` with room for `width * height * 4` bytes.
    #[wasm_bindgen(unchecked_return_type = "Promise<void>")]
    pub fn render(
        &self,
        #[wasm_bindgen(unchecked_param_type = "CameraStateLike")] camera_state: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] out: &JsValue,
    ) -> Promise {
        self.render_frame(camera_state, out, false)
    }

    /// `WgpuAccelerated::present`: draws a frame seen by `camera_state` on the
    /// canvas of a renderer made by `create_for_canvas`, without reading it
    /// back. False when the canvas had no texture to draw into (e.g. it was
    /// resized meanwhile): the frame is skipped, draw the next one later.
    /// `Error` for a renderer made by `create`.
    pub fn present(
        &self,
        #[wasm_bindgen(unchecked_param_type = "CameraStateLike")] camera_state: &JsValue,
    ) -> Result<bool> {
        let camera_state = super::camera_state(camera_state, &|| "camera_state".to_owned())?;
        self.with(|renderer| Ok(renderer.present(&camera_state)?))
    }

    /// Resolves once the GPU has finished all work submitted before the call,
    /// such as the frames of `present` and `render`. A caller that presents
    /// faster than the GPU draws can wait for it, so that frames do not queue
    /// up and lag behind its input. The renderer stays usable meanwhile.
    #[wasm_bindgen(unchecked_return_type = "Promise<void>")]
    pub fn frame_done(&self) -> Promise {
        match self.with(|renderer| Ok(renderer.submitted_work_done())) {
            Ok(done) => future_to_promise(async move {
                done.await;
                Ok(JsValue::UNDEFINED)
            }),
            Err(error) => Promise::reject(&error),
        }
    }

    /// `render` with RGBA pixels, as `ImageData` takes them: the channels are
    /// swapped before the frame is written to `out`.
    #[wasm_bindgen(unchecked_return_type = "Promise<void>")]
    pub fn render_rgba(
        &self,
        #[wasm_bindgen(unchecked_param_type = "CameraStateLike")] camera_state: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] out: &JsValue,
    ) -> Promise {
        self.render_frame(camera_state, out, true)
    }
}
