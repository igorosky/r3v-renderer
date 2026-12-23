//! Geometry layers: chunks kept apart by layer, each layer shown or hidden and
//! tinted on its own.

use std::sync::{Mutex, MutexGuard};

use cgmath::Point3;
use r3v_renderer::{
    Camera, Renderer, Tesselator,
    camera::OrbitCamera,
    geometry::{PointI, TriangleChunk},
    renderer::{
        DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, TerrainColoring, WgpuAccelerated,
        WgpuAcceleratedConfiguration,
    },
    tesselator::{CpuTesselator, CpuTesselatorConfiguration, CpuTesselatorContext},
};

const SIZE: u32 = 32;
/// Top of the blocks (voxel size 1.0, the block starts at voxel y 4).
const BLOCK_TOP: f32 = 8.0;

fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn renderer() -> WgpuAccelerated {
    let mut renderer = WgpuAccelerated::new().expect("no GPU");
    renderer.configure(WgpuAcceleratedConfiguration {
        width: SIZE,
        height: SIZE,
        background_color: DEFAULT_BACKGROUND_COLOR,
        color_depth_range: DEFAULT_COLOR_DEPTH_RANGE,
        terrain_coloring: TerrainColoring::default(),
    });
    renderer
}

/// The chunks of one 4x4x2 block of voxels, whose voxel at the origin is
/// `(x, 4, 0)`. Its chunk index is (0, 0, 0) at any voxel size.
fn block(voxel_size: f32, x: i32) -> Vec<TriangleChunk> {
    let mut tesselator = CpuTesselator::new();
    tesselator.configure(CpuTesselatorConfiguration {
        voxel_size,
        marching_cubes_enabled: false,
    });
    tesselator.update_input_geometry(&vec![PointI {
        x,
        y: BLOCK_TOP as i32 - 4,
        z: 0,
        i: u32::MAX,
    }]);
    let context = CpuTesselatorContext {
        camera_frustum: None,
    };
    let delta = tesselator
        .get_output_geometry_delta(&context)
        .expect("a delta");
    // The chunks next to it come empty
    let filled: Vec<_> = delta
        .iter()
        .filter(|chunk| !chunk.triangles.is_empty())
        .collect();
    assert_eq!(filled.len(), 1);
    let index = filled[0].index;
    assert_eq!((index.x, index.y, index.z), (0, 0, 0));
    delta
}

/// Layer 0 holds a block covering x 0..4 of the world, layer 1 one covering
/// x 4..8 (z 0..2 and top at `BLOCK_TOP` in both).
fn two_blocks() -> WgpuAccelerated {
    let mut renderer = renderer();
    renderer.update_geometry_layer(0, block(1.0, 0));
    renderer.update_geometry_layer(1, block(1.0, 4));
    renderer
}

/// Seen from above, 8 wide: the middle of the frame is on layer 0's block,
/// 1.5 to the left of it is layer 0's block, 1.5 to the right layer 1's.
fn render(renderer: &mut WgpuAccelerated) -> Vec<u8> {
    let state = OrbitCamera::new(Point3::new(3.0, BLOCK_TOP, 1.0), 10.0, 0.0, 89.0).get_state(1.0);
    let mut frame = vec![0; (SIZE * SIZE * 4) as usize];
    renderer.render(&state, &mut frame);
    renderer.render(&state, &mut frame);
    frame
}

/// The pixel at column `x` of the middle row, as `[r, g, b]`.
fn pixel(frame: &[u8], x: u32) -> [u8; 3] {
    let offset = ((SIZE / 2 * SIZE + x) * 4) as usize;
    [frame[offset + 2], frame[offset + 1], frame[offset]]
}

fn middle(frame: &[u8]) -> [u8; 3] {
    pixel(frame, SIZE / 2)
}

fn left(frame: &[u8]) -> [u8; 3] {
    pixel(frame, SIZE / 2 - 6)
}

fn right(frame: &[u8]) -> [u8; 3] {
    pixel(frame, SIZE / 2 + 6)
}

const BACKGROUND: [u8; 3] = [0; 3];

#[test]
fn layers_keep_their_own_chunks() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // The same chunk index, voxels of different sizes
    renderer.update_geometry_layer(0, block(1.0, 0));
    renderer.update_geometry_layer(1, block(0.5, 0));
    render(&mut renderer);
    assert_eq!(renderer.drawn_chunks(), (2, 2));
}

#[test]
fn clearing_a_layer_keeps_the_others() {
    let _gpu = gpu_lock();
    let mut renderer = two_blocks();
    let both = render(&mut renderer);
    assert_eq!(renderer.drawn_chunks(), (2, 2));
    assert_ne!(left(&both), BACKGROUND, "layer 0 is not in view");
    assert_ne!(right(&both), BACKGROUND, "layer 1 is not in view");

    renderer.clear_geometry_layer(1);
    let frame = render(&mut renderer);
    assert_eq!(renderer.drawn_chunks(), (1, 1));
    assert_ne!(middle(&frame), BACKGROUND);
    assert_eq!(middle(&frame), middle(&both));
    assert_eq!(left(&frame), left(&both));
    assert_eq!(right(&frame), BACKGROUND);

    // Clearing an empty layer changes nothing, and the layer takes new chunks
    renderer.clear_geometry_layer(1);
    renderer.clear_geometry_layer(5);
    assert_eq!(render(&mut renderer), frame);
    renderer.update_geometry_layer(1, block(1.0, 4));
    assert_eq!(render(&mut renderer), both);
}

#[test]
fn hidden_layer_is_not_drawn() {
    let _gpu = gpu_lock();
    let mut renderer = two_blocks();
    let frame = render(&mut renderer);
    assert_ne!(middle(&frame), BACKGROUND, "layer 0 is not in view");

    renderer.set_geometry_layer_visible(0, false);
    let hidden = render(&mut renderer);
    assert_eq!(middle(&hidden), BACKGROUND);
    assert_eq!(left(&hidden), BACKGROUND);
    assert_eq!(right(&hidden), right(&frame));
    assert_eq!(renderer.drawn_chunks(), (1, 1));

    // Updates still apply to a hidden layer
    renderer.update_geometry_layer(0, block(1.0, 0));
    renderer.set_geometry_layer_visible(0, true);
    assert_eq!(render(&mut renderer), frame);
    assert_eq!(renderer.drawn_chunks(), (2, 2));
}

#[test]
fn layer_color_overrides_the_colormap() {
    let _gpu = gpu_lock();
    let mut renderer = two_blocks();
    let frame = render(&mut renderer);

    renderer.set_geometry_layer_color(0, Some([1.0, 0.0, 0.0]));
    let tinted = render(&mut renderer);
    let [r, g, b] = middle(&tinted);
    assert!(r > 150 && g < 40 && b < 40, "{:?}", middle(&tinted));
    // Only the tinted layer changes
    assert_ne!(left(&tinted), left(&frame));
    assert_eq!(right(&tinted), right(&frame));

    // The tint is of layer 1 now
    renderer.set_geometry_layer_color(0, None);
    assert_eq!(render(&mut renderer), frame);
    renderer.set_geometry_layer_color(1, Some([0.0, 1.0, 0.0]));
    let tinted = render(&mut renderer);
    assert_eq!(left(&tinted), left(&frame));
    let [r, g, b] = right(&tinted);
    assert!(g > 150 && r < 40 && b < 40, "{:?}", right(&tinted));

    renderer.set_geometry_layer_color(1, None);
    assert_eq!(render(&mut renderer), frame);
}

#[test]
fn layer_zero_is_the_default() {
    let _gpu = gpu_lock();
    let mut default = renderer();
    default.update_geometry(block(1.0, 0));
    let mut layer_zero = renderer();
    layer_zero.update_geometry_layer(0, block(1.0, 0));
    let frame = render(&mut default);
    assert_ne!(middle(&frame), BACKGROUND, "the block is not in view");
    assert_eq!(render(&mut layer_zero), frame);

    // They address the same chunks
    default.update_geometry_layer(0, block(1.0, 0));
    assert_eq!(default.drawn_chunks().1, 1);
    default.clear_geometry_layer(0);
    assert_eq!(render(&mut default), render(&mut renderer()));
}

/// The pixel as linear color.
fn linear(pixel: [u8; 3]) -> [f32; 3] {
    pixel.map(|channel| {
        let c = f32::from(channel) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

#[track_caller]
fn assert_linear(actual: [u8; 3], expected: [f32; 3]) {
    let actual = linear(actual);
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, e)| (a - e).abs() < 0.02),
        "{actual:?}, expected {expected:?}"
    );
}

/// `chunks` moved up by `y`.
fn raised(mut chunks: Vec<TriangleChunk>, y: f32) -> Vec<TriangleChunk> {
    for triangle in chunks.iter_mut().flat_map(|chunk| &mut chunk.triangles) {
        for vertex in [&mut triangle.v0, &mut triangle.v1, &mut triangle.v2] {
            vertex[1] += y;
        }
    }
    chunks
}

const RED: [f32; 3] = [1.0, 0.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

#[test]
fn layer_opacity_blends_voxels() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.update_geometry_layer(0, block(1.0, 0));
    renderer.set_geometry_layer_color(0, Some(BLUE));
    let below = middle(&render(&mut renderer));
    renderer.update_geometry_layer(1, raised(block(1.0, 0), 1.0));
    renderer.set_geometry_layer_color(1, Some(RED));
    let above = middle(&render(&mut renderer));
    assert!(below[2] > 150 && above[0] > 150, "{below:?} {above:?}");

    renderer.set_geometry_layer_opacity(1, 0.5);
    let mixed = middle(&render(&mut renderer));
    let half = |k: usize| 0.5 * (linear(below)[k] + linear(above)[k]);
    assert_linear(mixed, [half(0), half(1), half(2)]);
    assert_eq!(renderer.drawn_chunks(), (2, 2));

    // The colormap blends too, and tinting leaves the opacity alone
    renderer.set_geometry_layer_color(1, None);
    let colormap = middle(&render(&mut renderer));
    assert_ne!(colormap, mixed);
    assert!(colormap[2] > 100, "no blue behind: {colormap:?}");
    renderer.set_geometry_layer_color(1, Some(RED));
    assert_eq!(middle(&render(&mut renderer)), mixed);

    // Clearing the layer keeps its opacity
    renderer.clear_geometry_layer(1);
    assert_eq!(middle(&render(&mut renderer)), below);
    renderer.update_geometry_layer(1, raised(block(1.0, 0), 1.0));
    assert_eq!(middle(&render(&mut renderer)), mixed);

    renderer.set_geometry_layer_opacity(1, 1.0);
    assert_eq!(middle(&render(&mut renderer)), above);
}

#[test]
fn transparent_layers_blend_in_depth_order() {
    let _gpu = gpu_lock();
    // The near layer has the lower number, then the higher one
    for near in [0, 1] {
        for culling in [true, false] {
            let mut renderer = renderer();
            renderer.set_frustum_culling(culling);
            renderer.update_geometry_layer(1 - near, block(1.0, 0));
            renderer.update_geometry_layer(near, raised(block(1.0, 0), 1.0));
            renderer.set_geometry_layer_color(near, Some(RED));
            renderer.set_geometry_layer_color(1 - near, Some(BLUE));
            let light = linear(middle(&render(&mut renderer)))[0];
            for layer in 0..2 {
                renderer.set_geometry_layer_opacity(layer, 0.5);
            }
            let frame = render(&mut renderer);
            assert_linear(middle(&frame), [0.5 * light, 0.0, 0.25 * light]);
        }
    }
}

#[test]
fn layer_of_opacity_zero_is_like_a_hidden_one() {
    let _gpu = gpu_lock();
    let mut renderer = two_blocks();
    renderer.set_geometry_layer_visible(0, false);
    let hidden = render(&mut renderer);
    assert_eq!(renderer.drawn_chunks(), (1, 1));
    renderer.set_geometry_layer_visible(0, true);
    renderer.set_geometry_layer_opacity(0, 0.0);
    assert_eq!(render(&mut renderer), hidden);
    assert_eq!(renderer.drawn_chunks(), (1, 1));
    // A transparent layer can be hidden, on its own or with all voxels
    renderer.set_geometry_layer_opacity(0, 0.5);
    assert_ne!(render(&mut renderer), hidden);
    renderer.set_geometry_layer_visible(0, false);
    assert_eq!(render(&mut renderer), hidden);
    renderer.set_geometry_layer_visible(0, true);
    renderer.set_environment_visible(false);
    assert_eq!(middle(&render(&mut renderer)), BACKGROUND);
}

#[test]
#[should_panic(expected = "opacity must be between 0 and 1, got 1.5")]
fn layer_opacity_is_checked() {
    let _gpu = gpu_lock();
    renderer().set_geometry_layer_opacity(0, 1.5);
}

#[test]
#[should_panic(expected = "geometry layer 64 is not below 64")]
fn opacity_of_a_layer_beyond_the_maximum_is_refused() {
    let _gpu = gpu_lock();
    renderer().set_geometry_layer_opacity(64, 0.5);
}
