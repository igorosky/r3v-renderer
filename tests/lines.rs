//! Line strips: camera facing quads of a width in pixels, a color per point,
//! drawn after the voxels and the assets.

use std::sync::{Mutex, MutexGuard};

use cgmath::Point3;
use r3v_renderer::{
    Camera, Renderer, Tesselator,
    camera::OrbitCamera,
    geometry::PointI,
    lines::LineDescription,
    renderer::{
        DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, TerrainColoring, WgpuAccelerated,
        WgpuAcceleratedConfiguration,
    },
    tesselator::{CpuTesselator, CpuTesselatorConfiguration, CpuTesselatorContext},
};

const SIZE: u32 = 32;
/// Tangent of half the vertical field of view (45 degrees) of the camera.
const HALF_FOV_TAN: f32 = 0.414_213_57;
const BACKGROUND: [u8; 3] = [0; 3];
const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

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

/// A camera at `distance` on the z axis looking at the origin: the plane
/// z = 0 shows `2 * distance * HALF_FOV_TAN` units across.
fn front(distance: f32) -> OrbitCamera {
    OrbitCamera::new(Point3::new(0.0, 0.0, 0.0), distance, 0.0, 0.0)
}

fn render(renderer: &mut WgpuAccelerated, camera: &OrbitCamera) -> Vec<u8> {
    let state = camera.get_state(1.0);
    let mut frame = vec![0; (SIZE * SIZE * 4) as usize];
    renderer.render(&state, &mut frame);
    renderer.render(&state, &mut frame);
    frame
}

/// The pixel at column `x` and row `y` as `[r, g, b]`.
fn pixel(frame: &[u8], x: u32, y: u32) -> [u8; 3] {
    let offset = ((y * SIZE + x) * 4) as usize;
    [frame[offset + 2], frame[offset + 1], frame[offset]]
}

/// Height in the plane z = 0 of the center of pixel row `row`, seen by
/// `front(distance)`.
fn row_height(row: u32, distance: f32) -> f32 {
    let ndc = 1.0 - 2.0 * (row as f32 + 0.5) / SIZE as f32;
    ndc * HALF_FOV_TAN * distance
}

/// A strip along the x axis in the plane z = 0 at `height`, `length` long.
fn horizontal(height: f32, length: f32, colors: Vec<[f32; 3]>, width_px: f32) -> LineDescription {
    LineDescription {
        points: vec![[-length / 2.0, height, 0.0], [length / 2.0, height, 0.0]],
        colors,
        width_px,
        depth_test: true,
    }
}

/// Pixels of column `x` that differ from the background.
fn lit_in_column(frame: &[u8], x: u32) -> usize {
    (0..SIZE)
        .filter(|&y| pixel(frame, x, y) != BACKGROUND)
        .count()
}

#[test]
fn line_strip_draws_along_its_points() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let camera = front(5.0);
    let middle_row = SIZE / 2;
    // Longer than the frame is wide, through the middle of the middle row
    renderer.create_line_strip(horizontal(
        row_height(middle_row, 5.0),
        20.0,
        vec![RED],
        3.0,
    ));
    let frame = render(&mut renderer, &camera);

    let [r, g, b] = pixel(&frame, SIZE / 2, middle_row);
    assert!(r > 200 && g < 40 && b < 40, "{:?}", [r, g, b]);
    assert_eq!(pixel(&frame, SIZE / 2, middle_row - 6), BACKGROUND);
    assert_eq!(pixel(&frame, SIZE / 2, middle_row + 6), BACKGROUND);
    // Across the whole frame, not only in the middle
    for x in [0, SIZE - 1] {
        assert_ne!(pixel(&frame, x, middle_row), BACKGROUND, "column {x}");
    }
}

#[test]
fn vertex_colors_interpolate_between_points() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let camera = front(5.0);
    let middle_row = SIZE / 2;
    renderer.create_line_strip(horizontal(
        row_height(middle_row, 5.0),
        // Twice as wide as the frame: its middle is the frame's middle
        4.0 * HALF_FOV_TAN * 5.0,
        vec![RED, BLUE],
        3.0,
    ));
    let frame = render(&mut renderer, &camera);

    // Halfway in linear space is 188 in sRGB
    let [r, g, b] = pixel(&frame, SIZE / 2, middle_row);
    assert!(
        r.abs_diff(188) <= 3 && g == 0 && b.abs_diff(188) <= 3,
        "{:?}",
        [r, g, b]
    );
    let [r, _, b] = pixel(&frame, SIZE / 10, middle_row);
    assert!(r > b, "red {r} and blue {b} at 10 percent of the frame");
    let [r, _, b] = pixel(&frame, SIZE - 1 - SIZE / 10, middle_row);
    assert!(b > r, "red {r} and blue {b} at 90 percent of the frame");
}

#[test]
fn width_stays_constant_in_pixels() {
    let _gpu = gpu_lock();
    for distance in [5.0, 20.0] {
        let mut renderer = renderer();
        renderer.create_line_strip(horizontal(
            row_height(SIZE / 2, distance),
            200.0,
            vec![GREEN],
            3.0,
        ));
        let frame = render(&mut renderer, &front(distance));
        let lit = lit_in_column(&frame, SIZE / 2);
        assert!(
            lit.abs_diff(3) <= 1,
            "{lit} pixels wide seen from {distance}"
        );
    }
}

/// One block of voxels, x 0..4, y 0..4 and z 0..2.
fn block() -> Vec<r3v_renderer::geometry::TriangleChunk> {
    let mut tesselator = CpuTesselator::new();
    tesselator.configure(CpuTesselatorConfiguration {
        voxel_size: 1.0,
        marching_cubes_enabled: false,
    });
    tesselator.update_input_geometry(&vec![PointI {
        x: 0,
        y: 0,
        z: 0,
        i: u32::MAX,
    }]);
    let context = CpuTesselatorContext {
        camera_frustum: None,
    };
    tesselator
        .get_output_geometry_delta(&context)
        .expect("a delta")
}

#[test]
fn lines_are_hidden_by_voxels_with_depth_test() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.update_geometry(block());
    // Looking at the middle of the block's front face (z = 2) from 10 units
    // away: the block covers the middle of the frame, not its left edge
    let camera = OrbitCamera::new(Point3::new(2.0, 2.0, 1.0), 10.0, 0.0, 0.0);
    let voxels = render(&mut renderer, &camera);
    let middle = pixel(&voxels, SIZE / 2, SIZE / 2);
    assert_ne!(middle, BACKGROUND, "the block is not in view");
    assert_eq!(pixel(&voxels, 2, SIZE / 2), BACKGROUND);

    // Behind the block, through the middle row of the frame
    let behind = |depth_test| LineDescription {
        points: vec![[-10.0, 2.0, -1.0], [14.0, 2.0, -1.0]],
        colors: vec![GREEN],
        width_px: 3.0,
        depth_test,
    };
    let strip = renderer.create_line_strip(behind(true));
    let hidden = render(&mut renderer, &camera);
    assert_eq!(pixel(&hidden, SIZE / 2, SIZE / 2), middle);
    // Outside the block's silhouette the strip shows
    let [r, g, b] = pixel(&hidden, 2, SIZE / 2);
    assert!(g > 200 && r < 40 && b < 40, "{:?}", [r, g, b]);

    renderer.update_line_strip(strip, behind(false));
    let through = render(&mut renderer, &camera);
    let [r, g, b] = pixel(&through, SIZE / 2, SIZE / 2);
    assert!(g > 200 && r < 40 && b < 40, "{:?}", [r, g, b]);
    assert_eq!(pixel(&through, 2, SIZE / 2), pixel(&hidden, 2, SIZE / 2));
}

#[test]
fn update_line_strip_replaces_points() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let camera = front(5.0);
    let (top_row, middle_row) = (3, SIZE / 2);
    let strip = renderer.create_line_strip(horizontal(
        row_height(middle_row, 5.0),
        20.0,
        vec![RED],
        3.0,
    ));
    let frame = render(&mut renderer, &camera);
    assert_ne!(pixel(&frame, SIZE / 2, middle_row), BACKGROUND);

    renderer.update_line_strip(
        strip,
        horizontal(row_height(top_row, 5.0), 20.0, vec![BLUE], 3.0),
    );
    let frame = render(&mut renderer, &camera);
    assert_eq!(pixel(&frame, SIZE / 2, middle_row), BACKGROUND);
    let [r, g, b] = pixel(&frame, SIZE / 2, top_row);
    assert!(b > 200 && r < 40 && g < 40, "{:?}", [r, g, b]);
}

#[test]
fn removed_line_strip_is_not_drawn_and_id_is_not_reused() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let camera = front(5.0);
    let empty = render(&mut renderer, &camera);

    let first = renderer.create_line_strip(horizontal(0.0, 20.0, vec![RED], 3.0));
    assert_ne!(render(&mut renderer, &camera), empty);
    renderer.remove_line_strip(first);
    assert_eq!(render(&mut renderer, &camera), empty);

    let second = renderer.create_line_strip(horizontal(0.0, 20.0, vec![RED], 3.0));
    assert!(second > first, "{second} after {first}");
    renderer.remove_line_strip(second);
    let third = renderer.create_line_strip(horizontal(0.0, 20.0, vec![RED], 3.0));
    assert!(third > second, "{third} after {second}");
}

#[test]
fn strip_with_fewer_than_two_points_draws_nothing() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let camera = front(5.0);
    let empty = render(&mut renderer, &camera);

    for (points, colors) in [
        (vec![], vec![]),
        (vec![], vec![RED]),
        (vec![[0.0, 0.0, 0.0]], vec![RED]),
    ] {
        let strip = renderer.create_line_strip(LineDescription {
            points,
            colors,
            width_px: 5.0,
            depth_test: false,
        });
        assert_eq!(render(&mut renderer, &camera), empty);
        renderer.remove_line_strip(strip);
    }

    // A strip shortened to a point stops being drawn
    let strip = renderer.create_line_strip(horizontal(0.0, 20.0, vec![RED], 3.0));
    assert_ne!(render(&mut renderer, &camera), empty);
    renderer.update_line_strip(strip, horizontal(0.0, 20.0, vec![RED], 3.0));
    renderer.update_line_strip(
        strip,
        LineDescription {
            points: vec![[0.0; 3]],
            colors: vec![RED],
            width_px: 3.0,
            depth_test: true,
        },
    );
    assert_eq!(render(&mut renderer, &camera), empty);
}
