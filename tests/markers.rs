//! Batched markers: many instances of one shape, set in one call.

use std::sync::{Mutex, MutexGuard};

use cgmath::Point3;
use r3v_renderer::{
    Camera, Renderer,
    camera::OrbitCamera,
    geometry::{RealTwist, Vector3D},
    markers::{MarkerShape, MarkersDescription},
    mesh::Mesh,
    renderer::{
        DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, MAX_TRANSPARENT_INSTANCES,
        TerrainColoring, WgpuAccelerated, WgpuAcceleratedConfiguration,
    },
    shapes,
};

const SIZE: u32 = 64;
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

/// The frame seen from above, about 6 units across at the ground: +X is to
/// the right and -Z up.
fn render(renderer: &mut WgpuAccelerated) -> Vec<u8> {
    let state = OrbitCamera::new(Point3::new(0.0, 0.0, 0.0), 7.5, 0.0, 89.0).get_state(1.0);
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

fn lit(frame: &[u8], x: u32, y: u32) -> bool {
    pixel(frame, x, y) != [0; 3]
}

/// The separate patches of lit pixels, each as its pixels, from the left.
fn blobs(frame: &[u8]) -> Vec<Vec<(u32, u32)>> {
    let mut seen = vec![false; (SIZE * SIZE) as usize];
    let mut blobs = Vec::new();
    for x in 0..SIZE {
        for y in 0..SIZE {
            let mut blob = Vec::new();
            let mut open = vec![(x, y)];
            while let Some((x, y)) = open.pop() {
                let k = (y * SIZE + x) as usize;
                if seen[k] || !lit(frame, x, y) {
                    continue;
                }
                seen[k] = true;
                blob.push((x, y));
                if x > 0 {
                    open.push((x - 1, y));
                }
                if y > 0 {
                    open.push((x, y - 1));
                }
                if x + 1 < SIZE {
                    open.push((x + 1, y));
                }
                if y + 1 < SIZE {
                    open.push((x, y + 1));
                }
            }
            if !blob.is_empty() {
                blobs.push(blob);
            }
        }
    }
    blobs
}

/// Spheres of `diameter` in a row along x.
fn spheres(xs: &[f32], diameter: f32, colors: Vec<[f32; 3]>) -> MarkersDescription {
    MarkersDescription {
        shape: MarkerShape::Sphere,
        positions: xs.iter().map(|&x| [x, 0.0, 0.0]).collect(),
        scales: vec![diameter],
        colors,
        orientations: None,
        opacity: 1.0,
    }
}

#[test]
fn markers_draw_one_shape_per_position() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.create_markers(spheres(&[-2.0, 0.0, 2.0], 1.0, vec![RED]));
    let frame = render(&mut renderer);

    let third = SIZE / 3;
    for k in 0..3 {
        let columns = k * third..(k + 1) * third;
        assert!(
            columns.clone().any(|x| {
                let [r, g, b] = pixel(&frame, x, SIZE / 2);
                r > 100 && g == 0 && b == 0
            }),
            "no marker in columns {columns:?}"
        );
    }
    assert_eq!(blobs(&frame).len(), 3);
    assert!(!lit(&frame, SIZE / 2, 2) && !lit(&frame, SIZE / 2, SIZE - 3));
}

#[test]
fn marker_colors_are_per_marker() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.create_markers(spheres(&[-2.0, 0.0, 2.0], 1.0, vec![RED, GREEN, BLUE]));
    let frame = render(&mut renderer);

    let blobs = blobs(&frame);
    assert_eq!(blobs.len(), 3);
    for (dominant, blob) in blobs.iter().enumerate() {
        for &(x, y) in blob {
            let color = pixel(&frame, x, y);
            for (channel, &value) in color.iter().enumerate() {
                assert_eq!(
                    value > 0,
                    channel == dominant,
                    "marker {dominant} has a pixel {color:?}"
                );
            }
        }
    }
}

/// Width and height of the box around the lit pixels, and the column or row,
/// counted within the box, that has the most of them across the other axis:
/// where the head of an arrow is.
fn arrow_extent(frame: &[u8]) -> ([u32; 2], [u32; 2]) {
    let pixels = blobs(frame).concat();
    assert!(!pixels.is_empty(), "nothing drawn");
    let mut size = [0; 2];
    let mut widest = [0; 2];
    for axis in 0..2 {
        let along = |&(x, y): &(u32, u32)| [x, y][axis];
        let min = pixels.iter().map(along).min().unwrap();
        let max = pixels.iter().map(along).max().unwrap();
        size[axis] = max - min + 1;
        widest[axis] = (min..=max)
            .max_by_key(|&at| pixels.iter().filter(|p| along(p) == at).count())
            .unwrap()
            - min;
    }
    (size, widest)
}

#[test]
fn arrow_points_along_its_orientation() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let arrow = |orientations| MarkersDescription {
        shape: MarkerShape::Arrow,
        positions: vec![[0.0; 3]],
        scales: vec![3.0],
        colors: vec![GREEN],
        orientations,
        opacity: 1.0,
    };
    let id = renderer.create_markers(arrow(None));
    let ([width, height], [head_column, _]) = arrow_extent(&render(&mut renderer));
    assert!(width > 2 * height, "{width} x {height}");
    // The head is at the +X end
    assert!(head_column > width / 2, "head at {head_column} of {width}");

    // A quarter turn about the vertical axis takes +X to -Z, up in the frame
    let half = std::f32::consts::FRAC_1_SQRT_2;
    renderer.update_markers(id, arrow(Some(vec![[0.0, half, 0.0, half]])));
    let ([width, height], [_, head_row]) = arrow_extent(&render(&mut renderer));
    assert!(height > 2 * width, "{width} x {height}");
    assert!(head_row < height / 2, "head at {head_row} of {height}");
}

#[test]
fn update_markers_changes_the_count() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let count = |renderer: &mut WgpuAccelerated| blobs(&render(renderer)).len();
    let id = renderer.create_markers(spheres(&[-2.0, 0.0, 2.0], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 3);
    renderer.update_markers(id, spheres(&[1.0], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 1);
    renderer.update_markers(id, spheres(&[-2.4, -1.2, 0.0, 1.2, 2.4], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 5);
    // None at all, and some again
    renderer.update_markers(id, spheres(&[], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 0);
    renderer.update_markers(id, spheres(&[-2.0, 2.0], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 2);

    // Far more than the first buffer has room for, and back to a few
    let many: Vec<f32> = (0..1000).map(|k| -2.0 + (k % 2) as f32 * 4.0).collect();
    renderer.update_markers(id, spheres(&many, 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 2);
    renderer.update_markers(id, spheres(&[0.0], 0.7, vec![RED]));
    assert_eq!(count(&mut renderer), 1);

    // One scale and one color per marker, and another shape
    renderer.update_markers(
        id,
        MarkersDescription {
            shape: MarkerShape::Cube,
            positions: vec![[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]],
            scales: vec![0.5, 1.5],
            colors: vec![RED, BLUE],
            orientations: None,
            opacity: 1.0,
        },
    );
    let frame = render(&mut renderer);
    let [small, big] = &blobs(&frame)[..] else {
        panic!("{:?}", blobs(&frame));
    };
    assert!(
        big.len() > 4 * small.len(),
        "{} and {}",
        small.len(),
        big.len()
    );
}

#[test]
fn removed_markers_are_not_drawn() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let empty = render(&mut renderer);

    // Markers and asset instances are numbered apart
    let asset = renderer.upload_asset(
        Mesh {
            triangles: shapes::cuboid([0.8; 3]),
            uvs: None,
        },
        1,
    )[0];
    let asset_only = render(&mut renderer);
    let first = renderer.create_markers(spheres(&[-2.0], 1.0, vec![RED]));
    let second = renderer.create_markers(spheres(&[2.0], 1.0, vec![GREEN]));
    assert_eq!(blobs(&render(&mut renderer)).len(), 3);
    assert!(second > first, "{second} after {first}");

    renderer.remove_asset(asset);
    assert_eq!(blobs(&render(&mut renderer)).len(), 2);
    renderer.upload_asset(
        Mesh {
            triangles: shapes::cuboid([0.8; 3]),
            uvs: None,
        },
        1,
    );
    renderer.remove_markers(first);
    renderer.remove_markers(second);
    assert_eq!(render(&mut renderer), asset_only);
    assert_ne!(asset_only, empty);

    // Ids are not reused, not even the last one
    let third = renderer.create_markers(spheres(&[2.0], 1.0, vec![GREEN]));
    assert!(third > second, "{third} after {second}");
    renderer.remove_markers(third);
    assert_eq!(render(&mut renderer), asset_only);
}

/// Cubes one above the other in the middle of the view, one per height.
fn stack(heights: &[f32], colors: Vec<[f32; 3]>, opacity: f32) -> MarkersDescription {
    MarkersDescription {
        shape: MarkerShape::Cube,
        positions: heights.iter().map(|&y| [0.0, y, 0.0]).collect(),
        scales: vec![0.5],
        colors,
        orientations: None,
        opacity,
    }
}

fn middle(frame: &[u8]) -> [u8; 3] {
    pixel(frame, SIZE / 2, SIZE / 2)
}

const HALF: u8 = 188; // of a full channel in linear space, in sRGB
const QUARTER: u8 = 137;

#[track_caller]
fn assert_within(actual: [u8; 3], expected: [u8; 3]) {
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, e)| a.abs_diff(*e) <= 3),
        "{actual:?}, expected {expected:?}"
    );
}

#[test]
fn transparent_markers_blend_in_depth_order() {
    let _gpu = gpu_lock();
    // Markers of one set, in either order
    for (heights, colors) in [([2.0, 0.0], [RED, BLUE]), ([0.0, 2.0], [BLUE, RED])] {
        let mut renderer = renderer();
        let id = renderer.create_markers(stack(&heights, colors.to_vec(), 0.5));
        assert_within(middle(&render(&mut renderer)), [HALF, 0, QUARTER]);
        renderer.update_markers(id, stack(&heights, colors.to_vec(), 1.0));
        assert_within(middle(&render(&mut renderer)), [255, 0, 0]);
        renderer.update_markers(id, stack(&heights, colors.to_vec(), 0.0));
        assert_eq!(middle(&render(&mut renderer)), [0; 3]);
    }
    // Two sets of different shapes and opacities, the near one made first
    let mut renderer = renderer();
    let sphere = |opacity| MarkersDescription {
        shape: MarkerShape::Sphere,
        ..stack(&[0.0], vec![BLUE], opacity)
    };
    let far = renderer.create_markers(sphere(0.375));
    // The rest that a cube of opacity 0.25 leaves of a sphere of 0.5
    let blue = middle(&render(&mut renderer))[2];
    renderer.remove_markers(far);
    renderer.create_markers(stack(&[2.0], vec![RED], 0.25));
    renderer.create_markers(sphere(0.5));
    assert_within(middle(&render(&mut renderer)), [QUARTER, 0, blue]);
}

#[test]
fn transparent_markers_sort_with_transparent_assets() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // An asset between the markers of one set
    renderer.create_markers(stack(&[2.0, 0.0], vec![RED, BLUE], 0.5));
    let asset = renderer.upload_asset(
        Mesh {
            triangles: shapes::cuboid([0.5; 3]),
            uvs: None,
        },
        1,
    )[0];
    let mut transform = RealTwist::identity();
    transform.linear = Vector3D {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    renderer.set_asset_transform(asset, transform);
    renderer.set_asset_color(asset, GREEN);
    renderer.set_asset_opacity(asset, 0.5);
    // Half of red, a quarter of green and an eighth of blue, which is 99
    assert_within(middle(&render(&mut renderer)), [HALF, QUARTER, 99]);
}

#[test]
fn more_transparent_markers_than_the_sort_takes_are_drawn_by_set() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // Out of view but for the first one
    let mut many = stack(&vec![-5.0; MAX_TRANSPARENT_INSTANCES], vec![BLUE], 0.5);
    many.shape = MarkerShape::Cube;
    for position in &mut many.positions[1..] {
        *position = [0.0, -5.0, 500.0];
    }
    many.positions[0] = [0.0, 0.0, 0.0];
    renderer.create_markers(many);
    assert_within(middle(&render(&mut renderer)), [0, 0, HALF]);
    // One too many: whole sets are sorted, the big one is the farther one
    let near = renderer.create_markers(stack(&[2.0], vec![RED], 0.5));
    assert_within(middle(&render(&mut renderer)), [HALF, 0, QUARTER]);
    renderer.remove_markers(near);
    assert_within(middle(&render(&mut renderer)), [0, 0, HALF]);
}
