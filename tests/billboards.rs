//! Billboards: textured rectangles that face the camera.

use std::sync::{Mutex, MutexGuard};

use cgmath::Point3;
use r3v_renderer::{
    Camera, Renderer,
    billboards::BillboardsDescription,
    camera::OrbitCamera,
    lines::LineDescription,
    markers::{MarkerShape, MarkersDescription},
    renderer::{
        DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, TerrainColoring, WgpuAccelerated,
        WgpuAcceleratedConfiguration,
    },
};

const SIZE: u32 = 128;
const RED: [f32; 3] = [1.0, 0.0, 0.0];
const GREEN: [f32; 3] = [0.0, 1.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];
const WHITE: [f32; 3] = [1.0; 3];

const HALF: u8 = 188; // of a full channel in linear space, in sRGB
const QUARTER: u8 = 137;

/// A 2x1 texture, red on the left and green on the right.
const RED_GREEN: [u8; 8] = [255, 0, 0, 255, 0, 255, 0, 255];

fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn renderer_on(background_color: [f32; 3]) -> WgpuAccelerated {
    let mut renderer = WgpuAccelerated::new().expect("no GPU");
    renderer.configure(WgpuAcceleratedConfiguration {
        width: SIZE,
        height: SIZE,
        background_color,
        color_depth_range: DEFAULT_COLOR_DEPTH_RANGE,
        terrain_coloring: TerrainColoring::default(),
    });
    renderer
}

fn renderer() -> WgpuAccelerated {
    renderer_on(DEFAULT_BACKGROUND_COLOR)
}

/// The frame seen from `distance` to the origin.
fn render_from(renderer: &mut WgpuAccelerated, distance: f32, yaw: f32, pitch: f32) -> Vec<u8> {
    let state = OrbitCamera::new(Point3::new(0.0, 0.0, 0.0), distance, yaw, pitch).get_state(1.0);
    let mut frame = vec![0; (SIZE * SIZE * 4) as usize];
    renderer.render(&state, &mut frame);
    renderer.render(&state, &mut frame);
    frame
}

/// The frame seen from +Z: +X is to the right and +Y up, and the frame is
/// about 4 units across at the origin.
fn render(renderer: &mut WgpuAccelerated) -> Vec<u8> {
    render_from(renderer, 5.0, 0.0, 0.0)
}

/// The pixel at column `x` and row `y` as `[r, g, b]`.
fn pixel(frame: &[u8], x: u32, y: u32) -> [u8; 3] {
    let offset = ((y * SIZE + x) * 4) as usize;
    [frame[offset + 2], frame[offset + 1], frame[offset]]
}

fn middle(frame: &[u8]) -> [u8; 3] {
    pixel(frame, SIZE / 2, SIZE / 2)
}

/// Where the pixels are that `wanted` takes, and their colors.
fn pixels_where(frame: &[u8], wanted: impl Fn([u8; 3]) -> bool) -> Vec<(u32, u32, [u8; 3])> {
    (0..SIZE)
        .flat_map(|y| (0..SIZE).map(move |x| (x, y)))
        .map(|(x, y)| (x, y, pixel(frame, x, y)))
        .filter(|&(_, _, color)| wanted(color))
        .collect()
}

fn lit(frame: &[u8]) -> Vec<(u32, u32, [u8; 3])> {
    pixels_where(frame, |color| color != [0; 3])
}

/// Width and height of the box around `pixels`.
fn extent(pixels: &[(u32, u32, [u8; 3])]) -> [u32; 2] {
    let span = |coordinate: fn(&(u32, u32, [u8; 3])) -> u32| {
        let min = pixels.iter().map(coordinate).min().expect("nothing drawn");
        let max = pixels.iter().map(coordinate).max().expect("nothing drawn");
        max - min + 1
    };
    [span(|p| p.0), span(|p| p.1)]
}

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

/// One billboard of `size` meters at `position`, without a texture.
fn billboard(position: [f32; 3], size: f32, color: [f32; 3]) -> BillboardsDescription {
    BillboardsDescription {
        texture: None,
        positions: vec![position],
        sizes: vec![[size; 2]],
        size_in_pixels: false,
        uv_rects: vec![],
        colors: vec![color],
        opacity: 1.0,
        depth_test: true,
    }
}

/// A strip across the middle of the view.
fn line(color: [f32; 3], opacity: f32, depth_test: bool) -> LineDescription {
    LineDescription {
        points: vec![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        colors: vec![color],
        width_px: 8.0,
        depth_test,
        opacity,
    }
}

/// A cube of edge 0.5.
fn cube(position: [f32; 3], color: [f32; 3], opacity: f32) -> MarkersDescription {
    MarkersDescription {
        shape: MarkerShape::Cube,
        positions: vec![position],
        scales: vec![0.5],
        colors: vec![color],
        orientations: None,
        opacity,
    }
}

#[test]
fn billboards_face_the_camera() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.create_billboards(billboard([0.0; 3], 2.0, RED));
    // 2 m of the 2 * 5 * tan(22.5 degrees) m the frame is tall
    let side = 2.0 / (10.0 * 22.5_f32.to_radians().tan()) * SIZE as f32;
    for (yaw, pitch) in [
        (0.0, 0.0),
        (90.0, 0.0),
        (180.0, 0.0),
        (37.0, 40.0),
        (-60.0, -70.0),
    ] {
        let drawn = lit(&render_from(&mut renderer, 5.0, yaw, pitch));
        let [width, height] = extent(&drawn);
        assert!(
            (width as f32 - side).abs() <= 1.5 && (height as f32 - side).abs() <= 1.5,
            "{width} x {height} at yaw {yaw} pitch {pitch}, expected {side}"
        );
        assert_eq!(drawn.len() as u32, width * height, "not a rectangle");
        assert!(drawn.iter().all(|&(_, _, color)| color == [255, 0, 0]));
    }
}

#[test]
fn billboard_uses_its_uv_region() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let texture = renderer.upload_texture(2, 1, &RED_GREEN);
    let textured = |uv_rects| BillboardsDescription {
        texture: Some(texture),
        uv_rects,
        ..billboard([0.0; 3], 2.0, WHITE)
    };
    let left_and_right = |frame: &[u8]| {
        (
            pixel(frame, SIZE * 3 / 8, SIZE / 2),
            pixel(frame, SIZE * 5 / 8, SIZE / 2),
        )
    };

    // The whole texture without rects
    let id = renderer.create_billboards(textured(vec![]));
    let (left, right) = left_and_right(&render(&mut renderer));
    assert!(left[0] > 200 && left[1] < 60, "{left:?}");
    assert!(right[1] > 200 && right[0] < 60, "{right:?}");

    // A region is only its own texels, to its very edge
    for (rect, color) in [
        ([0.0, 0.0, 0.5, 1.0], [255, 0, 0]),
        ([0.5, 0.0, 1.0, 1.0], [0, 255, 0]),
    ] {
        renderer.update_billboards(id, textured(vec![rect]));
        let drawn = lit(&render(&mut renderer));
        assert!(!drawn.is_empty());
        assert!(
            drawn.iter().all(|&(_, _, pixel)| pixel == color),
            "{rect:?}: {:?}",
            drawn.iter().find(|p| p.2 != color)
        );
    }

    // Swapped corners mirror the region
    renderer.update_billboards(id, textured(vec![[1.0, 0.0, 0.0, 1.0]]));
    let (left, right) = left_and_right(&render(&mut renderer));
    assert!(left[1] > 200 && right[0] > 200, "{left:?} {right:?}");

    // A region for each billboard
    renderer.update_billboards(
        id,
        BillboardsDescription {
            positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            sizes: vec![[1.0; 2]],
            ..textured(vec![[0.5, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 1.0]])
        },
    );
    let drawn = lit(&render(&mut renderer));
    for &(x, y, color) in &drawn {
        let expected = if x < SIZE / 2 {
            [0, 255, 0]
        } else {
            [255, 0, 0]
        };
        assert_eq!(color, expected, "at {x} {y}");
    }
    assert!(drawn.iter().any(|p| p.0 < SIZE / 2) && drawn.iter().any(|p| p.0 > SIZE / 2));

    // v runs from the top
    let red_over_blue = renderer.upload_texture(1, 2, &[255, 0, 0, 255, 0, 0, 255, 255]);
    renderer.update_billboards(
        id,
        BillboardsDescription {
            texture: Some(red_over_blue),
            ..billboard([0.0; 3], 2.0, WHITE)
        },
    );
    let frame = render(&mut renderer);
    let top = pixel(&frame, SIZE / 2, SIZE * 3 / 8);
    let bottom = pixel(&frame, SIZE / 2, SIZE * 5 / 8);
    assert!(top[0] > 200 && bottom[2] > 200, "{top:?} {bottom:?}");
}

#[test]
fn billboard_with_pixel_size_keeps_its_size() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let id = renderer.create_billboards(BillboardsDescription {
        sizes: vec![[30.0, 20.0]],
        size_in_pixels: true,
        ..billboard([0.0; 3], 1.0, WHITE)
    });
    let near = lit(&render_from(&mut renderer, 5.0, 0.0, 0.0));
    let far = lit(&render_from(&mut renderer, 20.0, 30.0, 25.0));
    assert_eq!(extent(&near), [30, 20]);
    let ratio = far.len() as f32 / near.len() as f32;
    assert!(
        (ratio - 1.0).abs() <= 0.05,
        "{} and {}",
        near.len(),
        far.len()
    );

    // In meters it shrinks with the distance
    renderer.update_billboards(id, billboard([0.0; 3], 1.0, WHITE));
    let near = lit(&render_from(&mut renderer, 5.0, 0.0, 0.0)).len();
    let far = lit(&render_from(&mut renderer, 20.0, 0.0, 0.0)).len();
    assert!(near > 10 * far, "{near} and {far}");
}

#[test]
fn billboards_with_alpha_texels_blend() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let half_red = renderer.upload_texture(1, 1, &[255, 0, 0, 128]);
    let textured = |position, texture, opacity| BillboardsDescription {
        texture: Some(texture),
        opacity,
        ..billboard(position, 2.0, WHITE)
    };
    // The alpha of the texel, and with the opacity of the set on top
    let id = renderer.create_billboards(textured([0.0; 3], half_red, 1.0));
    assert_within(middle(&render(&mut renderer)), [HALF, 0, 0]);
    renderer.update_billboards(id, textured([0.0; 3], half_red, 0.5));
    assert_within(middle(&render(&mut renderer)), [QUARTER, 0, 0]);
    renderer.update_billboards(id, textured([0.0; 3], half_red, 0.0));
    assert_eq!(middle(&render(&mut renderer)), [0; 3]);
    renderer.remove_billboards(id);

    // Over one another, the farthest first whichever was made first
    let near = billboard([0.0, 0.0, 1.0], 2.0, RED);
    let far = billboard([0.0, 0.0, -1.0], 2.0, BLUE);
    for order in [[&near, &far], [&far, &near]] {
        let ids = order.map(|description| {
            renderer.create_billboards(BillboardsDescription {
                opacity: 0.5,
                ..description.clone()
            })
        });
        assert_within(middle(&render(&mut renderer)), [HALF, 0, QUARTER]);
        // With a transparent line strip between them, sorted in one list with
        // them: half of red, a quarter of green and an eighth of blue
        let line = renderer.create_line_strip(line(GREEN, 0.5, true));
        assert_within(middle(&render(&mut renderer)), [HALF, QUARTER, 99]);
        renderer.remove_line_strip(line);
        for id in ids {
            renderer.remove_billboards(id);
        }
    }
}

#[test]
fn clear_texels_hide_nothing() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let clear_green = renderer.upload_texture(2, 1, &[0, 0, 0, 0, 0, 255, 0, 255]);
    // In front of an opaque cube and of a transparent one, one side each
    renderer.create_markers(cube([-0.5, 0.0, 0.0], RED, 1.0));
    renderer.create_markers(cube([0.5, 0.0, 0.0], BLUE, 0.5));
    let alone = render(&mut renderer);
    // Beyond the centers of the two texels, where nothing is blended in
    let left = |frame: &[u8]| pixel(frame, SIZE / 2 - 20, SIZE / 2);
    let right = |frame: &[u8]| pixel(frame, SIZE / 2 + 20, SIZE / 2);
    assert!(left(&alone)[0] > 0 && right(&alone)[2] > 0);

    let id = renderer.create_billboards(BillboardsDescription {
        texture: Some(clear_green),
        uv_rects: vec![[0.0, 0.0, 0.5, 1.0]],
        ..billboard([0.0, 0.0, 1.0], 2.0, WHITE)
    });
    assert_eq!(
        render(&mut renderer),
        alone,
        "clear texels changed the frame"
    );

    renderer.update_billboards(
        id,
        BillboardsDescription {
            texture: Some(clear_green),
            ..billboard([0.0, 0.0, 1.0], 2.0, WHITE)
        },
    );
    let frame = render(&mut renderer);
    assert_eq!(left(&frame), left(&alone));
    assert_within(right(&frame), [0, 255, 0]);
}

/// What is sorted after a clear billboard and lies behind its plane shows: the
/// cube is nearer to the camera than the center of the billboard, so it is drawn
/// later, but it is behind the billboard.
#[test]
fn clear_billboards_hide_nothing_drawn_after_them() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.create_markers(cube([0.0, 0.0, 0.5], RED, 0.5));
    let alone = render(&mut renderer);
    assert!(middle(&alone)[0] > 0);
    let clear = renderer.upload_texture(1, 1, &[0; 4]);
    renderer.create_billboards(BillboardsDescription {
        texture: Some(clear),
        ..billboard([3.0, 0.0, 1.0], 8.0, WHITE)
    });
    assert_eq!(
        render(&mut renderer),
        alone,
        "clear texels changed the frame"
    );
}

/// The color of a clear texel does not show at the edge of an opaque one: a
/// canvas gives clear pixels as transparent black, which would darken the
/// edges of the text drawn on it.
#[test]
fn clear_texels_do_not_darken_edges() {
    let _gpu = gpu_lock();
    let mut renderer = renderer_on(WHITE);
    let white_clear = renderer.upload_texture(2, 1, &[255, 255, 255, 255, 0, 0, 0, 0]);
    renderer.create_billboards(BillboardsDescription {
        texture: Some(white_clear),
        ..billboard([0.0; 3], 2.0, WHITE)
    });
    let frame = render(&mut renderer);
    let darkest = pixels_where(&frame, |color| color.iter().any(|&c| c < 254));
    assert!(darkest.is_empty(), "{:?}", darkest.first());
}

#[test]
fn billboard_without_depth_test_is_over_everything() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    renderer.create_markers(cube([0.0, 0.0, 1.0], BLUE, 1.0));
    let id = renderer.create_billboards(billboard([0.0; 3], 2.0, RED));
    let frame = render(&mut renderer);
    let marker = middle(&frame);
    assert!(marker[2] > 0 && marker[0] == 0, "{marker:?}");
    // Around the cube it shows
    assert_eq!(pixel(&frame, SIZE / 2 - 25, SIZE / 2), [255, 0, 0]);

    let over = |color, position| BillboardsDescription {
        depth_test: false,
        ..billboard(position, 2.0, color)
    };
    renderer.update_billboards(id, over(RED, [0.0; 3]));
    assert_eq!(middle(&render(&mut renderer)), [255, 0, 0]);

    // Over line strips without a depth test and over transparent things too
    let line = renderer.create_line_strip(line(GREEN, 1.0, false));
    assert_eq!(middle(&render(&mut renderer)), [255, 0, 0]);
    renderer.create_markers(cube([0.0, 0.0, 2.0], GREEN, 0.5));
    assert_eq!(middle(&render(&mut renderer)), [255, 0, 0]);
    renderer.remove_line_strip(line);

    // Among themselves the farthest first
    renderer.create_billboards(over(BLUE, [0.0, 0.0, -1.0]));
    assert_eq!(middle(&render(&mut renderer)), [255, 0, 0]);
    renderer.create_billboards(over(GREEN, [0.0, 0.0, 0.5]));
    assert_eq!(middle(&render(&mut renderer)), [0, 255, 0]);
}

#[test]
fn billboards_follow_their_texture() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let texture = renderer.upload_texture(1, 1, &[255, 0, 0, 255]);
    let textured = BillboardsDescription {
        texture: Some(texture),
        ..billboard([0.0; 3], 2.0, WHITE)
    };
    renderer.create_billboards(textured.clone());
    renderer.create_billboards(BillboardsDescription {
        depth_test: false,
        positions: vec![[1.7, 0.0, 0.0]],
        sizes: vec![[0.5; 2]],
        ..textured
    });
    let beside = |frame: &[u8]| pixel(frame, SIZE - 13, SIZE / 2);
    let frame = render(&mut renderer);
    assert_eq!((middle(&frame), beside(&frame)), ([255, 0, 0], [255, 0, 0]));

    renderer.update_texture(texture, &[0, 255, 0, 255]);
    let frame = render(&mut renderer);
    assert_eq!((middle(&frame), beside(&frame)), ([0, 255, 0], [0, 255, 0]));

    // Removed, the billboards are white times their color
    renderer.remove_texture(texture);
    let frame = render(&mut renderer);
    assert_eq!((middle(&frame), beside(&frame)), ([255; 3], [255; 3]));
}

#[test]
fn update_and_remove_billboards() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let empty = render(&mut renderer);
    let row = |xs: &[f32], colors: Vec<[f32; 3]>| BillboardsDescription {
        positions: xs.iter().map(|&x| [x, 0.0, 0.0]).collect(),
        colors,
        ..billboard([0.0; 3], 0.5, WHITE)
    };
    let first = renderer.create_billboards(row(&[-1.5, 0.0, 1.5], vec![RED, GREEN, BLUE]));
    let frame = render(&mut renderer);
    for (column, color) in [(16, [255, 0, 0]), (64, [0, 255, 0]), (111, [0, 0, 255])] {
        assert_eq!(pixel(&frame, column, SIZE / 2), color);
    }
    // One size for each, a size of 0 draws nothing
    let mut sized = row(&[-1.5, 0.0, 1.5], vec![RED]);
    sized.sizes = vec![[0.5, 0.5], [0.0, 1.0], [1.0, 0.25]];
    renderer.update_billboards(first, sized);
    let frame = render(&mut renderer);
    assert_eq!(middle(&frame), [0; 3]);
    let right = pixels_where(&frame, |color| color != [0; 3])
        .into_iter()
        .filter(|p| p.0 > SIZE / 2)
        .collect::<Vec<_>>();
    let [width, height] = extent(&right);
    assert!(width > 3 * height, "{width} x {height}");

    renderer.update_billboards(first, row(&[], vec![]));
    assert_eq!(render(&mut renderer), empty);
    renderer.update_billboards(first, row(&[0.0], vec![GREEN]));
    assert_eq!(middle(&render(&mut renderer)), [0, 255, 0]);

    // Ids are apart from those of markers, and not reused
    let marker = renderer.create_markers(cube([1.5, 0.0, 0.0], RED, 1.0));
    let second = renderer.create_billboards(row(&[-1.5], vec![BLUE]));
    assert!(second > first, "{second} after {first}");
    renderer.remove_billboards(first);
    renderer.remove_billboards(second);
    renderer.remove_markers(marker);
    assert_eq!(render(&mut renderer), empty);
    let third = renderer.create_billboards(row(&[0.0], vec![RED]));
    assert!(third > second, "{third} after {second}");
}
