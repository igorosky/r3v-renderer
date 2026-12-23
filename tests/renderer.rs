mod common;

use std::sync::{Mutex, MutexGuard};

use cgmath::Point3;
use common::{block_voxels, voxel_groups};
use r3v_renderer::{
    Camera, Renderer, Tesselator,
    camera::OrbitCamera,
    geometry::{PointI, RealTriangle, RealTwist, Vector3D},
    mesh::Mesh,
    renderer::{
        DEFAULT_BACKGROUND_COLOR, DEFAULT_COLOR_DEPTH_RANGE, MAX_TRANSPARENT_INSTANCES,
        TerrainColoring, WgpuAccelerated, WgpuAcceleratedConfiguration,
    },
    tesselator::{CpuTesselator, CpuTesselatorConfiguration, CpuTesselatorContext},
};

const SIZE: u32 = 32;
const BLOCK_TOP: f32 = 8.0;

fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn configuration() -> WgpuAcceleratedConfiguration {
    WgpuAcceleratedConfiguration {
        width: SIZE,
        height: SIZE,
        background_color: DEFAULT_BACKGROUND_COLOR,
        color_depth_range: DEFAULT_COLOR_DEPTH_RANGE,
        terrain_coloring: TerrainColoring::default(),
    }
}

fn renderer() -> WgpuAccelerated {
    let mut renderer = WgpuAccelerated::new().expect("no GPU");
    renderer.configure(configuration());
    renderer
}

fn add_block(renderer: &mut WgpuAccelerated) {
    let mut tesselator = CpuTesselator::new();
    tesselator.configure(CpuTesselatorConfiguration {
        voxel_size: 1.0,
        marching_cubes_enabled: false,
    });
    tesselator.update_input_geometry(&vec![PointI {
        x: 0,
        y: BLOCK_TOP as i32 - 4,
        z: 0,
        i: u32::MAX,
    }]);
    let context = CpuTesselatorContext {
        camera_frustum: None,
    };
    let delta = tesselator.get_output_geometry_delta(&context);
    renderer.update_geometry(delta.expect("a delta"));
}

fn scene() -> WgpuAccelerated {
    let mut renderer = renderer();
    add_block(&mut renderer);
    renderer
}

fn render(renderer: &mut WgpuAccelerated) -> Vec<u8> {
    let camera = OrbitCamera::new(Point3::new(2.0, BLOCK_TOP, 1.0), 10.0, 0.0, 89.0);
    let state = camera.get_state(1.0);
    let mut frame = vec![0; (SIZE * SIZE * 4) as usize];
    renderer.render(&state, &mut frame);
    renderer.render(&state, &mut frame);
    frame
}

fn middle(frame: &[u8]) -> [u8; 3] {
    let offset = (SIZE as usize * (SIZE as usize / 2) + SIZE as usize / 2) * 4;
    [frame[offset], frame[offset + 1], frame[offset + 2]]
}

#[track_caller]
fn assert_close(a: [u8; 3], b: [u8; 3]) {
    assert!(
        a.iter().zip(&b).all(|(a, b)| a.abs_diff(*b) <= 1),
        "{a:?} and {b:?}"
    );
}

fn by_height(neutral_height: f32) -> TerrainColoring {
    TerrainColoring {
        height_coloring_enabled: true,
        height_offset: neutral_height,
        ..TerrainColoring::default()
    }
}

fn from_robot(robot_height: f32) -> TerrainColoring {
    TerrainColoring {
        relative_to_robot: true,
        robot_height,
        ..by_height(0.0)
    }
}

fn set_coloring(renderer: &mut WgpuAccelerated, terrain_coloring: TerrainColoring) {
    renderer.configure(WgpuAcceleratedConfiguration {
        terrain_coloring,
        ..configuration()
    });
}

#[test]
fn depth_stays_the_default() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let depth = render(&mut renderer);
    assert_ne!(middle(&depth), [0; 3], "the block is not in view");

    set_coloring(&mut renderer, by_height(0.0));
    assert_ne!(render(&mut renderer), depth);

    set_coloring(&mut renderer, TerrainColoring::default());
    assert_eq!(render(&mut renderer), depth);
}

#[test]
fn neutral_height_separates_depths_from_heights() {
    let _gpu = gpu_lock();
    let mut renderer = scene();

    set_coloring(&mut renderer, by_height(BLOCK_TOP - 5.0));
    let [b, _, r] = middle(&render(&mut renderer));
    assert!(r > b, "above the neutral height: {r} red, {b} blue");

    set_coloring(&mut renderer, by_height(BLOCK_TOP + 5.0));
    let [b, _, r] = middle(&render(&mut renderer));
    assert!(b > r, "below the neutral height: {b} blue, {r} red");
}

#[test]
fn neutral_height_is_the_middle_of_the_colormap_at_any_scale() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    set_coloring(&mut renderer, by_height(BLOCK_TOP));
    let neutral = middle(&render(&mut renderer));
    let [b, g, r] = neutral;
    assert!(g > b && g > r, "{neutral:?}");

    set_coloring(
        &mut renderer,
        TerrainColoring {
            height_knee: 0.01,
            height_gain: 2.0,
            ..by_height(BLOCK_TOP)
        },
    );
    assert_close(middle(&render(&mut renderer)), neutral);
}

#[test]
fn robot_height_only_counts_relative_to_the_robot() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    set_coloring(&mut renderer, by_height(0.0));
    let frame = render(&mut renderer);

    set_coloring(
        &mut renderer,
        TerrainColoring {
            robot_height: BLOCK_TOP,
            ..by_height(0.0)
        },
    );
    assert_eq!(render(&mut renderer), frame);
}

#[test]
fn colors_follow_the_robot() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    set_coloring(&mut renderer, from_robot(BLOCK_TOP + 5.0));
    let [b, _, r] = middle(&render(&mut renderer));
    assert!(b > r, "below the robot: {b} blue, {r} red");

    set_coloring(&mut renderer, from_robot(BLOCK_TOP - 5.0));
    let [b, _, r] = middle(&render(&mut renderer));
    assert!(r > b, "above the robot: {r} red, {b} blue");
}

#[test]
fn offset_adds_to_the_robot() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    set_coloring(
        &mut renderer,
        TerrainColoring {
            height_offset: 2.0,
            ..from_robot(3.0)
        },
    );
    let frame = render(&mut renderer);

    set_coloring(&mut renderer, by_height(5.0));
    assert_eq!(render(&mut renderer), frame);
}

#[test]
fn function_parameters_change_the_color() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let base = by_height(0.0);
    set_coloring(&mut renderer, base);
    let frame = render(&mut renderer);
    for coloring in [
        TerrainColoring {
            height_knee: 4.0,
            ..base
        },
        TerrainColoring {
            height_gain: 0.1,
            ..base
        },
        TerrainColoring {
            height_bands: 4,
            ..base
        },
    ] {
        set_coloring(&mut renderer, coloring);
        assert_ne!(
            middle(&render(&mut renderer)),
            middle(&frame),
            "{coloring:?}"
        );
    }
}

#[test]
fn bands_are_flat() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let coloring = TerrainColoring {
        height_bands: 2,
        ..by_height(0.0)
    };
    set_coloring(&mut renderer, coloring);
    let at_zero = middle(&render(&mut renderer));
    set_coloring(
        &mut renderer,
        TerrainColoring {
            height_offset: 1.0,
            ..coloring
        },
    );
    assert_eq!(middle(&render(&mut renderer)), at_zero);
}

#[test]
fn depth_range_leaves_height_coloring_alone() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    set_coloring(&mut renderer, by_height(0.0));
    let frame = render(&mut renderer);

    renderer.configure(WgpuAcceleratedConfiguration {
        color_depth_range: 5.0,
        terrain_coloring: by_height(0.0),
        ..configuration()
    });
    assert_eq!(render(&mut renderer), frame);
}

#[test]
fn assets_keep_their_color() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let triangle = RealTriangle {
        v0: [-20.0, BLOCK_TOP, 20.0],
        v1: [20.0, BLOCK_TOP, 20.0],
        v2: [0.0, BLOCK_TOP, -20.0],
    };
    renderer.upload_asset(
        Mesh {
            triangles: vec![triangle],
            uvs: None,
        },
        1,
    );
    let frame = render(&mut renderer);
    assert_ne!(middle(&frame), [0; 3], "the asset is not in view");

    set_coloring(&mut renderer, by_height(0.0));
    assert_eq!(render(&mut renderer), frame);
}

/// Passes what changed in `tesselator` on to `renderer`.
fn feed(tesselator: &mut CpuTesselator, renderer: &mut WgpuAccelerated) {
    let context = CpuTesselatorContext {
        camera_frustum: None,
    };
    if let Some(delta) = tesselator.get_output_geometry_delta(&context) {
        renderer.update_geometry(delta);
    }
}

#[test]
fn replacing_the_voxels_renders_only_the_new_ones() {
    let _gpu = gpu_lock();
    let empty = render(&mut renderer());
    let block = render(&mut scene());
    assert_ne!(block, empty, "the block is not in view");

    let mut tesselator = CpuTesselator::new();
    tesselator.configure(CpuTesselatorConfiguration {
        voxel_size: 1.0,
        marching_cubes_enabled: false,
    });
    let mut renderer = renderer();
    let in_view = PointI {
        x: 0,
        y: BLOCK_TOP as i32 - 4,
        z: 0,
        i: u32::MAX,
    };
    let out_of_view = PointI {
        x: 200,
        y: 0,
        z: -200,
        i: u32::MAX,
    };
    let groups = |blocks: &[PointI]| voxel_groups(block_voxels(blocks));

    // Something else in view first, gone after the replace
    tesselator.update_input_geometry(&vec![PointI {
        x: 4,
        ..in_view.clone()
    }]);
    feed(&mut tesselator, &mut renderer);
    let other = render(&mut renderer);
    assert_ne!(other, empty);
    assert_ne!(other, block);

    tesselator.replace_input_geometry(&groups(&[in_view.clone(), out_of_view.clone()]));
    feed(&mut tesselator, &mut renderer);
    assert_eq!(render(&mut renderer), block);

    tesselator.replace_input_geometry(&groups(&[out_of_view]));
    feed(&mut tesselator, &mut renderer);
    assert_eq!(render(&mut renderer), empty);

    tesselator.replace_input_geometry(&groups(&[in_view]));
    feed(&mut tesselator, &mut renderer);
    assert_eq!(render(&mut renderer), block);

    tesselator.replace_input_geometry(&[]);
    feed(&mut tesselator, &mut renderer);
    assert_eq!(render(&mut renderer), empty);
}

/// Looks straight down at `(2, BLOCK_TOP, 1)` with +X to the right and -Z up:
/// a triangle in the plane at `BLOCK_TOP` that covers `x` from 1 or less to
/// the edge of the frame on one side of the view.
fn flat_triangle([v0, v1, v2]: [[f32; 2]; 3]) -> RealTriangle {
    let at = |[x, z]: [f32; 2]| [x, BLOCK_TOP, z];
    RealTriangle {
        v0: at(v0),
        v1: at(v1),
        v2: at(v2),
    }
}

fn mesh(triangles: Vec<RealTriangle>) -> Mesh {
    Mesh {
        triangles,
        uvs: None,
    }
}

/// A triangle over the whole view.
fn covering() -> RealTriangle {
    flat_triangle([[-40.0, 41.0], [42.0, 41.0], [2.0, -39.0]])
}

/// A triangle over the left half of the view, short of its middle.
fn left_half() -> RealTriangle {
    flat_triangle([[-40.0, 1.0], [1.0, 41.0], [1.0, -39.0]])
}

/// A triangle over the right half of the view, short of its middle.
fn right_half() -> RealTriangle {
    flat_triangle([[40.0, 1.0], [3.0, -39.0], [3.0, 41.0]])
}

/// The pixel `x` pixels from the left of the middle row, as BGR.
fn in_middle_row(frame: &[u8], x: u32) -> [u8; 3] {
    let offset = ((SIZE / 2 * SIZE + x) * 4) as usize;
    [frame[offset], frame[offset + 1], frame[offset + 2]]
}

const LEFT: u32 = SIZE / 4;
const RIGHT: u32 = SIZE * 3 / 4;

fn moved(x: f32, y: f32, z: f32) -> RealTwist {
    let mut twist = RealTwist::identity();
    twist.linear = Vector3D { x, y, z };
    twist
}

#[test]
fn removed_asset_is_not_drawn() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(mesh(vec![covering()]), 2);
    assert_ne!(middle(&render(&mut renderer)), [0; 3], "not in view");

    renderer.remove_asset(ids[1]);
    assert!(render(&mut renderer).chunks(4).all(|p| p[..3] == [0; 3]));
}

#[test]
fn update_asset_replaces_geometry() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(mesh(vec![left_half()]), 1);
    renderer.set_asset_color(ids[0], [1.0, 0.0, 0.0]);
    let frame = render(&mut renderer);
    let color = in_middle_row(&frame, LEFT);
    assert!(color[2] > 0 && color[..2] == [0; 2], "{color:?}");
    assert_eq!(in_middle_row(&frame, RIGHT), [0; 3]);

    renderer.update_asset(ids[0], mesh(vec![right_half()]));
    let frame = render(&mut renderer);
    assert_eq!(in_middle_row(&frame, LEFT), [0; 3]);
    assert_eq!(in_middle_row(&frame, RIGHT), color);
}

#[test]
fn update_keeps_transform_color_and_visibility() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // Both meshes are 100 to the side of the view, only the transform brings
    // them into it
    let away = |size: f32| {
        mesh(vec![flat_triangle([
            [102.0 - size, 1.0 + size],
            [102.0 + size, 1.0 + size],
            [102.0, 1.0 - size],
        ])])
    };
    let ids = renderer.upload_asset(away(2.0), 1);
    renderer.set_asset_transform(ids[0], moved(-100.0, 0.0, 0.0));
    renderer.set_asset_color(ids[0], [0.0, 1.0, 0.0]);
    renderer.set_asset_visibility(ids[0], false);

    renderer.update_asset(ids[0], away(3.0));
    assert_eq!(middle(&render(&mut renderer)), [0; 3], "shown again");

    renderer.set_asset_visibility(ids[0], true);
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(g > 0 && b == 0 && r == 0, "{:?}", [b, g, r]);
}

#[test]
fn update_asset_can_change_triangle_count() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let small = || mesh(vec![flat_triangle([[1.0, 2.0], [3.0, 2.0], [2.0, 0.0]])]);
    let ids = renderer.upload_asset(small(), 1);
    renderer.set_asset_color(ids[0], [1.0, 0.0, 0.0]);
    // Another asset after it, which has to stay drawn whatever moves
    let other = renderer.upload_asset(mesh(vec![left_half()]), 1);
    renderer.set_asset_color(other[0], [0.0, 1.0, 0.0]);
    renderer.set_asset_transform(other[0], moved(0.0, -0.1, 0.0));
    let first = render(&mut renderer);
    assert_ne!(middle(&first), [0; 3], "not in view");
    assert_ne!(in_middle_row(&first, LEFT), [0; 3], "not in view");
    assert_eq!(in_middle_row(&first, RIGHT), [0; 3]);

    // 1500 squares of 1 x 1, in 50 columns and 30 rows around the view
    let squares = (0..1500)
        .flat_map(|k| {
            let (x, z) = ((k % 50) as f32 - 23.0, (k / 50) as f32 - 14.0);
            [
                flat_triangle([[x, z + 1.0], [x + 1.0, z + 1.0], [x + 1.0, z]]),
                flat_triangle([[x, z + 1.0], [x + 1.0, z], [x, z]]),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(squares.len(), 3000);
    renderer.update_asset(ids[0], mesh(squares));
    let frame = render(&mut renderer);
    let [b, g, r] = in_middle_row(&frame, RIGHT);
    assert!(r > 0 && g == 0 && b == 0, "{:?}", [b, g, r]);
    assert_eq!(in_middle_row(&frame, RIGHT), middle(&frame));
    // The other asset lies below the squares
    assert_eq!(in_middle_row(&frame, LEFT), middle(&frame));
    for pixel in frame.chunks(4) {
        assert!(pixel[2] > 0, "a hole in the squares");
    }

    renderer.update_asset(ids[0], small());
    assert_eq!(render(&mut renderer), first);
}

#[test]
fn removed_asset_ids_are_never_reused() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let removed = renderer.upload_asset(mesh(vec![covering()]), 2);
    renderer.remove_asset(removed[0]);
    let next = renderer.upload_asset(mesh(vec![covering()]), 2);
    assert!(
        removed.iter().all(|id| *id < next[0]),
        "{removed:?} and {next:?}"
    );
}

/// `linear` as an 8 bit sRGB channel.
fn srgb(linear: f32) -> u8 {
    let c = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round() as u8
}

/// The linear value of an 8 bit sRGB channel.
fn linear(srgb: u8) -> f32 {
    let c = f32::from(srgb) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[track_caller]
fn assert_within(actual: [u8; 3], expected: [u8; 3], tolerance: u8) {
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, e)| a.abs_diff(*e) <= tolerance),
        "{actual:?}, expected {expected:?}"
    );
}

/// One instance of a triangle over the whole view, `above` the top of the
/// block, in a linear color.
fn sheet(renderer: &mut WgpuAccelerated, above: f32, color: [f32; 3], opacity: f32) -> u64 {
    let id = renderer.upload_asset(mesh(vec![covering()]), 1)[0];
    renderer.set_asset_transform(id, moved(0.0, above, 0.0));
    renderer.set_asset_color(id, color);
    renderer.set_asset_opacity(id, opacity);
    id
}

const WHITE: [f32; 3] = [1.0; 3];
const BLACK: [f32; 3] = [0.0; 3];
const RED: [f32; 3] = [1.0, 0.0, 0.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

#[test]
fn half_opaque_asset_blends_with_background() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    sheet(&mut renderer, 1.0, WHITE, 0.5);
    let frame = render(&mut renderer);
    // Half of white in linear space
    assert_within(middle(&frame), [188; 3], 3);
    // The frame itself stays opaque
    assert!(frame.chunks(4).all(|pixel| pixel[3] == 255));
}

#[test]
fn transparent_asset_shows_what_is_behind() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let voxels = middle(&render(&mut renderer));
    // Darker than the voxels in one channel and brighter in the others
    let asset = sheet(&mut renderer, 1.0, [0.0, 1.0, 0.6], 1.0);
    let opaque = middle(&render(&mut renderer));
    renderer.set_asset_opacity(asset, 0.5);
    let mixed = middle(&render(&mut renderer));
    for channel in 0..3 {
        let (low, high) = (
            voxels[channel].min(opaque[channel]),
            voxels[channel].max(opaque[channel]),
        );
        assert!(
            low < mixed[channel] && mixed[channel] < high,
            "{mixed:?} between {voxels:?} and {opaque:?}"
        );
    }
}

#[test]
fn transparent_assets_blend_in_depth_order() {
    let _gpu = gpu_lock();
    let near_first = {
        let mut renderer = renderer();
        sheet(&mut renderer, 2.0, RED, 0.5);
        sheet(&mut renderer, 1.0, BLUE, 0.5);
        middle(&render(&mut renderer))
    };
    let far_first = {
        let mut renderer = renderer();
        sheet(&mut renderer, 1.0, BLUE, 0.5);
        sheet(&mut renderer, 2.0, RED, 0.5);
        middle(&render(&mut renderer))
    };
    assert_eq!(near_first, far_first);
    // Half of red over a quarter of blue
    assert_within(near_first, [srgb(0.25), 0, srgb(0.5)], 3);
}

#[test]
fn transparent_instances_of_one_asset_blend_in_depth_order() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(mesh(vec![covering()]), 3);
    let colors = [RED, BLUE, [0.0, 1.0, 0.0]];
    for (id, color) in ids.iter().zip(colors) {
        renderer.set_asset_color(*id, color);
        renderer.set_asset_opacity(*id, 0.5);
    }
    // Every order of depths: the nearest color is half of the pixel
    for nearest in 0..3 {
        for (k, id) in ids.iter().enumerate() {
            let above = [3.0, 2.0, 1.0][(k + 3 - nearest) % 3];
            renderer.set_asset_transform(*id, moved(0.0, above, 0.0));
        }
        let mut expected = [0.0; 3];
        for (rank, share) in [0.5, 0.25, 0.125].into_iter().enumerate() {
            for (channel, value) in expected.iter_mut().zip(colors[(nearest + rank) % 3]) {
                *channel += share * value;
            }
        }
        let [r, g, b] = expected.map(srgb);
        assert_within(middle(&render(&mut renderer)), [b, g, r], 3);
    }
}

#[test]
fn opacity_one_renders_as_before() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let first = sheet(&mut renderer, -1.0, RED, 1.0);
    let before = {
        let mut untouched = scene();
        let id = untouched.upload_asset(mesh(vec![covering()]), 1)[0];
        untouched.set_asset_transform(id, moved(0.0, -1.0, 0.0));
        untouched.set_asset_color(id, RED);
        render(&mut untouched)
    };
    assert_ne!(before, render(&mut scene()), "the asset is not in view");
    assert_eq!(render(&mut renderer), before);
    // Also on the way back from a transparent frame
    renderer.set_asset_opacity(first, 0.5);
    renderer.set_geometry_layer_opacity(0, 0.5);
    assert_ne!(render(&mut renderer), before);
    renderer.set_asset_opacity(first, 1.0);
    renderer.set_geometry_layer_opacity(0, 1.0);
    assert_eq!(render(&mut renderer), before);
}

#[test]
fn transparent_assets_do_not_hide_voxels_behind_them() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let voxels = middle(&render(&mut renderer));
    let half_voxels = voxels.map(|channel| srgb(linear(channel) * 0.5));
    let glass = sheet(&mut renderer, 2.0, BLACK, 0.5);
    assert_within(middle(&render(&mut renderer)), half_voxels, 2);

    // The same for assets behind it that were uploaded later
    renderer.set_environment_visible(false);
    let opaque = sheet(&mut renderer, 1.0, RED, 1.0);
    assert_within(middle(&render(&mut renderer)), [0, 0, srgb(0.5)], 3);
    renderer.remove_asset(opaque);
    sheet(&mut renderer, 1.0, RED, 0.5);
    assert_within(middle(&render(&mut renderer)), [0, 0, srgb(0.25)], 3);
    renderer.remove_asset(glass);
    assert_within(middle(&render(&mut renderer)), [0, 0, srgb(0.5)], 3);
}

/// The order goes by the origins, which can be wrong for the surfaces. Those
/// behind still have to show: transparent things write no depth.
#[test]
fn transparent_assets_drawn_in_the_wrong_order_all_show() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // A sheet far from its origin: the lower one has the nearer origin
    let mut low = covering();
    for vertex in [&mut low.v0, &mut low.v1, &mut low.v2] {
        vertex[1] -= 5.0;
    }
    let ids = renderer.upload_asset(mesh(vec![low]), 1);
    renderer.set_asset_transform(ids[0], moved(0.0, 4.0, 0.0));
    renderer.set_asset_color(ids[0], BLUE);
    renderer.set_asset_opacity(ids[0], 0.5);
    sheet(&mut renderer, 1.0, RED, 0.5);
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(b > 100 && g == 0 && r > 100, "{:?}", [b, g, r]);
}

#[test]
fn opaque_things_hide_transparent_assets_behind_them() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let before = middle(&render(&mut renderer));
    sheet(&mut renderer, -6.0, WHITE, 0.5);
    assert_eq!(middle(&render(&mut renderer)), before);
}

#[test]
fn asset_of_opacity_zero_draws_nothing() {
    let _gpu = gpu_lock();
    let mut renderer = scene();
    let before = render(&mut renderer);
    let id = sheet(&mut renderer, 1.0, WHITE, 0.0);
    assert_eq!(render(&mut renderer), before);
    // Hidden is hidden at any opacity
    renderer.set_asset_opacity(id, 0.5);
    renderer.set_asset_visibility(id, false);
    assert_eq!(render(&mut renderer), before);
    renderer.set_asset_visibility(id, true);
    assert_ne!(render(&mut renderer), before);
}

#[test]
fn opacity_stays_with_its_instance() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // Removing it moves the instances after it to other slots
    let removed = renderer.upload_asset(mesh(vec![covering()]), 8);
    for id in &removed {
        renderer.set_asset_visibility(*id, false);
        renderer.set_asset_opacity(*id, 0.1);
    }
    let id = sheet(&mut renderer, 0.0, WHITE, 0.5);
    renderer.remove_asset(removed[0]);
    assert_within(middle(&render(&mut renderer)), [188; 3], 3);
    renderer.update_asset(id, mesh(vec![covering()]));
    assert_within(middle(&render(&mut renderer)), [188; 3], 3);
    // New instances are opaque, also in slots that were used before
    renderer.remove_asset(id);
    renderer.upload_asset(mesh(vec![covering()]), 1);
    assert_within(middle(&render(&mut renderer)), [255; 3], 3);
}

#[test]
fn transparent_assets_keep_their_textures() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let red = renderer.upload_texture(1, 1, &[255, 0, 0, 255]);
    let blue = renderer.upload_texture(1, 1, &[0, 0, 255, 255]);
    let ids = renderer.upload_asset(mesh(vec![covering()]), 2);
    for (id, texture, above) in [(ids[0], red, 2.0), (ids[1], blue, 1.0)] {
        renderer.set_asset_texture(id, Some(texture));
        renderer.set_asset_opacity(id, 0.5);
        renderer.set_asset_transform(id, moved(0.0, above, 0.0));
    }
    let expected = [srgb(0.25), 0, srgb(0.5)];
    assert_within(middle(&render(&mut renderer)), expected, 3);
}

#[test]
fn transparent_sort_cap_is_documented_and_safe() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let count = 70_000;
    assert_eq!(MAX_TRANSPARENT_INSTANCES, 65_536);
    assert!(count > MAX_TRANSPARENT_INSTANCES);
    // Triangles over a few pixels in the middle, one below the other
    let small = flat_triangle([[1.0, 2.0], [3.0, 2.0], [2.0, 0.0]]);
    let ids = renderer.upload_asset(mesh(vec![small]), count);
    for (k, id) in ids.iter().enumerate() {
        renderer.set_asset_opacity(*id, 0.5);
        renderer.set_asset_color(*id, BLUE);
        renderer.set_asset_transform(*id, moved(0.0, -1.0 - k as f32 * 1.0e-3, 0.0));
    }
    sheet(&mut renderer, 1.0, RED, 0.5);
    // The nearest ones are sorted: half of red over half of the blue ones,
    // which add up to blue
    let frame = render(&mut renderer);
    assert_within(middle(&frame), [srgb(0.5), 0, srgb(0.5)], 3);
}

#[test]
#[should_panic(expected = "opacity must be between 0 and 1, got NaN")]
fn asset_opacity_is_checked() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(mesh(vec![covering()]), 1);
    renderer.set_asset_opacity(ids[0], f32::NAN);
}

#[test]
#[should_panic(expected = "asset instance 0 does not exist")]
fn opacity_of_a_removed_instance_can_not_be_set() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(mesh(vec![covering()]), 1);
    renderer.remove_asset(ids[0]);
    renderer.set_asset_opacity(ids[0], 0.5);
}

/// A rectangle facing up, around the middle of the view, its texture's top
/// toward -Z (the top of the frame) and its left toward -X.
fn textured_quad(width: f32, height: f32) -> Mesh {
    let at = |u: f32, v: f32| {
        (
            [2.0 + (u - 0.5) * width, BLOCK_TOP, 1.0 + (v - 0.5) * height],
            [u, v],
        )
    };
    let corners = [at(0.0, 0.0), at(0.0, 1.0), at(1.0, 1.0), at(1.0, 0.0)];
    let faces = [[0, 1, 2], [0, 2, 3]].map(|face| face.map(|k| corners[k]));
    Mesh {
        triangles: faces
            .iter()
            .map(|&[a, b, c]| RealTriangle {
                v0: a.0,
                v1: b.0,
                v2: c.0,
            })
            .collect(),
        uvs: Some(
            faces
                .iter()
                .map(|face| face.map(|corner| corner.1))
                .collect(),
        ),
    }
}

const RED_TEXEL: [u8; 4] = [255, 0, 0, 255];
const GREEN_TEXEL: [u8; 4] = [0, 255, 0, 255];

/// The BGR of the pixels left and right of the middle of the middle row.
fn halves(renderer: &mut WgpuAccelerated) -> [[u8; 3]; 2] {
    let frame = render(renderer);
    [in_middle_row(&frame, LEFT), in_middle_row(&frame, RIGHT)]
}

#[test]
fn textured_asset_shows_texture_texels() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // The texel centers are a quarter in from the sides, where the pixels are
    let id = renderer.upload_asset(textured_quad(8.0, 8.0), 1)[0];
    let texture = renderer.upload_texture(2, 1, &[RED_TEXEL, GREEN_TEXEL].concat());
    renderer.set_asset_texture(id, Some(texture));
    let [[b, g, r], [b2, g2, r2]] = halves(&mut renderer);
    assert!(r > 200 && g < 90 && b == 0, "left {:?}", [r, g, b]);
    assert!(g2 > 200 && r2 < 90 && b2 == 0, "right {:?}", [r2, g2, b2]);

    // New geometry keeps the texture
    renderer.update_asset(id, textured_quad(8.0, 7.0));
    let [[b, g, r], [b2, g2, r2]] = halves(&mut renderer);
    assert!(r > 200 && g < 90 && b == 0, "left {:?}", [r, g, b]);
    assert!(g2 > 200 && r2 < 90 && b2 == 0, "right {:?}", [r2, g2, b2]);

    renderer.set_asset_texture(id, None);
    let [left, right] = halves(&mut renderer);
    assert_close(left, right);
    assert!(left.iter().all(|&channel| channel > 240), "{left:?}");
}

#[test]
fn texture_color_multiplies_instance_color() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let id = renderer.upload_asset(textured_quad(8.0, 8.0), 1)[0];
    let white = renderer.upload_texture(1, 1, &[255; 4]);
    renderer.set_asset_texture(id, Some(white));
    renderer.set_asset_color(id, [0.0, 1.0, 0.0]);
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(g > 240 && r == 0 && b == 0, "{:?}", [r, g, b]);

    // Both count: half of the light of a gray texel in the color of the instance
    let gray = renderer.upload_texture(1, 1, &[188, 188, 188, 255]);
    renderer.set_asset_texture(id, Some(gray));
    assert_within(middle(&render(&mut renderer)), [0, 186, 0], 3);
}

/// The alpha of a texture does not make an asset transparent, the opacity of
/// the instance does.
#[test]
fn texture_alpha_is_ignored_by_assets() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let id = renderer.upload_asset(textured_quad(8.0, 8.0), 1)[0];
    let clear = renderer.upload_texture(1, 1, &[255, 0, 0, 0]);
    renderer.set_asset_texture(id, Some(clear));
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(r > 240 && g == 0 && b == 0, "{:?}", [r, g, b]);
    renderer.set_asset_opacity(id, 0.5);
    assert_within(middle(&render(&mut renderer)), [0, 0, srgb(0.5)], 3);
}

#[test]
fn update_texture_changes_pixels() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let ids = renderer.upload_asset(textured_quad(8.0, 8.0), 2);
    // The second one is below, hidden by the first
    renderer.set_asset_transform(ids[1], moved(0.0, -1.0, 0.0));
    let texture = renderer.upload_texture(2, 1, &[RED_TEXEL, RED_TEXEL].concat());
    for &id in &ids {
        renderer.set_asset_texture(id, Some(texture));
    }
    let [[_, g, r], [_, g2, r2]] = halves(&mut renderer);
    assert!(r > 240 && g == 0 && r2 > 240 && g2 == 0);

    renderer.update_texture(texture, &[GREEN_TEXEL, GREEN_TEXEL].concat());
    let [[_, g, r], [_, g2, r2]] = halves(&mut renderer);
    assert!(g > 240 && r == 0 && g2 > 240 && r2 == 0);
}

#[test]
fn removed_texture_falls_back_to_white() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    // Removing it moves the instances after it to other slots
    let first = renderer.upload_asset(textured_quad(8.0, 8.0), 8);
    let ids = renderer.upload_asset(textured_quad(8.0, 8.0), 2);
    let red = renderer.upload_texture(1, 1, &RED_TEXEL);
    let green = renderer.upload_texture(1, 1, &GREEN_TEXEL);
    for &id in &first {
        renderer.set_asset_visibility(id, false);
        renderer.set_asset_texture(id, Some(red));
    }
    renderer.set_asset_texture(ids[0], Some(red));
    renderer.set_asset_texture(ids[1], Some(green));
    renderer.set_asset_transform(ids[1], moved(0.0, -1.0, 0.0));
    renderer.remove_asset(first[0]);
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(r > 240 && g == 0 && b == 0, "{:?}", [r, g, b]);

    renderer.remove_texture(red);
    let white = middle(&render(&mut renderer));
    assert!(white.iter().all(|&channel| channel > 240), "{white:?}");
    // The other texture stays on its instance
    renderer.set_asset_visibility(ids[0], false);
    let [b, g, r] = middle(&render(&mut renderer));
    assert!(g > 240 && r == 0 && b == 0, "{:?}", [r, g, b]);
    // A transparent instance falls back too
    renderer.set_asset_opacity(ids[1], 0.5);
    renderer.remove_texture(green);
    assert_within(middle(&render(&mut renderer)), [srgb(0.5); 3], 4);
}

/// A removed id stays unusable, also after more uploads.
#[test]
#[should_panic(expected = "unknown texture 1")]
fn removed_texture_ids_are_not_reused() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let id = renderer.upload_asset(textured_quad(8.0, 8.0), 1)[0];
    let first = renderer.upload_texture(1, 1, &RED_TEXEL);
    assert_eq!(first, 1);
    assert!(renderer.has_texture(first));
    renderer.remove_texture(first);
    assert!(!renderer.has_texture(first));
    assert_eq!(renderer.upload_texture(1, 1, &RED_TEXEL), 2);
    renderer.set_asset_texture(id, Some(first));
}

/// Id 0 is the white of the renderer itself, no upload returns it.
#[test]
#[should_panic(expected = "texture 0 does not exist")]
fn the_white_texture_can_not_be_removed() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    assert!(!renderer.has_texture(0));
    renderer.remove_texture(0);
}

#[test]
#[should_panic(expected = "texture 1 does not exist")]
fn a_removed_texture_can_not_be_updated() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let texture = renderer.upload_texture(1, 1, &RED_TEXEL);
    renderer.remove_texture(texture);
    renderer.update_texture(texture, &RED_TEXEL);
}

#[test]
#[should_panic(expected = "a 2x1 texture needs 8 bytes of RGBA, got 4")]
fn a_texture_update_has_to_keep_the_size() {
    let _gpu = gpu_lock();
    let mut renderer = renderer();
    let texture = renderer.upload_texture(2, 1, &[RED_TEXEL, RED_TEXEL].concat());
    renderer.update_texture(texture, &RED_TEXEL);
}

#[test]
#[should_panic(expected = "texture size must be between 1x1 and 8192x8192, got 8193x1")]
fn a_texture_has_to_fit_the_device() {
    let _gpu = gpu_lock();
    renderer().upload_texture(8193, 1, &vec![0; 8193 * 4]);
}

#[test]
#[should_panic(expected = "texture size must be between 1x1 and 8192x8192, got 0x0")]
fn a_texture_has_to_have_pixels() {
    let _gpu = gpu_lock();
    renderer().upload_texture(0, 0, &[]);
}
