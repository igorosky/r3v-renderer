/**
 * Test cases for the JS bindings: the JS facing API (classes, properties,
 * argument conversion, exceptions, Promises) and a port of the Python binding
 * tests in tests/python/renderer_tests.py.
 *
 * Test cases keep the snake_case names of the C and Python suites.
 */

import process from "node:process";

import {
    addBlock, check, close, fmt, lit, main, makeRenderer, makeTesselator, pixelIs, renderNow, rr, same, throws,
} from "./harness.mjs";

const U32_MAX = 2 ** 32 - 1;
const HALF_PI = Math.PI / 2;
// Pitch limit of the orbit camera (src/camera.rs).
const SAFE_PITCH = HALF_PI - 0.01;
const IDENTITY = new rr.Twist();

// A triangle facing +Z, around the origin.
const FRONT_TRIANGLE = new rr.Triangle([-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]);

const ROBOT_URDF = `
<robot name="test_bot">
  <material name="red"><color rgba="1 0 0 1"/></material>
  <link name="base">
    <visual name="body">
      <origin xyz="0 0 0.5" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/base.stl" scale="2 2 2"/></geometry>
    </visual>
  </link>
  <link name="arm">
    <visual>
      <geometry><box size="1 2 3"/></geometry>
      <material name="red"/>
    </visual>
    <visual><geometry><cylinder radius="0.5" length="2"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0 1" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="2"/>
  </joint>
</robot>
`;

/** Stands in for r3v-voxelizer's PointI: the same properties, read through
 * getters on the prototype as for every wasm-bindgen class, another class. */
class VoxelizerPointI {
    #values;

    constructor(x, y, z, i) {
        this.#values = [x, y, z, i];
    }

    get x() {
        return this.#values[0];
    }

    get y() {
        return this.#values[1];
    }

    get z() {
        return this.#values[2];
    }

    get i() {
        return this.#values[3];
    }
}

/** Stands in for r3v-voxelizer's CompressedVoxelGroup: the same properties,
 * read through getters (values as a copy, as wasm-bindgen returns it), another
 * class. */
class VoxelizerVoxelGroup {
    #point;
    #values;

    constructor(point, values) {
        this.#point = point;
        this.#values = BigUint64Array.from(values);
    }

    get point() {
        return this.#point;
    }

    get values() {
        return this.#values.slice();
    }
}

const GROUP_PAGES = 4096;
const U64_MAX = 2n ** 64n - 1n;

/** Index of the page at (x, y, z) in its group: bits of x, y and z
 * interleaved from the lowest one, as r3v-voxelizer packs them. */
function pageIndex(x, y, z) {
    let index = 0;
    for (let bit = 0; bit < 4; ++bit) {
        [x, y, z].forEach((coordinate, axis) => {
            index |= ((coordinate >> bit) & 1) << (3 * bit + axis);
        });
    }
    return index;
}

/** `voxels` as r3v-voxelizer's get_all_points_compressed returns them, made
 * into groups by `make(point, values)`. */
function voxelGroups(voxels, make = (point, values) => new rr.VoxelGroup(point, values)) {
    const groups = new Map();
    for (const [x, y, z] of voxels) {
        const key = [x >> 6, y >> 6, z >> 6];
        if (!groups.has(key.join())) {
            groups.set(key.join(), { point: new rr.PointI(...key, 0), values: new BigUint64Array(GROUP_PAGES) });
        }
        const page = pageIndex((x >> 2) & 15, (y >> 2) & 15, (z >> 2) & 15);
        groups.get(key.join()).values[page] |= 1n << BigInt((x & 3) + 4 * (y & 3) + 16 * (z & 3));
    }
    return [...groups.values()].map(({ point, values }) => make(point, values));
}

/** Voxels of the full 4x4x2 block at (x, y, z). */
function blockVoxels(x, y, z) {
    const voxels = [];
    for (let dz = 0; dz < 2; ++dz) {
        for (let dy = 0; dy < 4; ++dy) {
            for (let dx = 0; dx < 4; ++dx) {
                voxels.push([x + dx, y + dy, z + dz]);
            }
        }
    }
    return voxels;
}

/** [chunk index, its triangles] of every chunk of `delta`, sorted. */
function chunkTriangles(delta) {
    const chunks = [];
    for (let k = 0; k < delta.length; ++k) {
        const chunk = delta.chunk(k);
        chunks.push([chunk.index, chunk.triangles]);
    }
    return chunks.sort(([a], [b]) => fmt(a).localeCompare(fmt(b)));
}

/** [chunk index, triangle count] of every chunk of `delta`, sorted. */
function chunkSizes(delta) {
    return chunkTriangles(delta).map(([index, triangles]) => [index, triangles.length]);
}

/** view_proj * (point, 1), divided by w. */
function project(state, point) {
    const v = [...point, 1.0];
    const viewProj = state.view_proj;
    const clip = [0, 1, 2, 3].map((row) => [0, 1, 2, 3].reduce((sum, column) => sum + viewProj[column][row] * v[column], 0));
    return clip.slice(0, 3).map((c) => c / clip[3]);
}

/** Binary STL of triangles given as [normal, v0, v1, v2]. */
function binaryStl(triangles) {
    const bytes = new Uint8Array(84 + 50 * triangles.length);
    const view = new DataView(bytes.buffer);
    view.setUint32(80, triangles.length, true);
    triangles.forEach((triangle, k) => {
        triangle.flat().forEach((value, j) => view.setFloat32(84 + 50 * k + 4 * j, value, true));
    });
    return bytes;
}

/** z of (v1 - v0) x (v2 - v0): positive when the triangle faces +Z. */
function facingZ({ v0, v1, v2 }) {
    return (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);
}

/** `blocks` ([x, y, z, mask]) in the wire layout of a voxel stream DELTA. */
function wireBlocks(blocks) {
    const bytes = new Uint8Array(16 * blocks.length);
    const view = new DataView(bytes.buffer);
    blocks.forEach(([x, y, z, mask], k) => {
        view.setInt32(16 * k, x, true);
        view.setInt32(16 * k + 4, y, true);
        view.setInt32(16 * k + 8, z, true);
        view.setUint32(16 * k + 12, mask, true);
    });
    return bytes;
}

/** `groups` (VoxelGroupLike) in the wire layout of a voxel stream FULL. */
function wireGroups(groups) {
    const size = 16 + 8 * GROUP_PAGES;
    const bytes = new Uint8Array(size * groups.length);
    const view = new DataView(bytes.buffer);
    groups.forEach(({ point, values }, k) => {
        bytes.set(wireBlocks([[point.x, point.y, point.z, 0]]), size * k);
        values.forEach((word, page) => view.setBigUint64(size * k + 16 + 8 * page, word, true));
    });
    return bytes;
}

// ---------------------------------------------------------------- JS API

const CLASSES = [
    "CameraState", "CpuTesselator", "CpuTesselatorConfiguration", "GeometryDelta", "Mesh", "OrbitCamera", "PointI",
    "RobotTransforms", "Triangle", "Twist", "UrdfDescription", "UrdfRobot", "VoxelGroup", "WgpuRenderer",
    "WgpuRendererConfiguration",
];

function module_exports_its_classes() {
    // Besides what wasm-bindgen's --target web adds to load the module.
    const loader = ["default", "initSync", "__wasm"];
    const exported = Object.keys(rr).filter((name) => !loader.includes(name)).sort();
    check(same(exported, [...CLASSES].sort()), `module exports ${fmt(exported)}`);
    for (const name of CLASSES) {
        check(typeof rr[name] === "function", `r3v_renderer.${name} is no class`);
        check(rr[name].name === name, `${name} is named ${rr[name].name}`);
    }
}

function point_i_has_the_voxelizer_interface() {
    const p = new rr.PointI(4, -8, 2, U32_MAX);
    check(same([p.x, p.y, p.z, p.i], [4, -8, 2, U32_MAX]));
    p.x = 8;
    p.y = 4;
    p.z = -2;
    p.i = 1;
    check(same([p.x, p.y, p.z, p.i], [8, 4, -2, 1]));
    const extremes = new rr.PointI(-(2 ** 31), 2 ** 31 - 1, 0, U32_MAX);
    check(same([extremes.x, extremes.y], [-(2 ** 31), 2 ** 31 - 1]));
    // Converted the way wasm-bindgen converts every integer, as in
    // r3v-voxelizer: truncated and wrapped.
    const wrapped = new rr.PointI(1.9, 0, 0, -1);
    check(same([wrapped.x, wrapped.i], [1, U32_MAX]));
}

function value_classes_have_properties() {
    const twist = new rr.Twist();
    check(same(twist.linear, [0, 0, 0]) && same(twist.rotational, [0, 0, 0, 1]));
    twist.linear = [1, 2, 3];
    check(same(twist.linear, [1, 2, 3]));
    // Vectors are copies: changing one does not change the twist.
    twist.linear[0] = 42;
    check(twist.linear[0] === 1);
    check(same(new rr.Twist([1, 2, 3], new Float32Array([0, 0, 0, 1])).linear, [1, 2, 3]));

    const triangle = new rr.Triangle([0, 0, 0], [1, 0, 0], [0, 1, 0]);
    check(same(triangle.v1, [1, 0, 0]));
    triangle.v2 = [0, 2, 0];
    check(same(triangle.v2, [0, 2, 0]));

    const tesselatorConfiguration = new rr.CpuTesselatorConfiguration(0.5);
    check(tesselatorConfiguration.marching_cubes_enabled === false);
    tesselatorConfiguration.voxel_size = 0.25;
    tesselatorConfiguration.marching_cubes_enabled = true;
    check(tesselatorConfiguration.voxel_size === 0.25 && tesselatorConfiguration.marching_cubes_enabled === true);
    check(new rr.CpuTesselatorConfiguration(1, true).marching_cubes_enabled === true);
    const rendererConfiguration = new rr.WgpuRendererConfiguration(640, 480);
    check(same([rendererConfiguration.width, rendererConfiguration.height], [640, 480]));
    check(same(rendererConfiguration.background_color, [0, 0, 0]));
    check(rendererConfiguration.color_depth_range === 50);
    rendererConfiguration.background_color = [1, 0.5, 0];
    rendererConfiguration.color_depth_range = 10;
    check(same(rendererConfiguration.background_color, [1, 0.5, 0]));
    check(rendererConfiguration.color_depth_range === 10);
    const colored = new rr.WgpuRendererConfiguration(4, 4, [0, 0, 1], 5);
    check(same(colored.background_color, [0, 0, 1]) && colored.color_depth_range === 5);
    const coloring = {
        height_coloring_enabled: false, relative_to_robot: false, robot_height: 0, height_offset: 0, height_knee: 0.5,
        height_bands: 0,
    };
    const defaults = rendererConfiguration.terrain_coloring;
    close([defaults.height_gain], [0.35]);
    delete defaults.height_gain;
    check(same(Object.entries(defaults).sort(), Object.entries(coloring).sort()));
    rendererConfiguration.terrain_coloring = { height_coloring_enabled: true, height_bands: 8 };
    check(rendererConfiguration.terrain_coloring.height_coloring_enabled === true);
    check(rendererConfiguration.terrain_coloring.height_bands === 8);
    check(rendererConfiguration.terrain_coloring.height_knee === 0.5);
    const byHeight = new rr.WgpuRendererConfiguration(4, 4, undefined, undefined, { relative_to_robot: true });
    check(byHeight.terrain_coloring.relative_to_robot === true);

    const identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
    const state = new rr.CameraState(identity, [0, 0, 5], [0, 0, -1]);
    check(same(state.view_proj, identity));
    check(same([state.position, state.forward], [[0, 0, 5], [0, 0, -1]]));
}

async function value_classes_check_their_arguments() {
    await throws(() => new rr.Twist([1, 2]), TypeError, "linear must be an array of 3 numbers");
    await throws(() => new rr.Twist([0, 0, 0], [0, 0, 0, "1"]), TypeError, "rotational[3] is not a number");
    await throws(() => new rr.Triangle([0, 0, 0], [1, 0, 0]), TypeError, "v2");
    await throws(() => { new rr.Triangle([0, 0, 0], [1, 0, 0], [0, 1, 0]).v0 = 5; }, TypeError, "v0");
    await throws(() => new rr.CameraState([[1, 0, 0, 0]], [0, 0, 5], [0, 0, -1]), TypeError, "view_proj");
    await throws(() => new rr.OrbitCamera("origin"), TypeError, "target");
}

async function classes_without_constructor_can_not_be_used() {
    const uses = [
        [rr.GeometryDelta, (o) => o.length],
        [rr.RobotTransforms, (o) => o.links],
        [rr.UrdfDescription, (o) => o.name],
        [rr.UrdfRobot, (o) => o.last_transform()],
        [rr.WgpuRenderer, (o) => o.configure({ width: 1, height: 1 })],
    ];
    for (const [cls, use] of uses) {
        await throws(() => use(new cls()), Error);
    }
}

async function freed_objects_can_not_be_used() {
    const point = new rr.PointI(1, 2, 3, 4);
    point.free();
    await throws(() => point.x, Error);
    const triangle = new rr.Triangle([0, 0, 0], [1, 0, 0], [0, 1, 0]);
    triangle[Symbol.dispose]();
    await throws(() => new rr.Mesh([triangle]), Error);
}

// ---------------------------------------------------------------- camera

function camera_default_looks_down_negative_z() {
    const camera = new rr.OrbitCamera();
    close(camera.target, [0, 0, 0]);
    close(camera.distance, 5);
    close([camera.yaw, camera.pitch], [0, 0]);
    close([camera.near, camera.far], [0.1, 100]);
    check(camera.new_uniform_available);
    close(camera.forward(), [0, 0, -1]);
    const state = camera.get_state(1.0);
    close(state.position, [0, 0, 5]);
    close(state.forward, [0, 0, -1]);
}

function camera_new_takes_degrees() {
    const camera = new rr.OrbitCamera([1, 2, 3], 2, 90, 0);
    close(camera.yaw, HALF_PI);
    const state = camera.get_state(1.0);
    close(state.position, [3, 2, 3]);
    close(state.forward, [-1, 0, 0]);
    // Left out arguments take their defaults.
    close(new rr.OrbitCamera([1, 2, 3]).distance, 5);
}

function camera_view_proj_is_column_major() {
    const state = new rr.OrbitCamera().get_state(2.0);
    const [x, y, z] = project(state, [0, 0, 0]);
    close([x, y], [0, 0]);
    check(z > 0 && z < 1);
    check(project(state, [1, 0, 0])[0] > 0);
    check(project(state, [0, 1, 0])[1] > 0);
}

function camera_mutations_match_rust() {
    let camera = new rr.OrbitCamera();
    camera.new_uniform_available = false;
    camera.rotate(0.5, 0.25);
    close([camera.yaw, camera.pitch], [0.5, 0.25]);
    check(camera.new_uniform_available);
    camera.rotate(0, 10);
    close(camera.pitch, SAFE_PITCH);
    camera.zoom(-100);
    close(camera.distance, 0.1);

    camera = new rr.OrbitCamera();
    camera.pan(1, 2);
    close(camera.target, [1, 2, 0]);
    camera.look_at([4, 5, 6], 0, 90, 90);
    close(camera.target, [4, 5, 6]);
    close(camera.distance, 0.1);
    close([camera.yaw, camera.pitch], [HALF_PI, SAFE_PITCH]);
}

function camera_fields_are_writable() {
    const camera = new rr.OrbitCamera();
    camera.target = [1, 0, 0];
    camera.distance = 2;
    camera.yaw = HALF_PI;
    close(camera.get_state(1.0).position, [3, 0, 0]);
}

function camera_with_clip_planes_returns_a_copy() {
    const camera = new rr.OrbitCamera();
    const clipped = camera.with_clip_planes(0.5, 50);
    close([clipped.near, clipped.far], [0.5, 50]);
    close([camera.near, camera.far], [0.1, 100]);
}

async function camera_get_state_checks_arguments() {
    const camera = new rr.OrbitCamera();
    for (const aspectRatio of [0, -1, NaN, Infinity]) {
        await throws(() => camera.get_state(aspectRatio), RangeError, "aspect ratio");
    }
    for (const [near, far] of [[0, 100], [1, 1], [0.1, Infinity]]) {
        await throws(() => camera.with_clip_planes(near, far).get_state(1.0), RangeError, "clip planes");
    }
}

// ------------------------------------------------------------------- stl

function stl_read_ascii_bytes() {
    const ascii = "solid t\nfacet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n"
        + "  vertex 0 1 0\n endloop\nendfacet\nendsolid t\n";
    const bytes = new TextEncoder().encode(ascii);
    for (const input of [bytes, bytes.buffer]) {
        const triangles = rr.Mesh.read_stl_bytes(input).triangles;
        check(triangles.length === 1);
        check(triangles[0] instanceof rr.Triangle);
        check(same([triangles[0].v0, triangles[0].v1, triangles[0].v2], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]));
    }
}

function stl_read_binary_bytes() {
    // Declared to face -Z, so it is wound the other way round.
    const bytes = binaryStl([[[0, 0, -1], [0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [2, 0, 0], [0, 2, 0]]]);
    const [down, up] = rr.Mesh.read_stl_bytes(bytes).triangles;
    check(facingZ(down) < 0, `${fmt([down.v0, down.v1, down.v2])} does not face -Z`);
    check(facingZ(up) > 0, `${fmt([up.v0, up.v1, up.v2])} does not face +Z`);
}

async function stl_read_rejects_bad_input() {
    await throws(() => rr.Mesh.read_stl_bytes(new Uint8Array(10)), Error, "STL");
    for (const input of ["solid", null, [1, 2, 3], new Float32Array(4)]) {
        await throws(() => rr.Mesh.read_stl_bytes(input), TypeError, "Uint8Array");
    }
}

async function stl_triangles_are_copies() {
    const other = new rr.Triangle([0, 0, 0], [1, 0, 0], [0, 0, 7]);
    // Triangles and plain objects alike.
    const mesh = new rr.Mesh([FRONT_TRIANGLE, { v0: [0, 0, 0], v1: [1, 0, 0], v2: [0, 0, 7] }]);
    const triangles = mesh.triangles;
    check(same(triangles.map((t) => [t.v0, t.v1, t.v2]), [FRONT_TRIANGLE, other].map((t) => [t.v0, t.v1, t.v2])));
    // Changing a copy does not change the mesh, assigning does.
    triangles[0].v0 = [42, 0, 0];
    check(same(mesh.triangles[0].v0, FRONT_TRIANGLE.v0));
    mesh.triangles = triangles.map((t) => ({ v0: t.v0.map((c) => 3 * c), v1: t.v1.map((c) => 3 * c), v2: t.v2.map((c) => 3 * c) }));
    close(mesh.triangles[1].v2, [0, 0, 21]);
    check(new rr.Mesh([]).triangles.length === 0);
    await throws(() => new rr.Mesh([[0, 0, 0]]), TypeError, "triangles[0].v0");
    await throws(() => new rr.Mesh(FRONT_TRIANGLE), TypeError, "triangles is not an array");
}

function mesh_from_geometry_makes_primitives() {
    const box = rr.Mesh.from_geometry({ type: "box", size: [1, 2, 4] }).triangles;
    check(box.length === 12, `a box has ${box.length} triangles`);
    const extent = (triangles, axis) => {
        const values = triangles.flatMap((t) => [t.v0[axis], t.v1[axis], t.v2[axis]]);
        return [Math.min(...values), Math.max(...values)];
    };
    close([0, 1, 2].map((axis) => extent(box, axis)), [[-0.5, 0.5], [-1, 1], [-2, 2]]);
    // Cylinders and capsules along Z, as in URDF.
    const cylinder = rr.Mesh.from_geometry({ type: "cylinder", radius: 0.5, length: 2 }).triangles;
    close(extent(cylinder, 2), [-1, 1]);
    close(extent(cylinder, 0), [-0.5, 0.5]);
    const capsule = rr.Mesh.from_geometry({ type: "capsule", radius: 0.5, length: 2 }).triangles;
    close(extent(capsule, 2), [-1.5, 1.5]);
    const sphere = rr.Mesh.from_geometry({ type: "sphere", radius: 2 }).triangles;
    close([0, 1, 2].map((axis) => extent(sphere, axis)), [[-2, 2], [-2, 2], [-2, 2]], 1e-3);
    // What UrdfDescription returns works as it is.
    const arm = rr.UrdfDescription.read_str(ROBOT_URDF).links.find((link) => link.name === "arm");
    check(rr.Mesh.from_geometry(arm.visuals[0].geometry).triangles.length === 12);
}

async function mesh_from_geometry_rejects_bad_input() {
    await throws(() => rr.Mesh.from_geometry({ type: "mesh", filename: "a.stl", scale: null }), RangeError,
        "read_stl_bytes");
    await throws(() => rr.Mesh.from_geometry({ type: "cone", radius: 1 }), RangeError, "unknown geometry type");
    await throws(() => rr.Mesh.from_geometry({ type: "box", size: [1, 0, 1] }), RangeError, "geometry.size");
    await throws(() => rr.Mesh.from_geometry({ type: "sphere", radius: -1 }), RangeError, "geometry.radius");
    await throws(() => rr.Mesh.from_geometry({ type: "cylinder", radius: 1, length: NaN }), RangeError,
        "geometry.length");
    await throws(() => rr.Mesh.from_geometry({ type: "cylinder", radius: 1 }), TypeError, "geometry.length");
    await throws(() => rr.Mesh.from_geometry({ size: [1, 1, 1] }), TypeError, "geometry.type");
    await throws(() => rr.Mesh.from_geometry(null), TypeError, "geometry");
}

// ------------------------------------------------------------ tesselator

async function tesselator_requires_configure() {
    const tesselator = new rr.CpuTesselator();
    await throws(() => tesselator.update_input_geometry([new rr.PointI(0, 0, 0, 1)]), Error, "configure");
    await throws(() => tesselator.get_output_geometry_delta(), Error, "configure");
}

async function tesselator_checks_voxel_size() {
    const tesselator = new rr.CpuTesselator();
    for (const voxelSize of [0, -1, NaN, Infinity]) {
        await throws(() => tesselator.configure(new rr.CpuTesselatorConfiguration(voxelSize)), RangeError, "voxel size");
    }
    await throws(() => tesselator.configure({}), TypeError, "configuration.voxel_size");
    await throws(() => tesselator.update_input_geometry([]), Error, "configure");
    // A plain object works too.
    tesselator.configure({ voxel_size: 1 });
    tesselator.update_input_geometry([]);
}

async function tesselator_rejects_unaligned_blocks() {
    const tesselator = makeTesselator(1.0);
    for (const unaligned of [new rr.PointI(1, 0, 0, 1), new rr.PointI(0, 2, 0, 1), new rr.PointI(0, 0, -1, 1)]) {
        // A valid block first: none of them may be applied.
        await throws(() => tesselator.update_input_geometry([new rr.PointI(4, 4, 2, 1), unaligned]), RangeError, "blocks[1]");
    }
    check(tesselator.get_output_geometry_delta() === undefined);
}

async function tesselator_full_block_is_a_box() {
    const tesselator = makeTesselator(0.5);
    // Inside its chunk, so the neighbouring chunks stay untouched.
    const block = new rr.PointI(4, 4, 2, U32_MAX);
    tesselator.update_input_geometry([block]);
    const delta = tesselator.get_output_geometry_delta();
    check(delta instanceof rr.GeometryDelta);
    check(delta.length === 1);
    const chunk = delta.chunk(0);
    check(same(chunk.index, [0, 0, 0]));
    // Two triangles for each of the six faces, as plain objects.
    check(chunk.triangles.length === 12);
    check(Object.getPrototypeOf(chunk.triangles[0]) === Object.prototype);
    check(same(structuredClone(chunk), chunk));
    // Voxels 4..8 x 4..8 x 2..4 at 0.5 world units each.
    const [lo, hi] = [[2, 2, 1], [4, 4, 2]];
    for (const triangle of chunk.triangles) {
        for (const corner of [triangle.v0, triangle.v1, triangle.v2]) {
            check([0, 1, 2].every((a) => lo[a] - 1e-4 <= corner[a] && corner[a] <= hi[a] + 1e-4), fmt(triangle));
        }
    }
    await throws(() => delta.chunk(1), RangeError, "chunk 1");
    await throws(() => delta.chunk(-1), RangeError);
    await throws(() => delta.chunk("0"), TypeError);

    // Nothing changed since, sending the same block changes nothing either.
    check(tesselator.get_output_geometry_delta() === undefined);
    tesselator.update_input_geometry([block]);
    check(tesselator.get_output_geometry_delta() === undefined);

    // Clearing it leaves the chunk without triangles.
    block.i = 0;
    tesselator.update_input_geometry([block]);
    const cleared = tesselator.get_output_geometry_delta();
    check(cleared.length === 1 && cleared.chunk(0).triangles.length === 0);
}

function tesselator_culls_chunks_out_of_view() {
    const tesselator = makeTesselator(0.5);
    // Inside their chunks, 20 chunks apart, so no neighbouring chunks come along.
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX), new rr.PointI(324, 4, 2, U32_MAX)]);
    // Close to the far block, with a far plane well short of the other one.
    const camera = new rr.OrbitCamera([163, 2.5, 1.5], 10, 30, 30).with_clip_planes(0.1, 30);
    const state = camera.get_state(1.0);
    const indices = (delta) => Array.from({ length: delta.length }, (_, k) => Array.from(delta.chunk(k).index));
    check(same(indices(tesselator.get_output_geometry_delta(state)), [[320, 0, 0]]));
    // The chunk out of view stays changed for a call without a camera.
    check(tesselator.get_output_geometry_delta(state) === undefined);
    check(same(indices(tesselator.get_output_geometry_delta()), [[0, 0, 0]]));
    check(tesselator.get_output_geometry_delta(null) === undefined);
}

async function tesselator_toggles_marching_cubes() {
    const tesselator = makeTesselator(1.0);
    check(tesselator.marching_cubes_enabled() === false);
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX)]);
    check(tesselator.get_output_geometry_delta().chunk(0).triangles.length === 12);

    // Switching it on tesselates the chunk again, smoothed: marching cubes puts
    // vertices between voxel corners.
    tesselator.set_marching_cubes_enabled(true);
    check(tesselator.marching_cubes_enabled() === true);
    const delta = tesselator.get_output_geometry_delta();
    check(delta.length === 1);
    const triangles = delta.chunk(0).triangles;
    check(triangles.length !== 0 && triangles.length !== 12, `${triangles.length} triangles`);
    const corners = triangles.flatMap((triangle) => [...triangle.v0, ...triangle.v1, ...triangle.v2]);
    check(corners.some((corner) => corner !== Math.floor(corner)));
    tesselator.set_marching_cubes_enabled(true);
    check(tesselator.get_output_geometry_delta() === undefined);

    // The configuration switches it too, off when left out.
    tesselator.configure({ voxel_size: 1, marching_cubes_enabled: true });
    check(tesselator.marching_cubes_enabled() === true);
    tesselator.configure({ voxel_size: 1 });
    check(tesselator.marching_cubes_enabled() === false);
    check(tesselator.get_output_geometry_delta().chunk(0).triangles.length === 12);
    await throws(() => tesselator.configure({ voxel_size: 1, marching_cubes_enabled: 1 }), TypeError,
        "configuration.marching_cubes_enabled is not a boolean");
}

function tesselator_takes_voxelizer_points() {
    const tesselator = makeTesselator(1.0);
    // Anything with x, y, z and i properties, also mixed.
    tesselator.update_input_geometry([
        new VoxelizerPointI(4, 4, 2, U32_MAX),
        new rr.PointI(8, 4, 2, U32_MAX),
        { x: 4, y: 8, z: 2, i: U32_MAX },
        new VoxelizerPointI(8, 8, 2, U32_MAX),
    ]);
    const delta = tesselator.get_output_geometry_delta();
    // Four blocks side by side make one box, away from the chunk's sides
    // (blocks on a side touch the neighbouring chunk too).
    check(delta.length === 1 && delta.chunk(0).triangles.length === 12);
    tesselator.update_input_geometry([]);
    check(tesselator.get_output_geometry_delta() === undefined);
}

async function tesselator_rejects_other_objects() {
    const tesselator = makeTesselator(1.0);
    await throws(() => tesselator.update_input_geometry([new rr.PointI(0, 0, 0, 1), [0, 0, 0, 1]]), TypeError,
        "blocks[1].x is not a number");
    await throws(() => tesselator.update_input_geometry([null]), TypeError, "blocks[0] is not an object");
    await throws(() => tesselator.update_input_geometry(5), TypeError, "blocks is not an array");
    await throws(() => tesselator.update_input_geometry([{ x: 0, y: 0, z: 0, i: -1 }]), RangeError, "blocks[0].i");
    await throws(() => tesselator.update_input_geometry([{ x: 0.5, y: 0, z: 0, i: 1 }]), RangeError, "blocks[0].x");
    await throws(() => tesselator.update_input_geometry([{ x: 2 ** 31, y: 0, z: 0, i: 1 }]), RangeError, "blocks[0].x");
    check(tesselator.get_output_geometry_delta() === undefined);
}

async function voxel_group_has_the_voxelizer_interface() {
    const values = new BigUint64Array(GROUP_PAGES);
    values[5] = U64_MAX;
    const group = new rr.VoxelGroup(new rr.PointI(1, -2, 3, 0), values);
    check(group.point instanceof rr.PointI);
    check(same([group.point.x, group.point.y, group.point.z, group.point.i], [1, -2, 3, 0]));
    check(group.values instanceof BigUint64Array && group.values.length === GROUP_PAGES);
    check(group.values[5] === U64_MAX);
    // Copies both ways.
    values[6] = 1n;
    group.values[7] = 1n;
    check(group.values[6] === 0n && group.values[7] === 0n);
    // Any PointILike works as the key.
    const plain = new rr.VoxelGroup({ x: 1, y: -2, z: 3, i: 0 }, values);
    check(plain.point.x === 1 && plain.values[6] === 1n);

    await throws(() => new rr.VoxelGroup(new rr.PointI(0, 0, 0, 0), new BigUint64Array(GROUP_PAGES - 1)), RangeError,
        "values holds 4095 words, a group holds 4096");
    await throws(() => new rr.VoxelGroup(new rr.PointI(0, 0, 0, 0), new BigUint64Array(GROUP_PAGES + 1)), RangeError,
        "values holds 4097 words");
    await throws(() => new rr.VoxelGroup(new rr.PointI(0, 0, 0, 0), new Array(GROUP_PAGES).fill(0)), TypeError,
        "values is not a BigUint64Array");
    await throws(() => new rr.VoxelGroup(new rr.PointI(0, 0, 0, 0), new BigInt64Array(GROUP_PAGES)), TypeError,
        "values is not a BigUint64Array");
    await throws(() => new rr.VoxelGroup(null, values), TypeError, "point is not an object");
    await throws(() => new rr.VoxelGroup({ x: 0.5, y: 0, z: 0, i: 0 }, values), RangeError, "point.x");
}

async function tesselator_replace_requires_configure() {
    const tesselator = new rr.CpuTesselator();
    await throws(() => tesselator.replace_input_geometry(voxelGroups([[1, 2, 3]])), Error, "configure");
    await throws(() => tesselator.replace_input_geometry([]), Error, "configure");
}

function tesselator_replace_matches_update() {
    const updated = makeTesselator(0.5);
    updated.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX)]);
    const expected = chunkTriangles(updated.get_output_geometry_delta());
    check(same(expected.map(([, triangles]) => triangles.length), [12]));

    // Groups of this module, of r3v-voxelizer (stand-ins here) or plain
    // objects.
    const voxels = blockVoxels(4, 4, 2);
    const kinds = [
        voxelGroups(voxels),
        voxelGroups(voxels, (point, values) => new VoxelizerVoxelGroup(new VoxelizerPointI(point.x, point.y, point.z, 0),
            values)),
        voxelGroups(voxels, (point, values) => ({ point: { x: point.x, y: point.y, z: point.z, i: 0 }, values })),
    ];
    for (const groups of kinds) {
        const tesselator = makeTesselator(0.5);
        tesselator.replace_input_geometry(groups);
        check(same(chunkTriangles(tesselator.get_output_geometry_delta()), expected));
        // The same voxels again change nothing.
        tesselator.replace_input_geometry(kinds[0]);
        check(tesselator.get_output_geometry_delta() === undefined);
        updated.replace_input_geometry(groups);
        check(updated.get_output_geometry_delta() === undefined);
    }

    // Groups sharing a key add up, the i of a key is ignored.
    const tesselator = makeTesselator(1.0);
    const [first] = voxelGroups([[1, 1, 1]]);
    const [second] = voxelGroups([[9, 9, 9]]);
    tesselator.replace_input_geometry([first, { point: { x: 0, y: 0, z: 0, i: 7 }, values: second.values }]);
    check(same(chunkSizes(tesselator.get_output_geometry_delta()), [[[0, 0, 0], 24]]));
}

function tesselator_replace_clears_old_voxels() {
    const tesselator = makeTesselator(1.0);
    // Inside their chunks, so no neighbouring chunks come along.
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX), new rr.PointI(68, 4, 2, U32_MAX)]);
    check(tesselator.get_output_geometry_delta().length === 2);

    tesselator.replace_input_geometry(voxelGroups([...blockVoxels(36, 4, 2), ...blockVoxels(68, 4, 2)]));
    check(same(chunkSizes(tesselator.get_output_geometry_delta()), [[[0, 0, 0], 0], [[32, 0, 0], 12]]));
    check(tesselator.get_output_geometry_delta() === undefined);

    tesselator.replace_input_geometry([]);
    check(same(chunkSizes(tesselator.get_output_geometry_delta()), [[[32, 0, 0], 0], [[64, 0, 0], 0]]));
    tesselator.replace_input_geometry([]);
    check(tesselator.get_output_geometry_delta() === undefined);
}

async function tesselator_replace_rejects_bad_groups() {
    const tesselator = makeTesselator(1.0);
    const block = voxelGroups(blockVoxels(4, 4, 2));
    tesselator.replace_input_geometry(block);
    tesselator.get_output_geometry_delta();
    // Errors leave the voxels alone, which every one of these would clear.
    const [group] = voxelGroups([[0, 0, 0]]);
    const zero = { x: 0, y: 0, z: 0, i: 0 };
    await throws(() => tesselator.replace_input_geometry(5), TypeError, "groups is not an array");
    await throws(() => tesselator.replace_input_geometry([group, null]), TypeError, "groups[1] is not an object");
    await throws(() => tesselator.replace_input_geometry([{ values: group.values }]), TypeError,
        "groups[0].point is not an object");
    await throws(() => tesselator.replace_input_geometry([{ point: { x: 0, y: 0, z: 0, i: -1 }, values: group.values }]),
        RangeError, "groups[0].point.i");
    await throws(() => tesselator.replace_input_geometry([group, { point: zero, values: [0n, 0n] }]), TypeError,
        "groups[1].values is not a BigUint64Array");
    await throws(() => tesselator.replace_input_geometry([group, { point: zero, values: new BigUint64Array(3) }]),
        RangeError, "groups[1].values holds 3 words, a group holds 4096");
    for (const key of [[2 ** 25, 0, 0], [0, -(2 ** 25) - 1, 0], [0, 0, 2 ** 31 - 1], [-(2 ** 31), 0, 0]]) {
        const [x, y, z] = key;
        await throws(() => tesselator.replace_input_geometry([group, new rr.VoxelGroup({ x, y, z, i: 0 },
            new BigUint64Array(GROUP_PAGES))]), RangeError, "groups[1] has key");
    }
    check(tesselator.get_output_geometry_delta() === undefined);
    // The ends of the key range are fine.
    for (const [x, y, z] of [[2 ** 25 - 1, 0, 0], [0, -(2 ** 25), 2 ** 25 - 1]]) {
        tesselator.replace_input_geometry([...block, { point: { x, y, z, i: 0 }, values: new BigUint64Array(GROUP_PAGES) }]);
    }
    check(tesselator.get_output_geometry_delta() === undefined);
}

async function tesselator_takes_wire_blocks() {
    const expected = makeTesselator(0.5);
    expected.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX), new rr.PointI(-8, 0, -2, 5)]);
    const tesselator = makeTesselator(0.5);
    tesselator.update_input_bytes(wireBlocks([[4, 4, 2, U32_MAX], [-8, 0, -2, 5]]));
    check(same(chunkTriangles(tesselator.get_output_geometry_delta()),
        chunkTriangles(expected.get_output_geometry_delta())));
    // Errors apply none of the blocks.
    await throws(() => tesselator.update_input_bytes(new Uint8Array(20)), RangeError, "16 byte blocks");
    await throws(() => tesselator.update_input_bytes(wireBlocks([[0, 0, 0, 0], [1, 0, 0, 1]])), RangeError,
        "blocks[1]");
    check(tesselator.get_output_geometry_delta() === undefined);
    tesselator.update_input_bytes(new Uint8Array(0));
    check(tesselator.get_output_geometry_delta() === undefined);
    await throws(() => new rr.CpuTesselator().update_input_bytes(wireBlocks([[0, 0, 0, 1]])), Error, "configure");
}

async function tesselator_replace_takes_wire_groups() {
    const groups = voxelGroups([...blockVoxels(4, 4, 2), ...blockVoxels(68, 4, -64)]);
    const expected = makeTesselator(1.0);
    expected.replace_input_geometry(groups);
    const tesselator = makeTesselator(1.0);
    tesselator.update_input_geometry([new rr.PointI(200, 200, 200, U32_MAX)]);
    tesselator.replace_input_bytes(wireGroups(groups));
    // The voxels held before are gone (their chunk comes out empty), as with
    // replace_input_geometry.
    const filled = (delta) => chunkTriangles(delta).filter(([, triangles]) => triangles.length > 0);
    check(same(filled(tesselator.get_output_geometry_delta()), filled(expected.get_output_geometry_delta())));
    // Errors apply none of the groups.
    const bytes = wireGroups(groups);
    await throws(() => tesselator.replace_input_bytes(bytes.subarray(1)), RangeError, "32784 byte groups");
    const bad = wireGroups([...groups, { point: { x: 2 ** 25, y: 0, z: 0 }, values: new BigUint64Array(GROUP_PAGES) }]);
    await throws(() => tesselator.replace_input_bytes(bad), RangeError, "groups[2] has key");
    check(tesselator.get_output_geometry_delta() === undefined);
    tesselator.replace_input_bytes(new Uint8Array(0));
    check(chunkTriangles(tesselator.get_output_geometry_delta()).every(([, triangles]) => triangles.length === 0));
}

// -------------------------------------------------------------- renderer

async function renderer_configure_checks_size() {
    const renderer = await makeRenderer(8, 8);
    for (const [width, height] of [[0, 8], [8, 0], [8193, 8], [8, 8193]]) {
        await throws(() => renderer.configure(new rr.WgpuRendererConfiguration(width, height)), RangeError, "frame size");
    }
    await throws(() => renderer.configure({ width: -1, height: 8 }), RangeError, "configuration.width");
    await throws(() => renderer.configure({ width: 8, height: 1.5 }), RangeError, "configuration.height");
    await throws(() => renderer.configure(null), TypeError, "configuration");
    // A plain object works too.
    renderer.configure({ width: 8192, height: 1 });
}

async function renderer_configure_checks_colors() {
    const renderer = await makeRenderer(8, 8);
    for (const color_depth_range of [0, -1, NaN, Infinity]) {
        await throws(() => renderer.configure({ width: 8, height: 8, color_depth_range }), RangeError, "color depth range");
    }
    for (const background_color of [[-0.1, 0, 0], [0, 1.1, 0], [0, 0, NaN]]) {
        await throws(() => renderer.configure({ width: 8, height: 8, background_color }), RangeError, "background color");
    }
    await throws(() => renderer.configure({ width: 8, height: 8, background_color: [0, 0] }), TypeError,
        "configuration.background_color");
    await throws(() => renderer.configure({ width: 8, height: 8, color_depth_range: "5" }), TypeError,
        "configuration.color_depth_range");
}

async function renderer_configure_checks_terrain_coloring() {
    const renderer = await makeRenderer(8, 8);
    const configure = (terrain_coloring) => renderer.configure({ width: 8, height: 8, terrain_coloring });
    for (const bad of [0, -1, NaN, Infinity]) {
        await throws(() => configure({ height_knee: bad }), RangeError, "height knee");
        await throws(() => configure({ height_gain: bad }), RangeError, "height gain");
    }
    for (const bad of [NaN, Infinity, -Infinity]) {
        await throws(() => configure({ height_offset: bad }), RangeError, "height offset");
        await throws(() => configure({ robot_height: bad }), RangeError, "robot height");
    }
    await throws(() => configure({ height_knee: "2" }), TypeError, "configuration.terrain_coloring.height_knee");
    await throws(() => configure({ height_coloring_enabled: 1 }), TypeError,
        "configuration.terrain_coloring.height_coloring_enabled");
    await throws(() => configure({ height_bands: 1.5 }), RangeError, "configuration.terrain_coloring.height_bands");
    await throws(() => configure("height"), TypeError, "configuration.terrain_coloring");
    configure({});
}

async function renderer_clears_to_background_color() {
    const [w, h] = [8, 8];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera();
    renderer.configure(new rr.WgpuRendererConfiguration(w, h, [1, 0, 0]));
    const frame = await renderNow(renderer, camera, w, h);
    check(pixelIs(frame, w, 0, 0, [0, 0, 255]));
    check(pixelIs(frame, w, w - 1, h - 1, [0, 0, 255]));

    // At the same size it applies to the next frame; components are sRGB.
    renderer.configure({ width: w, height: h, background_color: [0, 0.5, 1] });
    check(pixelIs(await renderNow(renderer, camera, w, h), w, w / 2, h / 2, [255, 128, 0]));
}

async function renderer_color_depth_range_recolors_voxels() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    const centre = 4 * ((h / 2) * w + w / 2);
    // Near the start of the 50 m range: turbo's blue (BGRA).
    let frame = await renderNow(renderer, camera, w, h);
    check(frame[centre] > frame[centre + 2]);

    // The block is beyond a 5 m range: turbo's red end.
    renderer.configure({ width: w, height: h, color_depth_range: 5 });
    frame = await renderNow(renderer, camera, w, h);
    check(frame[centre + 2] > frame[centre]);
}

async function renderer_height_coloring_recolors_voxels() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    const centre = 4 * ((h / 2) * w + w / 2);
    const depth = await renderNow(renderer, camera, w, h);
    const rendered = (terrain_coloring) => {
        renderer.configure({ width: w, height: h, terrain_coloring });
        return renderNow(renderer, camera, w, h);
    };
    const byHeight = { height_coloring_enabled: true };

    let frame = await rendered(byHeight);
    check(frame[centre + 2] > frame[centre]);
    frame = await rendered({ ...byHeight, robot_height: 11 });
    check(frame[centre + 2] > frame[centre]);
    const fromRobot = { ...byHeight, relative_to_robot: true, robot_height: 11 };
    frame = await rendered(fromRobot);
    check(frame[centre] > frame[centre + 2]);
    frame = await rendered({ ...fromRobot, height_offset: -10 });
    check(frame[centre + 2] > frame[centre]);
    check(same([...await rendered({ height_knee: 2 })], [...depth]));
}

async function renderer_render_checks_arguments() {
    const renderer = await rr.WgpuRenderer.create();
    const state = new rr.OrbitCamera().get_state(1.0);
    await throws(() => renderer.render(state, new Uint8Array(64)), Error, "configure");
    renderer.configure(new rr.WgpuRendererConfiguration(4, 4));
    await throws(() => renderer.render(state, new Uint8Array(63)), RangeError, "64 bytes");
    for (const out of [new Float32Array(64), new Array(64).fill(0), "x".repeat(64), null]) {
        await throws(() => renderer.render(state, out), TypeError, "Uint8Array");
    }
    await throws(() => renderer.render(new rr.OrbitCamera(), new Uint8Array(64)), TypeError, "camera_state.view_proj");
    // The errors are rejections, render never throws.
    const rejected = renderer.render(state, new Uint8Array(1));
    check(rejected instanceof Promise);
    await throws(() => rejected, RangeError);
    await renderer.render(state, new Uint8Array(64));
}

async function renderer_writes_any_byte_array() {
    const renderer = await makeRenderer(4, 4);
    renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const state = new rr.OrbitCamera().get_state(1.0);
    await renderer.render(state, new Uint8Array(64));
    // A view on a part of a larger buffer only writes that part.
    const backing = new Uint8Array(96).fill(0xab);
    const view = new Uint8Array(backing.buffer, 16, 64);
    for (const out of [new Uint8Array(64), new Uint8ClampedArray(64), Buffer.alloc(64), view]) {
        await renderer.render(state, out);
        check(lit(out, 4, 2, 2), `nothing rendered into ${out.constructor.name}`);
    }
    check(backing.subarray(0, 16).every((b) => b === 0xab) && backing.subarray(80).every((b) => b === 0xab));
    // A larger array is fine, only the frame is written.
    const larger = new Uint8Array(80).fill(0xab);
    await renderer.render(state, larger);
    check(larger.subarray(64).every((b) => b === 0xab));
}

async function renderer_render_rgba_swaps_channels() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    addBlock(renderer, 1.0, 4, 4, 2);
    const state = new rr.OrbitCamera([6, 6, 3], 10).get_state(w / h);
    const bgra = new Uint8Array(w * h * 4);
    const rgba = new Uint8ClampedArray(w * h * 4);
    await renderer.render(state, bgra);
    await renderer.render(state, bgra);
    // The same scene once more.
    await renderer.render_rgba(state, rgba);
    let colored = false;
    for (let p = 0; p < bgra.length; p += 4) {
        check(rgba[p] === bgra[p + 2] && rgba[p + 1] === bgra[p + 1] && rgba[p + 2] === bgra[p]
            && rgba[p + 3] === bgra[p + 3], `pixel ${p / 4}: BGRA ${bgra.subarray(p, p + 4)}, RGBA ${rgba.subarray(p, p + 4)}`);
        colored ||= bgra[p] !== bgra[p + 2];
    }
    check(colored, "every pixel has blue = red, the swap can not be seen");
}

async function renderer_first_frame_is_zeros() {
    const renderer = await makeRenderer(16, 16);
    const state = new rr.OrbitCamera().get_state(1.0);
    const frame = new Uint8Array(16 * 16 * 4).fill(0xab);
    await renderer.render(state, frame);
    check(frame.every((b) => b === 0));
    // The next one is the cleared first frame: black, opaque.
    await renderer.render(state, frame);
    check(!lit(frame, 16, 8, 8));
    check(frame[3] === 255);
}

async function renderer_draws_voxels() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    // Voxels 4..8 x 4..8 x 2..4.
    const tesselator = addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    const frame = await renderNow(renderer, camera, w, h);
    check(lit(frame, w, w / 2, h / 2));
    check(!lit(frame, w, 0, 0));
    check(!lit(frame, w, w - 1, h - 1));

    // Clearing the block clears the frame.
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, 0)]);
    renderer.update_geometry(tesselator.get_output_geometry_delta());
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
}

async function renderer_draws_only_replaced_voxels() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    // Voxels 4..8 x 4..8 x 2..4.
    const tesselator = addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    const block = await renderNow(renderer, camera, w, h);
    check(lit(block, w, w / 2, h / 2));

    const outOfView = voxelGroups(blockVoxels(400, 400, 400));
    const inView = voxelGroups(blockVoxels(4, 4, 2), (point, values) => new VoxelizerVoxelGroup(point, values));
    for (const groups of [outOfView, inView, []]) {
        tesselator.replace_input_geometry(groups);
        renderer.update_geometry(tesselator.get_output_geometry_delta());
        const frame = await renderNow(renderer, camera, w, h);
        if (groups === inView) {
            check(same([...frame], [...block]));
        } else {
            for (let pixel = 0; pixel < w * h; ++pixel) {
                check(!lit(frame, w, pixel % w, Math.floor(pixel / w)));
            }
        }
    }
}

async function renderer_update_geometry_takes_the_delta() {
    const renderer = await makeRenderer(4, 4);
    const tesselator = makeTesselator(1.0);
    tesselator.update_input_geometry([new rr.PointI(0, 0, 0, 1)]);
    const delta = tesselator.get_output_geometry_delta();
    renderer.update_geometry(delta);
    for (const use of [() => renderer.update_geometry(delta), () => delta.length, () => delta.chunk(0)]) {
        await throws(use, Error, "update_geometry");
    }
    await throws(() => renderer.update_geometry(null), Error);
    await throws(() => renderer.update_geometry({ length: 0 }), Error);
}

async function renderer_draws_assets() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    const ids = renderer.upload_asset(mesh, 2);
    check(Array.isArray(ids) && same(ids, [0, 1]));
    check(same(renderer.upload_asset(mesh, 1), [2]));
    renderer.set_asset_visibility(2, false);

    const camera = new rr.OrbitCamera();
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    check(!lit(await renderNow(renderer, camera, w, h), w, 0, 0));

    for (const instance of ids) {
        renderer.set_asset_visibility(instance, false);
    }
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    renderer.set_asset_visibility(ids[1], true);
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));

    renderer.set_asset_transform(ids[1], new rr.Twist([100, 0, 0]));
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    // Turned half a turn around Y it shows its back, which is culled. A plain
    // object, e.g. a twist of RobotTransforms, works too.
    renderer.set_asset_transform(ids[1], { linear: [0, 0, 0], rotational: [0, 1, 0, 0] });
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    renderer.set_asset_transform(ids[1], IDENTITY);
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
}

async function renderer_colors_assets() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const [instance] = renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const camera = new rr.OrbitCamera();
    const center = (h / 2 * w + w / 2) * 4;
    const rgb = (frame) => [frame[center + 2], frame[center + 1], frame[center]];

    const [white, g, b] = rgb(await renderNow(renderer, camera, w, h));
    check(white !== 0 && g === white && b === white);

    renderer.set_asset_color(instance, [1, 0, 0]);
    check(same(rgb(await renderNow(renderer, camera, w, h)), [white, 0, 0]));

    await throws(() => renderer.set_asset_color(instance, [1.5, 0, 0]), RangeError, "between 0 and 1");
    await throws(() => renderer.set_asset_color(instance, [NaN, 0, 0]), RangeError, "between 0 and 1");
    await throws(() => renderer.set_asset_color(instance + 1, [1, 0, 0]), RangeError, "instance 1");
    await throws(() => renderer.set_asset_color(instance, [1, 0]), TypeError, "color");
    check(same(rgb(await renderNow(renderer, camera, w, h)), [white, 0, 0]));
}

async function renderer_rejects_unknown_instances() {
    const renderer = await makeRenderer(4, 4);
    await throws(() => renderer.set_asset_transform(0, IDENTITY), RangeError, "instance 0");
    const [instance] = renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    renderer.set_asset_transform(instance, IDENTITY);
    await throws(() => renderer.set_asset_transform(instance + 1, IDENTITY), RangeError, "instance 1");
    await throws(() => renderer.set_asset_visibility(instance + 1, false), RangeError, "instance 1");
    for (const id of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.set_asset_visibility(id, false), RangeError, "instance_id");
    }
    for (const id of ["0", null, undefined, 0n]) {
        await throws(() => renderer.set_asset_visibility(id, false), TypeError, "instance_id");
    }
    await throws(() => renderer.set_asset_transform(instance, { linear: [0, 0, 0] }), TypeError, "transform.rotational");
}

async function renderer_upload_checks_arguments() {
    const renderer = await makeRenderer(4, 4);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    check(same(renderer.upload_asset(mesh, 0), []));
    await throws(() => renderer.upload_asset(mesh, 2 ** 32), RangeError, "instances");
    await throws(() => renderer.upload_asset(mesh, -1), RangeError, "instances");
    await throws(() => renderer.upload_asset(mesh, "1"), TypeError, "instances");
    await throws(() => renderer.upload_asset([FRONT_TRIANGLE], 1), Error);
    // Failed uploads take no ids.
    check(same(renderer.upload_asset(mesh, 1), [0]));
}

async function renderer_rejects_removed_instances() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    const ids = renderer.upload_asset(mesh, 2);
    const camera = new rr.OrbitCamera();
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));

    // Removing one instance removes its asset, with all of them
    renderer.remove_asset(ids[1]);
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    for (const id of ids) {
        const gone = `instance ${id}`;
        await throws(() => renderer.set_asset_transform(id, IDENTITY), RangeError, gone);
        await throws(() => renderer.set_asset_color(id, [1, 0, 0]), RangeError, gone);
        await throws(() => renderer.set_asset_visibility(id, true), RangeError, gone);
        await throws(() => renderer.remove_asset(id), RangeError, gone);
        await throws(() => renderer.update_asset(id, mesh), RangeError, gone);
    }

    // Ids are not reused, the new asset is left alone by the old ones
    check(same(renderer.upload_asset(mesh, 2), [2, 3]));
    await throws(() => renderer.set_asset_visibility(0, false), RangeError, "instance 0");
    await throws(() => renderer.remove_asset(1), RangeError, "instance 1");
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
}

async function renderer_update_asset_checks_arguments() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    const camera = new rr.OrbitCamera();
    await throws(() => renderer.update_asset(0, mesh), RangeError, "instance 0");
    const [instance] = renderer.upload_asset(mesh, 1);
    const before = [...await renderNow(renderer, camera, w, h)];

    await throws(() => renderer.update_asset(instance + 1, mesh), RangeError, "instance 1");
    await throws(() => renderer.remove_asset(instance + 1), RangeError, "instance 1");
    for (const id of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.update_asset(id, mesh), RangeError, "instance_id");
        await throws(() => renderer.remove_asset(id), RangeError, "instance_id");
    }
    for (const id of ["0", null, undefined, 0n]) {
        await throws(() => renderer.update_asset(id, mesh), TypeError, "instance_id");
        await throws(() => renderer.remove_asset(id), TypeError, "instance_id");
    }
    await throws(() => renderer.update_asset(instance, [FRONT_TRIANGLE]), Error);
    await throws(() => renderer.update_asset(instance), Error);
    check(same([...await renderNow(renderer, camera, w, h)], before));

    // A mesh without triangles draws nothing, the instance stays
    renderer.update_asset(instance, new rr.Mesh([]));
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    renderer.update_asset(instance, mesh);
    check(same([...await renderNow(renderer, camera, w, h)], before));
}

/**
 * Runs `test` with `taken()`, the sorted labels of the GPU buffers destroyed
 * since it was last called. Dropping a buffer does nothing on the web, its
 * memory comes back only when the JavaScript object is collected, so what the
 * renderer replaces it has to destroy. `made()` gives the labels of the buffers
 * created since it was last called.
 */
async function recordingDestroyedBuffers(test) {
    const [destroyed, created] = [[], []];
    const { destroy } = GPUBuffer.prototype;
    const { createBuffer } = GPUDevice.prototype;
    GPUBuffer.prototype.destroy = function () {
        destroyed.push(this.label);
        destroy.call(this);
    };
    GPUDevice.prototype.createBuffer = function (descriptor) {
        created.push(descriptor.label);
        return createBuffer.call(this, descriptor);
    };
    try {
        await test(() => destroyed.splice(0).sort(), () => created.splice(0).sort());
    } finally {
        GPUBuffer.prototype.destroy = destroy;
        GPUDevice.prototype.createBuffer = createBuffer;
    }
}

async function renderer_destroys_replaced_asset_buffers() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    const camera = new rr.OrbitCamera();
    const [kept] = renderer.upload_asset(mesh, 1);
    const before = [...await renderNow(renderer, camera, w, h)];
    const same_frame = async () => same([...await renderNow(renderer, camera, w, h)], before);

    await recordingDestroyedBuffers(async (taken) => {
        // More instances than the instance buffers hold at first
        const many = renderer.upload_asset(mesh, 1024);
        check(same(taken(), ["Asset Color Buffer", "Asset Transform Buffer"]), "instance growth");
        for (const id of many) {
            renderer.set_asset_visibility(id, false);
        }
        check(await same_frame());

        // More vertices than the vertex buffer holds at first
        renderer.update_asset(many[0], new rr.Mesh(Array(350_000).fill(FRONT_TRIANGLE)));
        check(same(taken(), ["Asset Vertex Buffer"]), "vertex growth");
        check(await same_frame());

        // Closing the hole the big mesh leaves in front of another one
        const [last] = renderer.upload_asset(mesh, 1);
        renderer.set_asset_visibility(last, false);
        check(same(taken(), []), "nothing replaced");
        renderer.remove_asset(many[0]);
        check(same(taken(), ["Asset Vertex Buffer"]), "compaction");
        check(await same_frame());
        renderer.remove_asset(kept);
    });
}

async function renderer_destroys_replaced_output_buffers() {
    const renderer = await makeRenderer(32, 32);
    renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const camera = new rr.OrbitCamera();
    await recordingDestroyedBuffers(async (taken) => {
        check(lit(await renderNow(renderer, camera, 32, 32), 32, 16, 16));
        check(same(taken(), []), "nothing replaced");
        renderer.configure(new rr.WgpuRendererConfiguration(16, 8));
        check(lit(await renderNow(renderer, camera, 16, 8), 16, 8, 4));
        check(same(taken(), ["Output Buffer", "Output Buffer"]), "resize");
    });
}

async function renderer_destroys_replaced_textures() {
    const renderer = await makeRenderer(32, 32);
    renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const camera = new rr.OrbitCamera();
    const destroyed = [];
    const taken = () => destroyed.splice(0).sort();
    const { destroy } = GPUTexture.prototype;
    GPUTexture.prototype.destroy = function () {
        destroyed.push(this.label);
        destroy.call(this);
    };
    try {
        check(lit(await renderNow(renderer, camera, 32, 32), 32, 16, 16));
        check(same(taken(), []), "nothing replaced");
        renderer.configure(new rr.WgpuRendererConfiguration(16, 8));
        check(lit(await renderNow(renderer, camera, 16, 8), 16, 8, 4));
        check(same(taken(), ["Depth Texture", "Render Texture"]), "resize");
    } finally {
        GPUTexture.prototype.destroy = destroy;
    }
}

async function renderer_destroys_replaced_geometry_buffers() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera([3.2, 3.2, 0], 12);
    /** A block in each of `side` by `side` chunks. */
    const blocks = (side, voxelSize) => {
        const tesselator = makeTesselator(voxelSize);
        const points = [];
        for (let x = 0; x < side; x++) {
            for (let y = 0; y < side; y++) {
                points.push(new rr.PointI(16 * x, 16 * y, 0, U32_MAX));
            }
        }
        tesselator.update_input_geometry(points);
        return tesselator.get_output_geometry_delta();
    };

    renderer.update_geometry_layer(0, blocks(1, 0.5));
    const before = [...await renderNow(renderer, camera, w, h)];
    check(countLit(Uint8Array.from(before), w, h) > 0);

    await recordingDestroyedBuffers(async (taken) => {
        // More vertices than the arena holds at first
        renderer.update_geometry_layer(1, blocks(40, 0.01));
        check(same(taken(), ["Vertex Arena Buffer"]), "vertex growth");
        // More chunks in view than the draw buffer holds at first
        const grown = await renderNow(renderer, camera, w, h);
        check(same(taken(), ["Vertex Arena Draw Buffer"]), "draw growth");
        check(countLit(grown, w, h) > countLit(Uint8Array.from(before), w, h));
        // Most of the arena free: it is compacted
        renderer.clear_geometry_layer(1);
        check(same(taken(), ["Vertex Arena Buffer"]), "compaction");
        check(same([...await renderNow(renderer, camera, w, h)], before));
        check(same(taken(), []), "nothing replaced");
    });
}

async function renderer_resize_restarts_readback() {
    const renderer = await makeRenderer(32, 32);
    renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const camera = new rr.OrbitCamera();
    check(lit(await renderNow(renderer, camera, 32, 32), 32, 16, 16));
    renderer.configure(new rr.WgpuRendererConfiguration(16, 8));
    const state = camera.get_state(2.0);
    const frame = new Uint8Array(16 * 8 * 4).fill(0xab);
    await renderer.render(state, frame);
    check(frame.every((b) => b === 0));
    await renderer.render(state, frame);
    check(lit(frame, 16, 8, 4));
}

async function renderer_is_busy_while_rendering() {
    const renderer = await makeRenderer(4, 4);
    const state = new rr.OrbitCamera().get_state(1.0);
    const tesselator = makeTesselator(1.0);
    tesselator.update_input_geometry([new rr.PointI(0, 0, 0, 1)]);
    const delta = tesselator.get_output_geometry_delta();
    const chunks = delta.length;
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);

    // throws() calls each of them right away, before the render settles.
    const pending = renderer.render(state, new Uint8Array(64));
    const busy = [
        () => renderer.render(state, new Uint8Array(64)),
        () => renderer.render_rgba(state, new Uint8Array(64)),
        () => renderer.configure(new rr.WgpuRendererConfiguration(8, 8)),
        () => renderer.update_geometry(delta),
        () => renderer.update_geometry_layer(1, delta),
        () => renderer.clear_geometry_layer(1),
        () => renderer.set_geometry_layer_visible(1, false),
        () => renderer.set_geometry_layer_color(1, null),
        () => renderer.set_geometry_layer_opacity(1, 0.5),
        () => renderer.set_asset_opacity(0, 0.5),
        () => renderer.upload_asset(mesh, 1),
        () => renderer.upload_texture(1, 1, new Uint8Array(4)),
        () => renderer.set_asset_texture(0, null),
        () => renderer.update_texture(1, new Uint8Array(4)),
        () => renderer.remove_texture(1),
        () => renderer.set_asset_visibility(0, false),
        () => renderer.remove_asset(0),
        () => renderer.update_asset(0, mesh),
        () => renderer.create_grid({}),
        () => renderer.create_line_strip(acrossTheFrame()),
        () => renderer.update_line_strip(0, acrossTheFrame()),
        () => renderer.remove_line_strip(0),
        () => renderer.create_markers(rowOfSpheres()),
        () => renderer.update_markers(0, rowOfSpheres()),
        () => renderer.remove_markers(0),
        () => renderer.create_billboards(billboard()),
        () => renderer.update_billboards(0, billboard()),
        () => renderer.remove_billboards(0),
        () => renderer.set_frame_transform("base_link", IDENTITY),
        () => renderer.frame_done(),
    ].map((call) => throws(call, Error, "still running"));
    await pending;
    await Promise.all(busy);

    // The delta was not taken, the renderer works again.
    check(delta.length === chunks);
    renderer.update_geometry(delta);
    check(same(renderer.upload_asset(mesh, 1), [0]));
    check(renderer.create_grid({}) === 0);
    await renderer.render(state, new Uint8Array(64));
}

async function renderer_survives_a_detached_out() {
    const renderer = await makeRenderer(4, 4);
    const state = new rr.OrbitCamera().get_state(1.0);
    const detach = (array) => structuredClone(array.buffer, { transfer: [array.buffer] });

    const detached = new Uint8Array(64);
    detach(detached);
    await throws(() => renderer.render(state, detached), RangeError, "has 0");

    // Transferred while the frame is being rendered.
    const out = new Uint8ClampedArray(64);
    const pending = renderer.render(state, out);
    detach(out);
    await throws(() => pending, Error, "detached");
    await renderer.render(state, new Uint8Array(64));
}

// ----------------------------------------------------------------- robot

async function renderer_hides_the_environment() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const tesselator = addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    check(renderer.environment_visible());
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    renderer.set_environment_visible(false);
    check(!renderer.environment_visible());
    check(!lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
    // Updates still apply while hidden.
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, 0)]);
    renderer.update_geometry(tesselator.get_output_geometry_delta());
    tesselator.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX)]);
    renderer.update_geometry(tesselator.get_output_geometry_delta());
    renderer.set_environment_visible(true);
    check(lit(await renderNow(renderer, camera, w, h), w, w / 2, h / 2));
}

/** The pixel at (x, y) as [b, g, r]. */
function bgr(frame, width, x, y) {
    const offset = (y * width + x) * 4;
    return [frame[offset], frame[offset + 1], frame[offset + 2]];
}

async function renderer_layers_are_independent() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    // Two blocks of the same chunk (0, 0, 0): voxels 0..4 and 4..8 in x, 4..8 in y, 2..4 in z. Seen from the front
    // with the middle between them, the left pixel is on layer 0's block and the right one on layer 1's.
    const tesselator = makeTesselator(1.0);
    tesselator.update_input_geometry([new rr.PointI(0, 4, 2, U32_MAX)]);
    renderer.update_geometry_layer(0, tesselator.get_output_geometry_delta());
    const other = makeTesselator(1.0);
    other.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX)]);
    renderer.update_geometry_layer(1, other.get_output_geometry_delta());
    const camera = new rr.OrbitCamera([4, 6, 3], 10);
    const [left, right, y] = [10, 22, h / 2];
    const frame = await renderNow(renderer, camera, w, h);
    check(lit(frame, w, left, y) && lit(frame, w, right, y));

    // Hiding a layer hides its block only, and showing it brings back the same frame.
    renderer.set_geometry_layer_visible(0, false);
    let now = await renderNow(renderer, camera, w, h);
    check(!lit(now, w, left, y) && lit(now, w, right, y));
    renderer.set_geometry_layer_visible(0, true);
    check(same([...await renderNow(renderer, camera, w, h)], [...frame]));

    // The tint replaces the colormap of its layer, lit but flat.
    renderer.set_geometry_layer_color(0, [1, 0, 0]);
    now = await renderNow(renderer, camera, w, h);
    const [b, g, r] = bgr(now, w, left, y);
    // The front faces are lit dimly (the light comes from above), so only the hue is checked.
    check(r > 100 && g < 40 && b < 40, fmt([r, g, b]));
    check(same(bgr(now, w, right, y), bgr(frame, w, right, y)));
    renderer.set_geometry_layer_color(0, null);
    check(same([...await renderNow(renderer, camera, w, h)], [...frame]));

    // Clearing a layer drops its chunks and keeps the other layer, visibility and tint.
    renderer.set_geometry_layer_color(1, [0, 1, 0]);
    renderer.clear_geometry_layer(1);
    now = await renderNow(renderer, camera, w, h);
    check(lit(now, w, left, y) && !lit(now, w, right, y));
    other.update_input_geometry([new rr.PointI(4, 4, 2, 0)]);
    other.get_output_geometry_delta();
    other.update_input_geometry([new rr.PointI(4, 4, 2, U32_MAX)]);
    renderer.update_geometry_layer(1, other.get_output_geometry_delta());
    now = await renderNow(renderer, camera, w, h);
    const [blue, green, red] = bgr(now, w, right, y);
    check(green > 100 && red < 40 && blue < 40, fmt([red, green, blue]));
}

async function renderer_layer_arguments_are_checked() {
    const renderer = await makeRenderer(4, 4);
    const tesselator = makeTesselator(1.0);
    tesselator.update_input_geometry([new rr.PointI(0, 0, 0, 1)]);
    const delta = tesselator.get_output_geometry_delta();
    const chunks = delta.length;

    const bad = [[64, RangeError], [-1, RangeError], [1.5, RangeError], ["0", TypeError], [NaN, RangeError],
        [undefined, TypeError], [null, TypeError]];
    for (const [layer, cls] of bad) {
        await throws(() => renderer.update_geometry_layer(layer, delta), cls, "layer");
        await throws(() => renderer.clear_geometry_layer(layer), cls, "layer");
        await throws(() => renderer.set_geometry_layer_visible(layer, true), cls, "layer");
        await throws(() => renderer.set_geometry_layer_color(layer, null), cls, "layer");
    }
    // The delta is not taken by a call that fails.
    check(delta.length === chunks);

    for (const color of [[1.5, 0, 0], [0, -0.5, 0], [0, 0, NaN]]) {
        await throws(() => renderer.set_geometry_layer_color(0, color), RangeError, "color");
    }
    for (const color of ["red", [1, 0], [1, 0, 0, 0], {}, undefined, 5]) {
        await throws(() => renderer.set_geometry_layer_color(0, color), TypeError, "color");
    }

    // The first and the last layer work, the delta is taken by the first call that works.
    renderer.set_geometry_layer_color(63, [0, 0.5, 1]);
    renderer.set_geometry_layer_color(63, null);
    renderer.set_geometry_layer_visible(63, false);
    renderer.clear_geometry_layer(63);
    renderer.update_geometry_layer(63, delta);
    await throws(() => renderer.update_geometry_layer(0, delta), Error, "update_geometry");
}

async function renderer_frame_done() {
    const renderer = await makeRenderer(8, 8);
    const state = new rr.OrbitCamera().get_state(1);
    // Nothing submitted yet, then a frame on the way.
    check(await renderer.frame_done() === undefined);
    await renderer.render(state, new Uint8Array(8 * 8 * 4));
    check(await renderer.frame_done() === undefined);
    // The renderer is free at once, not only when the Promise settles.
    const waiting = renderer.frame_done();
    renderer.configure(new rr.WgpuRendererConfiguration(16, 16));
    await waiting;
}

async function renderer_canvas_checks_arguments() {
    // Node.js has no canvas: only the argument checks can run here.
    for (const canvas of [5, null, {}, new Uint8Array(4)]) {
        await throws(() => rr.WgpuRenderer.create_for_canvas(canvas), TypeError, "canvas must be");
    }
    // A renderer of create has no canvas to present on.
    const renderer = await makeRenderer(8, 8);
    const state = new rr.OrbitCamera().get_state(1);
    await throws(() => renderer.present(state), Error, "no canvas");
    await throws(() => renderer.present({}), TypeError, "camera_state");
}

function urdf_description_reads_everything() {
    const description = rr.UrdfDescription.read_str(ROBOT_URDF);
    check(description.name === "test_bot");
    const [base, arm] = description.links;
    check(same([base.name, arm.name], ["base", "arm"]));
    check(same([base.visuals.length, arm.visuals.length], [1, 2]));

    const [body] = base.visuals;
    check(body.name === "body");
    close(body.origin.xyz, [0, 0, 0.5]);
    check(body.geometry.type === "mesh");
    // read_str has no directory to resolve against.
    check(body.geometry.filename === "meshes/base.stl");
    close(body.geometry.scale, [2, 2, 2]);
    check(body.material === null);

    const [box, cylinder] = arm.visuals;
    check(box.name === null);
    check(box.geometry.type === "box");
    close(box.geometry.size, [1, 2, 3]);
    check(box.material.name === "red");
    check(cylinder.geometry.type === "cylinder");
    close([cylinder.geometry.radius, cylinder.geometry.length], [0.5, 2]);

    const [joint] = description.joints;
    check(same([joint.name, joint.joint_type, joint.parent, joint.child], ["shoulder", "revolute", "base", "arm"]));
    close(joint.origin.xyz, [0, 0, 1]);
    close(joint.axis, [0, 0, 1]);
    const { limit } = joint;
    close([limit.lower, limit.upper, limit.effort, limit.velocity], [-1.5, 1.5, 10, 2]);

    const [material] = description.materials;
    check(material.name === "red");
    close(material.color.rgba, [1, 0, 0, 1]);

    // Made anew on every read, so changing what was read changes nothing.
    check(same(rr.UrdfDescription.read_str(ROBOT_URDF).links, description.links));
    check(description.links !== description.links);
    base.name = "elbow";
    check(description.links[0].name === "base");
}

function urdf_data_is_plain() {
    const description = rr.UrdfDescription.read_str(ROBOT_URDF);
    const links = description.links;
    check(Object.getPrototypeOf(links[0].visuals[0].geometry) === Object.prototype);
    // What wasm-bindgen classes lose: their data lives in wasm memory.
    check(structuredClone(links)[0].visuals[0].geometry.filename === "meshes/base.stl");
    check(JSON.parse(JSON.stringify(description.joints))[0].limit.upper === 1.5);
    const transforms = rr.UrdfRobot.from_description(description).feed_sensor_input({ shoulder: 1 });
    close(structuredClone(transforms.links).arm.linear, [0, 0, 1]);
    close(JSON.parse(JSON.stringify(transforms.visuals)).base[0].linear, [0, 0, 0.5]);
}

async function urdf_read_rejects_bad_input() {
    await throws(() => rr.UrdfDescription.read_str('<link name="base"/>'), Error, "<robot>");
    for (const xml of [null, 5, new TextEncoder().encode(ROBOT_URDF)]) {
        await throws(() => rr.UrdfDescription.read_str(xml), TypeError, "xml");
    }
}

async function urdf_robot_moves_links() {
    const description = rr.UrdfDescription.read_str(ROBOT_URDF);
    const robot = rr.UrdfRobot.from_description(description);
    check(same(robot.description().links, description.links));
    check(robot.last_transform() === undefined);

    const transforms = robot.feed_sensor_input({ shoulder: HALF_PI });
    check(transforms instanceof rr.RobotTransforms);
    const links = transforms.links;
    check(same(Object.keys(links), ["arm", "base"]));
    close(links.base.linear, [0, 0, 0]);
    close(links.arm.linear, [0, 0, 1]);
    close(links.arm.rotational, [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
    const visuals = transforms.visuals;
    check(same(Object.keys(visuals), ["arm", "base"]));
    check(same([visuals.arm.length, visuals.base.length], [2, 1]));
    close(visuals.base[0].linear, [0, 0, 0.5]);

    close(transforms.get_link_origin("arm"), [0, 0, 1]);
    close(transforms.transform_visual_point("arm", 0, [1, 0, 0]), [0, 1, 1]);
    check(transforms.get_link_origin("nope") === undefined);
    check(transforms.transform_visual_point("arm", 5, [0, 0, 0]) === undefined);
    await throws(() => transforms.transform_visual_point("arm", -1, [0, 0, 0]), RangeError, "visual_index");
    await throws(() => transforms.get_link_origin(5), TypeError, "link");

    close(robot.last_transform().links.arm.rotational, links.arm.rotational);
    // A Map works too. Joints left out are at 0.
    robot.feed_sensor_input(new Map([["shoulder", -HALF_PI]]));
    close(robot.last_transform().links.arm.rotational, [0, 0, -Math.SQRT1_2, Math.SQRT1_2]);
    robot.feed_sensor_input({});
    close(robot.last_transform().links.arm.rotational, [0, 0, 0, 1]);
    await throws(() => robot.feed_sensor_input({ shoulder: "far" }), TypeError, "shoulder");
    await throws(() => robot.feed_sensor_input(new Map([[1, 0]])), TypeError, "joint name");
    await throws(() => robot.feed_sensor_input(5), TypeError, "input");
}

// ----------------------------------------------------------------- grids

const ORANGE = [1.0, 0.5, 0.0];
const ORANGE_BGR = [0, 128, 255];

function topDown() {
    return new rr.OrbitCamera([0, 0, 0], 10, 0, 89);
}

function countPixels(frame, w, h, bgr) {
    let count = 0;
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            count += pixelIs(frame, w, x, y, bgr);
        }
    }
    return count;
}

function countLit(frame, w, h) {
    let count = 0;
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            count += lit(frame, w, x, y);
        }
    }
    return count;
}

function orangeFloor(fields = {}) {
    return { size: [4, 0, 4], color: ORANGE, ...fields };
}

async function renderer_draws_grids() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const first = renderer.create_grid(orangeFloor());
    check(first === 0);
    let frame = await renderNow(renderer, topDown(), w, h);
    const orange = countPixels(frame, w, h, ORANGE_BGR);
    check(orange > 20, `${orange} grid pixels`);
    check(countLit(frame, w, h) === orange);
    check(!lit(frame, w, 0, 0));

    renderer.update_grid(first, orangeFloor({ color: [0, 1, 0] }));
    frame = await renderNow(renderer, topDown(), w, h);
    check(countPixels(frame, w, h, ORANGE_BGR) === 0);
    check(countPixels(frame, w, h, [0, 255, 0]) === orange);

    renderer.update_grid(first, orangeFloor({ resolution: [0.5, 0.5, 0.5] }));
    check(countPixels(await renderNow(renderer, topDown(), w, h), w, h, ORANGE_BGR) > orange);

    // Left out fields take their defaults: a gray 10 by 10 plane.
    const second = renderer.create_grid({});
    check(second === 1);
    frame = await renderNow(renderer, topDown(), w, h);
    check(countPixels(frame, w, h, [128, 128, 128]) > 0);
    renderer.remove_grid(first);
    renderer.remove_grid(second);
    check(countLit(await renderNow(renderer, topDown(), w, h), w, h) === 0);
    await throws(() => renderer.remove_grid(second), RangeError, "grid 1");
    await throws(() => renderer.update_grid(first, orangeFloor()), RangeError, "grid 0");
    // Ids are not reused.
    check(renderer.create_grid(orangeFloor()) === 2);
}

async function renderer_grid_follows_frames() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const grid = renderer.create_grid(orangeFloor({ frame: "base_link" }));
    check(countLit(await renderNow(renderer, topDown(), w, h), w, h) === 0);

    renderer.set_frame_transform("base_link", IDENTITY);
    const inView = countPixels(await renderNow(renderer, topDown(), w, h), w, h, ORANGE_BGR);
    check(inView > 20, `${inView} grid pixels`);

    renderer.set_frame_transform("base_link", { linear: [100, 0, 0], rotational: [0, 0, 0, 1] });
    check(countLit(await renderNow(renderer, topDown(), w, h), w, h) === 0);

    // The pose is relative to the frame.
    renderer.update_grid(grid, orangeFloor({ frame: "base_link", pose: new rr.Twist([-100, 0, 0]) }));
    check(countPixels(await renderNow(renderer, topDown(), w, h), w, h, ORANGE_BGR) === inView);

    renderer.remove_frame("base_link");
    check(countLit(await renderNow(renderer, topDown(), w, h), w, h) === 0);
    renderer.remove_frame("never_set");

    // A null frame is the world.
    renderer.update_grid(grid, orangeFloor({ frame: null }));
    check(countPixels(await renderNow(renderer, topDown(), w, h), w, h, ORANGE_BGR) === inView);

    // A robot link as the frame.
    const robot = rr.UrdfRobot.from_description(rr.UrdfDescription.read_str(ROBOT_URDF));
    const transforms = robot.feed_sensor_input({});
    renderer.update_grid(grid, orangeFloor({ frame: "arm" }));
    for (const [link, transform] of Object.entries(transforms.links)) {
        renderer.set_frame_transform(link, transform);
    }
    check(countPixels(await renderNow(renderer, topDown(), w, h), w, h, ORANGE_BGR) > 20);
}

async function renderer_grid_checks_arguments() {
    const renderer = await makeRenderer(4, 4);
    await throws(() => renderer.create_grid({ size: [-1, 0, 1] }), RangeError, "grid size");
    await throws(() => renderer.create_grid({ size: [NaN, 0, 1] }), RangeError, "grid size");
    await throws(() => renderer.create_grid({ resolution: [1, 0, 1] }), RangeError, "grid resolution");
    await throws(() => renderer.create_grid({ resolution: [1, Infinity, 1] }), RangeError, "grid resolution");
    await throws(() => renderer.create_grid({ color: [1.5, 0, 0] }), RangeError, "between 0 and 1");
    await throws(() => renderer.create_grid({ frame: "" }), RangeError, "must not be empty");
    await throws(() => renderer.create_grid({ size: [10000, 10000, 10000] }), RangeError, "lines");
    await throws(() => renderer.create_grid({ size: [1, 2] }), TypeError, "description.size");
    await throws(() => renderer.create_grid({ frame: 5 }), TypeError, "description.frame");
    await throws(() => renderer.create_grid({ pose: { linear: [0, 0, 0] } }), TypeError, "description.pose.rotational");
    await throws(() => renderer.create_grid(null), TypeError, "description");
    await throws(() => renderer.create_grid(), TypeError, "description");

    // Failed calls take no ids and leave the grid as it was.
    const grid = renderer.create_grid({});
    check(grid === 0);
    await throws(() => renderer.update_grid(grid, { resolution: [0, 0, 0] }), RangeError, "grid resolution");
    renderer.update_grid(grid, {});
    await throws(() => renderer.remove_grid(grid + 1), RangeError, "grid 1");
    for (const id of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.remove_grid(id), RangeError, "grid_id");
    }
    for (const id of ["0", null, undefined, 0n]) {
        await throws(() => renderer.update_grid(id, {}), TypeError, "grid_id");
    }
    renderer.remove_grid(grid);

    await throws(() => renderer.set_frame_transform("", IDENTITY), RangeError, "must not be empty");
    await throws(() => renderer.remove_frame(""), RangeError, "must not be empty");
    await throws(() => renderer.set_frame_transform(null, IDENTITY), TypeError, "frame");
    await throws(() => renderer.set_frame_transform("base_link", null), TypeError, "transform");
    await throws(() => renderer.remove_frame(5), TypeError, "frame");
}

async function renderer_destroys_replaced_grid_buffers() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const shown = async () => [...await renderNow(renderer, topDown(), w, h)];
    const id = renderer.create_grid(orangeFloor());
    const before = await shown();

    await recordingDestroyedBuffers(async (taken) => {
        renderer.update_grid(id, orangeFloor({ color: [0, 1, 0] }));
        renderer.update_grid(id, orangeFloor());
        check(same(taken(), []), "the lines stay");
        renderer.update_grid(id, orangeFloor({ resolution: [0.5, 0.5, 0.5] }));
        check(same(taken(), ["Grid Vertex Buffer"]), "resolution");
        renderer.update_grid(id, orangeFloor({ size: [0, 0, 0] }));
        check(same(taken(), ["Grid Vertex Buffer"]), "emptied");
        renderer.update_grid(id, orangeFloor());
        check(same(taken(), []));
        check(same(await shown(), before));

        // More grids than the instance buffer holds at first
        const more = Array.from({ length: 16 }, () => renderer.create_grid(orangeFloor()));
        check(same(await shown(), before));
        check(same(taken(), ["Grid Instance Buffer"]), "instance growth");

        for (const other of [id, ...more]) {
            renderer.remove_grid(other);
        }
        check(same(taken(), Array(17).fill("Grid Vertex Buffer")), "removal");
        check(countLit(await renderNow(renderer, topDown(), w, h), w, h) === 0);
    });
}

// ----------------------------------------------------------- line strips

const RED_BGR = [0, 0, 255];

/** A strip of the width in pixels, across the middle of the frame of the default camera. */
function acrossTheFrame(fields = {}) {
    return {
        points: new Float32Array([-10, 0, 0, 10, 0, 0]),
        colors: new Float32Array([1, 0, 0]),
        width_px: 4,
        depth_test: true,
        ...fields,
    };
}

async function renderer_draws_line_strips() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera();
    const empty = await renderNow(renderer, camera, w, h);
    check(countLit(empty, w, h) === 0);

    // The flat Float32Array form is the fast one
    const first = renderer.create_line_strip(acrossTheFrame());
    check(first === 0);
    const flat = await renderNow(renderer, camera, w, h);
    check(pixelIs(flat, w, 16, 16, RED_BGR) || pixelIs(flat, w, 16, 15, RED_BGR), "no red strip in the middle");
    check(pixelIs(flat, w, 2, 15, RED_BGR) && pixelIs(flat, w, w - 3, 15, RED_BGR), "the strip stops short");
    check(!lit(flat, w, 16, 8) && !lit(flat, w, 16, 24), "the strip is wider than it should be");

    // Arrays of numbers give the same frame
    const second = renderer.create_line_strip({
        points: [[-10, 0, 0], [10, 0, 0]],
        colors: [[1, 0, 0]],
        width_px: 4,
        depth_test: true,
    });
    check(second === 1);
    renderer.remove_line_strip(first);
    check(same([...await renderNow(renderer, camera, w, h)], [...flat]));

    // A color per point, as flat numbers and as arrays
    const gradient = { points: [[-10, 0, 0], [10, 0, 0]], width_px: 4, depth_test: true };
    renderer.update_line_strip(second, { ...gradient, colors: [[1, 0, 0], [0, 0, 1]] });
    const arrays = await renderNow(renderer, camera, w, h);
    const [leftBlue, leftRed] = [arrays[(15 * w + 4) * 4], arrays[(15 * w + 4) * 4 + 2]];
    const [rightBlue, rightRed] = [arrays[(15 * w + 27) * 4], arrays[(15 * w + 27) * 4 + 2]];
    check(leftRed > leftBlue && rightBlue > rightRed, `${fmt([leftRed, leftBlue, rightRed, rightBlue])}`);
    renderer.update_line_strip(second, {
        ...gradient,
        points: new Float32Array([-10, 0, 0, 10, 0, 0]),
        colors: new Float32Array([1, 0, 0, 0, 0, 1]),
    });
    check(same([...await renderNow(renderer, camera, w, h)], [...arrays]));

    // A path of 100000 samples is two typed arrays, not 100000 objects
    const samples = 100000;
    const path = new Float32Array(3 * samples);
    for (let k = 0; k < samples; k++) {
        const t = k / (samples - 1);
        path.set([-4 + 8 * t, Math.sin(t * 20) * 0.5, 0], 3 * k);
    }
    renderer.update_line_strip(second, { points: path, colors: new Float32Array([0, 1, 0]), width_px: 2, depth_test: false });
    const wave = await renderNow(renderer, camera, w, h);
    check(countPixels(wave, w, h, [0, 255, 0]) > 20, "the long path is not drawn");

    // Removed strips are gone, ids are not reused, fewer than 2 points draw nothing
    renderer.remove_line_strip(second);
    check(same([...await renderNow(renderer, camera, w, h)], [...empty]));
    const third = renderer.create_line_strip(acrossTheFrame({ points: new Float32Array([1, 2, 3]), colors: [[1, 1, 1]] }));
    check(third === 2);
    check(same([...await renderNow(renderer, camera, w, h)], [...empty]));
}

async function renderer_line_strip_checks_arguments() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera();
    const create = (fields) => () => renderer.create_line_strip(acrossTheFrame(fields));
    const at = (point) => new Float32Array([-1, 0, 0, ...point]);

    await throws(create({ points: at([NaN, 0, 0]) }), RangeError, "line point 1 is not finite");
    await throws(create({ points: at([0, Infinity, 0]) }), RangeError, "not finite");
    await throws(create({ points: [[0, 0, 0], [0, 0, -Infinity]] }), RangeError, "not finite");
    await throws(create({ points: [[0, 0, 0], [0, 0, 1e300]] }), RangeError, "not finite");
    await throws(create({ colors: new Float32Array(9) }), RangeError, "one color or one per point (2)");
    await throws(create({ colors: [] }), RangeError, "one color or one per point");
    await throws(create({ points: new Float32Array(9), colors: [[1, 0, 0], [0, 1, 0]] }), RangeError, "one color or one per point (3)");
    await throws(create({ colors: [[1.5, 0, 0]] }), RangeError, "between 0 and 1");
    await throws(create({ colors: new Float32Array([0, -0.5, 0]) }), RangeError, "between 0 and 1");
    for (const width_px of [0, 0.5, 33, NaN, Infinity, -1]) {
        await throws(create({ width_px }), RangeError, "line width");
    }
    await throws(create({ points: new Float32Array(7) }), RangeError, "3 per entry");
    await throws(create({ colors: new Float32Array(4) }), RangeError, "3 per entry");
    const most = 2 ** 20;
    await throws(create({ points: new Float32Array(3 * (most + 1)) }), RangeError, "at most 1048576");
    await throws(create({ points: new Array(most + 1) }), RangeError, "at most 1048576");
    await throws(create({ colors: new Float32Array(3 * (most + 1)) }), RangeError, "at most 1048576");

    await throws(create({ points: 5 }), TypeError, "description.points");
    await throws(create({ points: new Float64Array(6) }), TypeError, "description.points");
    await throws(create({ points: [[0, 0], [1, 1]] }), TypeError, "description.points[0]");
    await throws(create({ points: [[0, 0, 0], [0, "1", 0]] }), TypeError, "description.points[1][1]");
    await throws(create({ colors: "red" }), TypeError, "description.colors");
    await throws(create({ colors: undefined }), TypeError, "description.colors");
    await throws(create({ width_px: "3" }), TypeError, "description.width_px");
    await throws(create({ width_px: undefined }), TypeError, "description.width_px");
    await throws(create({ depth_test: 1 }), TypeError, "description.depth_test");
    await throws(create({ depth_test: undefined }), TypeError, "description.depth_test");
    await throws(() => renderer.create_line_strip(null), TypeError, "description");
    await throws(() => renderer.create_line_strip(), TypeError, "description");

    // The widest, narrowest and longest strips are fine
    const widest = renderer.create_line_strip(acrossTheFrame({ width_px: 32 }));
    check(widest === 0, "failed calls took ids");
    renderer.update_line_strip(widest, acrossTheFrame({ width_px: 1 }));
    renderer.update_line_strip(widest, acrossTheFrame({ points: new Float32Array(3 * most), colors: [[0, 0, 0]] }));
    renderer.update_line_strip(widest, acrossTheFrame());

    // A failed update changes nothing
    const before = [...await renderNow(renderer, camera, w, h)];
    check(countLit(Uint8Array.from(before), w, h) > 0);
    await throws(() => renderer.update_line_strip(widest, acrossTheFrame({ width_px: 100 })), RangeError, "line width");
    await throws(() => renderer.update_line_strip(widest, acrossTheFrame({ points: [[NaN, 0, 0], [0, 0, 0]] })), RangeError, "not finite");
    await throws(() => renderer.update_line_strip(widest, acrossTheFrame({ colors: [] })), RangeError, "one color");
    check(same([...await renderNow(renderer, camera, w, h)], before));

    // Unknown and removed ids
    await throws(() => renderer.update_line_strip(widest + 1, acrossTheFrame()), RangeError, "line strip 1");
    await throws(() => renderer.remove_line_strip(widest + 1), RangeError, "line strip 1");
    for (const id of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.remove_line_strip(id), RangeError, "id");
        await throws(() => renderer.update_line_strip(id, acrossTheFrame()), RangeError, "id");
    }
    for (const id of ["0", null, undefined, 0n]) {
        await throws(() => renderer.remove_line_strip(id), TypeError, "id");
    }
    renderer.remove_line_strip(widest);
    await throws(() => renderer.remove_line_strip(widest), RangeError, "line strip 0");
    await throws(() => renderer.update_line_strip(widest, acrossTheFrame()), RangeError, "line strip 0");
    check(renderer.create_line_strip(acrossTheFrame()) === 1);
}

async function renderer_destroys_replaced_line_buffers() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera();
    const shown = async () => [...await renderNow(renderer, camera, w, h)];
    /** `count` points across the middle of the frame. */
    const path = (count, fields = {}) => acrossTheFrame({
        points: new Float32Array(Array.from({ length: count }, (_, k) => [-10 + 20 * k / Math.max(count - 1, 1), 0, 0]).flat()),
        ...fields,
    });

    const id = renderer.create_line_strip(path(2));
    const thin = await shown();
    renderer.update_line_strip(id, path(2, { width_px: 12 }));
    const wide = await shown();
    check(!same(wide, thin));

    await recordingDestroyedBuffers(async (taken, made) => {
        // A few points that change are written into the same buffer
        for (const count of [2, 3, 4, 5, 2]) {
            renderer.update_line_strip(id, path(count));
            renderer.update_line_strip(id, path(count));
        }
        check(same(made(), []) && same(taken(), []), "a small strip keeps its buffer");
        check(same(await shown(), thin));
        renderer.update_line_strip(id, path(2, { width_px: 12 }));
        check(same(made(), []) && same(taken(), []), "the width is written in place");
        check(same(await shown(), wide));

        renderer.update_line_strip(id, path(100));
        check(same(taken(), ["Line Strip Buffer"]), "growth");
        check(same(await shown(), thin));
        renderer.update_line_strip(id, path(2));
        check(same(taken(), ["Line Strip Buffer"]), "shrinking");
        check(same(await shown(), thin));
        renderer.update_line_strip(id, path(1));
        check(same(taken(), ["Line Strip Buffer"]), "emptied");
        check(countLit(Uint8Array.from(await shown()), w, h) === 0);
        renderer.update_line_strip(id, path(2));
        check(same(taken(), []));
        check(same(await shown(), thin));

        renderer.remove_line_strip(id);
        check(same(taken(), ["Line Strip Buffer", "Line Style Buffer"]), "removal");
        const short = renderer.create_line_strip(path(1));
        renderer.remove_line_strip(short);
        check(same(taken(), ["Line Style Buffer"]), "removal of an empty strip");
        check(countLit(Uint8Array.from(await shown()), w, h) === 0);
    });
}

// ----------------------------------------------------------------- markers

/** Spheres in a row along x, seen from above by `markersCamera`. */
function rowOfSpheres(fields = {}) {
    return {
        shape: "sphere",
        positions: new Float32Array([-2, 0, 0, 0, 0, 0, 2, 0, 0]),
        scales: new Float32Array([1]),
        colors: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ...fields,
    };
}

/** About 6 units across at the ground, +X to the right and -Z up. */
const markersCamera = () => new rr.OrbitCamera([0, 0, 0], 7.5, 0, 89);

/** The red, green and blue of the pixel at (x, y) of a 64 wide frame. */
const rgbAt = (frame, x, y) => {
    const offset = (y * 64 + x) * 4;
    return [frame[offset + 2], frame[offset + 1], frame[offset]];
};

/** Columns of the middle row where the markers of rowOfSpheres are. */
const MARKER_COLUMNS = [11, 32, 53];

async function renderer_draws_markers() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = markersCamera();
    const shown = async () => {
        const frame = await renderNow(renderer, camera, w, h);
        return MARKER_COLUMNS.map((x) => lit(frame, w, x, h / 2));
    };

    const id = renderer.create_markers(rowOfSpheres());
    check(id === 0);
    const frame = await renderNow(renderer, camera, w, h);
    MARKER_COLUMNS.forEach((x, k) => {
        const rgb = rgbAt(frame, x, h / 2);
        check(rgb.every((value, channel) => (value > 0) === (channel === k)), `marker ${k} is ${rgb}`);
    });
    check(!lit(frame, w, 21, h / 2) && !lit(frame, w, w / 2, 2));

    renderer.update_markers(id, rowOfSpheres({ positions: new Float32Array([2, 0, 0]), colors: new Float32Array([1, 1, 1]) }));
    check(same(await shown(), [false, false, true]));
    renderer.update_markers(id, rowOfSpheres({ scales: new Float32Array([1, 0, 1]) }));
    check(same(await shown(), [true, false, true]));
    // Arrays of numbers work too, and every shape
    for (const shape of ["cube", "cone", "arrow", "sphere"]) {
        renderer.update_markers(id, {
            shape,
            positions: [[-2, 0, 0], [0, 0, 0], [2, 0, 0]],
            scales: [1, 1, 1],
            colors: [[1, 1, 1]],
            orientations: [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 2]],
        });
        check(same(await shown(), [true, true, true]), shape);
    }
    renderer.update_markers(id, rowOfSpheres({
        positions: new Float32Array(0), colors: new Float32Array(0), orientations: null,
    }));
    check(same(await shown(), [false, false, false]));

    renderer.update_markers(id, rowOfSpheres());
    check(same(renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1), [0]), "markers take no instance ids");
    renderer.set_asset_visibility(0, false);
    renderer.remove_markers(id);
    check(same(await shown(), [false, false, false]));
    check(renderer.create_markers(rowOfSpheres()) === 1);
}

async function renderer_marker_arguments_are_checked() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = markersCamera();
    const id = renderer.create_markers(rowOfSpheres());
    const before = [...await renderNow(renderer, camera, w, h)];
    const bad = async (fields, cls, message) => {
        await throws(() => renderer.create_markers(rowOfSpheres(fields)), cls, message);
        await throws(() => renderer.update_markers(id, rowOfSpheres(fields)), cls, message);
    };
    const floats = (values) => new Float32Array(values);

    await bad({ positions: floats([0, 0]) }, RangeError, "description.positions holds 2 numbers, 3 per entry");
    await bad({ colors: floats([1, 0]) }, RangeError, "description.colors holds 2 numbers, 3 per entry");
    await bad({ orientations: floats([0, 0, 0, 1, 0]) }, RangeError,
        "description.orientations holds 5 numbers, 4 per entry");
    for (const scales of [[], [1, 1], [1, 1, 1, 1]]) {
        await bad({ scales: floats(scales) }, RangeError, "one scale or one per marker (3)");
    }
    for (const colors of [[], [1, 0, 0, 0, 1, 0]]) {
        await bad({ colors: floats(colors) }, RangeError, "one color or one per marker (3)");
    }
    await bad({ orientations: floats([0, 0, 0, 1]) }, RangeError, "one orientation per marker (3)");
    for (const value of [NaN, Infinity, -Infinity]) {
        await bad({ positions: floats([0, 0, 0, value, 0, 0, 0, 0, 0]) }, RangeError, "marker position 1");
        await bad({ scales: floats([value]) }, RangeError, "marker scale 0");
        await bad({ colors: floats([0, value, 0]) }, RangeError, "marker color 0");
        await bad({ orientations: floats([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, value, 1]) }, RangeError,
            "marker orientation 2");
    }
    await bad({ scales: floats([-1]) }, RangeError, "marker scale 0");
    await bad({ colors: floats([0, 1.5, 0]) }, RangeError, "between 0 and 1");
    await bad({ orientations: new Float32Array(12) }, RangeError, "marker orientation 0");
    const tooMany = 2 ** 20 + 1;
    await bad({ positions: new Float32Array(3 * tooMany) }, RangeError, "at most 1048576");
    await bad({ scales: new Float32Array(tooMany) }, RangeError, "at most 1048576");
    await bad({ orientations: new Float32Array(4 * tooMany) }, RangeError, "at most 1048576");

    await bad({ shape: "torus" }, RangeError, "description.shape");
    for (const shape of [undefined, null, 0]) {
        await bad({ shape }, TypeError, "description.shape");
    }
    for (const field of ["positions", "scales", "colors"]) {
        for (const value of [undefined, null, 1, "1"]) {
            await bad({ [field]: value }, TypeError, `description.${field}`);
        }
    }
    await bad({ orientations: 1 }, TypeError, "description.orientations");
    await throws(() => renderer.create_markers(null), TypeError, "description");
    await throws(() => renderer.create_markers(), TypeError, "description");

    for (const unknown of [id + 1, id + 100]) {
        await throws(() => renderer.update_markers(unknown, rowOfSpheres()), RangeError, `markers ${unknown}`);
        await throws(() => renderer.remove_markers(unknown), RangeError, `markers ${unknown}`);
    }
    for (const value of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.update_markers(value, rowOfSpheres()), RangeError, "id");
        await throws(() => renderer.remove_markers(value), RangeError, "id");
    }
    for (const value of ["0", null, undefined, 0n]) {
        await throws(() => renderer.update_markers(value, rowOfSpheres()), TypeError, "id");
        await throws(() => renderer.remove_markers(value), TypeError, "id");
    }
    // Nothing was changed, and no id was taken
    check(same([...await renderNow(renderer, camera, w, h)], before));
    renderer.remove_markers(id);
    await throws(() => renderer.remove_markers(id), RangeError, "markers 0");
    await throws(() => renderer.update_markers(id, rowOfSpheres()), RangeError, "markers 0");
    check(renderer.create_markers(rowOfSpheres()) === 1);
    await throws(() => renderer.update_markers(id, rowOfSpheres()), RangeError, "markers 0");
}

/** A red square of 2 m around the origin, seen from the front by `new rr.OrbitCamera()`. */
function billboard(fields = {}) {
    return {
        positions: new Float32Array([0, 0, 0]),
        sizes: new Float32Array([2, 2]),
        size_in_pixels: false,
        colors: new Float32Array([1, 0, 0]),
        depth_test: true,
        ...fields,
    };
}

async function renderer_draws_billboards() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera([0, 0, 0], 5, 0, 0);
    const at = async (x, y) => rgbAt(await renderNow(renderer, camera, w, h), x, y);

    const id = renderer.create_billboards(billboard());
    check(id === 0);
    check(same(await at(32, 32), [255, 0, 0]));
    check(same(await at(4, 32), [0, 0, 0]));

    // A region of a texture, tinted by the color
    const texture = renderer.upload_texture(2, 1, texels(RED_TEXEL, GREEN_TEXEL));
    const textured = (uv_rects) => billboard({ texture, colors: [[1, 1, 1]], uv_rects });
    renderer.update_billboards(id, textured([[0.5, 0, 1, 1]]));
    check(same(await at(24, 32), [0, 255, 0]) && same(await at(40, 32), [0, 255, 0]));
    renderer.update_billboards(id, textured(new Float32Array([0, 0, 0.5, 1])));
    check(same(await at(24, 32), [255, 0, 0]) && same(await at(40, 32), [255, 0, 0]));
    // Without rects the whole texture, with null too
    for (const uv_rects of [undefined, null, []]) {
        renderer.update_billboards(id, textured(uv_rects));
        const [left, right] = [await at(24, 32), await at(40, 32)];
        check(left[0] > left[1] && right[1] > right[0], `${left} and ${right}`);
    }
    // White again without its texture
    renderer.remove_texture(texture);
    check(same(await at(32, 32), [255, 255, 255]));

    // Sizes in pixels, opacity, and arrays of numbers
    renderer.update_billboards(id, billboard({
        positions: [[0, 0, 0]], sizes: [[8, 8]], size_in_pixels: true, colors: [[0, 1, 0]], opacity: 0.5,
    }));
    const half = await at(32, 32);
    check(half[0] === 0 && Math.abs(half[1] - 188) <= 2, `${half}`);
    check(same(await at(40, 32), [0, 0, 0]));

    // Without a depth test it is over what is in front
    renderer.create_markers(rowOfSpheres({ positions: new Float32Array([0, 0, 1]), colors: new Float32Array([0, 0, 1]) }));
    renderer.update_billboards(id, billboard());
    check((await at(32, 32))[0] === 0);
    renderer.update_billboards(id, billboard({ depth_test: false }));
    check(same(await at(32, 32), [255, 0, 0]));

    renderer.remove_billboards(id);
    check((await at(32, 32))[0] === 0);
    check(renderer.create_billboards(billboard()) === 1);
}

async function billboard_arguments_are_checked() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = new rr.OrbitCamera([0, 0, 0], 5, 0, 0);
    const id = renderer.create_billboards(billboard());
    const before = [...await renderNow(renderer, camera, w, h)];
    const bad = async (fields, cls, message) => {
        await throws(() => renderer.create_billboards(billboard(fields)), cls, message);
        await throws(() => renderer.update_billboards(id, billboard(fields)), cls, message);
    };
    const floats = (values) => new Float32Array(values);
    const three = { positions: new Float32Array(9) };

    await bad({ positions: floats([0, 0]) }, RangeError, "description.positions holds 2 numbers, 3 per entry");
    await bad({ sizes: floats([1]) }, RangeError, "description.sizes holds 1 numbers, 2 per entry");
    await bad({ uv_rects: floats([0, 0, 1]) }, RangeError, "description.uv_rects holds 3 numbers, 4 per entry");
    await bad({ colors: floats([1, 0]) }, RangeError, "description.colors holds 2 numbers, 3 per entry");
    for (const sizes of [[], [1, 1, 1, 1]]) {
        await bad({ ...three, sizes: floats(sizes) }, RangeError, "one size or one per billboard (3)");
    }
    for (const colors of [[], [1, 0, 0, 0, 1, 0]]) {
        await bad({ ...three, colors: floats(colors) }, RangeError, "one color or one per billboard (3)");
    }
    await bad({ ...three, uv_rects: new Float32Array(8) }, RangeError, "one or one per billboard (3)");
    for (const value of [NaN, Infinity, -Infinity, 1e300]) {
        await bad({ positions: [[0, value, 0]] }, RangeError, "billboard position 0");
        await bad({ sizes: [[1, value]] }, RangeError, "billboard size 0");
        await bad({ uv_rects: [[0, 0, value, 1]] }, RangeError, "billboard uv rect 0");
        await bad({ colors: [[value, 0, 0]] }, RangeError, "billboard color 0");
        await bad({ opacity: value }, RangeError, "opacity");
    }
    await bad({ sizes: floats([-1, 1]) }, RangeError, "billboard size 0");
    await bad({ colors: floats([0, 1.5, 0]) }, RangeError, "between 0 and 1");
    for (const opacity of [-0.1, 1.1]) {
        await bad({ opacity }, RangeError, "opacity must be between 0 and 1");
    }
    const tooMany = 2 ** 16 + 1;
    await bad({ positions: new Float32Array(3 * tooMany) }, RangeError, "at most 65536");
    await bad({ positions: new Array(tooMany) }, RangeError, "at most 65536");
    await bad({ sizes: new Float32Array(2 * tooMany) }, RangeError, "at most 65536");
    await bad({ uv_rects: new Float32Array(4 * tooMany) }, RangeError, "at most 65536");
    await bad({ colors: new Float32Array(3 * tooMany) }, RangeError, "at most 65536");

    // Textures there are none of: never made, the white one, removed
    const gone = renderer.upload_texture(1, 1, new Uint8Array(4));
    renderer.remove_texture(gone);
    for (const texture of [0, gone, gone + 1, 2 ** 40]) {
        await bad({ texture }, RangeError, `texture ${texture} `);
    }
    for (const texture of [-1, 0.5, NaN]) {
        await bad({ texture }, RangeError, "description.texture");
    }
    await bad({ texture: "1" }, TypeError, "description.texture");

    for (const field of ["positions", "sizes", "colors"]) {
        for (const value of [undefined, null, 1, "1"]) {
            await bad({ [field]: value }, TypeError, `description.${field}`);
        }
    }
    await bad({ uv_rects: 1 }, TypeError, "description.uv_rects");
    for (const field of ["size_in_pixels", "depth_test"]) {
        for (const value of [undefined, null, 0]) {
            await bad({ [field]: value }, TypeError, `description.${field}`);
        }
    }
    await throws(() => renderer.create_billboards(null), TypeError, "description");
    await throws(() => renderer.create_billboards(), TypeError, "description");

    for (const unknown of [id + 1, id + 100]) {
        await throws(() => renderer.update_billboards(unknown, billboard()), RangeError, `billboards ${unknown}`);
        await throws(() => renderer.remove_billboards(unknown), RangeError, `billboards ${unknown}`);
    }
    for (const value of [-1, 0.5, NaN, 2 ** 53]) {
        await throws(() => renderer.update_billboards(value, billboard()), RangeError, "id");
        await throws(() => renderer.remove_billboards(value), RangeError, "id");
    }
    for (const value of ["0", null, undefined, 0n]) {
        await throws(() => renderer.update_billboards(value, billboard()), TypeError, "id");
        await throws(() => renderer.remove_billboards(value), TypeError, "id");
    }
    // Nothing was changed, and no id was taken
    check(same([...await renderNow(renderer, camera, w, h)], before));

    // As many as fit
    renderer.update_billboards(id, billboard({ positions: new Float32Array(3 * (tooMany - 1)), sizes: [[0, 0]] }));
    renderer.remove_billboards(id);
    await throws(() => renderer.remove_billboards(id), RangeError, "billboards 0");
    await throws(() => renderer.update_billboards(id, billboard()), RangeError, "billboards 0");
    check(renderer.create_billboards(billboard()) === 1);
    await throws(() => renderer.update_billboards(id, billboard()), RangeError, "billboards 0");
}

async function renderer_destroys_replaced_marker_buffers() {
    const renderer = await makeRenderer(4, 4);
    const many = (count) => rowOfSpheres({ positions: new Float32Array(3 * count), colors: new Float32Array([1, 1, 1]) });

    await recordingDestroyedBuffers(async (taken) => {
        const id = renderer.create_markers(many(100));
        renderer.update_markers(id, many(100));
        check(same(taken(), []), "the buffer is written again");
        renderer.update_markers(id, many(1000));
        check(same(taken(), ["Marker Instance Buffer"]), "growth");
        renderer.update_markers(id, many(10));
        check(same(taken(), ["Marker Instance Buffer"]), "shrinking");
        renderer.update_markers(id, many(0));
        check(same(taken(), ["Marker Instance Buffer"]), "emptied");
        renderer.update_markers(id, many(10));
        check(same(taken(), []));
        renderer.remove_markers(id);
        check(same(taken(), ["Marker Instance Buffer"]), "removal");
    });
}

// ----------------------------------------------------------------- transparency

/** 0.5 and 0.25 of a full channel in linear space, in 8 bit sRGB. */
const [HALF, QUARTER] = [188, 137];

const near3 = (actual, expected) => actual.every((value, k) => Math.abs(value - expected[k]) <= 3);

async function renderer_opacity_blends() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = markersCamera();
    const shown = async (expected, what) => {
        const rgb = rgbAt(await renderNow(renderer, camera, w, h), w / 2, h / 2);
        check(near3(rgb, expected), `${what}: ${rgb}, expected ${expected}`);
    };
    const cube = (y, color, opacity) => ({
        shape: "cube", positions: [[0, y, 0]], scales: [0.5], colors: [color], opacity,
    });

    // An asset near the camera, markers below it and a line over everything
    const sheet = new rr.Mesh([new rr.Triangle([-9, 0, 9], [9, 0, 9], [0, 0, -9])]);
    const [asset] = renderer.upload_asset(sheet, 1);
    renderer.set_asset_transform(asset, new rr.Twist([0, 2, 0]));
    renderer.set_asset_color(asset, [1, 0, 0]);
    await shown([255, 0, 0], "opaque asset");
    renderer.set_asset_opacity(asset, 0.5);
    await shown([HALF, 0, 0], "asset");
    const markers = renderer.create_markers(cube(0, [0, 0, 1], 0.5));
    await shown([HALF, 0, QUARTER], "markers behind an asset");
    renderer.update_markers(markers, cube(0, [0, 0, 1]));
    await shown([HALF, 0, HALF], "opaque by default");
    const line = acrossTheFrame({ depth_test: false, colors: [[0, 1, 0]], width_px: 8 });
    const id = renderer.create_line_strip({ ...line, opacity: 0.5 });
    await shown([QUARTER, HALF, QUARTER], "line over everything");
    renderer.update_line_strip(id, line);
    await shown([0, 255, 0], "opaque line");
    renderer.update_line_strip(id, { ...line, opacity: 0 });
    renderer.set_asset_opacity(asset, 0);
    renderer.remove_markers(markers);
    await shown([0, 0, 0], "opacity 0");
}

async function renderer_opacity_arguments_are_checked() {
    const [w, h] = [32, 32];
    const renderer = await makeRenderer(w, h);
    addBlock(renderer, 1.0, 4, 4, 2);
    const camera = new rr.OrbitCamera([6, 6, 3], 10);
    const [asset] = renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 1);
    const line = renderer.create_line_strip(acrossTheFrame());
    const markers = renderer.create_markers(rowOfSpheres());
    const before = [...await renderNow(renderer, camera, w, h)];
    const calls = [
        (opacity) => renderer.set_asset_opacity(asset, opacity),
        (opacity) => renderer.set_geometry_layer_opacity(0, opacity),
        (opacity) => renderer.create_line_strip(acrossTheFrame({ opacity })),
        (opacity) => renderer.update_line_strip(line, acrossTheFrame({ opacity })),
        (opacity) => renderer.create_markers(rowOfSpheres({ opacity })),
        (opacity) => renderer.update_markers(markers, rowOfSpheres({ opacity })),
    ];
    for (const call of calls) {
        for (const opacity of [-0.1, 1.1, NaN, Infinity, -Infinity, 1e300]) {
            await throws(() => call(opacity), RangeError, "opacity must be between 0 and 1");
        }
        for (const opacity of ["0.5", null, true, {}]) {
            await throws(() => call(opacity), TypeError, "opacity");
        }
    }
    await throws(() => renderer.set_asset_opacity(asset), TypeError, "opacity");
    await throws(() => renderer.set_geometry_layer_opacity(0), TypeError, "opacity");

    for (const layer of [64, -1, 1.5, NaN]) {
        await throws(() => renderer.set_geometry_layer_opacity(layer, 0.5), RangeError, "layer");
    }
    await throws(() => renderer.set_geometry_layer_opacity("0", 0.5), TypeError, "layer");
    for (const id of [asset + 1, -1, 0.5]) {
        await throws(() => renderer.set_asset_opacity(id, 0.5), RangeError, "instance");
    }
    await throws(() => renderer.set_asset_opacity("0", 0.5), TypeError, "instance_id");

    // Nothing was changed and no id was taken
    check(same([...await renderNow(renderer, camera, w, h)], before));
    for (const call of calls) {
        for (const opacity of [0, 0.5, 1]) {
            call(opacity);
        }
    }
    check(renderer.create_line_strip(acrossTheFrame()) === line + 4);
    check(renderer.create_markers(rowOfSpheres()) === markers + 4);
    renderer.remove_asset(asset);
    await throws(() => renderer.set_asset_opacity(asset, 0.5), RangeError, `instance ${asset}`);
}

async function renderer_refuses_counts_no_buffer_holds() {
    const renderer = await makeRenderer(32, 32);
    const mesh = new rr.Mesh([FRONT_TRIANGLE]);
    // Buffers of tens of GB of instances
    for (const count of [2 ** 30, 2 ** 31, 2 ** 32 - 1]) {
        await throws(() => renderer.upload_asset(mesh, count), RangeError, "do not fit");
    }
    // Nothing was taken and the module works on
    check(same([...renderer.upload_asset(mesh, 2)], [0, 1]));
}

async function renderer_destroys_replaced_transparent_buffers() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const shown = async () => [...await renderNow(renderer, markersCamera(), w, h)];
    // The first ones are in view, the others far away
    const many = (count, fields) => {
        const positions = new Float32Array(3 * count).fill(1000);
        positions.set([-2, 0, 0, 0, 0, 0, 2, 0, 0]);
        return rowOfSpheres({ positions, colors: new Float32Array([1, 1, 1]), opacity: 0.5, ...fields });
    };

    // All out of view
    const billboards = (count) => ({
        positions: new Float32Array(3 * count).fill(1000),
        sizes: new Float32Array([1, 1]),
        colors: new Float32Array([1, 1, 1]),
        size_in_pixels: false,
        depth_test: true,
    });

    await recordingDestroyedBuffers(async (taken, made) => {
        const id = renderer.create_markers(many(3));
        const labels = renderer.create_billboards(billboards(3));
        const assets = renderer.upload_asset(new rr.Mesh([FRONT_TRIANGLE]), 3000);
        for (const asset of assets) {
            renderer.set_asset_transform(asset, new rr.Twist([1000, 0, 0]));
        }
        renderer.set_asset_opacity(assets[0], 0.5);
        const few = await shown();
        taken();
        made();
        check(same(await shown(), few));
        check(same(taken(), []) && same(made(), []), "frames make no buffers");

        renderer.update_markers(id, many(3000));
        taken();
        check(same(await shown(), few));
        check(same(taken(), ["Transparent Marker Buffer"]), "more markers");
        for (const asset of assets) {
            renderer.set_asset_opacity(asset, 0.5);
        }
        check(same(await shown(), few));
        check(same(taken(), ["Transparent Asset Buffer"]), "more instances");
        renderer.update_billboards(labels, billboards(3000));
        check(same(await shown(), few));
        check(same(taken(), ["Billboard Buffer"]), "more billboards");
    });
}

// -------------------------------------------------------------- textures

const RED_TEXEL = [255, 0, 0, 255];
const GREEN_TEXEL = [0, 255, 0, 255];
const texels = (...colors) => new Uint8Array(colors.flat());
const reddish = ([r, g, b]) => r > 200 && g < 90 && b === 0;
const greenish = ([r, g, b]) => g > 200 && r < 90 && b === 0;
const whitish = (rgb) => rgb.every((value) => value > 240);

async function renderer_draws_textured_assets() {
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const camera = markersCamera();
    // The pixels a quarter in from the left, the right, the top and the bottom
    const sample = async () => {
        const frame = await renderNow(renderer, camera, w, h);
        const places = [[w / 4, h / 2], [3 * w / 4, h / 2], [w / 2, h / 4], [w / 2, 3 * h / 4]];
        return places.map(([x, y]) => rgbAt(frame, x, y));
    };
    const shows = async (expected, what) => {
        const colors = await sample();
        check(expected.every((like, k) => !like || like(colors[k])), `${what}: ${fmt(colors)}`);
    };
    const [id] = renderer.upload_asset(rr.Mesh.quad(6, 6), 1);

    // Columns from the left, which is -X
    const across = renderer.upload_texture(2, 1, texels(RED_TEXEL, GREEN_TEXEL));
    check(across === 1);
    renderer.set_asset_texture(id, across);
    await shows([reddish, greenish], "columns");

    // Rows from the top, which is -Z. The data of an ImageData is clamped
    const down = renderer.upload_texture(1, 2, new Uint8ClampedArray([...RED_TEXEL, ...GREEN_TEXEL]));
    check(down === 2);
    renderer.set_asset_texture(id, down);
    await shows([null, null, reddish, greenish], "rows");

    renderer.set_asset_color(id, [0, 1, 0]);
    await shows([null, null, (rgb) => rgb[0] === 0 && rgb[1] < 90, greenish], "with a color");
    renderer.set_asset_color(id, [1, 1, 1]);

    renderer.update_texture(down, new Uint8ClampedArray([...GREEN_TEXEL, ...RED_TEXEL]));
    await shows([null, null, greenish, reddish], "updated");
    renderer.update_texture(down, texels(RED_TEXEL, RED_TEXEL));
    await shows([reddish, reddish, reddish, reddish], "updated again");

    renderer.set_asset_texture(id, null);
    await shows([whitish, whitish, whitish, whitish], "taken off");

    renderer.set_asset_texture(id, down);
    const destroyed = [];
    const { destroy } = GPUTexture.prototype;
    GPUTexture.prototype.destroy = function () {
        destroyed.push(this.label);
        destroy.call(this);
    };
    try {
        await shows([reddish, reddish, reddish, reddish], "put back");
        check(same(destroyed, []), "nothing replaced");
        renderer.remove_texture(down);
        check(same(destroyed, ["Asset Texture"]), `destroyed ${fmt(destroyed)}`);
    } finally {
        GPUTexture.prototype.destroy = destroy;
    }
    await shows([whitish, whitish, whitish, whitish], "removed");
    // The other one is still there
    renderer.set_asset_texture(id, across);
    await shows([reddish, greenish], "the other one");
}

async function renderer_texture_checks_arguments() {
    const renderer = await makeRenderer(8, 8);
    const red = texels(RED_TEXEL);
    const [instance] = renderer.upload_asset(rr.Mesh.quad(1, 1), 1);

    for (const [width, height] of [[0, 1], [1, 0], [0, 0], [8193, 1], [1, 8193], [U32_MAX, U32_MAX]]) {
        await throws(() => renderer.upload_texture(width, height, red), RangeError, "texture size");
    }
    for (const size of [-1, 1.5, NaN, 2 ** 32]) {
        await throws(() => renderer.upload_texture(size, 1, red), RangeError, "width");
        await throws(() => renderer.upload_texture(1, size, red), RangeError, "height");
    }
    await throws(() => renderer.upload_texture("1", 1, red), TypeError, "width");
    await throws(() => renderer.upload_texture(1, undefined, red), TypeError, "height");
    for (const length of [0, 3, 5, 8]) {
        await throws(() => renderer.upload_texture(1, 1, new Uint8Array(length)), RangeError, "needs 4 bytes");
    }
    for (const rgba of [[255, 0, 0, 255], new Float32Array(4), new ArrayBuffer(4), null, undefined]) {
        await throws(() => renderer.upload_texture(1, 1, rgba), TypeError, "rgba");
    }
    const detached = texels(RED_TEXEL);
    structuredClone(detached.buffer, { transfer: [detached.buffer] });
    await throws(() => renderer.upload_texture(1, 1, detached), RangeError, "got 0");

    // The largest side the device takes, and the failed uploads took no ids
    const wide = renderer.upload_texture(8192, 1, new Uint8Array(4 * 8192));
    check(wide === 1);
    const texture = renderer.upload_texture(2, 1, texels(RED_TEXEL, GREEN_TEXEL));
    check(texture === 2);

    await throws(() => renderer.update_texture(texture, red), RangeError, "needs 8 bytes");
    await throws(() => renderer.update_texture(texture, new Uint8Array(12)), RangeError, "needs 8 bytes");
    await throws(() => renderer.update_texture(texture, null), TypeError, "rgba");

    renderer.set_asset_texture(instance, texture);
    renderer.remove_texture(texture);
    // Neither removed ids nor ids no upload returned, 0 among them
    for (const id of [texture, 0, 3, 2 ** 40]) {
        const gone = `texture ${id} `;
        await throws(() => renderer.set_asset_texture(instance, id), RangeError, gone);
        await throws(() => renderer.update_texture(id, red), RangeError, gone);
        await throws(() => renderer.remove_texture(id), RangeError, gone);
    }
    for (const id of [-1, 0.5, NaN]) {
        await throws(() => renderer.set_asset_texture(instance, id), RangeError, "texture_id");
        await throws(() => renderer.update_texture(id, red), RangeError, "texture_id");
        await throws(() => renderer.remove_texture(id), RangeError, "texture_id");
    }
    for (const id of ["1", undefined]) {
        await throws(() => renderer.set_asset_texture(instance, id), TypeError, "texture_id");
        await throws(() => renderer.remove_texture(id), TypeError, "texture_id");
    }
    await throws(() => renderer.set_asset_texture(instance + 1, null), RangeError, "instance 1");
    await throws(() => renderer.set_asset_texture(instance + 1, wide), RangeError, "instance 1");
    renderer.remove_asset(instance);
    await throws(() => renderer.set_asset_texture(instance, wide), RangeError, "instance 0");

    // Ids are not reused
    check(renderer.upload_texture(1, 1, red) === 3);
    renderer.remove_texture(wide);
}

async function mesh_uvs_are_checked() {
    const triangles = [FRONT_TRIANGLE, FRONT_TRIANGLE];
    // With none, the renderer projects the texture
    for (const uvs of [undefined, null, new Float32Array(12), new Float32Array(12).fill(-3)]) {
        new rr.Mesh(triangles, uvs);
    }
    new rr.Mesh([], new Float32Array(0));
    for (const length of [0, 6, 11, 13, 18]) {
        await throws(() => new rr.Mesh(triangles, new Float32Array(length)), RangeError, "6 per triangle");
    }
    for (const value of [NaN, Infinity, -Infinity]) {
        const uvs = new Float32Array(12);
        uvs[7] = value;
        await throws(() => new rr.Mesh(triangles, uvs), RangeError, "uvs[7]");
    }
    for (const uvs of [Array(12).fill(0), new Float64Array(12), new Uint8Array(12), 0, "uv"]) {
        await throws(() => new rr.Mesh(triangles, uvs), TypeError, "uvs");
    }

    // A rectangle in the XZ plane around the origin, facing +Y
    const quad = rr.Mesh.quad(2, 4);
    const faces = quad.triangles;
    check(faces.length === 2);
    const corners = faces.flatMap(({ v0, v1, v2 }) => [v0, v1, v2]);
    check(corners.every(([x, y, z]) => Math.abs(x) === 1 && y === 0 && Math.abs(z) === 2), fmt(corners));
    for (const { v0, v1, v2 } of faces) {
        const [a, b] = [v1, v2].map((v) => v.map((value, axis) => value - v0[axis]));
        check(a[2] * b[0] - a[0] * b[2] > 0, "faces down");
    }
    for (const size of [0, -1, NaN, Infinity, 1e39, 1e-46]) {
        await throws(() => rr.Mesh.quad(size, 1), RangeError, "width");
        await throws(() => rr.Mesh.quad(1, size), RangeError, "height");
    }
    await throws(() => rr.Mesh.quad("1", 1), TypeError, "width");
    await throws(() => rr.Mesh.quad(1), TypeError, "height");

    // The UVs given are used, until the triangles are replaced
    const [w, h] = [64, 64];
    const renderer = await makeRenderer(w, h);
    const green = new Float32Array(12);
    for (let k = 0; k < green.length; k += 2) {
        green.set([0.75, 0.5], k);
    }
    const square = rr.Mesh.quad(6, 6).triangles;
    const mesh = new rr.Mesh(square, green);
    const [id] = renderer.upload_asset(mesh, 1);
    renderer.set_asset_texture(id, renderer.upload_texture(2, 1, texels(RED_TEXEL, GREEN_TEXEL)));
    const leftPixel = async () => rgbAt(await renderNow(renderer, markersCamera(), w, h), w / 4, h / 2);
    check(greenish(await leftPixel()), "the UVs given");
    mesh.triangles = square;
    renderer.update_asset(id, mesh);
    check(reddish(await leftPixel()), "projected");
}

const TEST_CASES = [
    module_exports_its_classes,
    point_i_has_the_voxelizer_interface,
    value_classes_have_properties,
    value_classes_check_their_arguments,
    classes_without_constructor_can_not_be_used,
    freed_objects_can_not_be_used,
    camera_default_looks_down_negative_z,
    camera_new_takes_degrees,
    camera_view_proj_is_column_major,
    camera_mutations_match_rust,
    camera_fields_are_writable,
    camera_with_clip_planes_returns_a_copy,
    camera_get_state_checks_arguments,
    stl_read_ascii_bytes,
    stl_read_binary_bytes,
    stl_read_rejects_bad_input,
    stl_triangles_are_copies,
    mesh_from_geometry_makes_primitives,
    mesh_from_geometry_rejects_bad_input,
    tesselator_requires_configure,
    tesselator_checks_voxel_size,
    tesselator_rejects_unaligned_blocks,
    tesselator_full_block_is_a_box,
    tesselator_culls_chunks_out_of_view,
    tesselator_toggles_marching_cubes,
    tesselator_takes_voxelizer_points,
    tesselator_rejects_other_objects,
    voxel_group_has_the_voxelizer_interface,
    tesselator_replace_requires_configure,
    tesselator_replace_matches_update,
    tesselator_replace_clears_old_voxels,
    tesselator_replace_rejects_bad_groups,
    tesselator_takes_wire_blocks,
    tesselator_replace_takes_wire_groups,
    renderer_configure_checks_size,
    renderer_configure_checks_colors,
    renderer_configure_checks_terrain_coloring,
    renderer_clears_to_background_color,
    renderer_color_depth_range_recolors_voxels,
    renderer_height_coloring_recolors_voxels,
    renderer_render_checks_arguments,
    renderer_writes_any_byte_array,
    renderer_render_rgba_swaps_channels,
    renderer_first_frame_is_zeros,
    renderer_draws_voxels,
    renderer_draws_only_replaced_voxels,
    renderer_update_geometry_takes_the_delta,
    renderer_draws_assets,
    renderer_colors_assets,
    renderer_rejects_unknown_instances,
    renderer_upload_checks_arguments,
    renderer_rejects_removed_instances,
    renderer_update_asset_checks_arguments,
    renderer_destroys_replaced_asset_buffers,
    renderer_destroys_replaced_output_buffers,
    renderer_destroys_replaced_textures,
    renderer_destroys_replaced_geometry_buffers,
    renderer_resize_restarts_readback,
    renderer_is_busy_while_rendering,
    renderer_survives_a_detached_out,
    renderer_hides_the_environment,
    renderer_layers_are_independent,
    renderer_layer_arguments_are_checked,
    renderer_frame_done,
    renderer_canvas_checks_arguments,
    urdf_description_reads_everything,
    urdf_data_is_plain,
    urdf_read_rejects_bad_input,
    urdf_robot_moves_links,
    renderer_draws_grids,
    renderer_grid_follows_frames,
    renderer_grid_checks_arguments,
    renderer_destroys_replaced_grid_buffers,
    renderer_draws_line_strips,
    renderer_line_strip_checks_arguments,
    renderer_destroys_replaced_line_buffers,
    renderer_draws_markers,
    renderer_marker_arguments_are_checked,
    renderer_destroys_replaced_marker_buffers,
    renderer_opacity_blends,
    renderer_opacity_arguments_are_checked,
    renderer_refuses_counts_no_buffer_holds,
    renderer_destroys_replaced_transparent_buffers,
    renderer_draws_textured_assets,
    renderer_texture_checks_arguments,
    mesh_uvs_are_checked,
    renderer_draws_billboards,
    billboard_arguments_are_checked,
];

process.exit(await main(TEST_CASES));
