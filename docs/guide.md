# Guide

[Back to README](../README.md)

- [The building blocks](#the-building-blocks)
- [Voxel input](#voxel-input)
- [Tesselator](#tesselator)
- [Renderer](#renderer)
- [Layers](#layers)
- [Meshes](#meshes)
- [Robots](#robots)
- [Grids](#grids)
- [Lines](#lines)
- [Markers](#markers)
- [Billboards](#billboards)
- [Transparency](#transparency)
- [Camera](#camera)

## The building blocks

The crate has four traits in `src/lib.rs`, each with one implementation:

| Trait | Implementation | Job |
|---|---|---|
| `Tesselator` | `CpuTesselator` (`tesselator`) | Turns voxels into triangle chunks |
| `Renderer` | `WgpuAccelerated` (`renderer`) | Holds geometry, meshes and grids on the GPU and renders frames |
| `Robot` | `UrdfRobot` (`robot`) | Computes link poses of a URDF robot from joint values |
| `Camera` | `OrbitCamera` (`camera`) | A camera orbiting a target point |

A frame is made like this:

1. Voxels go into the tesselator (`update_input_geometry` or
   `replace_input_geometry`).
2. The tesselator gives triangle chunks for what changed
   (`get_output_geometry_delta`) and they go to the renderer
   (`update_geometry`).
3. Meshes are uploaded once (`upload_asset`) and moved every frame
   (`set_asset_transform`).
4. `render(camera_state, buffer)` draws the frame.

Geometry, meshes, lines, markers and settings can change any number of times between frames,
or without frames at all: every call hands its GPU writes over at once
instead of holding them for the next frame.

The world is Y up. Coordinates are in meters if you set the voxel size and
mesh sizes in meters.

## Voxel input

The tesselator takes voxels in two forms. Both match what
[r3v-voxelizer](https://github.com/igorosky/r3v-voxelizer) returns with
`compress` on.

**Blocks (`PointI`)**, for incremental updates (r3v-voxelizer `add_points`):

- one `PointI { x, y, z, i }` per 4x4x2 block of voxels,
- `x`, `y`, `z` is the block origin in voxels: `x` and `y` multiples of 4, `z` a multiple of 2,
- `i` is a 32 bit occupancy mask, bit `lx | ly << 2 | lz << 4` for voxel `(lx, ly, lz)` inside the block,
- a block replaces whatever mask was stored at its origin, so `i = 0` clears it and `u32::MAX` fills it.

**Groups (`VoxelGroup`)**, for the whole map at once (r3v-voxelizer
`get_all_points_compressed`):

- one group per cube of 64x64x64 voxels,
- `point` is the group key: voxel coordinates shifted right by 6 (`point.i` is ignored, keys outside `[-2^25, 2^25)` wrap),
- `values[k]` is the occupancy of the 4x4x4 page whose offset in the group, with the bits of x, y and z interleaved from the lowest one, is `k`,
- bit `x + 4 * y + 16 * z` of a value is set when voxel `(x, y, z)` of the page is occupied.

`VoxelGroup::blocks()` splits a group into `PointI` blocks.

## Tesselator

```rust
let mut tesselator = CpuTesselator::new();
tesselator.configure(CpuTesselatorConfiguration {
    voxel_size: 0.1,               // voxel edge length in world units
    marching_cubes_enabled: false, // true smooths the surface
});
```

- `update_input_geometry(&blocks)` applies a list of blocks.
- `replace_input_geometry(&groups)` drops every voxel the tesselator holds and
  keeps only the given groups. Only chunks that really changed are rebuilt.
- `get_output_geometry_delta(&context)` returns the triangles of the chunks
  that changed (16x16x16 voxels each), or `None` when nothing changed.
- `set_marching_cubes_enabled(bool)` switches smoothing at runtime and
  rebuilds everything.

The context can hold the camera frustum
(`CpuTesselatorContext { camera_frustum: Some(state.frustum()) }`). Then only
visible chunks are rebuilt and the rest wait for a later call. To rebuild
everything, pass `None` and drain the deltas:

```rust
let all = CpuTesselatorContext { camera_frustum: None };
while let Some(delta) = tesselator.get_output_geometry_delta(&all) {
    renderer.update_geometry(delta);
}
```

With the `multi-threaded` feature the tesselator uses rayon.

## Renderer

`WgpuAccelerated::new()` returns `None` when there is no GPU adapter
(`new_async()` is the async version). Configure it before the first frame:

```rust
renderer.configure(WgpuAcceleratedConfiguration {
    width: 1280,
    height: 720,
    background_color: [0.0, 0.0, 0.0],             // sRGB, 0..1
    color_depth_range: DEFAULT_COLOR_DEPTH_RANGE,  // 50 m
    terrain_coloring: TerrainColoring::default(),
});
```

`configure` can be called again at any time, for example to resize.

### Frames

- `render(&camera_state, &mut buffer)` writes `width * height * 4` bytes of
  BGRA, 8 bit sRGB, rows from the top, no padding.
- Frames are read back one call late. The first call, and the first call after
  a size change, gives zeros.

### Voxel colors

By default voxels are colored by their distance along the camera's forward
axis, with the turbo colormap running once over `color_depth_range`.

`TerrainColoring` switches to coloring by height with a hypsometric colormap
(blue below the neutral height, then green, yellow, brown and white above it):

| Field | Meaning |
|---|---|
| `height_coloring_enabled` | Color by height instead of distance |
| `relative_to_robot` | Neutral height is `robot_height` (true) or 0 (false) |
| `robot_height` | Height of the robot, used with `relative_to_robot` |
| `height_offset` | Added to the neutral height |
| `height_knee` | Distance from the neutral height after which colors change slower (logarithmic), default 0.5 |
| `height_gain` | How quickly colors run toward the ends of the colormap, default 0.35 |
| `height_bands` | 0 for a continuous colormap, otherwise that many flat color bands |

### Frustum culling

The renderer skips chunks outside the camera view. It is on by default,
`set_frustum_culling(false)` turns it off and `drawn_chunks()` returns
`(drawn, total)` of the last frame (of the visible [layers](#layers)).

## Layers

Voxel geometry goes into numbered layers, `0` to `MAX_GEOMETRY_LAYERS - 1`
(`renderer::MAX_GEOMETRY_LAYERS`, 64). A layer keeps chunks of its own: the
same chunk index in two layers is two chunks, so a coarse map and a fine crop
made by tesselators with different voxel sizes do not overwrite each other.
`update_geometry(delta)` is `update_geometry_layer(0, delta)`; a program that
never names a layer works on layer 0 only, drawn by the colormap as before.

```rust
renderer.update_geometry_layer(0, coarse_delta);          // whole map, voxel size 0.2
renderer.update_geometry_layer(1, fine_delta);            // crop box, voxel size 0.05
renderer.set_geometry_layer_color(1, Some([1.0, 0.5, 0.0])); // flat orange, still lit
renderer.set_geometry_layer_visible(0, false);            // hide the coarse map
renderer.clear_geometry_layer(1);                         // drop every chunk of layer 1
```

- Layers start empty, visible and drawn by the colormap.
- `set_geometry_layer_visible(layer, false)` hides a layer without touching its
  chunks: updates still apply and showing it again needs no new tesselation.
- `set_geometry_layer_color(layer, Some([r, g, b]))` draws the layer in one flat
  sRGB color (components in 0..1), lit like the rest, instead of by the
  colormap. `None` goes back to the colormap. Colormap settings
  (`TerrainColoring`, `color_depth_range`) do not change a tinted layer.
- `clear_geometry_layer(layer)` drops every chunk of the layer. Its visibility,
  tint and opacity stay.
- A layer number from `MAX_GEOMETRY_LAYERS` on panics in Rust (`RangeError` in
  JavaScript).
- `set_geometry_layer_opacity(layer, opacity)` makes a layer
  [transparent](#transparency).
- `drawn_chunks()` counts the chunks of visible layers only, both the drawn
  ones and the total. A layer of opacity 0 counts as hidden.
- Layers are drawn one after the other, in layer order, with the depth buffer
  shared. They are kept apart by number, not by drawing order.
- All layers share one vertex buffer, as large as the largest buffer of the GPU
  at most. A delta that would not fit into it is refused as a whole, with
  nothing changed: a panic in Rust, `RangeError` in JavaScript, `ValueError` in
  Python, `R3V_INVALID_ARGUMENT` in C and C++.

Layers also serve to color by something the renderer does not know, such as the
time a voxel was first seen: put each time bucket into a layer and give each a
tint.

## Meshes

Meshes are drawn white unless they get a color or a texture.

```rust
let mesh = r3v_renderer::mesh::read_file(Path::new("part.stl"))?; // STL or OBJ
let ids = renderer.upload_asset(mesh, 2);                       // two instances
renderer.set_asset_transform(ids[0], twist);                    // RealTwist: position + quaternion
renderer.set_asset_color(ids[1], [1.0, 0.5, 0.0]);
renderer.set_asset_visibility(ids[1], false);
renderer.set_asset_opacity(ids[0], 0.4);                        // a ghost, 1.0 is opaque
```

- `set_asset_color` takes linear RGB, unlike the colors of layers, line strips,
  markers and billboards, which are sRGB: the same numbers are a lighter color
  here.
- `stl::read_file` / `read_bytes` and `obj::read_file` / `read_bytes` load a
  specific format.
- `shapes::tessellate(&geometry)` turns a URDF box, sphere, cylinder or capsule
  into a mesh.
- `shapes::cone(radius, length)` and `shapes::arrow(radius, length)` give the
  triangles of a cone and an arrow pointing to +Z, centered on the origin. The
  head of an arrow is a cone of `radius` over `shapes::ARROW_HEAD_LENGTH_SHARE`
  (0.35) of its length, the radius of its shaft is
  `shapes::ARROW_SHAFT_RADIUS_SHARE` (0.4) of the head's.

### Textures

An image draped on a mesh, such as a map or a coverage heatmap on the ground.

```rust
let map = renderer.upload_texture(width, height, &rgba);  // 8 bit sRGB RGBA
renderer.set_asset_texture(ids[0], Some(map));
renderer.update_texture(map, &new_rgba);                  // same size
renderer.remove_texture(map);                             // ids[0] is white again
```

In JavaScript, where `rgba` is a `Uint8Array` or a `Uint8ClampedArray` (the
data of an `ImageData`) and the mesh can be a rectangle with the whole image on
it:

```js
const [ground] = renderer.upload_asset(Mesh.quad(20, 20), 1); // in the XZ plane, facing +Y
const map = renderer.upload_texture(image.width, image.height, image.data);
renderer.set_asset_texture(ground, map);                      // null takes it off
```

- `rgba` holds `width * height * 4` bytes, rows from the top. Each side is at
  least 1 and at most `max_texture_dimension_2d` of the device, 8192 here.
  Anything else panics in Rust (`RangeError` in JavaScript, where nothing is
  changed).
- An instance has one texture or none (white). Instances can share one. The
  color of the instance multiplies it.
- On a mesh the alpha of a texture is ignored: a transparent pixel of an image
  shows its color. How much an instance covers what is behind it is its
  [opacity](#transparency) alone, for the whole instance.
  [Billboards](#billboards) do use the alpha.
- Texture coordinates are those of the mesh (`Mesh::uvs`, `new Mesh(triangles,
  uvs)` with a `Float32Array` of `u0 v0 u1 v1 u2 v2` per triangle), `(0, 0)`
  the top left corner of the texture. Without them the texture is projected on
  the bounding box of the mesh.
- `Mesh.quad(width, height)` is a rectangle of `width` along X and `height`
  along Z around the origin, with the top of the texture toward -Z and its left
  toward -X. It is not drawn from below. JavaScript only.
- The texture is filtered linearly and repeats outside 0..1, so along an edge
  of a rectangle up to half a texel of the opposite edge blends in. There are
  no mipmaps: a large image seen small may shimmer.
- Texture ids count up from 1 and are never reused. A removed or never returned
  id panics in Rust (`RangeError` in JavaScript). `remove_texture` frees the
  GPU memory, and the instances and billboards that had the texture are left
  without one.
- `update_texture` uploads the whole image: call it when the image changed, not
  every frame.

### Removing and updating

```rust
renderer.update_asset(ids[0], new_mesh);  // new geometry for both instances
renderer.remove_asset(ids[0]);            // the asset goes, ids[1] with it
```

- An instance id belongs to one asset, the upload that returned it. Ids count
  up from 0 over all uploads and are never reused, so an id that was kept past
  a removal can not change another object.
- `remove_asset(id)` removes the asset `id` belongs to, with all its instances.
  Any of its ids will do.
- `update_asset(id, mesh)` replaces the geometry of that asset, with any number
  of triangles. Instance ids, transforms, colors, opacity, visibility and
  textures stay;
  the texture coordinates are those of the new mesh. To only move an instance,
  set its transform instead.
- A removed or never returned id panics in Rust (`RangeError` in JavaScript,
  where nothing is changed).
- The GPU memory of removed and replaced meshes and instances is used again, so
  a marker or a robot model that is replaced over and over does not grow it.
  The buffers do not shrink.
- All meshes share one vertex buffer (32 bytes per vertex, three per triangle)
  and all instances one buffer per property (28 bytes per instance for the
  transforms, the widest), none larger than the largest buffer of the GPU
  (`max_buffer_size`). What does not fit panics in Rust. In JavaScript
  `upload_asset` and `update_asset` throw a `RangeError` and change nothing, the
  other bindings report an invalid argument for `upload_asset`.
- Textures are not freed by removing assets, only by `remove_texture`.
- An upload with 0 instances keeps nothing, there would be no id to remove the
  mesh with.

## Robots

```rust
let description = r3v_renderer::urdf::read_file(Path::new("robot.urdf"))?;
let mut robot = UrdfRobot::from_description(description);

let joints: HashMap<String, f32> = HashMap::from([("arm_joint".into(), 0.5)]);
let transforms = robot.feed_sensor_input(&joints);
// transforms.links[link] and transforms.visuals[(link, visual_index)] are RealTwists
```

- `urdf::read_file` resolves relative mesh paths against the URDF directory and
  `package://name/` against the closest directory called `name` above the file.
  Other URLs (`file://` too) are left as they are. `urdf::read_str` parses a
  string and leaves all paths as they are.
- Missing joints count as 0, unknown names are ignored.
- The robot does not draw itself. Upload a mesh per visual (file or primitive)
  and set its transform from `transforms.visuals` every frame. The demo
  (`src/main.rs`, `RobotScene`) shows the full pattern, including the Z up to Y
  up rotation.

## Grids

Line grids in the rendered world: a lattice of cells, or a plane when one of
the sizes is 0, placed in the world or relative to a named frame (for example
a robot link).

```rust
let grid = renderer.create_grid(GridDescription {
    size: [10.0, 0.0, 10.0],      // a plane on the ground
    resolution: [1.0, 1.0, 1.0],  // 1 m cells
    color: [0.5, 0.5, 0.5],
    frame: Some("base_link".into()),
    pose: RealTwist::identity(),
});
renderer.set_frame_transform("base_link", base_link_pose); // keep it up to date
```

`GridDescription::default()` is a 10 x 10 m gray ground plane in the world.
A grid attached to a frame is drawn only while the renderer knows the frame's
pose. `update_grid`, `remove_grid` and `remove_frame` change or remove them.

## Lines

Polylines in the rendered world, such as a driven path, a planned path or the
outline of a crop box. A GPU line is one pixel wide, so a strip is drawn as
camera facing quads, one per segment, with a width in pixels. There are no
joins and no anti-aliasing (the renderer has none): each segment sticks out
half the width past its ends, so that consecutive segments overlap and leave
no gap at a bend.

```rust
let path = renderer.create_line_strip(LineDescription {
    points: vec![[0.0, 0.1, 0.0], [1.0, 0.1, 0.5], [2.0, 0.1, 0.5]], // world, Y up
    colors: vec![[1.0, 0.5, 0.0]],  // one for the strip, or one per point
    width_px: 3.0,                  // on the screen, at any distance
    depth_test: true,               // voxels and meshes in front hide it
    opacity: 1.0,                   // opaque
});
renderer.update_line_strip(path, longer_description);  // replaces everything
renderer.remove_line_strip(path);
```

| Field | Meaning |
|---|---|
| `points` | World coordinates, each finite, at most `MAX_LINE_POINTS` (2^20). Fewer than 2 points draw nothing, which is not an error |
| `colors` | sRGB, components in 0..1. Exactly one color for the whole strip, or one per point; between two points the color is interpolated in linear space |
| `width_px` | From 1 to `MAX_LINE_WIDTH_PX` (32) pixels, constant on the screen whatever the distance |
| `depth_test` | True: voxels and meshes in front of the strip hide it, and strips hide each other by depth. False: over everything, strips with a depth test and transparent things included; only billboards without a depth test are over it |
| `opacity` | From 0 (draws nothing) to 1 (opaque), see [Transparency](#transparency) |

- Opaque strips with a depth test are drawn after the voxels, the meshes and the
  grids, those without one after everything [transparent](#transparency), each
  group in the order the strips were created. Ids count up from 0 and are never
  reused.
- `update_line_strip` takes a whole description and uploads all the points:
  call it when the path changed, not every frame. A frame uploads nothing
  for strips.
- A strip that goes behind the camera is cut at the near plane.
- A description with a point that is not finite, a number of colors that is
  neither 1 nor the number of points, a color component outside 0..1, a width
  outside the range or too many points panics in Rust (`RangeError` in
  JavaScript, where nothing is changed). So does an id that was removed or never
  made. `LineDescription::validate` tells why.
- In JavaScript `points` and `colors` are a flat `Float32Array` (`3 * n`
  numbers, the fast path: a path of 100000 samples is one array, not 100000
  objects) or an array of `[x, y, z]` arrays.

## Markers

Many markers of one shape, such as goals, samples or waypoints, set in one
call. A set is one buffer and one draw call, and changing all of its markers
is one upload. The vertex cost still grows with the number of markers, since
each one draws the whole mesh of the shape.

```rust
let goals = renderer.create_markers(MarkersDescription {
    shape: MarkerShape::Arrow,
    positions: vec![[1.0, 0.0, 0.0], [2.0, 0.0, 1.0]], // world, Y up
    scales: vec![0.5],                 // one for all, or one per marker
    colors: vec![[1.0, 0.5, 0.0]],     // sRGB, one for all or one per marker
    orientations: None,                // or a quaternion x, y, z, w per marker
    opacity: 1.0,                      // of the whole set, 1.0 is opaque
});
renderer.update_markers(goals, other_description); // replaces everything
renderer.remove_markers(goals);
```

| Field | Meaning |
|---|---|
| `shape` | `Sphere`, `Cube`, `Cone` or `Arrow`. Cones and arrows point along +X of their own frame |
| `positions` | World coordinates of the centers, each finite, at most `MAX_MARKERS` (2^20). None draws nothing |
| `scales` | In meters, finite and at least 0: the diameter of a sphere, the edge of a cube, both the base diameter and the length of a cone, the length of an arrow (its head is 0.4 of that across). One value or one per marker |
| `colors` | sRGB, components in 0..1. One color or one per marker |
| `orientations` | `None`, or one quaternion x, y, z, w per marker, which is normalized. Finite and not all zeros |
| `opacity` | Of all markers of the set, from 0 (draws nothing) to 1 (opaque), see [Transparency](#transparency) |

- Markers are lit like meshes and hide and are hidden by everything else by
  depth. They are drawn after the voxels and the meshes, before grids and lines.
- Marker ids are apart from all other ids: markers and asset
  instances do not affect each other. Ids count up from 0 and are never reused.
- `update_markers` takes a whole description and uploads all markers, any
  number up to the limit and any shape. To hide a set, update it to no markers
  or to opacity 0, or remove it.
- A description with a value that is not finite or out of range, a number of
  scales or colors that is neither 1 nor the number of markers, another number
  of orientations than of markers or too many markers panics in Rust
  (`RangeError` in JavaScript, where nothing is changed). So does an id that
  was removed or never made. `MarkersDescription::validate` tells why.
- In JavaScript `positions`, `scales`, `colors` and `orientations` are flat
  `Float32Array`s (`3 * n`, `n`, `3 * n` and `4 * n` numbers), or arrays.

## Billboards

Textured rectangles that always face the camera, such as labels, icons or sample
tags. The renderer has no fonts: draw the text of the labels into one image (a
texture atlas, e.g. with a 2D canvas), upload it as a [texture](#textures) and
give each billboard its region of it.

```rust
let atlas = renderer.upload_texture(width, height, &rgba);
let labels = renderer.create_billboards(BillboardsDescription {
    texture: Some(atlas),              // or None: rectangles in their colors
    positions: vec![[1.0, 1.0, 0.0], [2.0, 1.0, 1.0]], // centers, world, Y up
    sizes: vec![[64.0, 16.0]],         // one for all, or one per billboard
    size_in_pixels: true,              // false: meters
    uv_rects: vec![[0.0, 0.0, 0.5, 0.25], [0.5, 0.0, 1.0, 0.25]],
    colors: vec![[1.0; 3]],            // sRGB, multiplies the texture
    opacity: 1.0,
    depth_test: true,                  // false: over everything
});
renderer.update_billboards(labels, other_description); // replaces everything
renderer.remove_billboards(labels);
```

In JavaScript the description is a plain object with the same names, `texture`,
`uv_rects` and `opacity` may be left out:

```js
const canvas = new OffscreenCanvas(256, 64);
const context = canvas.getContext("2d");
context.fillStyle = "white";
context.font = "24px sans-serif";
context.fillText("goal", 4, 24);
const atlas = renderer.upload_texture(256, 64, context.getImageData(0, 0, 256, 64).data);
const labels = renderer.create_billboards({
    texture: atlas, positions: [[1, 1, 0]], sizes: [[64, 32]], size_in_pixels: true,
    uv_rects: [[0, 0, 0.25, 0.5]], colors: [[1, 1, 1]], depth_test: false,
});
```

| Field | Meaning |
|---|---|
| `texture` | A texture of `upload_texture`, or `None` |
| `positions` | World coordinates of the centers, each finite, at most `MAX_BILLBOARDS` (`billboards::MAX_BILLBOARDS`, 2^16). None draws nothing |
| `sizes` | Width and height, finite and at least 0. One pair or one per billboard. A side of 0 draws nothing |
| `size_in_pixels` | True: pixels of the frame, the same at any distance. False: meters |
| `uv_rects` | `u0 v0 u1 v1`, finite, `(0, 0)` the top left corner of the texture and `(u0, v0)` that of the billboard. None for the whole texture, one for all or one per billboard |
| `colors` | sRGB, components in 0..1, multiplying the texture. One color or one per billboard |
| `opacity` | Of all billboards of the set, from 0 (draws nothing) to 1, on top of the alpha of the texture |
| `depth_test` | True: what is opaque and in front hides them. False: drawn over everything |

- A billboard is a rectangle parallel to the screen around its position, with
  the top of its region up. It is not lit.
- Each pixel covers what is behind it by the alpha of the texture times the
  opacity of the set, and is blended like everything
  [transparent](#transparency), also at opacity 1. Clear parts hide nothing.
  The alpha is not premultiplied, as `getImageData` gives it.
- A billboard with `depth_test: true` writes no depth, even a fully opaque one,
  so a transparent thing with a nearer center but a surface behind the billboard
  (typically a voxel chunk of a half transparent layer) tints it.
- `MAX_BILLBOARDS` limits one set, not the number of sets: what a frame costs
  grows with the billboards of all sets and is not bounded.
- The texture is filtered linearly within the region: neighbors in an atlas do
  not bleed in, and the color of a clear texel does not show at the edge of an
  opaque one. A region beyond 0..1 repeats the texture, swapped corners mirror
  it. There are no mipmaps: a billboard much smaller than its region shimmers,
  so draw the atlas at about the size it is shown at. In pixels, a billboard as
  large as its region is sharpest.
- `update_texture` shows in the billboards at once. Removing the texture leaves
  them without one: rectangles in their colors. Updating a set with a removed
  or never made texture panics in Rust (`RangeError` in JavaScript).
- Billboard ids are apart from all other ids, count up from 0 and are never
  reused.
- `update_billboards` takes a whole description. Changing billboards costs no
  GPU memory: they are uploaded by the frames, sorted by distance.
- A description with a value that is not finite or out of range, a number of
  sizes, rects or colors that does not fit, too many billboards or an unknown
  texture panics in Rust (`RangeError` in JavaScript, where nothing is
  changed). So does an id that was removed or never made.
  `BillboardsDescription::validate` tells why, except for the texture.

## Transparency

Asset instances, voxel layers, line strips, marker sets and billboard sets have
an opacity from 0 to 1: a ghost of the robot at a planned pose, a crop box to look into, a
safety zone.

```rust
renderer.set_asset_opacity(ghost, 0.4);
renderer.set_geometry_layer_opacity(1, 0.5);
// and `opacity` in LineDescription, MarkersDescription and BillboardsDescription
```

- 1 is opaque and the default, drawn exactly as without any of this. 0 draws
  nothing. An opacity outside 0..=1 or NaN panics in Rust (`RangeError` in
  JavaScript, where nothing is changed).
- The opacity belongs to the object: updating the geometry of an asset, clearing
  a layer or changing a color or a texture keeps it. Hiding works at any opacity.
  The alpha of a [texture](#textures) has no part in it, except for
  [billboards](#billboards).
- Blending is in linear space: half of white over black is 188 in sRGB.

A frame is drawn in this order:

1. Everything opaque: voxels, meshes, markers, grids, line strips with a depth
   test.
2. Everything transparent and the billboards, sorted by distance from the
   camera, the farthest first. It is hidden by opaque things in front of it, but
   hides nothing itself.
3. The line strips with `depth_test: false`, opaque and transparent ones, in the
   order they were created: they are over everything.
4. The billboards with `depth_test: false`, the farthest first: they are over
   the strips too.

What is sorted, all in one list, and by which distance:

| | Sorted by |
|---|---|
| Asset instances, each one | Its position (the origin of the mesh) |
| Markers, each one | Its position |
| Billboards, each one | Its position |
| Voxel layers, each chunk | The center of the box around its triangles |
| Line strips, each one | The center of the box around its points |

- One distance for a whole object is a simplification. Large or long ones that
  pass through each other may blend in the wrong order, but nothing disappears.
- The triangles of one mesh or chunk are not sorted. Surfaces of it that lie one
  behind the other all show, the order in which they blend depends on the mesh.
- A strip leaves a pixel out only when the segment directly before the one
  drawing it covers it too. So it blends once along a smooth path, also with
  points much closer than the line width. It blends again where the segments
  over a pixel are not next to each other in the strip: where the strip crosses
  itself or turns back, and along noisy points less than about a pixel apart,
  whose segments point every which way. Such a strip turns blotchy and nearly
  opaque: thin its points out before giving them to the renderer.
- Up to `renderer::MAX_TRANSPARENT_INSTANCES` (65536) things are sorted for a
  frame. Above this, the farthest are drawn unsorted before the nearest 65536. When
  the transparent markers alone are more than that, they are sorted set by set,
  by the center of the box around each set, and the markers of a set are drawn in
  the order they were given.
- Sorting and uploading the transparent instances is done again for every frame,
  and nothing without them. The sort takes about 5 ms of CPU time for 65536
  things, measured natively in a release build without the upload, not in
  WebAssembly. Instances of one mesh and texture, markers of one shape and
  billboards of one texture share a draw call when nothing else lies between
  them. Opaque things cost what they did before.
- The billboards without a depth test are sorted as a list of their own, up to
  `MAX_TRANSPARENT_INSTANCES` of them too.
- The buffers of the transparent instances keep the size of the largest frame so
  far. When the instances of a frame do not fit into the largest buffer of the
  GPU, the farthest are not drawn.

## Camera

```rust
let mut camera = OrbitCamera::new(Point3::new(0.0, 0.0, 0.0), 10.0, 30.0, 25.0)
    .with_clip_planes(0.1, 1000.0);
camera.rotate(0.1, 0.0); // radians
camera.zoom(-1.0);
camera.pan(0.5, 0.0);
let state = camera.get_state(width as f32 / height as f32);
```

`OrbitCamera::new(target, distance, yaw_deg, pitch_deg)` looks at `target`
from `distance`. Its fields are public, `look_at` sets all four at once.
`CameraState` holds the view projection matrix, the position and the forward
vector, and `state.frustum()` gives the frustum for culling.
