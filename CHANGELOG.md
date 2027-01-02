# Changelog

## Unreleased

### Breaking

- The `Renderer` trait has new required methods, for layers, removing and
  updating assets and textures, opacity, line strips, markers and billboards,
  and the new associated types `LineId`, `LineDescription`, `MarkersId`,
  `MarkersDescription`, `BillboardsId` and `BillboardsDescription`.
  Implementations of it outside this crate have to add them.

### Added

- Geometry layers, each hidden, tinted or cleared on its own
- Line strips with a color per point, a width in pixels and an optional depth
  test
- Markers: many spheres, cubes, cones or arrows in one call
- Billboards: textured rectangles facing the camera, sized in meters or pixels
- Opacity for asset instances, voxel layers, line strips, marker sets and
  billboard sets
- Removing assets, replacing their geometry, updating and removing textures
- `shapes::cone` and `shapes::arrow`
- JavaScript bindings for all of the above, for textures and texture
  coordinates, and `Mesh.quad`
- `WgpuRenderer.frame_done()` in the JavaScript bindings: resolves when the GPU
  has finished the work submitted so far

### Fixed

- Replaced GPU buffers are destroyed at once, so memory does not pile up while
  no frame is rendered
- Voxel geometry that does not fit into the largest buffer of the GPU is refused
  with nothing changed (a panic in Rust, an error in the bindings) instead of
  breaking the renderer

## 0.1.0

First release on crates.io.

- Incremental voxel tessellation, optionally with marching cubes
- Headless wgpu renderer for voxels, STL and OBJ meshes and line grids
- URDF robots posed from joint values, orbit camera
- Bindings for C, C++, Python and JavaScript
