//! Triangles of simple shapes.
//!
//! All shapes are centered on the origin, round ones have their axis along Z,
//! as in URDF. Cones and arrows point to +Z.
//!
//! ```
//! use r3v_renderer::shapes;
//! use r3v_renderer::urdf::UrdfGeometry;
//!
//! assert_eq!(shapes::cuboid([1.0, 2.0, 3.0]).len(), 12);
//! let mesh = shapes::tessellate(&UrdfGeometry::Sphere { radius: 0.5 });
//! assert!(mesh.is_some());
//! ```

use crate::{geometry::RealTriangle, mesh::Mesh, urdf::UrdfGeometry};

/// Segments a round shape has around its axis
pub const ROUND_SEGMENTS: usize = 32;
/// Rings of a sphere or of both ends of a capsule, from pole to pole
pub const SPHERE_RINGS: usize = 16;
/// Part of the length of an [`arrow`] that is its head
pub const ARROW_HEAD_LENGTH_SHARE: f32 = 0.35;
/// Radius of the shaft of an [`arrow`], as a part of the radius of its head
pub const ARROW_SHAFT_RADIUS_SHARE: f32 = 0.4;

/// Mesh of a URDF shape, `None` for [`UrdfGeometry::Mesh`], which has to be
/// read from its file.
pub fn tessellate(geometry: &UrdfGeometry) -> Option<Mesh> {
    let triangles = match *geometry {
        UrdfGeometry::Mesh(_) => return None,
        UrdfGeometry::Box { size } => cuboid([size.x, size.y, size.z]),
        UrdfGeometry::Sphere { radius } => capsule(radius, 0.0),
        UrdfGeometry::Cylinder { radius, length } => cylinder(radius, length),
        UrdfGeometry::Capsule { radius, length } => capsule(radius, length),
    };
    Some(Mesh {
        triangles,
        uvs: None,
    })
}

/// Box with edges of lengths `size` along x, y and z.
pub fn cuboid(size: [f32; 3]) -> Vec<RealTriangle> {
    let half = size.map(|edge| edge * 0.5);
    let mut triangles = Vec::with_capacity(12);
    for axis in 0..3 {
        let (u_axis, v_axis) = ((axis + 1) % 3, (axis + 2) % 3);
        for sign in [1.0, -1.0] {
            let mut center = [0.0; 3];
            center[axis] = sign * half[axis];
            let (u_axis, v_axis) = if sign > 0.0 {
                (u_axis, v_axis)
            } else {
                (v_axis, u_axis)
            };
            let corner = |u: f32, v: f32| {
                let mut corner = center;
                corner[u_axis] = u * half[u_axis];
                corner[v_axis] = v * half[v_axis];
                corner
            };
            let [a, b, c, d] = [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            triangles.push(RealTriangle {
                v0: a,
                v1: b,
                v2: c,
            });
            triangles.push(RealTriangle {
                v0: a,
                v1: c,
                v2: d,
            });
        }
    }
    triangles
}

/// Closed cylinder of height `length`.
pub fn cylinder(radius: f32, length: f32) -> Vec<RealTriangle> {
    let top = length * 0.5;
    lathe(&[(0.0, top), (radius, top), (radius, -top), (0.0, -top)])
}

/// Closed cone of height `length` pointing to +Z, with a base of `radius`.
pub fn cone(radius: f32, length: f32) -> Vec<RealTriangle> {
    let top = length * 0.5;
    lathe(&[(0.0, top), (radius, -top), (0.0, -top)])
}

/// Closed arrow of `length` pointing to +Z: a cone of `radius` on a thinner
/// shaft, see [`ARROW_HEAD_LENGTH_SHARE`] and [`ARROW_SHAFT_RADIUS_SHARE`].
pub fn arrow(radius: f32, length: f32) -> Vec<RealTriangle> {
    let top = length * 0.5;
    let neck = top - length * ARROW_HEAD_LENGTH_SHARE;
    let shaft = radius * ARROW_SHAFT_RADIUS_SHARE;
    lathe(&[
        (0.0, top),
        (radius, neck),
        (shaft, neck),
        (shaft, -top),
        (0.0, -top),
    ])
}

/// Cylinder of height `length` with a half sphere on each end, which `length`
/// does not include. With `length` 0 it is a sphere.
pub fn capsule(radius: f32, length: f32) -> Vec<RealTriangle> {
    let half_length = length * 0.5;
    let mut profile = Vec::with_capacity(SPHERE_RINGS + 2);
    for ring in 0..=SPHERE_RINGS {
        let polar = std::f32::consts::PI * ring as f32 / SPHERE_RINGS as f32;
        let (mut sin, cos) = polar.sin_cos();
        if ring == 0 || ring == SPHERE_RINGS {
            sin = 0.0;
        }
        let point = |offset: f32| (radius * sin, radius * cos + offset);
        if 2 * ring < SPHERE_RINGS {
            profile.push(point(half_length));
        } else if 2 * ring > SPHERE_RINGS {
            profile.push(point(-half_length));
        } else {
            profile.push(point(half_length));
            if length != 0.0 {
                profile.push(point(-half_length));
            }
        }
    }
    lathe(&profile)
}

fn lathe(profile: &[(f32, f32)]) -> Vec<RealTriangle> {
    let around = |(radius, z): (f32, f32), segment: usize| {
        let angle =
            std::f32::consts::TAU * (segment % ROUND_SEGMENTS) as f32 / ROUND_SEGMENTS as f32;
        let (sin, cos) = angle.sin_cos();
        if radius == 0.0 {
            return [0.0, 0.0, z];
        }
        [radius * cos, radius * sin, z]
    };
    let mut triangles = Vec::with_capacity(2 * ROUND_SEGMENTS * profile.len());
    for pair in profile.windows(2) {
        let (upper, lower) = (pair[0], pair[1]);
        for segment in 0..ROUND_SEGMENTS {
            let [a0, a1] = [segment, segment + 1].map(|segment| around(upper, segment));
            let [b0, b1] = [segment, segment + 1].map(|segment| around(lower, segment));
            if lower.0 != 0.0 {
                triangles.push(RealTriangle {
                    v0: b0,
                    v1: b1,
                    v2: a1,
                });
            }
            if upper.0 != 0.0 {
                triangles.push(RealTriangle {
                    v0: b0,
                    v1: a1,
                    v2: a0,
                });
            }
        }
    }
    triangles
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// Every edge is shared by two triangles, which run along it in opposite
    /// directions: the mesh is closed and faces one way. The volume it
    /// encloses, which is positive when it faces outward.
    #[track_caller]
    fn closed_volume(triangles: &[RealTriangle]) -> f32 {
        let mut edges = HashMap::new();
        let mut volume = 0.0;
        for triangle in triangles {
            let corners = [triangle.v0, triangle.v1, triangle.v2];
            let [a, b, c] = corners.map(|v| v.map(f32::to_bits));
            for edge in [(a, b), (b, c), (c, a)] {
                *edges.entry(edge).or_insert(0) += 1;
            }
            let [u, v, w] = corners;
            volume += (u[0] * (v[1] * w[2] - v[2] * w[1])
                + u[1] * (v[2] * w[0] - v[0] * w[2])
                + u[2] * (v[0] * w[1] - v[1] * w[0]))
                / 6.0;
        }
        for (&(a, b), &count) in &edges {
            assert_eq!(count, 1, "edge {a:?} -> {b:?} is used {count} times");
            assert!(edges.contains_key(&(b, a)), "edge {a:?} -> {b:?} is open");
        }
        volume
    }

    /// Least and greatest coordinate on each axis.
    fn bounds(triangles: &[RealTriangle]) -> [[f32; 2]; 3] {
        std::array::from_fn(|axis| {
            triangles
                .iter()
                .flat_map(|t| [t.v0, t.v1, t.v2])
                .fold([f32::MAX, f32::MIN], |[min, max], v| {
                    [min.min(v[axis]), max.max(v[axis])]
                })
        })
    }

    #[test]
    fn shapes_cone_and_arrow_are_closed_meshes() {
        let (radius, length) = (0.5, 2.0);
        // A round shape of 32 segments has a little less than the circle
        let circle = std::f32::consts::PI * radius * radius;

        let cone = cone(radius, length);
        assert_eq!(bounds(&cone), [[-0.5, 0.5], [-0.5, 0.5], [-1.0, 1.0]]);
        let volume = closed_volume(&cone);
        let expected = circle * length / 3.0;
        assert!(
            (0.97 * expected..expected).contains(&volume),
            "cone volume {volume}, not {expected}"
        );
        // The point is at +Z, the base at -Z
        assert!(
            cone.iter()
                .flat_map(|t| [t.v0, t.v1, t.v2])
                .filter(|v| v[2] == 1.0)
                .all(|v| v[0] == 0.0 && v[1] == 0.0)
        );

        let arrow = arrow(radius, length);
        assert_eq!(bounds(&arrow), [[-0.5, 0.5], [-0.5, 0.5], [-1.0, 1.0]]);
        let volume = closed_volume(&arrow);
        let head = circle * length * ARROW_HEAD_LENGTH_SHARE / 3.0;
        let shaft =
            circle * ARROW_SHAFT_RADIUS_SHARE.powi(2) * length * (1.0 - ARROW_HEAD_LENGTH_SHARE);
        let expected = head + shaft;
        assert!(
            (0.97 * expected..expected).contains(&volume),
            "arrow volume {volume}, not {expected}"
        );
    }
}
