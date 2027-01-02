//! `mesh::Mesh` and `stl::read_bytes`.

use js_sys::{Array, ArrayBuffer, Float32Array, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::{
    geometry::RealTriangle,
    mesh::Mesh,
    shapes, stl,
    urdf::{UrdfGeometry, Vector3},
};

use super::{
    JsTriangle, Result, array, describe, error, f32_property, number, property, range_error,
    string, triangle, type_error, vector_property,
};

/// `triangles` as `Mesh` reads them: an array of `TriangleLike`s.
fn triangles(value: &JsValue) -> Result<Vec<RealTriangle>> {
    array(value, &|| "triangles".to_owned())?
        .iter()
        .enumerate()
        .map(|(k, item)| triangle(&item, &|| format!("triangles[{k}]")))
        .collect()
}

/// The texture coordinates of `count` triangles: a `Float32Array` of
/// `u0 v0 u1 v1 u2 v2` for each.
fn uvs(value: &JsValue, count: usize) -> Result<Vec<[[f32; 2]; 3]>> {
    let Some(flat) = value.dyn_ref::<Float32Array>() else {
        return Err(type_error(format!(
            "uvs must be a Float32Array (got {})",
            describe(value)
        )));
    };
    let len = flat.length() as usize;
    if Some(len) != count.checked_mul(6) {
        return Err(range_error(format!(
            "uvs holds {len} numbers, 6 per triangle are needed for {count} triangles"
        )));
    }
    let mut uvs = vec![[[0.0; 2]; 3]; count];
    let numbers: &mut [f32] = bytemuck::cast_slice_mut(&mut uvs);
    flat.copy_to(numbers);
    if let Some(k) = numbers.iter().position(|number| !number.is_finite()) {
        return Err(range_error(format!("uvs[{k}] is not finite")));
    }
    Ok(uvs)
}

/// A side of `Mesh::quad`.
fn side(value: &JsValue, name: &str) -> Result<f32> {
    let length = number(value, &|| name.to_owned())? as f32;
    if length.is_finite() && length > 0.0 {
        Ok(length)
    } else {
        Err(range_error(format!(
            "{name} must be positive and finite, got {length}"
        )))
    }
}

/// A rectangle of `width` along X and `height` along Z around the origin,
/// facing +Y, the texture's top toward -Z and its left toward -X.
fn quad(width: f32, height: f32) -> Mesh {
    let [x, z] = [width / 2.0, height / 2.0];
    // From the top left corner of the texture around the front
    let corners = [
        ([-x, 0.0, -z], [0.0, 0.0]),
        ([-x, 0.0, z], [0.0, 1.0]),
        ([x, 0.0, z], [1.0, 1.0]),
        ([x, 0.0, -z], [1.0, 0.0]),
    ];
    let faces = [[0, 1, 2], [0, 2, 3]].map(|face| face.map(|k| corners[k]));
    Mesh {
        triangles: faces
            .iter()
            .map(|&[(v0, _), (v1, _), (v2, _)]| RealTriangle { v0, v1, v2 })
            .collect(),
        uvs: Some(faces.iter().map(|face| face.map(|(_, uv)| uv)).collect()),
    }
}

/// A primitive geometry as `UrdfDescription` describes it.
fn primitive(value: &JsValue) -> Result<UrdfGeometry> {
    let what = || "geometry".to_owned();
    let kind = string(&property(value, "type", &what)?, &|| {
        "geometry.type".to_owned()
    })?;
    let positive = |key: &str| {
        let number = f32_property(value, key, &what)?;
        if number.is_finite() && number > 0.0 {
            Ok(number)
        } else {
            Err(range_error(format!(
                "geometry.{key} must be positive, got {number}"
            )))
        }
    };
    Ok(match kind.as_str() {
        "box" => {
            let [x, y, z] = vector_property(value, "size", &what)?;
            if ![x, y, z].iter().all(|edge| edge.is_finite() && *edge > 0.0) {
                return Err(range_error(format!(
                    "geometry.size must be positive, got [{x}, {y}, {z}]"
                )));
            }
            UrdfGeometry::Box {
                size: Vector3 { x, y, z },
            }
        }
        "sphere" => UrdfGeometry::Sphere {
            radius: positive("radius")?,
        },
        "cylinder" => UrdfGeometry::Cylinder {
            radius: positive("radius")?,
            length: positive("length")?,
        },
        "capsule" => UrdfGeometry::Capsule {
            radius: positive("radius")?,
            length: positive("length")?,
        },
        "mesh" => {
            return Err(range_error(
                "a mesh geometry is read from its file, with read_stl_bytes",
            ));
        }
        _ => return Err(range_error(format!("unknown geometry type {kind:?}"))),
    })
}

/// Triangle mesh for `WgpuRenderer.upload_asset` (`mesh::Mesh`).
#[wasm_bindgen(js_name = Mesh)]
pub struct JsMesh(pub(super) Mesh);

#[wasm_bindgen(js_class = Mesh)]
impl JsMesh {
    /// A mesh of `triangles`. `uvs` are the texture coordinates of their
    /// corners, 6 numbers per triangle (`u0 v0 u1 v1 u2 v2`), `(0, 0)` the top
    /// left corner of the texture, which repeats outside 0 to 1. Without them
    /// (`undefined` or `null`) the texture is projected on the bounding box of
    /// the mesh. `RangeError` for another number of them or one that is not
    /// finite.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "TriangleLike[]")] triangles: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float32Array | null")] uvs: Option<JsValue>,
    ) -> Result<JsMesh> {
        let triangles = self::triangles(&triangles)?;
        let uvs = uvs
            .map(|uvs| self::uvs(&uvs, triangles.len()))
            .transpose()?;
        Ok(Self(Mesh { triangles, uvs }))
    }

    /// A rectangle of `width` along X and `height` along Z around the origin,
    /// facing +Y (it is not drawn from below), with the whole texture on it:
    /// the top of the texture toward -Z, its left toward -X. `RangeError`
    /// unless both sides are positive and finite.
    pub fn quad(
        #[wasm_bindgen(unchecked_param_type = "number")] width: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] height: JsValue,
    ) -> Result<JsMesh> {
        Ok(Self(self::quad(
            side(&width, "width")?,
            side(&height, "height")?,
        )))
    }

    /// `stl::read_bytes`: reads the contents of an ASCII or binary STL file
    /// and winds every triangle to match the normal declared for it. `Error`
    /// when they are no STL.
    pub fn read_stl_bytes(
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
    ) -> Result<JsMesh> {
        let bytes = if let Some(bytes) = bytes.dyn_ref::<Uint8Array>() {
            bytes.to_vec()
        } else if let Some(buffer) = bytes.dyn_ref::<ArrayBuffer>() {
            Uint8Array::new(buffer).to_vec()
        } else {
            return Err(type_error("bytes must be a Uint8Array or an ArrayBuffer"));
        };
        stl::read_bytes(&bytes).map(Self).map_err(error)
    }

    /// `shapes::tessellate`: a mesh of a box, sphere, cylinder or capsule
    /// centered on its origin, the cylinder and capsule along Z, as URDF
    /// places them. `geometry` is a `UrdfGeometry`, e.g. of a visual of
    /// `UrdfDescription.links`. `RangeError` for a mesh geometry, which is
    /// read from its file (`read_stl_bytes`), and for sizes that are not
    /// positive.
    pub fn from_geometry(
        #[wasm_bindgen(unchecked_param_type = "UrdfGeometry")] geometry: JsValue,
    ) -> Result<JsMesh> {
        let geometry = primitive(&geometry)?;
        Ok(Self(
            shapes::tessellate(&geometry).expect("a primitive has triangles"),
        ))
    }

    /// The triangles, as copies: assign an array to change them.
    #[wasm_bindgen(getter, unchecked_return_type = "Triangle[]")]
    pub fn triangles(&self) -> Array {
        self.0
            .triangles
            .iter()
            .map(|&triangle| JsValue::from(JsTriangle(triangle)))
            .collect()
    }

    /// Replaces the triangles and drops the texture coordinates.
    #[wasm_bindgen(setter)]
    pub fn set_triangles(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "TriangleLike[]")] triangles: JsValue,
    ) -> Result<()> {
        self.0.triangles = self::triangles(&triangles)?;
        self.0.uvs = None;
        Ok(())
    }
}
