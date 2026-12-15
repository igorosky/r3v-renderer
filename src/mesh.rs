//! Meshes the renderer takes, and reading them from files.

use std::path::Path;

use crate::{geometry::RealTriangle, obj, stl};

/// Triangles of a mesh, with texture coordinates or without.
#[derive(Debug, Clone)]
pub struct Mesh {
    /// Triangles wound counter clockwise seen from the outside. The renderer
    /// does not draw their back faces.
    pub triangles: Vec<RealTriangle>,
    /// Texture coordinates of the corners of each triangle, as many as
    /// `triangles`. `(0, 0)` is the top left corner of the texture. With `None`
    /// the renderer projects the texture on the bounding box of the mesh.
    pub uvs: Option<Vec<[[f32; 2]; 3]>>,
}

/// Reads an STL or OBJ file, told apart by the extension.
///
/// # Errors
///
/// When the extension is another one, or reading or parsing the file fails.
pub fn read_file(path: &Path) -> Result<Mesh, String> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    if extension.eq_ignore_ascii_case("stl") {
        stl::read_file(path)
    } else if extension.eq_ignore_ascii_case("obj") {
        obj::read_file(path)
    } else {
        Err(format!(
            "unsupported mesh format '{}', only STL and OBJ are supported",
            path.display()
        ))
    }
}
