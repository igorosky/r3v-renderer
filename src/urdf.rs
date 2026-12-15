//! Reading URDF robot descriptions.
//!
//! ```
//! use r3v_renderer::urdf::{self, UrdfGeometry};
//!
//! let robot = urdf::read_str(
//!     r#"<robot name="ball">
//!         <link name="base">
//!             <visual><geometry><sphere radius="0.5"/></geometry></visual>
//!         </link>
//!     </robot>"#,
//! )?;
//! assert_eq!(robot.links[0].visuals[0].geometry, UrdfGeometry::Sphere { radius: 0.5 });
//! # Ok::<(), String>(())
//! ```

use std::fs;
use std::path::Path;

/// Three numbers: a position, a size, a scale or angles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vector3 {
    /// X component
    pub x: f32,
    /// Y component
    pub y: f32,
    /// Z component
    pub z: f32,
}

/// A pose relative to the parent: a rotation followed by a translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfOrigin {
    /// Translation in meters
    pub xyz: Vector3,
    /// Roll, pitch and yaw in radians
    pub rpy: Vector3,
}

/// A mesh file. It is not read here, see [`mesh::read_file`](crate::mesh::read_file).
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfMesh {
    /// Path or URL of the file, see [`read_file`] for how it is resolved
    pub filename: String,
    /// Scale along each axis, to be applied to the mesh by the caller
    pub scale: Option<Vector3>,
}

/// Shape of a visual. [`shapes::tessellate`](crate::shapes::tessellate) makes
/// triangles of all but meshes.
#[derive(Debug, Clone, PartialEq)]
pub enum UrdfGeometry {
    /// A mesh file
    Mesh(UrdfMesh),
    /// A box centered on the origin
    Box {
        /// Edge lengths along x, y and z
        size: Vector3,
    },
    /// A sphere centered on the origin
    Sphere {
        /// Radius
        radius: f32,
    },
    /// A cylinder centered on the origin, with its axis along Z
    Cylinder {
        /// Radius
        radius: f32,
        /// Height
        length: f32,
    },
    /// A cylinder with a half sphere on each end, centered on the origin, with
    /// its axis along Z
    Capsule {
        /// Radius of the cylinder and of the half spheres
        radius: f32,
        /// Height of the cylinder, without the half spheres
        length: f32,
    },
}

/// A color.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfColor {
    /// Red, green, blue and alpha, each in 0..1
    pub rgba: [f32; 4],
}

/// Look of a visual. A material that only names another one of the robot has
/// its color and texture filled in.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfMaterial {
    /// Name, `None` when it is empty
    pub name: Option<String>,
    /// Color
    pub color: Option<UrdfColor>,
    /// Path or URL of the texture file, resolved like a mesh
    pub texture: Option<String>,
}

/// A part of a link to draw.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfVisual {
    /// Name
    pub name: Option<String>,
    /// Pose in the frame of the link
    pub origin: UrdfOrigin,
    /// Shape
    pub geometry: UrdfGeometry,
    /// Look
    pub material: Option<UrdfMaterial>,
}

/// A rigid part of the robot.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfLink {
    /// Name, joints refer to it
    pub name: String,
    /// What the link looks like
    pub visuals: Vec<UrdfVisual>,
}

/// Limits of a joint, in radians, or in meters for prismatic ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrdfJointLimit {
    /// Lowest position
    pub lower: f32,
    /// Highest position
    pub upper: f32,
    /// Largest force or torque
    pub effort: f32,
    /// Largest velocity
    pub velocity: f32,
    /// Largest acceleration
    pub acceleration: f32,
    /// Largest deceleration
    pub deceleration: f32,
    /// Largest jerk
    pub jerk: f32,
}

/// How a joint moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UrdfJointType {
    /// Turns around its axis, within limits
    Revolute,
    /// Turns around its axis without limits
    Continuous,
    /// Slides along its axis
    Prismatic,
    /// Does not move
    Fixed,
    /// Moves freely in all directions
    Floating,
    /// Moves in a plane perpendicular to its axis
    Planar,
    /// Turns in all directions
    Spherical,
}

/// A connection between two links.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfJoint {
    /// Name, joint positions refer to it
    pub name: String,
    /// How it moves
    pub joint_type: UrdfJointType,
    /// Name of the parent link
    pub parent: String,
    /// Name of the link it moves
    pub child: String,
    /// Pose of the child in the frame of the parent, with the joint at 0
    pub origin: UrdfOrigin,
    /// Axis in the frame of the joint, does not have to be normalized
    pub axis: Vector3,
    /// Limits, `None` when the file has none
    pub limit: Option<UrdfJointLimit>,
}

/// A robot as described by a URDF file.
#[derive(Debug, Clone, PartialEq)]
pub struct UrdfRobot {
    /// Name of the robot
    pub name: String,
    /// Links, in the order of the file
    pub links: Vec<UrdfLink>,
    /// Joints, in the order of the file
    pub joints: Vec<UrdfJoint>,
    /// Materials defined for the whole robot
    pub materials: Vec<UrdfMaterial>,
}

/// Reads a URDF file.
///
/// Paths of meshes and textures are resolved: relative ones against the
/// directory of the file, and `package://name/path` against the closest
/// directory called `name` above the file. When there is none, and for
/// `file://`, `http://` and `https://` URLs, they are left as they are.
///
/// # Errors
///
/// When the file can not be read or is not a valid URDF. Xacro has to be
/// expanded first.
pub fn read_file(path: &Path) -> Result<UrdfRobot, String> {
    let path = path
        .canonicalize()
        .map_err(|err| format!("Failed to resolve URDF path '{}': {err}", path.display()))?;
    let contents = fs::read_to_string(&path)
        .map_err(|err| format!("Failed to read URDF '{}': {err}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    read_str_with_base_dir(&contents, Some(base_dir))
}

/// [`read_file`] for the contents of a file. Paths are left as they are.
///
/// # Errors
///
/// When `xml` is not a valid URDF.
pub fn read_str(xml: &str) -> Result<UrdfRobot, String> {
    read_str_with_base_dir(xml, None)
}

fn read_str_with_base_dir(xml: &str, base_dir: Option<&Path>) -> Result<UrdfRobot, String> {
    check_root_element(xml)?;
    let joint_has_limit = joints_with_limit(xml)?;
    let parsed = urdf_rs::read_from_string(xml)
        .map_err(|err| format!("urdf-rs failed to parse URDF: {err}"))?;
    if joint_has_limit.len() != parsed.joints.len() {
        return Err(format!(
            "Found {} <joint> elements but urdf-rs read {} joints",
            joint_has_limit.len(),
            parsed.joints.len()
        ));
    }

    let mut named_colors = std::collections::HashMap::new();
    let mut named_textures = std::collections::HashMap::new();
    let inline_materials = parsed
        .links
        .iter()
        .flat_map(|link| &link.visual)
        .filter_map(|visual| visual.material.as_ref());
    for material in parsed.materials.iter().chain(inline_materials) {
        if material.name.is_empty() {
            continue;
        }
        if let Some(color) = &material.color {
            named_colors
                .entry(material.name.clone())
                .or_insert(color.rgba.0);
        }
        if let Some(texture) = &material.texture {
            named_textures
                .entry(material.name.clone())
                .or_insert(texture.filename.clone());
        }
    }
    let convert_material = |mut material: urdf_rs::Material| {
        if material.color.is_none()
            && let Some(&rgba) = named_colors.get(&material.name)
        {
            material.color = Some(urdf_rs::Color {
                rgba: urdf_rs::Vec4(rgba),
            });
        }
        if material.texture.is_none()
            && let Some(filename) = named_textures.get(&material.name)
        {
            material.texture = Some(urdf_rs::Texture {
                filename: filename.clone(),
            });
        }
        convert_material(material, base_dir)
    };

    Ok(UrdfRobot {
        name: parsed.name,
        links: parsed
            .links
            .into_iter()
            .map(|link| UrdfLink {
                name: link.name,
                visuals: link
                    .visual
                    .into_iter()
                    .map(|visual| UrdfVisual {
                        name: visual.name,
                        origin: convert_origin(visual.origin),
                        geometry: convert_geometry(visual.geometry, base_dir),
                        material: visual.material.map(convert_material),
                    })
                    .collect(),
            })
            .collect(),
        joints: parsed
            .joints
            .into_iter()
            .zip(joint_has_limit)
            .map(|(joint, has_limit)| UrdfJoint {
                name: joint.name,
                joint_type: match joint.joint_type {
                    urdf_rs::JointType::Revolute => UrdfJointType::Revolute,
                    urdf_rs::JointType::Continuous => UrdfJointType::Continuous,
                    urdf_rs::JointType::Prismatic => UrdfJointType::Prismatic,
                    urdf_rs::JointType::Fixed => UrdfJointType::Fixed,
                    urdf_rs::JointType::Floating => UrdfJointType::Floating,
                    urdf_rs::JointType::Planar => UrdfJointType::Planar,
                    urdf_rs::JointType::Spherical => UrdfJointType::Spherical,
                },
                parent: joint.parent.link,
                child: joint.child.link,
                origin: convert_origin(joint.origin),
                axis: convert_vector3(joint.axis.xyz.0),
                limit: has_limit.then(|| convert_joint_limit(joint.limit)),
            })
            .collect(),
        materials: parsed.materials.into_iter().map(convert_material).collect(),
    })
}

fn check_root_element(xml: &str) -> Result<(), String> {
    let mut reader = quick_xml::Reader::from_str(xml);
    loop {
        match reader.read_event() {
            Ok(
                quick_xml::events::Event::Start(element) | quick_xml::events::Event::Empty(element),
            ) => {
                return match element.name().as_ref() {
                    b"robot" => Ok(()),
                    name => Err(format!(
                        "URDF root element must be <robot>, found <{}>",
                        String::from_utf8_lossy(name)
                    )),
                };
            }
            Ok(quick_xml::events::Event::Eof) => {
                return Err("URDF document has no root element".to_string());
            }
            Ok(_) => {}
            Err(err) => return Err(format!("Failed to parse URDF XML: {err}")),
        }
    }
}

fn joints_with_limit(xml: &str) -> Result<Vec<bool>, String> {
    use quick_xml::events::Event;

    let mut reader = quick_xml::Reader::from_str(xml);
    let mut joints = Vec::new();
    let mut depth = 0;
    let mut in_joint = false;
    loop {
        let event = reader
            .read_event()
            .map_err(|err| format!("Failed to parse URDF XML: {err}"))?;
        match event {
            Event::Start(element) => {
                depth += 1;
                match (depth, element.name().as_ref()) {
                    (2, b"joint") => {
                        joints.push(false);
                        in_joint = true;
                    }
                    (3, b"limit") if in_joint => *joints.last_mut().unwrap() = true,
                    _ => {}
                }
            }
            Event::Empty(element) => match (depth + 1, element.name().as_ref()) {
                (2, b"joint") => joints.push(false),
                (3, b"limit") if in_joint => *joints.last_mut().unwrap() = true,
                _ => {}
            },
            Event::End(_) => {
                if depth == 2 {
                    in_joint = false;
                }
                depth -= 1;
            }
            Event::Eof => return Ok(joints),
            _ => {}
        }
    }
}

fn convert_vector3(value: [f64; 3]) -> Vector3 {
    Vector3 {
        x: value[0] as f32,
        y: value[1] as f32,
        z: value[2] as f32,
    }
}

fn convert_origin(origin: urdf_rs::Pose) -> UrdfOrigin {
    UrdfOrigin {
        xyz: convert_vector3(origin.xyz.0),
        rpy: convert_vector3(origin.rpy.0),
    }
}

fn convert_joint_limit(limit: urdf_rs::JointLimit) -> UrdfJointLimit {
    UrdfJointLimit {
        lower: limit.lower as f32,
        upper: limit.upper as f32,
        effort: limit.effort as f32,
        velocity: limit.velocity as f32,
        acceleration: limit.acceleration as f32,
        deceleration: limit.deceleration as f32,
        jerk: limit.jerk as f32,
    }
}

fn convert_geometry(geometry: urdf_rs::Geometry, base_dir: Option<&Path>) -> UrdfGeometry {
    match geometry {
        urdf_rs::Geometry::Mesh { filename, scale } => UrdfGeometry::Mesh(UrdfMesh {
            filename: resolve_mesh_path(&filename, base_dir),
            scale: scale.map(|scale| convert_vector3(scale.0)),
        }),
        urdf_rs::Geometry::Box { size } => UrdfGeometry::Box {
            size: convert_vector3(size.0),
        },
        urdf_rs::Geometry::Sphere { radius } => UrdfGeometry::Sphere {
            radius: radius as f32,
        },
        urdf_rs::Geometry::Cylinder { radius, length } => UrdfGeometry::Cylinder {
            radius: radius as f32,
            length: length as f32,
        },
        urdf_rs::Geometry::Capsule { radius, length } => UrdfGeometry::Capsule {
            radius: radius as f32,
            length: length as f32,
        },
    }
}

fn resolve_mesh_path(filename: &str, base_dir: Option<&Path>) -> String {
    if let Some((package, relative_path)) = filename
        .strip_prefix("package://")
        .and_then(|uri| uri.split_once('/'))
    {
        if let Some(package_dir) = base_dir.and_then(|base_dir| {
            base_dir
                .ancestors()
                .find(|ancestor| ancestor.file_name().is_some_and(|name| name == package))
        }) {
            return package_dir
                .join(relative_path)
                .to_string_lossy()
                .replace('\\', "/");
        }
        return filename.to_string();
    }

    if filename.starts_with("file://")
        || filename.starts_with("http://")
        || filename.starts_with("https://")
        || Path::new(filename).is_absolute()
    {
        return filename.to_string();
    }

    let Some(base_dir) = base_dir else {
        return filename.to_string();
    };

    base_dir
        .join(filename)
        .to_string_lossy()
        .replace('\\', "/")
        .to_string()
}

fn convert_material(material: urdf_rs::Material, base_dir: Option<&Path>) -> UrdfMaterial {
    UrdfMaterial {
        name: (!material.name.is_empty()).then_some(material.name),
        color: material.color.map(|color| UrdfColor {
            rgba: color.rgba.0.map(|channel| channel as f32),
        }),
        texture: material
            .texture
            .map(|texture| resolve_mesh_path(&texture.filename, base_dir)),
    }
}
