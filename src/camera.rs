//! The camera frames are rendered from.
//!
//! ```
//! use cgmath::Point3;
//! use r3v_renderer::Camera;
//! use r3v_renderer::camera::OrbitCamera;
//!
//! let mut camera =
//!     OrbitCamera::new(Point3::new(0.0, 0.0, 0.0), 10.0, 30.0, 25.0).with_clip_planes(0.1, 1000.0);
//! camera.rotate(10_f32.to_radians(), 0.0);
//! camera.zoom(-1.0);
//! assert_eq!(camera.distance, 9.0);
//!
//! let state = camera.get_state(16.0 / 9.0);
//! assert!(state.frustum().intersects_box([-1.0; 3], [1.0; 3]));
//! ```

use crate::Camera;
use cgmath::prelude::*;

// Public only for the tests
#[doc(hidden)]
#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    position: [f32; 3],
    _pad0: f32,
    forward: [f32; 3],
    _pad1: f32,
}

impl From<&CameraState> for CameraUniform {
    fn from(state: &CameraState) -> Self {
        Self {
            view_proj: state.view_proj.into(),
            position: state.position.into(),
            _pad0: 0.0,
            forward: state.forward.into(),
            _pad1: 0.0,
        }
    }
}

impl Default for CameraUniform {
    fn default() -> Self {
        Self {
            view_proj: cgmath::Matrix4::identity().into(),
            position: [0.0; 3],
            _pad0: 0.0,
            forward: [0.0, 0.0, -1.0],
            _pad1: 0.0,
        }
    }
}

/// What rendering needs to know about a camera.
#[derive(Debug, Copy, Clone)]
pub struct CameraState {
    /// World to clip space, with depth in 0..1 as wgpu has it
    pub view_proj: cgmath::Matrix4<f32>,
    /// Position of the camera in the world
    pub position: cgmath::Point3<f32>,
    /// Unit vector along which the camera looks
    pub forward: cgmath::Vector3<f32>,
}

impl CameraState {
    /// The part of the world the camera sees.
    pub fn frustum(&self) -> Frustum {
        Frustum::from_view_proj(&self.view_proj)
    }
}

/// The part of the world a camera sees, bounded by 6 planes.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Frustum {
    planes: [cgmath::Vector4<f32>; 6],
}

impl Frustum {
    /// Frustum of a [`CameraState::view_proj`].
    pub fn from_view_proj(view_proj: &cgmath::Matrix4<f32>) -> Self {
        let row = |i| view_proj.row(i);
        Self {
            planes: [
                row(3) + row(0),
                row(3) - row(0),
                row(3) + row(1),
                row(3) - row(1),
                row(2),
                row(3) - row(2),
            ],
        }
    }

    /// Whether the box between the corners `min` and `max` may be visible. Never
    /// false for a visible box, but can be true for one just outside.
    pub fn intersects_box(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        self.planes.iter().all(|plane| {
            let corner = cgmath::Vector4::new(
                if plane.x >= 0.0 { max[0] } else { min[0] },
                if plane.y >= 0.0 { max[1] } else { min[1] },
                if plane.z >= 0.0 { max[2] } else { min[2] },
                1.0,
            );
            plane.dot(corner) >= 0.0
        })
    }
}

#[rustfmt::skip]
const OPENGL_TO_WGPU_MATRIX: cgmath::Matrix4<f32> = cgmath::Matrix4::new(
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.5, 0.0,
    0.0, 0.0, 0.5, 1.0,
);

const SAFE_PITCH: f32 = std::f32::consts::FRAC_PI_2 - 0.01;
const MIN_DISTANCE: f32 = 0.1;

struct CameraBasis {
    eye: cgmath::Point3<f32>,
    forward: cgmath::Vector3<f32>,
    right: cgmath::Vector3<f32>,
    up: cgmath::Vector3<f32>,
}

/// Camera circling a target point, with Y up.
///
/// The vertical field of view is 45 degrees.
pub struct OrbitCamera {
    /// Point the camera looks at
    pub target: cgmath::Point3<f32>,
    /// Distance from the target
    pub distance: f32,
    /// Angle around the Y axis in radians, at 0 the camera is on the +Z side of
    /// the target
    pub yaw: f32,
    /// Angle above the target in radians. The methods of [`Camera`] keep it just
    /// below a right angle, where the camera would look straight down.
    pub pitch: f32,
    /// Distance of the near clip plane, nothing closer is drawn
    pub near: f32,
    /// Distance of the far clip plane, nothing further is drawn
    pub far: f32,
    // Set by every change and never cleared. Public for the bindings, which
    // have it in their API.
    #[doc(hidden)]
    pub new_uniform_available: bool,
}

impl OrbitCamera {
    /// Camera looking at `target` from `distance`, with the angles in degrees and
    /// clip planes at 0.1 and 100. The angles and the distance are not limited
    /// here, unlike in [`Camera::look_at`].
    pub fn new(target: cgmath::Point3<f32>, distance: f32, yaw_deg: f32, pitch_deg: f32) -> Self {
        Self {
            target,
            distance,
            yaw: yaw_deg.to_radians(),
            pitch: pitch_deg.to_radians(),
            near: 0.1,
            far: 100.0,
            new_uniform_available: true,
        }
    }

    fn calculate_basis(&self) -> CameraBasis {
        let eye_x = self.target.x + self.distance * self.yaw.sin() * self.pitch.cos();
        let eye_y = self.target.y + self.distance * self.pitch.sin();
        let eye_z = self.target.z + self.distance * self.yaw.cos() * self.pitch.cos();
        let eye = cgmath::Point3::new(eye_x, eye_y, eye_z);
        let forward = (self.target - eye).normalize();
        let world_up = cgmath::Vector3::unit_y();
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        CameraBasis {
            eye,
            forward,
            right,
            up,
        }
    }

    /// Unit vector from the camera to the target.
    pub fn forward(&self) -> cgmath::Vector3<f32> {
        self.calculate_basis().forward
    }

    /// The camera with other clip planes. They need `0 < near < far`.
    pub fn with_clip_planes(mut self, near: f32, far: f32) -> Self {
        self.near = near;
        self.far = far;
        self
    }
}

/// At distance 5 from the origin, on its +Z side.
impl Default for OrbitCamera {
    fn default() -> Self {
        Self::new(cgmath::Point3::new(0.0, 0.0, 0.0), 5.0, 0.0, 0.0)
    }
}

impl Camera for OrbitCamera {
    /// The pitch stops just before the camera would look straight up or down.
    fn rotate(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch += delta_pitch;
        self.pitch = self.pitch.clamp(-SAFE_PITCH, SAFE_PITCH);
        self.new_uniform_available = true;
    }

    /// The distance stays at least 0.1.
    fn zoom(&mut self, delta_distance: f32) {
        self.distance += delta_distance;
        self.distance = self.distance.max(MIN_DISTANCE);
        self.new_uniform_available = true;
    }

    fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let basis = self.calculate_basis();
        self.target += basis.right * delta_x;
        self.target += basis.up * delta_y;
        self.new_uniform_available = true;
    }

    /// # Panics
    ///
    /// When `aspect_ratio` is 0, a clip plane is not positive or both are at the
    /// same distance.
    fn get_state(&self, aspect_ratio: f32) -> CameraState {
        let basis = self.calculate_basis();
        let view = cgmath::Matrix4::look_at_rh(basis.eye, self.target, basis.up);
        let proj = OPENGL_TO_WGPU_MATRIX
            * cgmath::perspective(
                cgmath::Rad(std::f32::consts::FRAC_PI_4),
                aspect_ratio,
                self.near,
                self.far,
            );
        CameraState {
            view_proj: proj * view,
            position: basis.eye,
            forward: basis.forward,
        }
    }

    /// The distance and the pitch are limited as in [`Camera::zoom`] and
    /// [`Camera::rotate`].
    fn look_at(
        &mut self,
        target: crate::geometry::Point<f32>,
        distance: f32,
        yaw_deg: f32,
        pitch_deg: f32,
    ) {
        self.target = cgmath::Point3::new(target.x, target.y, target.z);
        self.distance = distance.max(MIN_DISTANCE);
        self.yaw = yaw_deg.to_radians();
        self.pitch = pitch_deg.to_radians().clamp(-SAFE_PITCH, SAFE_PITCH);
        self.new_uniform_available = true;
    }
}
