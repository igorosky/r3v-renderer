//! What is drawn blended, after everything opaque: voxel chunks, asset
//! instances, markers and line strips of an opacity below 1 and billboards, the
//! farthest from the camera first. Billboards without a depth test are a list
//! of their own, drawn over everything.
//!
//! Every frame the renderer adds what is transparent to a [`TransparentPass`],
//! which sorts it and uploads the instances in that order. Neighbors that are
//! drawn alike (instances of one mesh, markers of one shape, billboards of one
//! texture) share a draw call.

use std::{cmp::Ordering, ops::Range};

use crate::{
    billboards::BillboardInstance,
    geometry::RealTwist,
    markers::{MarkerInstance, MarkerShape},
    renderer::MAX_TRANSPARENT_INSTANCES,
    wgpu_utils::{buffer_room, replace_buffer},
};

/// Why `opacity` would be refused, if it would.
pub(crate) fn check_opacity(opacity: f32) -> Result<(), String> {
    if (0.0..=1.0).contains(&opacity) {
        Ok(())
    } else {
        Err(format!("opacity must be between 0 and 1, got {opacity}"))
    }
}

/// Whether something of a valid `opacity` is drawn blended.
pub(crate) fn is_transparent(opacity: f32) -> bool {
    opacity > 0.0 && opacity < 1.0
}

/// The middle of the box around `points`, the origin without any.
pub(crate) fn center<'a>(points: impl IntoIterator<Item = &'a [f32; 3]>) -> [f32; 3] {
    points
        .into_iter()
        .fold(None, |bounds: Option<[[f32; 3]; 2]>, &point| {
            let [min, max] = bounds.unwrap_or([point; 2]);
            Some([
                std::array::from_fn(|axis| min[axis].min(point[axis])),
                std::array::from_fn(|axis| max[axis].max(point[axis])),
            ])
        })
        .map_or([0.0; 3], |[min, max]| {
            // Halved first, the sum may not fit
            std::array::from_fn(|axis| 0.5 * min[axis] + 0.5 * max[axis])
        })
}

/// Sorts `items` from the farthest to the nearest by `distance`, the same
/// distance in the order they came. Above `cap` items only the `cap` nearest
/// are sorted: the others come before them in the order they came.
fn sort_farthest_first<T>(items: &mut Vec<T>, cap: usize, distance: impl Fn(&T) -> f32) {
    let unsorted = items.len().saturating_sub(cap);
    if unsorted > 0 {
        let mut distances: Vec<f32> = items.iter().map(&distance).collect();
        // The nearest of those that are not sorted
        let (_, &mut limit, _) =
            distances.select_nth_unstable_by(unsorted - 1, |a, b| b.total_cmp(a));
        let beyond = |item: &T| distance(item).total_cmp(&limit);
        let farther = items.iter().filter(|item| beyond(item).is_gt()).count();
        let mut room_at_limit = unsorted - farther;
        let (far, near): (Vec<T>, Vec<T>) = items.drain(..).partition(|item| match beyond(item) {
            Ordering::Greater => true,
            Ordering::Equal if room_at_limit > 0 => {
                room_at_limit -= 1;
                true
            }
            _ => false,
        });
        items.extend(far);
        items.extend(near);
    }
    items[unsorted..].sort_by(|a, b| distance(b).total_cmp(&distance(a)));
}

/// An asset instance as the shader reads it when it is transparent.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct AssetInstance {
    pub transform: RealTwist,
    /// Linear
    pub color: [f32; 3],
    pub opacity: f32,
}

/// Something transparent of the scene, before it is sorted.
enum Object {
    Chunk {
        layer: u32,
        vertices: Range<u32>,
    },
    Asset {
        vertices: Range<u32>,
        texture: usize,
        instance: u32,
    },
    Marker {
        shape: MarkerShape,
        instance: u32,
    },
    MarkerSet(u64),
    LineStrip(u64),
    Billboard {
        texture: usize,
        instance: u32,
    },
}

struct Item {
    /// Squared, from the camera
    distance: f32,
    object: Object,
}

/// A draw call of the transparent pass. `instances` are those of the sorted
/// buffers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TransparentDraw {
    /// A chunk of voxels
    Chunk {
        layer: u32,
        vertices: Range<u32>,
    },
    /// Instances of a mesh with a texture
    Assets {
        vertices: Range<u32>,
        texture: usize,
        instances: Range<u32>,
    },
    /// Markers of a shape, of any sets
    Markers {
        shape: MarkerShape,
        instances: Range<u32>,
    },
    /// A set of markers as a whole, from its own buffer
    MarkerSet(u64),
    LineStrip(u64),
    /// Billboards with a texture, of any sets
    Billboards {
        texture: usize,
        instances: Range<u32>,
    },
}

/// Instances and the buffer they are uploaded to in the order they are drawn.
struct SortedInstances<T> {
    label: &'static str,
    /// Made once there is something to upload
    buffer: Option<wgpu::Buffer>,
    capacity: usize,
    added: Vec<T>,
    sorted: Vec<T>,
}

impl<T: bytemuck::Pod> SortedInstances<T> {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            buffer: None,
            capacity: 0,
            added: Vec::new(),
            sorted: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.added.clear();
        self.sorted.clear();
    }

    fn add(&mut self, instance: T) -> u32 {
        self.added.push(instance);
        self.added.len() as u32 - 1
    }

    /// Puts what `add` numbered `instance` next. Returns where it is.
    fn append(&mut self, instance: u32) -> u32 {
        self.sorted.push(self.added[instance as usize]);
        self.sorted.len() as u32 - 1
    }

    /// Uploads the instances a buffer of `max_bytes` holds, the nearest
    /// ones. Returns how many of the farthest are left out.
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, max_bytes: u64) -> u32 {
        let stride = std::mem::size_of::<T>() as u64;
        let room = buffer_room(max_bytes, stride);
        let left_out = self.sorted.len().saturating_sub(room);
        let kept = &self.sorted[left_out..];
        if kept.is_empty() {
            return left_out as u32;
        }
        if kept.len() > self.capacity {
            self.capacity = kept.len().next_power_of_two().min(room);
            let new_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: self.capacity as u64 * stride,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            match &mut self.buffer {
                Some(buffer) => replace_buffer(queue, buffer, new_buffer),
                None => self.buffer = Some(new_buffer),
            }
        }
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(kept));
        }
        left_out as u32
    }
}

/// What a frame draws blended: filled between `begin` and `finish`, then
/// drawn in the order of `draws`.
pub(crate) struct TransparentPass {
    camera: [f32; 3],
    items: Vec<Item>,
    assets: SortedInstances<AssetInstance>,
    markers: SortedInstances<MarkerInstance>,
    billboards: SortedInstances<BillboardInstance>,
    draws: Vec<TransparentDraw>,
    /// The billboards without a depth test
    overlays: Vec<Item>,
    overlay_draws: Vec<TransparentDraw>,
    /// Of the device, which the instance buffers stay below
    max_buffer_size: u64,
}

impl TransparentPass {
    pub(crate) fn new(max_buffer_size: u64) -> Self {
        Self {
            max_buffer_size,
            camera: [0.0; 3],
            items: Vec::new(),
            assets: SortedInstances::new("Transparent Asset Buffer"),
            markers: SortedInstances::new("Transparent Marker Buffer"),
            billboards: SortedInstances::new("Billboard Buffer"),
            draws: Vec::new(),
            overlays: Vec::new(),
            overlay_draws: Vec::new(),
        }
    }

    /// Forgets the last frame and starts one seen from `camera`.
    pub(crate) fn begin(&mut self, camera: [f32; 3]) {
        self.camera = camera;
        self.items.clear();
        self.assets.clear();
        self.markers.clear();
        self.billboards.clear();
        self.draws.clear();
        self.overlays.clear();
        self.overlay_draws.clear();
    }

    /// Adds `object`, which is sorted by the distance of `origin`.
    fn add(&mut self, origin: [f32; 3], object: Object) {
        let item = self.item(origin, object);
        self.items.push(item);
    }

    fn item(&self, origin: [f32; 3], object: Object) -> Item {
        let distance = origin
            .iter()
            .zip(&self.camera)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        Item { distance, object }
    }

    /// Adds the vertices of a voxel chunk of `layer`.
    pub(crate) fn add_chunk(&mut self, center: [f32; 3], layer: u32, vertices: Range<u32>) {
        self.add(center, Object::Chunk { layer, vertices });
    }

    /// Adds an instance of the mesh `vertices`.
    pub(crate) fn add_asset(
        &mut self,
        vertices: Range<u32>,
        texture: usize,
        instance: AssetInstance,
    ) {
        let position = &instance.transform.linear;
        let origin = [position.x, position.y, position.z];
        let instance = self.assets.add(instance);
        self.add(
            origin,
            Object::Asset {
                vertices,
                texture,
                instance,
            },
        );
    }

    /// Adds a marker.
    pub(crate) fn add_marker(&mut self, shape: MarkerShape, marker: MarkerInstance) {
        let instance = self.markers.add(marker);
        self.add(marker.position, Object::Marker { shape, instance });
    }

    /// Adds a whole set of markers, to be drawn from its own buffer.
    pub(crate) fn add_marker_set(&mut self, center: [f32; 3], id: u64) {
        self.add(center, Object::MarkerSet(id));
    }

    pub(crate) fn add_line_strip(&mut self, center: [f32; 3], id: u64) {
        self.add(center, Object::LineStrip(id));
    }

    /// Adds a billboard with a texture.
    pub(crate) fn add_billboard(
        &mut self,
        texture: usize,
        depth_test: bool,
        billboard: BillboardInstance,
    ) {
        let instance = self.billboards.add(billboard);
        let object = Object::Billboard { texture, instance };
        let item = self.item(billboard.position, object);
        if depth_test {
            self.items.push(item);
        } else {
            self.overlays.push(item);
        }
    }

    /// Sorts what was added, and uploads the instances. The farthest ones a
    /// buffer can not hold are not drawn.
    pub(crate) fn finish(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.sort();
        let assets = self.assets.upload(device, queue, self.max_buffer_size);
        let markers = self.markers.upload(device, queue, self.max_buffer_size);
        let billboards = self.billboards.upload(device, queue, self.max_buffer_size);
        self.leave_out(assets, markers, billboards);
    }

    /// Takes the first `assets` asset instances, `markers` markers and
    /// `billboards` billboards, which were not uploaded, out of the draw calls.
    fn leave_out(&mut self, assets: u32, markers: u32, billboards: u32) {
        if assets == 0 && markers == 0 && billboards == 0 {
            return;
        }
        for draws in [&mut self.draws, &mut self.overlay_draws] {
            draws.retain_mut(|draw| {
                let (instances, left_out) = match draw {
                    TransparentDraw::Assets { instances, .. } => (instances, assets),
                    TransparentDraw::Markers { instances, .. } => (instances, markers),
                    TransparentDraw::Billboards { instances, .. } => (instances, billboards),
                    _ => return true,
                };
                *instances = instances.start.saturating_sub(left_out)
                    ..instances.end.saturating_sub(left_out);
                instances.start < instances.end
            });
        }
    }

    fn sort(&mut self) {
        // The overlays last: they are drawn last, and so are the last to be
        // left out of a buffer that is full
        for (items, draws) in [
            (&mut self.items, &mut self.draws),
            (&mut self.overlays, &mut self.overlay_draws),
        ] {
            sort_farthest_first(items, MAX_TRANSPARENT_INSTANCES, |item| item.distance);
            for item in items.drain(..) {
                let draw = match item.object {
                    Object::Chunk { layer, vertices } => TransparentDraw::Chunk { layer, vertices },
                    Object::Asset {
                        vertices,
                        texture,
                        instance,
                    } => {
                        let at = self.assets.append(instance);
                        if let Some(TransparentDraw::Assets {
                            vertices: last_vertices,
                            texture: last_texture,
                            instances,
                        }) = draws.last_mut()
                            && *last_vertices == vertices
                            && *last_texture == texture
                        {
                            instances.end = at + 1;
                            continue;
                        }
                        TransparentDraw::Assets {
                            vertices,
                            texture,
                            instances: at..at + 1,
                        }
                    }
                    Object::Marker { shape, instance } => {
                        let at = self.markers.append(instance);
                        if let Some(TransparentDraw::Markers {
                            shape: last_shape,
                            instances,
                        }) = draws.last_mut()
                            && *last_shape == shape
                        {
                            instances.end = at + 1;
                            continue;
                        }
                        TransparentDraw::Markers {
                            shape,
                            instances: at..at + 1,
                        }
                    }
                    Object::Billboard { texture, instance } => {
                        let at = self.billboards.append(instance);
                        if let Some(TransparentDraw::Billboards {
                            texture: last_texture,
                            instances,
                        }) = draws.last_mut()
                            && *last_texture == texture
                        {
                            instances.end = at + 1;
                            continue;
                        }
                        TransparentDraw::Billboards {
                            texture,
                            instances: at..at + 1,
                        }
                    }
                    Object::MarkerSet(id) => TransparentDraw::MarkerSet(id),
                    Object::LineStrip(id) => TransparentDraw::LineStrip(id),
                };
                draws.push(draw);
            }
        }
    }

    /// The draw calls of the frame, in order.
    pub(crate) fn draws(&self) -> &[TransparentDraw] {
        &self.draws
    }

    /// The draw calls of the billboards without a depth test, in order.
    pub(crate) fn overlay_draws(&self) -> &[TransparentDraw] {
        &self.overlay_draws
    }

    /// The instances of `TransparentDraw::Billboards`, once there were some.
    pub(crate) fn billboard_buffer(&self) -> Option<&wgpu::Buffer> {
        self.billboards.buffer.as_ref()
    }

    /// The instances of `TransparentDraw::Assets`, once there were some.
    pub(crate) fn asset_buffer(&self) -> Option<&wgpu::Buffer> {
        self.assets.buffer.as_ref()
    }

    /// The instances of `TransparentDraw::Markers`, once there were some.
    pub(crate) fn marker_buffer(&self) -> Option<&wgpu::Buffer> {
        self.markers.buffer.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgpu_utils::test_support::TestGpu;

    /// Items of a distance and their place in the list.
    fn sorted(distances: &[f32], cap: usize) -> Vec<usize> {
        let mut items: Vec<(f32, usize)> = distances.iter().copied().zip(0..).collect();
        sort_farthest_first(&mut items, cap, |item| item.0);
        items.into_iter().map(|(_, place)| place).collect()
    }

    #[test]
    fn opacity_is_between_zero_and_one() {
        for opacity in [0.0, 0.5, 1.0] {
            assert_eq!(check_opacity(opacity), Ok(()));
        }
        for opacity in [-0.1, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let message = check_opacity(opacity).expect_err("accepted");
            assert_eq!(
                message,
                format!("opacity must be between 0 and 1, got {opacity}")
            );
        }
    }

    #[test]
    fn farthest_comes_first_and_ties_keep_their_order() {
        assert!(sorted(&[], 4).is_empty());
        assert_eq!(sorted(&[1.0, 3.0, 2.0], 4), [1, 2, 0]);
        assert_eq!(sorted(&[1.0, 2.0, 1.0, 2.0], 4), [1, 3, 0, 2]);
        assert_eq!(
            sorted(&[1.0, f32::INFINITY, f32::NAN, 2.0], 4),
            [2, 1, 3, 0]
        );
    }

    #[test]
    fn only_the_nearest_are_sorted_above_the_cap() {
        // The 3 nearest are 1, 2 and 3 away
        assert_eq!(
            sorted(&[5.0, 1.0, 4.0, 3.0, 6.0, 2.0], 3),
            [0, 2, 4, 3, 5, 1]
        );
        assert_eq!(sorted(&[2.0, 1.0, 3.0], 3), [2, 0, 1]);
        // As many as the cap allows of those at the same distance
        assert_eq!(sorted(&[1.0; 5], 2), [0, 1, 2, 3, 4]);
        assert_eq!(sorted(&[2.0, 1.0, 2.0, 1.0, 2.0], 3), [0, 2, 4, 1, 3]);
        assert_eq!(sorted(&[1.0, 3.0, 2.0], 0), [0, 1, 2]);
    }

    #[test]
    fn center_is_the_middle_of_the_box() {
        assert_eq!(center(&[]), [0.0; 3]);
        assert_eq!(center(&[[1.0, 2.0, 3.0]]), [1.0, 2.0, 3.0]);
        let points = [[0.0, -1.0, 5.0], [4.0, 3.0, 5.0], [1.0, 1.0, 5.0]];
        assert_eq!(center(&points), [2.0, 1.0, 5.0]);
        assert_eq!(center(&[[f32::MAX; 3], [f32::MAX; 3]]), [f32::MAX; 3]);
    }

    /// Instances next to each other in the order share a draw call when they
    /// are drawn alike.
    #[test]
    fn neighbors_share_a_draw_call() {
        let asset = |z: f32| {
            let mut transform = RealTwist::identity();
            transform.linear.z = z;
            AssetInstance {
                transform,
                color: [z; 3],
                opacity: 0.5,
            }
        };
        let mut pass = TransparentPass::new(u64::MAX);
        pass.begin([0.0; 3]);
        for z in [1.0, 2.0, 3.0, 6.0] {
            pass.add_asset(0..3, 0, asset(z));
        }
        pass.add_asset(3..9, 0, asset(4.0));
        pass.add_asset(3..9, 1, asset(5.0));
        pass.add_line_strip([0.0, 0.0, 2.5], 7);
        pass.add_chunk([0.0, 0.0, 9.0], 2, 5..8);
        pass.sort();
        let assets = |vertices, texture, instances| TransparentDraw::Assets {
            vertices,
            texture,
            instances,
        };
        assert_eq!(
            pass.draws(),
            [
                TransparentDraw::Chunk {
                    layer: 2,
                    vertices: 5..8
                },
                assets(0..3, 0, 0..1),
                assets(3..9, 1, 1..2),
                assets(3..9, 0, 2..3),
                assets(0..3, 0, 3..4),
                TransparentDraw::LineStrip(7),
                assets(0..3, 0, 4..6),
            ]
        );
        let order: Vec<f32> = pass.assets.sorted.iter().map(|a| a.color[0]).collect();
        assert_eq!(order, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);

        pass.begin([0.0; 3]);
        pass.sort();
        assert!(pass.draws().is_empty());
    }

    /// Billboards next to each other in the order share a draw call when they
    /// have one texture, those without a depth test are a list of their own.
    /// Of too many for a buffer the farthest with a depth test go first.
    #[test]
    fn billboards_are_drawn_by_texture_and_overlays_apart() {
        let gpu = TestGpu::new();
        let billboard = |z: f32| {
            let mut billboard: BillboardInstance = bytemuck::Zeroable::zeroed();
            billboard.position = [0.0, 0.0, z];
            billboard
        };
        let add = |pass: &mut TransparentPass| {
            pass.begin([0.0; 3]);
            pass.add_billboard(0, true, billboard(5.0));
            pass.add_billboard(1, false, billboard(1.0));
            pass.add_billboard(1, true, billboard(2.0));
            pass.add_billboard(0, true, billboard(4.0));
            pass.add_billboard(1, false, billboard(3.0));
            pass.add_line_strip([0.0, 0.0, 3.0], 7);
        };
        let billboards = |texture, instances| TransparentDraw::Billboards { texture, instances };
        let mut pass = TransparentPass::new(u64::MAX);
        add(&mut pass);
        pass.finish(&gpu.device, &gpu.queue);
        assert_eq!(
            pass.draws(),
            [
                billboards(0, 0..2),
                TransparentDraw::LineStrip(7),
                billboards(1, 2..3),
            ]
        );
        assert_eq!(pass.overlay_draws(), [billboards(1, 3..5)]);
        let order: Vec<f32> = pass
            .billboards
            .sorted
            .iter()
            .map(|b| b.position[2])
            .collect();
        assert_eq!(order, [5.0, 4.0, 2.0, 3.0, 1.0]);

        // Room for 3 of the 5
        let limit = 3 * std::mem::size_of::<BillboardInstance>() as u64;
        let mut pass = TransparentPass::new(limit);
        add(&mut pass);
        pass.finish(&gpu.device, &gpu.queue);
        assert_eq!(
            pass.draws(),
            [TransparentDraw::LineStrip(7), billboards(1, 0..1)]
        );
        assert_eq!(pass.overlay_draws(), [billboards(1, 1..3)]);
        let buffer = pass.billboard_buffer().expect("a buffer");
        assert!(buffer.size() <= limit, "{}", buffer.size());

        pass.begin([0.0; 3]);
        pass.finish(&gpu.device, &gpu.queue);
        assert!(pass.draws().is_empty() && pass.overlay_draws().is_empty());
    }

    #[test]
    fn instances_beyond_the_largest_buffer_are_left_out() {
        let gpu = TestGpu::new();
        let asset = |z: f32| {
            let mut transform = RealTwist::identity();
            transform.linear.z = z;
            AssetInstance {
                transform,
                color: [z; 3],
                opacity: 0.5,
            }
        };
        let marker = |z: f32| {
            let mut marker: MarkerInstance = bytemuck::Zeroable::zeroed();
            marker.position = [0.0, 0.0, z];
            marker
        };
        // Room for 3 asset instances or 2 markers
        let limit = 3 * std::mem::size_of::<AssetInstance>() as u64;
        let mut pass = TransparentPass::new(limit);
        for _frame in 0..2 {
            pass.begin([0.0; 3]);
            // All of it left out, so is its draw call
            pass.add_asset(3..9, 0, asset(9.0));
            for z in [1.0, 2.0, 3.0, 4.0, 5.0] {
                pass.add_asset(0..3, 0, asset(z));
            }
            for z in [6.0, 7.0, 8.0] {
                pass.add_marker(MarkerShape::Sphere, marker(z));
            }
            pass.add_line_strip([0.0, 0.0, 10.0], 1);
            pass.finish(&gpu.device, &gpu.queue);
            assert_eq!(
                pass.draws(),
                [
                    TransparentDraw::LineStrip(1),
                    TransparentDraw::Markers {
                        shape: MarkerShape::Sphere,
                        instances: 0..2
                    },
                    TransparentDraw::Assets {
                        vertices: 0..3,
                        texture: 0,
                        instances: 0..3
                    },
                ]
            );
            let buffer = pass.asset_buffer().expect("a buffer");
            assert!(buffer.size() <= limit, "{}", buffer.size());
            let buffer = pass.marker_buffer().expect("a buffer");
            assert!(buffer.size() <= limit, "{}", buffer.size());
        }
    }
}
