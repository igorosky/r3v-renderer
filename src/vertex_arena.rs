use std::ops::Range;

use rustc_hash::FxHashMap;
use wgpu::util::DrawIndirectArgs;

use crate::camera::Frustum;
use crate::geometry::{DiscretePoint, Vertex};
use crate::renderer::MAX_GEOMETRY_LAYERS;
use crate::transparency::center;
use crate::wgpu_utils::*;

/// Chunks are keyed by layer and chunk index, so layers can hold chunks of
/// the same index (voxels of different sizes, say) next to each other.
type ChunkKey = (u32, DiscretePoint);

const MIN_CLASS_SHIFT: u32 = 6;
const INITIAL_VERTEX_CAPACITY: usize = 1 << 16;
const INITIAL_DRAW_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    fn of(vertices: &[Vertex]) -> Self {
        let mut bounds = Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        };
        for vertex in vertices {
            for axis in 0..3 {
                bounds.min[axis] = bounds.min[axis].min(vertex.position[axis]);
                bounds.max[axis] = bounds.max[axis].max(vertex.position[axis]);
            }
        }
        bounds
    }
}

struct ChunkAlloc {
    offset: u32,
    capacity: u32,
    count: u32,
    draw_slot: usize,
}

pub(crate) struct VertexArena {
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    high_water: u32,
    free_lists: Vec<Vec<u32>>,
    free_slots: u32,

    chunks: FxHashMap<ChunkKey, ChunkAlloc>,
    /// Chunks of each layer
    layer_chunks: [u32; MAX_GEOMETRY_LAYERS as usize],

    draws: Vec<DrawIndirectArgs>,
    draw_owners: Vec<ChunkKey>,
    draw_bounds: Vec<Bounds>,

    /// What `cull` picked: the draws of each layer one after the other, in
    /// layer order
    visible_draws: Vec<DrawIndirectArgs>,
    visible_buffer: wgpu::Buffer,
    visible_capacity: usize,
    /// Where in `visible_draws` the draws of each layer that has some are
    layer_ranges: Vec<(u32, Range<u32>)>,
    /// Scratch space of `cull`: the draws that passed, with their layer
    passed: Vec<(u32, DrawIndirectArgs)>,
    /// What `chunks_in_view` last picked, kept for its room
    in_view: Vec<(u32, Range<u32>, [f32; 3])>,
    /// The layers `visible_buffer` holds all the draws of, when the last `cull`
    /// was without a frustum and no chunk has changed since: the next one
    /// without a frustum for the same layers has nothing to redo.
    unculled_layers: Option<u64>,
    /// How often `cull` wrote `visible_buffer`
    #[cfg(test)]
    cull_uploads: u32,
}

fn size_class(count: u32) -> u32 {
    count.max(1 << MIN_CLASS_SHIFT).next_power_of_two()
}

fn class_index(capacity: u32) -> usize {
    (capacity.trailing_zeros() - MIN_CLASS_SHIFT) as usize
}

/// Vertices the buffer has to hold for a chunk of `count`, its size class.
fn slots(count: usize) -> u64 {
    if count == 0 {
        0
    } else {
        (count as u64).max(1 << MIN_CLASS_SHIFT).next_power_of_two()
    }
}

/// Most vertices the vertex buffer of `device` can hold.
fn room(device: &wgpu::Device) -> u64 {
    let room = buffer_room(device.limits().max_buffer_size, VERTEX_STRIDE);
    // Offsets are kept in u32
    (room as u64).min(u64::from(u32::MAX))
}

impl VertexArena {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            vertex_buffer: create_vertex_buffer(device, INITIAL_VERTEX_CAPACITY),
            vertex_capacity: INITIAL_VERTEX_CAPACITY,
            high_water: 0,
            free_lists: Vec::new(),
            free_slots: 0,
            chunks: FxHashMap::default(),
            layer_chunks: [0; MAX_GEOMETRY_LAYERS as usize],
            draws: Vec::new(),
            draw_owners: Vec::new(),
            draw_bounds: Vec::new(),
            visible_draws: Vec::new(),
            visible_buffer: create_draw_buffer(device, INITIAL_DRAW_CAPACITY),
            visible_capacity: INITIAL_DRAW_CAPACITY,
            layer_ranges: Vec::new(),
            passed: Vec::new(),
            in_view: Vec::new(),
            unculled_layers: None,
            #[cfg(test)]
            cull_uploads: 0,
        }
    }

    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    /// Chunks in the layers of `layers`, a mask with a bit per layer.
    pub fn chunk_count(&self, layers: u64) -> u32 {
        self.layer_chunks
            .iter()
            .enumerate()
            .filter(|&(layer, _)| layers >> layer & 1 != 0)
            .map(|(_, count)| count)
            .sum()
    }

    pub fn visible_buffer(&self) -> &wgpu::Buffer {
        &self.visible_buffer
    }

    /// The draws `cull` picked, as ranges of draws in `visible_buffer`, one
    /// per layer that has some, in layer order.
    pub fn layer_ranges(&self) -> &[(u32, Range<u32>)] {
        &self.layer_ranges
    }

    /// The chunks of the layers in `layers` (a mask with a bit per layer) that
    /// touch `frustum`, or all of them without one, to be drawn one by one:
    /// the layer, the vertices and the center of each, in layer order.
    pub fn chunks_in_view(
        &mut self,
        frustum: Option<&Frustum>,
        layers: u64,
    ) -> &[(u32, Range<u32>, [f32; 3])] {
        self.in_view.clear();
        if self.chunk_count(layers) == 0 {
            return &self.in_view;
        }
        let chunks = self
            .draws
            .iter()
            .zip(&self.draw_bounds)
            .zip(&self.draw_owners)
            .filter(|&((_, bounds), &(layer, _))| {
                layers >> layer & 1 != 0
                    && frustum.is_none_or(|frustum| frustum.intersects_box(bounds.min, bounds.max))
            })
            .map(|((draw, bounds), &(layer, _))| {
                (
                    layer,
                    draw.first_vertex..draw.first_vertex + draw.vertex_count,
                    center(&[bounds.min, bounds.max]),
                )
            });
        self.in_view.extend(chunks);
        // In place: a stable sort would allocate
        self.in_view
            .sort_unstable_by_key(|(layer, vertices, _)| (*layer, vertices.start));
        &self.in_view
    }

    /// Picks the chunks to draw into `visible_buffer`: those of the layers in
    /// `layers` (a mask with a bit per layer) that touch `frustum`, or all of
    /// them without one. Returns how many. Without a frustum the draws are
    /// only picked and uploaded again after a chunk or the layers changed, as
    /// they are the same every frame otherwise (a culled frame picks anew
    /// whenever the camera moves).
    pub fn cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frustum: Option<&Frustum>,
        layers: u64,
    ) -> u32 {
        if frustum.is_none() && self.unculled_layers == Some(layers) {
            return self.visible_draws.len() as u32;
        }
        self.unculled_layers = frustum.is_none().then_some(layers);
        #[cfg(test)]
        {
            self.cull_uploads += 1;
        }
        self.passed.clear();
        let mut counts = [0u32; MAX_GEOMETRY_LAYERS as usize];
        for ((draw, bounds), &(layer, _)) in self
            .draws
            .iter()
            .zip(&self.draw_bounds)
            .zip(&self.draw_owners)
        {
            if layers >> layer & 1 != 0
                && frustum.is_none_or(|frustum| frustum.intersects_box(bounds.min, bounds.max))
            {
                counts[layer as usize] += 1;
                self.passed.push((layer, *draw));
            }
        }

        // Counting sort by layer
        self.layer_ranges.clear();
        let mut starts = [0u32; MAX_GEOMETRY_LAYERS as usize];
        let mut total = 0;
        for (layer, &count) in counts.iter().enumerate() {
            starts[layer] = total;
            if count > 0 {
                self.layer_ranges.push((layer as u32, total..total + count));
            }
            total += count;
        }
        self.visible_draws.clear();
        self.visible_draws.resize(
            total as usize,
            DrawIndirectArgs {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            },
        );
        for &(layer, draw) in &self.passed {
            let next = &mut starts[layer as usize];
            self.visible_draws[*next as usize] = draw;
            *next += 1;
        }

        if self.visible_draws.len() > self.visible_capacity {
            self.visible_capacity = self.visible_draws.len().next_power_of_two();
            let new_buffer = create_draw_buffer(device, self.visible_capacity);
            replace_buffer(queue, &mut self.visible_buffer, new_buffer);
        }
        queue.write_buffer(
            &self.visible_buffer,
            0,
            bytemuck::cast_slice(&self.visible_draws),
        );
        total
    }

    /// Whether the chunks of `layer` can get the vertex counts of `counts`,
    /// given as `(index, count)`, next to all the other chunks of all layers
    /// in the largest vertex buffer of the device. Of a chunk listed more than
    /// once the largest count is taken.
    pub fn fits(
        &self,
        device: &wgpu::Device,
        layer: u32,
        counts: &[(DiscretePoint, usize)],
    ) -> bool {
        // Fits behind everything there is: nothing to add up
        if self.fits_behind(device, counts) {
            return true;
        }
        let mut replaced = FxHashMap::<DiscretePoint, u64>::default();
        for &(index, count) in counts {
            let most = replaced.entry(index).or_default();
            *most = (*most).max(slots(count));
        }
        // What compaction leaves of the chunks that stay
        let kept: u64 = self
            .chunks
            .iter()
            .filter(|((of, index), _)| *of != layer || !replaced.contains_key(index))
            .map(|(_, alloc)| u64::from(size_class(alloc.count)))
            .sum();
        kept + replaced.values().sum::<u64>() <= room(device)
    }

    fn fits_behind(&self, device: &wgpu::Device, counts: &[(DiscretePoint, usize)]) -> bool {
        let new: u64 = counts.iter().map(|&(_, count)| slots(count)).sum();
        u64::from(self.high_water) + new <= room(device)
    }

    /// Gets the arena ready for the `set_chunk` calls that give the chunks of
    /// `layer` the vertex counts of `counts`. False, with nothing changed, when
    /// they do not `fits`.
    pub fn reserve(
        &mut self,
        device: &wgpu::Device,
        layer: u32,
        counts: &[(DiscretePoint, usize)],
    ) -> bool {
        if !self.fits(device, layer, counts) {
            return false;
        }
        // Then `allocate` may have to compact, which keeps every chunk there
        // is: those about to be replaced go first
        if !self.fits_behind(device, counts) {
            for &(index, _) in counts {
                self.remove_chunk(layer, index);
            }
        }
        true
    }

    /// The vertices of a chunk, none to remove it. They have to fit, see
    /// `reserve`.
    pub fn set_chunk(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer: u32,
        index: DiscretePoint,
        vertices: &[Vertex],
    ) {
        assert!(
            layer < MAX_GEOMETRY_LAYERS,
            "layer {layer} is not below {MAX_GEOMETRY_LAYERS}"
        );
        let key = (layer, index);
        if vertices.is_empty() {
            self.remove_chunk(layer, index);
            return;
        }
        self.unculled_layers = None;
        let count = vertices.len() as u32;
        let bounds = Bounds::of(vertices);
        if let Some(alloc) = self.chunks.get_mut(&key)
            && count <= alloc.capacity
        {
            alloc.count = count;
            queue.write_buffer(
                &self.vertex_buffer,
                alloc.offset as wgpu::BufferAddress * VERTEX_STRIDE,
                bytemuck::cast_slice(vertices),
            );
            self.draws[alloc.draw_slot].vertex_count = count;
            self.draw_bounds[alloc.draw_slot] = bounds;
            return;
        }
        // Gone before `allocate`, which may compact and must not keep it
        self.remove_chunk(layer, index);
        let capacity = size_class(count);
        let offset = self.allocate(device, queue, capacity);
        queue.write_buffer(
            &self.vertex_buffer,
            offset as wgpu::BufferAddress * VERTEX_STRIDE,
            bytemuck::cast_slice(vertices),
        );

        let args = DrawIndirectArgs {
            vertex_count: count,
            instance_count: 1,
            first_vertex: offset,
            first_instance: 0,
        };
        self.chunks.insert(
            key,
            ChunkAlloc {
                offset,
                capacity,
                count,
                draw_slot: self.draws.len(),
            },
        );
        self.layer_chunks[layer as usize] += 1;
        self.draws.push(args);
        self.draw_owners.push(key);
        self.draw_bounds.push(bounds);
    }

    pub fn remove_chunk(&mut self, layer: u32, index: DiscretePoint) {
        let Some(alloc) = self.chunks.remove(&(layer, index)) else {
            return;
        };
        self.unculled_layers = None;
        self.layer_chunks[layer as usize] -= 1;
        self.release(alloc.offset, alloc.capacity);
        self.draws.swap_remove(alloc.draw_slot);
        self.draw_owners.swap_remove(alloc.draw_slot);
        self.draw_bounds.swap_remove(alloc.draw_slot);
        if let Some(moved) = self.draw_owners.get(alloc.draw_slot) {
            self.chunks
                .get_mut(moved)
                .expect("Draw owner without allocation")
                .draw_slot = alloc.draw_slot;
        }
    }

    /// Removes every chunk of `layer`.
    pub fn clear_layer(&mut self, layer: u32) {
        assert!(
            layer < MAX_GEOMETRY_LAYERS,
            "layer {layer} is not below {MAX_GEOMETRY_LAYERS}"
        );
        if self.layer_chunks[layer as usize] == 0 {
            return;
        }
        let indices: Vec<DiscretePoint> = self
            .chunks
            .keys()
            .filter(|(chunk_layer, _)| *chunk_layer == layer)
            .map(|&(_, index)| index)
            .collect();
        for index in indices {
            self.remove_chunk(layer, index);
        }
    }

    /// Call after a batch of `set_chunk`s and `remove_chunk`s: gives back the
    /// space of removed chunks once there is a lot of it.
    pub fn finish_update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.free_slots > self.high_water / 2 {
            self.compact(device, queue);
        }
    }

    fn allocate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, capacity: u32) -> u32 {
        if let Some(offset) = self
            .free_lists
            .get_mut(class_index(capacity))
            .and_then(Vec::pop)
        {
            self.free_slots -= capacity;
            return offset;
        }
        // `reserve` made sure it fits once the buffer is compacted
        if u64::from(self.high_water) + u64::from(capacity) > room(device) {
            self.compact(device, queue);
        }
        if (self.high_water + capacity) as usize > self.vertex_capacity {
            self.grow(device, queue, (self.high_water + capacity) as usize);
        }
        let offset = self.high_water;
        self.high_water += capacity;
        offset
    }

    fn release(&mut self, offset: u32, capacity: u32) {
        let class = class_index(capacity);
        if self.free_lists.len() <= class {
            self.free_lists.resize_with(class + 1, Vec::new);
        }
        self.free_lists[class].push(offset);
        self.free_slots += capacity;
    }

    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, required: usize) {
        let new_capacity = grown_capacity(self.vertex_capacity, required, room(device) as usize);
        let new_buffer = create_vertex_buffer(device, new_capacity);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Vertex Arena Grow Encoder"),
        });
        if self.high_water > 0 {
            encoder.copy_buffer_to_buffer(
                &self.vertex_buffer,
                0,
                &new_buffer,
                0,
                self.high_water as wgpu::BufferAddress * VERTEX_STRIDE,
            );
        }
        queue.submit(Some(encoder.finish()));
        replace_buffer(queue, &mut self.vertex_buffer, new_buffer);
        self.vertex_capacity = new_capacity;
    }

    fn compact(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.unculled_layers = None;
        let new_buffer = create_vertex_buffer(device, self.vertex_capacity);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Vertex Arena Compact Encoder"),
        });
        let mut high_water = 0;
        for alloc in self.chunks.values_mut() {
            encoder.copy_buffer_to_buffer(
                &self.vertex_buffer,
                alloc.offset as wgpu::BufferAddress * VERTEX_STRIDE,
                &new_buffer,
                high_water as wgpu::BufferAddress * VERTEX_STRIDE,
                alloc.count as wgpu::BufferAddress * VERTEX_STRIDE,
            );
            alloc.offset = high_water;
            alloc.capacity = size_class(alloc.count);
            self.draws[alloc.draw_slot].first_vertex = high_water;
            high_water += alloc.capacity;
        }
        queue.submit(Some(encoder.finish()));

        replace_buffer(queue, &mut self.vertex_buffer, new_buffer);
        self.high_water = high_water;
        self.free_lists.clear();
        self.free_slots = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::wgpu_utils::test_support::TestGpu;

    fn index(i: i32) -> DiscretePoint {
        DiscretePoint {
            x: i * 16,
            y: -i * 16,
            z: 0,
        }
    }

    fn vertices(layer: u32, chunk: i32, version: u32, triangles: usize) -> Vec<Vertex> {
        (0..triangles * 3)
            .map(|i| Vertex {
                position: [
                    chunk as f32,
                    version as f32,
                    i as f32 + 1000.0 * layer as f32,
                ],
                normal: [0.0, 1.0, 0.0],
            })
            .collect()
    }

    const ALL_LAYERS: u64 = u64::MAX;

    struct Harness {
        gpu: TestGpu,
        arena: VertexArena,
        expected: HashMap<ChunkKey, Vec<Vertex>>,
    }

    impl Harness {
        fn new() -> Self {
            Self::on(TestGpu::new())
        }

        fn on(gpu: TestGpu) -> Self {
            let arena = VertexArena::new(&gpu.device);
            Self {
                gpu,
                arena,
                expected: HashMap::new(),
            }
        }

        fn set(&mut self, chunk: i32, version: u32, triangles: usize) {
            self.set_in(0, chunk, version, triangles);
        }

        fn set_in(&mut self, layer: u32, chunk: i32, version: u32, triangles: usize) {
            let data = vertices(layer, chunk, version, triangles);
            self.arena.set_chunk(
                &self.gpu.device,
                &self.gpu.queue,
                layer,
                index(chunk),
                &data,
            );
            if data.is_empty() {
                self.expected.remove(&(layer, index(chunk)));
            } else {
                self.expected.insert((layer, index(chunk)), data);
            }
        }

        fn remove(&mut self, chunk: i32) {
            self.remove_in(0, chunk);
        }

        fn remove_in(&mut self, layer: u32, chunk: i32) {
            self.arena.remove_chunk(layer, index(chunk));
            self.expected.remove(&(layer, index(chunk)));
        }

        /// Sets `(chunk, triangles)` in `layer` as one update, the way the
        /// renderer applies a delta. False when it is refused.
        fn apply(&mut self, layer: u32, batch: &[(i32, usize)]) -> bool {
            let counts: Vec<_> = batch
                .iter()
                .map(|&(chunk, triangles)| (index(chunk), 3 * triangles))
                .collect();
            if !self.arena.reserve(&self.gpu.device, layer, &counts) {
                return false;
            }
            for &(chunk, triangles) in batch {
                self.set_in(layer, chunk, 0, triangles);
            }
            true
        }

        fn clear(&mut self, layer: u32) {
            self.arena.clear_layer(layer);
            self.expected.retain(|(owner, _), _| *owner != layer);
        }

        /// Finishes the update and checks that the indirect draws read from the GPU (all
        /// the layers, no culling) are exactly the expected chunks: one draw per chunk,
        /// covering exactly its vertices, with no two draws sharing vertices, and in the
        /// range of the layer of the chunk.
        #[track_caller]
        fn finish_and_check(&mut self) {
            self.arena.finish_update(&self.gpu.device, &self.gpu.queue);
            let draw_count = self
                .arena
                .cull(&self.gpu.device, &self.gpu.queue, None, ALL_LAYERS);
            assert_eq!(draw_count as usize, self.expected.len());
            assert_eq!(self.arena.chunk_count(ALL_LAYERS), draw_count);

            let draw_bytes = self.gpu.read_buffer(self.arena.visible_buffer());
            let draws: &[DrawIndirectArgs] = bytemuck::cast_slice(
                &draw_bytes[..draw_count as usize * DRAW_ARGS_STRIDE as usize],
            );
            let vertex_bytes = self.gpu.read_buffer(self.arena.vertex_buffer());
            let gpu_vertices: &[Vertex] = bytemuck::cast_slice(&vertex_bytes);

            let mut used_vertices = HashSet::new();
            let mut matched = HashSet::new();
            let mut previous_layer = None;
            for (layer, range) in self.arena.layer_ranges() {
                assert!(previous_layer < Some(*layer), "layers are not in order");
                previous_layer = Some(*layer);
                assert_eq!(
                    range.len() as u32,
                    self.arena.chunk_count(1 << layer),
                    "layer {layer}"
                );
                for draw in &draws[range.start as usize..range.end as usize] {
                    assert_eq!(draw.instance_count, 1);
                    let first = draw.first_vertex as usize;
                    let count = draw.vertex_count as usize;
                    assert!(
                        first + count <= gpu_vertices.len(),
                        "draw reads past vertex buffer"
                    );
                    for vertex in first..first + count {
                        assert!(used_vertices.insert(vertex), "vertex {vertex} drawn twice");
                    }
                    let drawn = &gpu_vertices[first..first + count];
                    let owner = self
                        .expected
                        .iter()
                        .find(|(_, expected)| {
                            bytemuck::cast_slice::<Vertex, u8>(expected)
                                == bytemuck::cast_slice::<Vertex, u8>(drawn)
                        })
                        .map(|(key, _)| *key)
                        .unwrap_or_else(|| panic!("draw {draw:?} does not match any chunk"));
                    assert_eq!(owner.0, *layer, "chunk {owner:?} drawn in layer {layer}");
                    assert!(matched.insert(owner), "chunk {owner:?} drawn twice");
                }
            }
            assert_eq!(matched.len(), self.expected.len());
        }
    }

    #[test]
    fn new_arena_draws_nothing() {
        let mut harness = Harness::new();
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 0);
    }

    #[test]
    fn chunks_are_drawn() {
        let mut harness = Harness::new();
        harness.set(0, 0, 1);
        harness.finish_and_check();
        harness.set(1, 0, 3);
        harness.set(2, 0, 64);
        harness.set(3, 0, 65);
        harness.finish_and_check();
    }

    #[test]
    fn updating_a_chunk_replaces_its_vertices() {
        let mut harness = Harness::new();
        harness.set(0, 0, 10);
        harness.set(1, 0, 10);
        harness.finish_and_check();
        // Shrink, same size, grow a little and grow a lot.
        for (version, triangles) in [(1, 4), (2, 4), (3, 12), (4, 500), (5, 1)] {
            harness.set(0, version, triangles);
            harness.finish_and_check();
        }
    }

    #[test]
    fn several_updates_before_finish() {
        let mut harness = Harness::new();
        harness.set(0, 0, 10);
        harness.set(0, 1, 100);
        harness.set(1, 0, 5);
        harness.remove(1);
        harness.set(1, 1, 7);
        harness.finish_and_check();
    }

    #[test]
    fn removing_chunks_in_any_position() {
        let mut harness = Harness::new();
        for chunk in 0..6 {
            harness.set(chunk, 0, chunk as usize + 1);
        }
        harness.finish_and_check();
        for chunk in [0, 5, 2, 3, 1, 4] {
            harness.remove(chunk);
            harness.finish_and_check();
        }
    }

    #[test]
    fn empty_vertices_remove_the_chunk() {
        let mut harness = Harness::new();
        harness.set(0, 0, 3);
        harness.set(1, 0, 3);
        harness.finish_and_check();
        harness.set(0, 1, 0);
        harness.finish_and_check();
        // Removing again, or removing something never added, is a no-op.
        harness.set(0, 2, 0);
        harness.remove(0);
        harness.remove(42);
        harness.finish_and_check();
        // A removed chunk can come back.
        harness.set(0, 3, 2);
        harness.finish_and_check();
    }

    #[test]
    fn space_is_reused_and_compacted_after_removals() {
        let mut harness = Harness::new();
        for chunk in 0..40 {
            harness.set(chunk, 0, 50);
        }
        harness.finish_and_check();
        for chunk in (0..40).filter(|c| c % 4 != 0) {
            harness.remove(chunk);
        }
        harness.finish_and_check();
        for chunk in 40..60 {
            harness.set(chunk, 0, 30);
        }
        harness.finish_and_check();
    }

    #[test]
    fn more_chunks_than_initial_draw_capacity() {
        let mut harness = Harness::new();
        for chunk in 0..(INITIAL_DRAW_CAPACITY as i32 * 3 + 5) {
            harness.set(chunk, 0, 1);
        }
        harness.finish_and_check();
    }

    #[test]
    fn more_vertices_than_initial_capacity() {
        let mut harness = Harness::new();
        let triangles = INITIAL_VERTEX_CAPACITY / 3 / 3;
        for chunk in 0..5 {
            harness.set(chunk, 0, triangles);
            harness.finish_and_check();
        }
    }

    /// A largest buffer of `LIMIT` bytes holds 87381 vertices.
    const LIMIT: u64 = 2 << 20;

    #[test]
    fn growth_stops_at_the_largest_buffer_of_the_device() {
        let mut harness = Harness::on(TestGpu::with_max_buffer_size(LIMIT));
        // Five times a size class of 16384: doubling on to 131072 vertices
        // would not fit
        for chunk in 0..5 {
            harness.set(chunk, 0, 5_000);
        }
        assert!(harness.arena.vertex_buffer().size() <= LIMIT);
        harness.finish_and_check();
    }

    /// Five chunks of the size class of 16384 vertices, as many as fit under
    /// `LIMIT`.
    fn nearly_full() -> Harness {
        let mut harness = Harness::on(TestGpu::with_max_buffer_size(LIMIT));
        for chunk in 0..5 {
            assert!(harness.apply(0, &[(chunk, 5_000)]));
        }
        harness
    }

    #[test]
    fn a_batch_that_does_not_fit_is_refused_as_a_whole() {
        let mut harness = nearly_full();
        // A removal, a chunk that fits and one that does not
        let batch = [(0, 0), (7, 1), (8, 5_000), (9, 5_000)];
        assert!(!harness.apply(0, &batch));
        harness.finish_and_check();
        // The layers share the buffer
        assert!(!harness.apply(1, &[(0, 5_000)]));
        harness.finish_and_check();
        assert!(harness.apply(1, &[(0, 1_000)]));
        harness.finish_and_check();
    }

    #[test]
    fn a_batch_fits_with_the_room_of_what_it_removes() {
        let mut harness = nearly_full();
        // Two chunks of another size class, and the removal that makes room
        // for them last
        assert!(harness.apply(0, &[(5, 1_000), (6, 1_000), (0, 0)]));
        harness.finish_and_check();
    }

    #[test]
    fn room_left_by_chunks_that_shrank_is_used() {
        let mut harness = nearly_full();
        // In place: nothing is free, only compacting gives the room back
        assert!(harness.apply(0, &[(0, 10)]));
        assert!(harness.apply(0, &[(5, 2_500)]));
        harness.finish_and_check();
    }

    #[test]
    fn a_chunk_grows_into_the_room_of_others_in_the_same_batch() {
        let mut harness = nearly_full();
        assert!(!harness.apply(0, &[(0, 6_500)]));
        assert!(harness.apply(0, &[(0, 6_500), (1, 10), (2, 10)]));
        harness.finish_and_check();
    }

    #[test]
    fn a_chunk_more_than_once_in_a_batch_stays_within_the_buffer() {
        let mut harness = nearly_full();
        harness.apply(0, &[(0, 6_500), (0, 10)]);
        harness.apply(0, &[(1, 10), (1, 6_500), (2, 0), (2, 1_000)]);
        harness.finish_and_check();
        assert!(harness.arena.vertex_buffer().size() <= LIMIT);
    }

    #[test]
    fn randomized_batches_near_the_limit() {
        let mut harness = Harness::on(TestGpu::with_max_buffer_size(LIMIT));
        let room = LIMIT / VERTEX_STRIDE;
        let mut seed = 1u64;
        let mut random = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % n
        };
        let mut refused = 0;
        for _ in 0..100 {
            let layer = random(2) as u32;
            let mut batch: Vec<(i32, usize)> = Vec::new();
            for _ in 0..=random(4) {
                let chunk = random(10) as i32;
                let triangles = [0, 10, 350, 1_000, 2_500, 5_000][random(6) as usize];
                if !batch.iter().any(|&(other, _)| other == chunk) {
                    batch.push((chunk, triangles));
                }
            }
            // What the chunks would take, without any room between them
            let mut after: HashMap<ChunkKey, u64> = harness
                .expected
                .iter()
                .map(|(&key, vertices)| (key, vertices.len() as u64))
                .collect();
            for &(chunk, triangles) in &batch {
                after.insert((layer, index(chunk)), 3 * triangles as u64);
            }
            let taken: u64 = after
                .values()
                .filter(|&&count| count > 0)
                .map(|&count| count.max(64).next_power_of_two())
                .sum();
            let accepted = harness.apply(layer, &batch);
            assert_eq!(accepted, taken <= room, "{taken} of {room}: {batch:?}");
            refused += u32::from(!accepted);
            harness.finish_and_check();
        }
        assert!((10..90).contains(&refused), "{refused} of 100 refused");
    }

    #[test]
    fn randomized_operations() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut harness = Harness::new();
        for round in 0..30 {
            for _ in 0..next(20) + 1 {
                let chunk = next(40) as i32;
                match next(5) {
                    0 => harness.remove(chunk),
                    1 => harness.set(chunk, round, 0),
                    _ => harness.set(chunk, round, next(300) as usize + 1),
                }
            }
            harness.finish_and_check();
        }
    }

    #[test]
    fn randomized_operations_on_layers() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut harness = Harness::new();
        for round in 0..30 {
            for _ in 0..next(20) + 1 {
                let layer = next(5) as u32 * 15;
                let chunk = next(10) as i32;
                match next(8) {
                    0 => harness.remove_in(layer, chunk),
                    1 => harness.set_in(layer, chunk, round, 0),
                    2 => harness.clear(layer),
                    _ => harness.set_in(layer, chunk, round, next(200) as usize + 1),
                }
            }
            harness.finish_and_check();
        }
    }

    #[test]
    fn layers_keep_chunks_of_the_same_index_apart() {
        let mut harness = Harness::new();
        harness.set_in(0, 1, 0, 3);
        harness.set_in(1, 1, 0, 5);
        harness.set_in(63, 1, 0, 7);
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 3);
        assert_eq!(harness.arena.chunk_count(1 << 1), 1);
        assert_eq!(harness.arena.chunk_count(1 << 0 | 1 << 63), 2);
        assert_eq!(harness.arena.chunk_count(0), 0);

        // Replacing a chunk of one layer leaves the others
        harness.set_in(1, 1, 1, 40);
        harness.finish_and_check();
        harness.remove_in(0, 1);
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 2);
        // Removing a chunk from a layer that does not have it is a no-op
        harness.remove_in(5, 1);
        harness.finish_and_check();
    }

    #[test]
    fn clearing_a_layer_drops_only_its_chunks() {
        let mut harness = Harness::new();
        for layer in 0..4 {
            for chunk in 0..10 {
                harness.set_in(layer, chunk, 0, 1 + chunk as usize);
            }
        }
        harness.finish_and_check();
        harness.clear(2);
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 30);
        // Again, and a layer that was never used
        harness.clear(2);
        harness.clear(40);
        harness.finish_and_check();
        // Its space is free for new chunks
        harness.set_in(2, 3, 1, 9);
        harness.clear(0);
        harness.clear(1);
        harness.clear(3);
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 1);
        harness.clear(2);
        harness.finish_and_check();
        assert_eq!(harness.arena.chunk_count(ALL_LAYERS), 0);
    }

    #[test]
    fn cull_picks_the_visible_layers_in_layer_order() {
        let mut harness = Harness::new();
        for layer in [7, 0, 3] {
            for chunk in 0..2 {
                harness.set_in(layer, chunk, 0, 2);
            }
        }
        harness.finish_and_check();
        let picked = |harness: &mut Harness, layers: u64| {
            let count = harness
                .arena
                .cull(&harness.gpu.device, &harness.gpu.queue, None, layers);
            (count, harness.arena.layer_ranges().to_vec())
        };
        assert_eq!(
            picked(&mut harness, ALL_LAYERS),
            (6, vec![(0, 0..2), (3, 2..4), (7, 4..6)])
        );
        assert_eq!(
            picked(&mut harness, 1 << 3 | 1 << 7 | 1 << 9),
            (4, vec![(3, 0..2), (7, 2..4)])
        );
        assert_eq!(picked(&mut harness, 1 << 1), (0, vec![]));
        assert_eq!(picked(&mut harness, 0), (0, vec![]));
    }

    #[test]
    fn unculled_draws_are_uploaded_only_when_they_change() {
        let mut harness = Harness::new();
        harness.set_in(0, 1, 0, 3);
        harness.set_in(2, 1, 0, 3);
        let uploads = |harness: &mut Harness, layers: u64| {
            let before = harness.arena.cull_uploads;
            let count = harness
                .arena
                .cull(&harness.gpu.device, &harness.gpu.queue, None, layers);
            (count, harness.arena.cull_uploads - before)
        };
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (2, 1));
        // Nothing changed: nothing to redo, the picked draws are still there
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (2, 0));
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (2, 0));
        assert_eq!(harness.arena.layer_ranges().len(), 2);
        // Other layers, a changed chunk, a removed chunk, a clear
        assert_eq!(uploads(&mut harness, 1), (1, 1));
        assert_eq!(uploads(&mut harness, 1), (1, 0));
        harness.set_in(2, 1, 1, 9);
        assert_eq!(uploads(&mut harness, 1), (1, 1));
        harness.set_in(0, 1, 2, 9);
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (2, 1));
        harness.remove_in(2, 1);
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (1, 1));
        harness.clear(0);
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (0, 1));
        // A culled pick replaces the list, so the next unculled one picks again
        harness.set_in(0, 1, 3, 3);
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (1, 1));
        let frustum = {
            use crate::{Camera, camera::OrbitCamera};
            OrbitCamera::default().get_state(1.0).frustum()
        };
        harness.arena.cull(
            &harness.gpu.device,
            &harness.gpu.queue,
            Some(&frustum),
            ALL_LAYERS,
        );
        assert_eq!(uploads(&mut harness, ALL_LAYERS), (1, 1));
        // The draws stay right after all of it
        harness.finish_and_check();
    }

    #[test]
    fn chunks_in_view_come_in_layer_order_with_their_centers() {
        use crate::{Camera, camera::OrbitCamera};

        let mut harness = Harness::new();
        let frustum = OrbitCamera::default().get_state(1.0).frustum();
        let boxes = [
            (3, 1, [-1.0, -1.0, -1.0], [1.0, 1.0, 0.0]),
            (1, 1, [0.0; 3], [1.0; 3]),
            (1, 2, [50.0; 3], [60.0; 3]),
            (2, 1, [0.0; 3], [1.0; 3]),
        ];
        for (layer, chunk, min, max) in boxes {
            harness.arena.set_chunk(
                &harness.gpu.device,
                &harness.gpu.queue,
                layer,
                index(chunk),
                &box_vertices(min, max, 0.0),
            );
        }
        let mut picked = |frustum, layers| -> Vec<(u32, usize, [f32; 3])> {
            harness
                .arena
                .chunks_in_view(frustum, layers)
                .iter()
                .map(|(layer, vertices, center)| (*layer, vertices.len(), *center))
                .collect()
        };
        assert_eq!(
            picked(Some(&frustum), 1 << 1 | 1 << 3),
            [(1, 24, [0.5; 3]), (3, 24, [0.0, 0.0, -0.5])]
        );
        assert_eq!(
            picked(None, 1 << 1),
            [(1, 24, [0.5; 3]), (1, 24, [55.0; 3])]
        );
        assert!(picked(None, 1 << 5).is_empty());
    }

    /// Picking the chunks of every frame makes no new list.
    #[test]
    fn chunks_in_view_reuses_its_list() {
        let mut harness = Harness::new();
        for chunk in 0..100 {
            harness.set(chunk, 0, 1);
        }
        let first = harness.arena.chunks_in_view(None, ALL_LAYERS).as_ptr();
        assert!(harness.arena.chunks_in_view(None, 0).is_empty());
        let again = harness.arena.chunks_in_view(None, ALL_LAYERS);
        assert_eq!((again.len(), again.as_ptr()), (100, first));
        assert!(harness.arena.in_view.capacity() >= 100);
    }

    #[test]
    #[should_panic(expected = "layer 64")]
    fn chunks_of_a_layer_beyond_the_maximum_are_refused() {
        let mut harness = Harness::new();
        harness.set_in(MAX_GEOMETRY_LAYERS, 0, 0, 1);
    }

    fn box_vertices(min: [f32; 3], max: [f32; 3], tag: f32) -> Vec<Vertex> {
        (0..24)
            .map(|i| {
                let corner = i / 3;
                let pick = |axis: usize| {
                    if corner >> axis & 1 == 0 {
                        min[axis]
                    } else {
                        max[axis]
                    }
                };
                Vertex {
                    position: [pick(0), pick(1), pick(2)],
                    normal: [tag, 1.0, 0.0],
                }
            })
            .collect()
    }

    #[test]
    fn culling_draws_only_chunks_in_view() {
        use crate::{Camera, camera::OrbitCamera};

        let gpu = TestGpu::new();
        let mut arena = VertexArena::new(&gpu.device);
        let frustum = OrbitCamera::default().get_state(1.0).frustum();
        let cull = |arena: &mut VertexArena| {
            arena.finish_update(&gpu.device, &gpu.queue);
            let count = arena.cull(&gpu.device, &gpu.queue, Some(&frustum), ALL_LAYERS) as usize;
            let draws = gpu.read_buffer(arena.visible_buffer());
            let vertices = gpu.read_buffer(arena.vertex_buffer());
            let vertices: &[Vertex] = bytemuck::cast_slice(&vertices);
            let mut tags: Vec<f32> = bytemuck::cast_slice::<u8, DrawIndirectArgs>(
                &draws[..count * DRAW_ARGS_STRIDE as usize],
            )
            .iter()
            .map(|draw| {
                assert_eq!(draw.vertex_count, 24);
                vertices[draw.first_vertex as usize].normal[0]
            })
            .collect();
            tags.sort_by(f32::total_cmp);
            tags
        };

        let in_view = box_vertices([-1.0; 3], [1.0; 3], 1.0);
        let set = |arena: &mut VertexArena, chunk, vertices: &[Vertex]| {
            arena.set_chunk(&gpu.device, &gpu.queue, 0, index(chunk), vertices);
        };
        set(&mut arena, 1, &in_view);
        set(&mut arena, 2, &box_vertices([50.0; 3], [60.0; 3], 2.0));
        set(
            &mut arena,
            3,
            &box_vertices([-1.0, -1.0, 8.0], [1.0, 1.0, 9.0], 3.0),
        );
        set(&mut arena, 4, &box_vertices([-0.5; 3], [0.5; 3], 4.0));
        assert_eq!(cull(&mut arena), [1.0, 4.0]);

        set(&mut arena, 2, &box_vertices([0.0; 3], [0.5; 3], 2.0));
        assert_eq!(cull(&mut arena), [1.0, 2.0, 4.0]);
        arena.remove_chunk(0, index(1));
        assert_eq!(cull(&mut arena), [2.0, 4.0]);
        set(
            &mut arena,
            3,
            &box_vertices([-0.2, -0.2, -3.0], [0.2, 0.2, -2.0], 3.0),
        );
        assert_eq!(cull(&mut arena), [2.0, 3.0, 4.0]);
        assert_eq!(arena.chunk_count(ALL_LAYERS), 3);
    }
}
