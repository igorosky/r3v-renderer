//! Billboards: textured rectangles that face the camera, such as labels drawn
//! into a texture atlas.
//!
//! All billboards are drawn blended, by the alpha of their texture, so a set
//! has no GPU buffer of its own: every frame the billboards are sorted with
//! everything else that is blended and uploaded in that order. Sets have ids
//! of their own, apart from all other ids.

use std::{collections::BTreeMap, ops::Range};

use crate::{
    textures::NO_TEXTURE,
    transparency::{TransparentPass, check_opacity},
    wgpu_utils::{color_target, depth_state, srgb_to_linear},
};

/// Most billboards one set can have. A set with more is rejected.
pub const MAX_BILLBOARDS: usize = 1 << 16;

/// The region of a billboard without one.
const WHOLE_TEXTURE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// A set of billboards: a rectangle facing the camera at each of the
/// `positions`, all with the same texture.
#[derive(Clone, Debug, PartialEq)]
pub struct BillboardsDescription {
    /// The texture they show regions of, as `Renderer::upload_texture` returned
    /// it. Its alpha says how much of each pixel they cover. `None` draws them
    /// in their colors alone.
    pub texture: Option<usize>,
    /// Where the centers are: world coordinates, Y up, each one finite. At
    /// most `MAX_BILLBOARDS`, none draws nothing.
    pub positions: Vec<[f32; 3]>,
    /// Width and height, finite and at least 0: one pair for all billboards or
    /// one per billboard.
    pub sizes: Vec<[f32; 2]>,
    /// True: the sizes are pixels of the frame, whatever the distance. False:
    /// they are meters.
    pub size_in_pixels: bool,
    /// The region of the texture each billboard shows, as u0 v0 u1 v1 with
    /// (0, 0) the top left corner of the texture and (u0, v0) that of the
    /// billboard: none for the whole texture, one for all billboards or one per
    /// billboard. Finite.
    pub uv_rects: Vec<[f32; 4]>,
    /// sRGB, each component in 0..1, multiplying the texture: one color for all
    /// billboards or one per billboard.
    pub colors: Vec<[f32; 3]>,
    /// How much the billboards cover what is behind them, on top of the alpha
    /// of the texture: from 0 (draws nothing) to 1.
    pub opacity: f32,
    /// True: what is opaque and in front hides them. False: they are drawn
    /// over everything.
    pub depth_test: bool,
}

impl BillboardsDescription {
    /// Why the renderer would refuse this description, if it would. Whether the
    /// texture exists only the renderer knows.
    pub fn validate(&self) -> Result<(), String> {
        check_opacity(self.opacity)?;
        let count = self.positions.len();
        if count > MAX_BILLBOARDS {
            return Err(format!(
                "billboards have {count} positions, at most {MAX_BILLBOARDS} fit"
            ));
        }
        if let Some((k, position)) = self
            .positions
            .iter()
            .enumerate()
            .find(|(_, position)| !position.iter().all(|c| c.is_finite()))
        {
            return Err(format!(
                "billboard position {k} is not finite, got {position:?}"
            ));
        }
        if self.sizes.len() != 1 && self.sizes.len() != count {
            return Err(format!(
                "billboards need one size or one per billboard ({count}), got {} sizes",
                self.sizes.len()
            ));
        }
        if let Some((k, size)) = self
            .sizes
            .iter()
            .enumerate()
            .find(|(_, size)| !size.iter().all(|side| side.is_finite() && *side >= 0.0))
        {
            return Err(format!(
                "billboard size {k} needs sides that are finite and at least 0, got {size:?}"
            ));
        }
        if self.uv_rects.len() > 1 && self.uv_rects.len() != count {
            return Err(format!(
                "billboards need no uv rect, one or one per billboard ({count}), got {} rects",
                self.uv_rects.len()
            ));
        }
        if let Some((k, rect)) = self
            .uv_rects
            .iter()
            .enumerate()
            .find(|(_, rect)| !rect.iter().all(|c| c.is_finite()))
        {
            return Err(format!("billboard uv rect {k} is not finite, got {rect:?}"));
        }
        if self.colors.len() != 1 && self.colors.len() != count {
            return Err(format!(
                "billboards need one color or one per billboard ({count}), got {} colors",
                self.colors.len()
            ));
        }
        if let Some((k, color)) = self
            .colors
            .iter()
            .enumerate()
            .find(|(_, color)| !color.iter().all(|channel| (0.0..=1.0).contains(channel)))
        {
            return Err(format!(
                "billboard color {k} needs components between 0 and 1, got {color:?}"
            ));
        }
        Ok(())
    }
}

/// A billboard as the shader reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BillboardInstance {
    pub position: [f32; 3],
    /// 1 when the size is in pixels, else 0
    in_pixels: f32,
    size: [f32; 2],
    uv_rect: [f32; 4],
    /// Linear
    color: [f32; 3],
    opacity: f32,
}

/// The billboards of a valid `description` as the shader reads them, without
/// those that have a side of 0.
fn encode(description: &BillboardsDescription) -> Vec<BillboardInstance> {
    let colors: Vec<[f32; 3]> = description
        .colors
        .iter()
        .map(|color| color.map(|channel| srgb_to_linear(channel) as f32))
        .collect();
    let sizes = &description.sizes;
    let uv_rects = &description.uv_rects;
    description
        .positions
        .iter()
        .enumerate()
        .map(|(k, &position)| BillboardInstance {
            position,
            in_pixels: f32::from(u8::from(description.size_in_pixels)),
            // One value for all, or the billboard's own
            size: sizes[k.min(sizes.len() - 1)],
            uv_rect: uv_rects
                .get(k.min(uv_rects.len().saturating_sub(1)))
                .copied()
                .unwrap_or(WHOLE_TEXTURE),
            color: colors[k.min(colors.len() - 1)],
            opacity: description.opacity,
        })
        .filter(|billboard| !billboard.size.contains(&0.0))
        .collect()
}

struct Billboards {
    texture: usize,
    depth_test: bool,
    /// Empty when the set draws nothing
    instances: Vec<BillboardInstance>,
}

impl Billboards {
    fn new(description: &BillboardsDescription) -> Self {
        Self {
            texture: description.texture.unwrap_or(NO_TEXTURE),
            depth_test: description.depth_test,
            instances: if description.opacity > 0.0 {
                encode(description)
            } else {
                Vec::new()
            },
        }
    }
}

/// The billboard sets of a renderer.
pub(crate) struct BillboardBatch {
    depth_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    viewport_bind_group: wgpu::BindGroup,
    sets: BTreeMap<u64, Billboards>,
    next_id: u64,
}

impl BillboardBatch {
    /// Billboards drawn into `color_format`, sampling textures bound with
    /// `texture_layout`. `viewport_buffer` holds the frame size in pixels.
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_layout: &wgpu::BindGroupLayout,
        texture_layout: &wgpu::BindGroupLayout,
        viewport_buffer: &wgpu::Buffer,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let viewport_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Billboard Viewport Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let viewport_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Billboard Viewport Bind Group"),
            layout: &viewport_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: viewport_buffer.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Billboard Pipeline Layout"),
            bind_group_layouts: &[
                Some(camera_layout),
                Some(texture_layout),
                Some(&viewport_layout),
            ],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Billboard Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/billboard.wgsl").into()),
        });
        // Neither writes depth: a billboard is blended, and its clear parts
        // must hide nothing
        let pipeline = |depth_test: bool| {
            let mut depth_stencil = depth_state(true);
            if let Some(state) = &mut depth_stencil
                && !depth_test
            {
                state.depth_compare = Some(wgpu::CompareFunction::Always);
            }
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if depth_test {
                    "Billboard Render Pipeline"
                } else {
                    "Overlay Billboard Render Pipeline"
                }),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<BillboardInstance>()
                            as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3, // position
                            1 => Float32,   // in pixels
                            2 => Float32x2, // size
                            3 => Float32x4, // uv rect
                            4 => Float32x4, // color, opacity
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[color_target(color_format, true)],
                }),
                // Facing the camera, so nothing to cull
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            depth_pipeline: pipeline(true),
            overlay_pipeline: pipeline(false),
            viewport_bind_group,
            sets: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Adds a set. The caller has validated `description` and its texture.
    pub(crate) fn create(&mut self, description: &BillboardsDescription) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.sets.insert(id, Billboards::new(description));
        id
    }

    /// Replaces a set. The caller has validated `id`, `description` and its
    /// texture.
    pub(crate) fn update(&mut self, id: u64, description: &BillboardsDescription) {
        let set = self.sets.get_mut(&id).expect("the caller checked the id");
        *set = Billboards::new(description);
    }

    pub(crate) fn remove(&mut self, id: u64) {
        self.sets
            .remove(&id)
            .unwrap_or_else(|| panic!("billboards {id} do not exist"));
    }

    pub(crate) fn contains(&self, id: u64) -> bool {
        self.sets.contains_key(&id)
    }

    /// Leaves the sets of a removed texture without one: white.
    pub(crate) fn forget_texture(&mut self, texture: usize) {
        for set in self.sets.values_mut() {
            if set.texture == texture {
                set.texture = NO_TEXTURE;
            }
        }
    }

    /// Adds every billboard to `pass`.
    pub(crate) fn add_transparent(&self, pass: &mut TransparentPass) {
        for set in self.sets.values() {
            for &billboard in &set.instances {
                pass.add_billboard(set.texture, set.depth_test, billboard);
            }
        }
    }

    /// Prepares `pass` for `draw`, of billboards with a depth test or without.
    /// `buffer` holds them.
    pub(crate) fn begin(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        camera_bind_group: &wgpu::BindGroup,
        buffer: &wgpu::Buffer,
        depth_test: bool,
    ) {
        pass.set_pipeline(if depth_test {
            &self.depth_pipeline
        } else {
            &self.overlay_pipeline
        });
        pass.set_bind_group(0, camera_bind_group, &[]);
        pass.set_bind_group(2, &self.viewport_bind_group, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
    }

    /// Draws the `instances` of the buffer given to `begin`, with a texture.
    pub(crate) fn draw(
        pass: &mut wgpu::RenderPass<'_>,
        texture: &wgpu::BindGroup,
        instances: Range<u32>,
    ) {
        pass.set_bind_group(1, texture, &[]);
        pass.draw(0..6, instances);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description() -> BillboardsDescription {
        BillboardsDescription {
            texture: None,
            positions: vec![[0.0; 3], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            sizes: vec![[1.0, 2.0]],
            size_in_pixels: false,
            uv_rects: vec![],
            colors: vec![[0.0; 3]],
            opacity: 1.0,
            depth_test: true,
        }
    }

    #[track_caller]
    fn refused(description: BillboardsDescription, reason: &str) {
        let message = description.validate().expect_err("accepted");
        assert!(message.contains(reason), "{message:?} lacks {reason:?}");
    }

    #[test]
    fn valid_billboard_descriptions_pass() {
        assert_eq!(description().validate(), Ok(()));
        let one_each = BillboardsDescription {
            sizes: vec![[0.0, 1.0]; 3],
            uv_rects: vec![[1.0, 1.0, -1.0, 2.0]; 3],
            colors: vec![[0.0; 3], [0.5; 3], [1.0; 3]],
            ..description()
        };
        assert_eq!(one_each.validate(), Ok(()));
        let one_rect = BillboardsDescription {
            uv_rects: vec![WHOLE_TEXTURE],
            ..description()
        };
        assert_eq!(one_rect.validate(), Ok(()));
        // No billboards, with one value or none
        for (sizes, colors) in [(vec![], vec![]), (vec![[1.0; 2]], vec![[0.0; 3]])] {
            let none = BillboardsDescription {
                positions: vec![],
                sizes,
                colors,
                ..description()
            };
            assert_eq!(none.validate(), Ok(()));
        }
    }

    #[test]
    fn billboard_counts_have_to_match() {
        for sizes in [vec![], vec![[1.0; 2]; 2], vec![[1.0; 2]; 4]] {
            let sizes = BillboardsDescription {
                sizes,
                ..description()
            };
            refused(sizes, "one size or one per billboard (3)");
        }
        for colors in [vec![], vec![[0.0; 3]; 2], vec![[0.0; 3]; 4]] {
            let colors = BillboardsDescription {
                colors,
                ..description()
            };
            refused(colors, "one color or one per billboard (3)");
        }
        for count in [2, 4] {
            let uv_rects = BillboardsDescription {
                uv_rects: vec![WHOLE_TEXTURE; count],
                ..description()
            };
            refused(uv_rects, "no uv rect, one or one per billboard (3)");
        }
    }

    #[test]
    fn billboard_values_have_to_be_finite_and_in_range() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut position = description();
            position.positions[1][2] = bad;
            refused(position, "billboard position 1 is not finite");
            let mut size = description();
            size.sizes[0][1] = bad;
            refused(size, "billboard size 0");
            let mut uv_rect = description();
            uv_rect.uv_rects = vec![WHOLE_TEXTURE; 3];
            uv_rect.uv_rects[2][3] = bad;
            refused(uv_rect, "billboard uv rect 2 is not finite");
            let mut color = description();
            color.colors[0][1] = bad;
            refused(color, "billboard color 0");
        }
        let negative = BillboardsDescription {
            sizes: vec![[1.0, -0.5]],
            ..description()
        };
        refused(negative, "billboard size 0");
        for bad in [-0.1, 1.1] {
            let mut color = description();
            color.colors[0][0] = bad;
            refused(color, "between 0 and 1");
        }
        for opacity in [-0.1, 1.1, f32::NAN] {
            let billboards = BillboardsDescription {
                opacity,
                ..description()
            };
            refused(billboards, "opacity must be between 0 and 1");
        }
    }

    #[test]
    fn empty_billboards_are_not_encoded() {
        let instances = encode(&BillboardsDescription {
            sizes: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            ..description()
        });
        let positions: Vec<_> = instances.iter().map(|i| i.position).collect();
        assert_eq!(positions, [[1.0, 2.0, 3.0]]);
        let none = BillboardsDescription {
            sizes: vec![[0.0; 2]],
            ..description()
        };
        assert!(encode(&none).is_empty());
    }

    #[test]
    fn billboards_are_limited() {
        let fits = BillboardsDescription {
            positions: vec![[0.0; 3]; MAX_BILLBOARDS],
            ..description()
        };
        assert_eq!(fits.validate(), Ok(()));
        let over = BillboardsDescription {
            positions: vec![[0.0; 3]; MAX_BILLBOARDS + 1],
            ..description()
        };
        refused(over, "at most 65536");
    }

    #[test]
    fn billboard_values_reach_their_instance() {
        let instances = encode(&BillboardsDescription {
            sizes: vec![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            size_in_pixels: true,
            colors: vec![[0.5, 0.0, 1.0]],
            opacity: 0.25,
            ..description()
        });
        assert_eq!(instances.len(), 3);
        assert_eq!(instances[1].position, [1.0, 2.0, 3.0]);
        assert_eq!(instances[2].size, [5.0, 6.0]);
        assert_eq!(instances[2].uv_rect, WHOLE_TEXTURE);
        assert_eq!(instances[0].in_pixels, 1.0);
        assert_eq!(instances[0].opacity, 0.25);
        let [r, g, b] = instances[2].color;
        // 0.5 in sRGB is about 0.214 in linear
        assert!((r - 0.214).abs() < 1.0e-3 && g == 0.0 && (b - 1.0).abs() < 1.0e-6);

        let rects = [[0.0, 0.0, 0.5, 0.5], [0.5; 4], [1.0; 4]];
        for (uv_rects, expected) in [(rects.to_vec(), rects), (vec![rects[0]], [rects[0]; 3])] {
            let instances = encode(&BillboardsDescription {
                uv_rects,
                ..description()
            });
            let encoded: Vec<_> = instances.iter().map(|i| i.uv_rect).collect();
            assert_eq!(encoded, expected);
            assert_eq!(instances[0].in_pixels, 0.0);
        }
    }
}
