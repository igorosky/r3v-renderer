//! The textures of asset instances: 8 bit sRGB RGBA images, uploaded, written
//! over and removed by id. Ids count up and are never used again.

use std::collections::BTreeMap;

use crate::wgpu_utils::destroy_texture;

/// The white texture of an instance without one. No upload returns it.
pub(crate) const NO_TEXTURE: usize = 0;

/// Why a texture of this size would be refused, if it would: a side of it is 0
/// or longer than `max_side`.
pub(crate) fn check_size(width: u32, height: u32, max_side: u32) -> Result<(), String> {
    let sides = 1..=max_side;
    if sides.contains(&width) && sides.contains(&height) {
        Ok(())
    } else {
        Err(format!(
            "texture size must be between 1x1 and {max_side}x{max_side}, got {width}x{height}"
        ))
    }
}

/// Why `len` bytes would be refused as the pixels of a texture of this size,
/// if they would.
pub(crate) fn check_data(width: u32, height: u32, len: usize) -> Result<(), String> {
    let needed = u64::from(width) * u64::from(height) * 4;
    if len as u64 == needed {
        Ok(())
    } else {
        Err(format!(
            "a {width}x{height} texture needs {needed} bytes of RGBA, got {len}"
        ))
    }
}

struct Texture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

/// Every texture there is, `NO_TEXTURE` among them.
pub(crate) struct Textures {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    textures: BTreeMap<usize, Texture>,
    next_id: usize,
}

impl Textures {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mut textures = Self {
            layout: create_layout(device),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Asset Texture Sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            textures: BTreeMap::new(),
            next_id: NO_TEXTURE,
        };
        // The first one, so it gets the id `NO_TEXTURE`
        textures.upload(device, queue, 1, 1, &[255; 4]);
        textures
    }

    /// The layout of `bind_group`, for the pipelines that sample a texture.
    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Whether `upload` returned `id` and it was not removed since.
    pub(crate) fn contains(&self, id: usize) -> bool {
        id != NO_TEXTURE && self.textures.contains_key(&id)
    }

    /// Width and height of a texture that `contains`.
    #[cfg(feature = "js")]
    pub(crate) fn size(&self, id: usize) -> Option<(u32, u32)> {
        self.contains(id).then(|| {
            let texture = &self.textures[&id].texture;
            (texture.width(), texture.height())
        })
    }

    fn expect(&self, id: usize) -> &Texture {
        assert!(self.contains(id), "texture {id} does not exist");
        &self.textures[&id]
    }

    /// What binds the texture `id`, `NO_TEXTURE` or one that `contains`.
    pub(crate) fn bind_group(&self, id: usize) -> &wgpu::BindGroup {
        &self.textures[&id].bind_group
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> usize {
        let max_side = device.limits().max_texture_dimension_2d;
        if let Err(message) =
            check_size(width, height, max_side).and_then(|()| check_data(width, height, rgba.len()))
        {
            panic!("{message}");
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Asset Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write(queue, &texture, rgba);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Asset Texture Bind Group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let id = self.next_id;
        self.next_id += 1;
        self.textures.insert(
            id,
            Texture {
                texture,
                bind_group,
            },
        );
        id
    }

    /// Replaces the pixels of the texture `id`, which keeps its size.
    pub(crate) fn update(&self, queue: &wgpu::Queue, id: usize, rgba: &[u8]) {
        let texture = &self.expect(id).texture;
        if let Err(message) = check_data(texture.width(), texture.height(), rgba.len()) {
            panic!("{message}");
        }
        write(queue, texture, rgba);
    }

    /// Frees the texture `id`. Nothing may use it afterwards.
    pub(crate) fn remove(&mut self, queue: &wgpu::Queue, id: usize) {
        self.expect(id);
        if let Some(removed) = self.textures.remove(&id) {
            destroy_texture(queue, removed.texture);
        }
    }
}

/// Writes all the pixels of `texture`.
fn write(queue: &wgpu::Queue, texture: &wgpu::Texture, rgba: &[u8]) {
    queue.write_texture(
        texture.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width() * 4),
            rows_per_image: None,
        },
        texture.size(),
    );
}

fn create_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Asset Texture Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}
