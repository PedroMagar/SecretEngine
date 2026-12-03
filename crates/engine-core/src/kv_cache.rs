use anyhow::{Result, bail};
use engine_cuda::DeviceBuffer;
use std::collections::VecDeque;

pub struct QsaPagedLayerPool {
    pub k_cache: DeviceBuffer,
    pub v_cache: DeviceBuffer,
    pub k_scales: DeviceBuffer,
    pub v_scales: DeviceBuffer,
    pub block_keys: DeviceBuffer,
}

impl QsaPagedLayerPool {
    pub fn allocate(
        total_phys_blocks: usize,
        num_kv_heads: usize,
        head_dim: usize,
        idx_dim: usize,
    ) -> Result<Self> {
        let cache_bytes = total_phys_blocks * 4 * num_kv_heads * head_dim;
        let scale_bytes = total_phys_blocks * num_kv_heads * 2;
        let block_key_bytes = total_phys_blocks * idx_dim * 2;

        Ok(Self {
            k_cache: DeviceBuffer::alloc(cache_bytes)?,
            v_cache: DeviceBuffer::alloc(cache_bytes)?,
            k_scales: DeviceBuffer::alloc(scale_bytes)?,
            v_scales: DeviceBuffer::alloc(scale_bytes)?,
            block_keys: DeviceBuffer::alloc(block_key_bytes)?,
        })
    }
}

pub struct GdnLayerPool {
    pub state_pool: DeviceBuffer,
}

impl GdnLayerPool {
    pub fn allocate(max_slots: usize, num_heads: usize, head_dim: usize) -> Result<Self> {
        let bytes = max_slots * num_heads * head_dim * head_dim * std::mem::size_of::<f32>();
        Ok(Self {
            state_pool: DeviceBuffer::alloc(bytes)?,
        })
    }
}

pub struct SequenceResources {
    pub seq_slot: usize,
    pub gdn_slot: usize,
    pub allocated_blocks: Vec<i32>,
    pub max_allowed_tokens: usize,
    pub rope_scale: f32,
}

pub struct PagedMemoryManager {
    free_phys_blocks: VecDeque<i32>,
    free_seq_slots: VecDeque<usize>,
    free_gdn_slots: VecDeque<usize>,
    host_page_tables: Vec<i32>,
    pub gpu_page_tables: DeviceBuffer,
    pub max_seqs: usize,
    pub max_blocks_per_seq: usize,
    pub total_phys_blocks: usize,
}

impl PagedMemoryManager {
    pub fn new(
        total_phys_blocks: usize,
        max_seqs: usize,
        max_blocks_per_seq: usize,
    ) -> Result<Self> {
        let free_phys_blocks = (0..total_phys_blocks as i32).collect();
        let free_seq_slots = (0..max_seqs).collect();
        let free_gdn_slots = (0..max_seqs).collect();

        let table_elems = max_seqs * max_blocks_per_seq;
        let host_page_tables = vec![-1i32; table_elems];
        let gpu_page_tables = DeviceBuffer::alloc(table_elems * std::mem::size_of::<i32>())?;

        Ok(Self {
            free_phys_blocks,
            free_seq_slots,
            free_gdn_slots,
            host_page_tables,
            gpu_page_tables,
            max_seqs,
            max_blocks_per_seq,
            total_phys_blocks,
        })
    }

    pub fn free_block_count(&self) -> usize {
        self.free_phys_blocks.len()
    }

    pub fn acquire_sequence(
        &mut self,
        max_allowed_tokens: usize,
        native_context_len: usize,
        max_multiplier: f32,
    ) -> Result<SequenceResources> {
        let abs_limit = (native_context_len as f32 * max_multiplier) as usize;
        if max_allowed_tokens > abs_limit {
            bail!(
                "Contexto solicitado ({}) excede o limite 4x configurado ({})",
                max_allowed_tokens,
                abs_limit
            );
        }

        let seq_slot = self
            .free_seq_slots
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("Sem slots de sequência livres"))?;
        let gdn_slot = self
            .free_gdn_slots
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("Sem slots GDN livres"))?;

        let rope_scale = (max_allowed_tokens as f32 / native_context_len as f32).clamp(1.0, max_multiplier);

        Ok(SequenceResources {
            seq_slot,
            gdn_slot,
            allocated_blocks: Vec::new(),
            max_allowed_tokens,
            rope_scale,
        })
    }

    pub fn ensure_block_for_pos(&mut self, seq: &mut SequenceResources, pos: usize) -> Result<()> {
        if pos >= seq.max_allowed_tokens {
            bail!(
                "Sequência atingiu seu teto de contexto ({} tokens)",
                seq.max_allowed_tokens
            );
        }
        let logical_block = pos >> 2;
        if logical_block >= self.max_blocks_per_seq {
            bail!("Bloco lógico excede max_blocks_per_seq");
        }

        if logical_block >= seq.allocated_blocks.len() {
            let phys = self
                .free_phys_blocks
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("PagedKvPool esgotado na VRAM"))?;
            seq.allocated_blocks.push(phys);
            let idx = seq.seq_slot * self.max_blocks_per_seq + logical_block;
            self.host_page_tables[idx] = phys;
        }
        Ok(())
    }

    pub fn sync_page_tables_to_gpu(&self) -> Result<()> {
        self.gpu_page_tables
            .copy_from_host(bytemuck::cast_slice(&self.host_page_tables))
    }

    pub fn release_sequence(&mut self, mut seq: SequenceResources) {
        let base = seq.seq_slot * self.max_blocks_per_seq;
        for logical_idx in 0..seq.allocated_blocks.len() {
            self.host_page_tables[base + logical_idx] = -1;
        }
        for phys in seq.allocated_blocks.drain(..) {
            self.free_phys_blocks.push_back(phys);
        }
        self.free_seq_slots.push_back(seq.seq_slot);
        self.free_gdn_slots.push_back(seq.gdn_slot);
    }
}