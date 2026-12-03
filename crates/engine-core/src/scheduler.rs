use crate::kv_cache::{PagedMemoryManager, SequenceResources};
use crate::sampler::{SamplingParams, sample_next_token};
use anyhow::Result;
use engine_cuda::SeqStepDesc;
use std::collections::VecDeque;
use tokio::sync::mpsc;

pub struct InferenceRequest {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub sampling: SamplingParams,
    pub max_context_tokens: usize, // Ex.: 524288 (agente 2x) ou 131072 (sub-agente)
    pub token_tx: mpsc::UnboundedSender<Result<String>>,
}

pub struct ActiveSequence {
    pub req: InferenceRequest,
    pub resources: SequenceResources,
    pub pos: usize,
    pub prompt_cursor: usize,
    pub generated_tokens: usize,
    pub last_token: u32,
    pub global_step: i32,
}

pub struct ContinuousBatchScheduler {
    waiting: VecDeque<InferenceRequest>,
    running: Vec<ActiveSequence>,
    pub mem_mgr: PagedMemoryManager,
    native_context_len: usize,
    max_multiplier: f32,
    step_counter: i32,
}

impl ContinuousBatchScheduler {
    pub fn new(
        mem_mgr: PagedMemoryManager,
        native_context_len: usize,
        max_multiplier: f32,
    ) -> Self {
        Self {
            waiting: VecDeque::new(),
            running: Vec::new(),
            mem_mgr,
            native_context_len,
            max_multiplier,
            step_counter: 0,
        }
    }

    pub fn enqueue(&mut self, req: InferenceRequest) {
        self.waiting.push_back(req);
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn active_count(&self) -> usize {
        self.running.len()
    }

    // Promove requisições da fila enquanto houver slots e blocos físicos livres
    pub fn schedule_waiting(&mut self) {
        while let Some(front) = self.waiting.front() {
            let needed_blocks = (front.prompt_ids.len() + 3) / 4;
            if self.mem_mgr.free_block_count() < needed_blocks + 16 {
                break;
            }
            let req = self.waiting.pop_front().unwrap();
            match self.mem_mgr.acquire_sequence(
                req.max_context_tokens,
                self.native_context_len,
                self.max_multiplier,
            ) {
                Ok(resources) => {
                    let first_tok = *req.prompt_ids.first().unwrap_or(&0);
                    self.running.push(ActiveSequence {
                        req,
                        resources,
                        pos: 0,
                        prompt_cursor: 0,
                        generated_tokens: 0,
                        last_token: first_tok,
                        global_step: 0,
                    });
                }
                Err(e) => {
                    let _ = req.token_tx.send(Err(e));
                }
            }
        }
    }

    // Prepara os descritores de lote da iteração atual e garante alocação dos blocos físicos
    pub fn prepare_batch(&mut self) -> Result<Vec<SeqStepDesc>> {
        self.schedule_waiting();
        let mut batch = Vec::with_capacity(self.running.len());
        let mut completed_indices = Vec::new();

        for (idx, seq) in self.running.iter_mut().enumerate() {
            if let Err(e) = self.mem_mgr.ensure_block_for_pos(&mut seq.resources, seq.pos) {
                let _ = seq.req.token_tx.send(Err(e));
                completed_indices.push(idx);
                continue;
            }

            let tok = if seq.prompt_cursor < seq.req.prompt_ids.len() {
                seq.req.prompt_ids[seq.prompt_cursor]
            } else {
                seq.last_token
            };

            self.step_counter = self.step_counter.wrapping_add(1).max(1);
            seq.global_step = self.step_counter;

            batch.push(SeqStepDesc {
                token_id: tok as i32,
                pos: seq.pos as i32,
                seq_slot: seq.resources.seq_slot as i32,
                gdn_slot: seq.resources.gdn_slot as i32,
                rope_scale: seq.resources.rope_scale,
                seq_step: seq.global_step,
            });
        }

        for idx in completed_indices.into_iter().rev() {
            let finished = self.running.remove(idx);
            self.mem_mgr.release_sequence(finished.resources);
        }

        if !batch.is_empty() {
            self.mem_mgr.sync_page_tables_to_gpu()?;
        }
        Ok(batch)
    }

    // Processa os logits retornados pelo batch, emite tokens SSE e libera sequências finalizadas
    pub fn commit_batch_outputs<F>(
        &mut self,
        logits_per_seq: &mut [Vec<f32>],
        eos_id: u32,
        mut decode_piece: F,
    ) where
        F: FnMut(u32) -> Result<String>,
    {
        let mut to_remove = Vec::new();

        for (idx, seq) in self.running.iter_mut().enumerate() {
            seq.pos += 1;
            if seq.prompt_cursor + 1 < seq.req.prompt_ids.len() {
                seq.prompt_cursor += 1;
                continue;
            }
            seq.prompt_cursor = seq.req.prompt_ids.len();

            let next_id = sample_next_token(&mut logits_per_seq[idx], &seq.req.sampling);
            seq.last_token = next_id;
            seq.generated_tokens += 1;

            if next_id == eos_id || seq.generated_tokens >= seq.req.sampling.max_tokens {
                to_remove.push(idx);
                continue;
            }

            match decode_piece(next_id) {
                Ok(piece) => {
                    if seq.req.token_tx.send(Ok(piece)).is_err() {
                        to_remove.push(idx);
                    }
                }
                Err(e) => {
                    let _ = seq.req.token_tx.send(Err(e));
                    to_remove.push(idx);
                }
            }
        }

        for idx in to_remove.into_iter().rev() {
            let finished = self.running.remove(idx);
            self.mem_mgr.release_sequence(finished.resources);
        }
    }
}